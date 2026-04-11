"""NumPy-accelerated MLP policy-value model (optional backend)."""

from __future__ import annotations

import math
import pickle
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

from .encoding import ActionCodec

try:
    import numpy as np
except Exception:  # pragma: no cover - exercised when numpy is unavailable
    np = None


NUM_ACTIONS = ActionCodec.NUM_ACTIONS
_SCORE_NORM = 50.0
INPUT_DIM = (7 * NUM_ACTIONS) + 8  # 456
HIDDEN_DIM = 256
MODEL_TYPE_MARKER = "mlp_v1"


def _require_numpy() -> None:
    if np is None:  # pragma: no cover - depends on local environment
        raise RuntimeError(
            "WhiskMLPModel requires numpy. Install it (for example: pip install numpy) "
            "or use --model-backend tabular."
        )


def _obs_to_vec(obs: Dict[str, object]) -> "np.ndarray":
    _require_numpy()

    vec = np.empty(INPUT_DIM, dtype=np.float32)
    idx = 0
    for key in (
        "board_self",
        "board_opponent",
        "board_empty",
        "age_self",
        "age_opponent",
        "reserved",
        "legal_action_mask",
    ):
        arr = np.asarray(obs[key], dtype=np.float32)
        vec[idx : idx + NUM_ACTIONS] = arr
        idx += NUM_ACTIONS

    score_self = float(obs.get("score_self", 0.0))
    score_opp = float(obs.get("score_opponent", 0.0))
    vec[idx] = min(1.0, score_self / _SCORE_NORM)
    idx += 1
    vec[idx] = min(1.0, score_opp / _SCORE_NORM)
    idx += 1
    vec[idx] = max(-1.0, min(1.0, (score_self - score_opp) / _SCORE_NORM))
    idx += 1
    vec[idx] = float(obs.get("pending_self", 0.0))
    idx += 1
    vec[idx] = float(obs.get("pending_opponent", 0.0))
    idx += 1
    vec[idx] = 1.0 if obs.get("viewer_mark") == "O" else 0.0
    idx += 1
    turn = float(obs.get("turn", 0.0))
    angle = 2.0 * math.pi * (turn % 256.0) / 256.0
    vec[idx] = math.sin(angle)
    idx += 1
    vec[idx] = math.cos(angle)

    return vec


def _softmax(logits: "np.ndarray") -> "np.ndarray":
    shifted = logits - float(np.max(logits))
    exps = np.exp(shifted).astype(np.float32, copy=False)
    denom = float(np.sum(exps))
    if denom <= 0.0:
        return np.full_like(logits, 1.0 / max(1, logits.shape[0]), dtype=np.float32)
    return exps / denom


def _layernorm_forward(
    x: "np.ndarray",
    gamma: "np.ndarray",
    beta: "np.ndarray",
    eps: float,
) -> Tuple["np.ndarray", "np.ndarray", float]:
    mean = float(np.mean(x))
    var = float(np.var(x))
    inv_std = 1.0 / math.sqrt(var + eps)
    x_hat = (x - mean) * inv_std
    y = (gamma * x_hat) + beta
    return y, x_hat, inv_std


def _layernorm_backward(
    d_out: "np.ndarray",
    x_hat: "np.ndarray",
    inv_std: float,
    gamma: "np.ndarray",
) -> Tuple["np.ndarray", "np.ndarray", "np.ndarray"]:
    n = float(d_out.shape[0])
    d_beta = d_out
    d_gamma = d_out * x_hat
    d_x_hat = d_out * gamma
    sum_dxhat = float(np.sum(d_x_hat))
    sum_dxhat_xhat = float(np.sum(d_x_hat * x_hat))
    d_x = (inv_std / n) * ((n * d_x_hat) - sum_dxhat - (x_hat * sum_dxhat_xhat))
    return d_x, d_gamma, d_beta


class WhiskMLPModel:
    """Two-hidden-layer policy-value MLP with NumPy backprop."""

    def __init__(
        self,
        hidden_dim: int = HIDDEN_DIM,
        policy_lr: float = 3e-3,
        value_lr: float = 1e-3,
        momentum: float = 0.9,
        weight_decay: float = 1e-4,
        grad_clip: float = 1.0,
        seed: int = 0,
        ln_eps: float = 1e-5,
    ) -> None:
        _require_numpy()
        self.hidden_dim = int(hidden_dim)
        self.policy_lr = float(policy_lr)
        self.value_lr = float(value_lr)
        self.momentum = float(momentum)
        self.weight_decay = float(weight_decay)
        self.grad_clip = float(grad_clip)
        self.ln_eps = float(ln_eps)
        self.seed = int(seed)

        rng = np.random.default_rng(self.seed)

        def he_uniform(in_dim: int, out_dim: int) -> "np.ndarray":
            bound = math.sqrt(6.0 / float(in_dim))
            return rng.uniform(-bound, bound, size=(in_dim, out_dim)).astype(np.float32)

        self.params = {
            "W1": he_uniform(INPUT_DIM, self.hidden_dim),
            "b1": np.zeros((self.hidden_dim,), dtype=np.float32),
            "ln1_gamma": np.ones((self.hidden_dim,), dtype=np.float32),
            "ln1_beta": np.zeros((self.hidden_dim,), dtype=np.float32),
            "W2": he_uniform(self.hidden_dim, self.hidden_dim),
            "b2": np.zeros((self.hidden_dim,), dtype=np.float32),
            "ln2_gamma": np.ones((self.hidden_dim,), dtype=np.float32),
            "ln2_beta": np.zeros((self.hidden_dim,), dtype=np.float32),
            "Wp": rng.uniform(-0.01, 0.01, size=(self.hidden_dim, NUM_ACTIONS)).astype(np.float32),
            "bp": np.zeros((NUM_ACTIONS,), dtype=np.float32),
            "Wv": rng.uniform(-0.01, 0.01, size=(self.hidden_dim,)).astype(np.float32),
            "bv": np.array(0.0, dtype=np.float32),
        }
        self.mom = {name: np.zeros_like(param) for name, param in self.params.items()}

    def _forward(self, x: "np.ndarray") -> Dict[str, "np.ndarray | float"]:
        z1 = (x @ self.params["W1"]) + self.params["b1"]
        n1, xhat1, inv1 = _layernorm_forward(z1, self.params["ln1_gamma"], self.params["ln1_beta"], self.ln_eps)
        h1 = np.maximum(n1, 0.0)

        z2 = (h1 @ self.params["W2"]) + self.params["b2"]
        n2, xhat2, inv2 = _layernorm_forward(z2, self.params["ln2_gamma"], self.params["ln2_beta"], self.ln_eps)
        h2 = np.maximum(n2, 0.0)

        logits = (h2 @ self.params["Wp"]) + self.params["bp"]
        value_logit = float((h2 @ self.params["Wv"]) + self.params["bv"])

        return {
            "x": x,
            "z1": z1,
            "n1": n1,
            "xhat1": xhat1,
            "inv1": inv1,
            "h1": h1,
            "z2": z2,
            "n2": n2,
            "xhat2": xhat2,
            "inv2": inv2,
            "h2": h2,
            "logits": logits,
            "value_logit": value_logit,
        }

    def predict(self, obs: Dict[str, object]) -> Tuple[List[float], float]:
        legal_mask = np.asarray(obs["legal_action_mask"], dtype=np.float32)
        x = _obs_to_vec(obs)
        cache = self._forward(x)

        logits = cache["logits"]
        assert isinstance(logits, np.ndarray)
        masked_logits = np.where(legal_mask > 0.0, logits, np.float32(-1e9))
        priors = _softmax(masked_logits)

        value_logit = float(cache["value_logit"])
        value = math.tanh(value_logit)
        return priors.astype(np.float64).tolist(), float(value)

    def _sgd_step(self, name: str, grad: "np.ndarray", lr: float) -> None:
        g = np.clip(grad, -self.grad_clip, self.grad_clip)
        g = g + (self.weight_decay * self.params[name])
        self.mom[name] = (self.momentum * self.mom[name]) + g
        self.params[name] = self.params[name] - (lr * self.mom[name])

    def train_on_examples(
        self,
        examples: Sequence[Dict[str, object]],
        policy_lr: float | None = None,
        value_lr: float | None = None,
    ) -> None:
        p_lr = float(self.policy_lr if policy_lr is None else policy_lr)
        v_lr = float(self.value_lr if value_lr is None else value_lr)

        for ex in examples:
            obs = ex["obs"]
            target_policy = np.asarray(ex["policy_target"], dtype=np.float32)
            target_value = float(ex["value_target"])
            legal_mask = np.asarray(obs["legal_action_mask"], dtype=np.float32)

            x = _obs_to_vec(obs)
            cache = self._forward(x)

            logits = cache["logits"]
            h2 = cache["h2"]
            n2 = cache["n2"]
            z2 = cache["z2"]
            xhat2 = cache["xhat2"]
            inv2 = float(cache["inv2"])
            h1 = cache["h1"]
            n1 = cache["n1"]
            z1 = cache["z1"]
            xhat1 = cache["xhat1"]
            inv1 = float(cache["inv1"])

            assert isinstance(logits, np.ndarray)
            assert isinstance(h2, np.ndarray)
            assert isinstance(n2, np.ndarray)
            assert isinstance(z2, np.ndarray)
            assert isinstance(xhat2, np.ndarray)
            assert isinstance(h1, np.ndarray)
            assert isinstance(n1, np.ndarray)
            assert isinstance(z1, np.ndarray)
            assert isinstance(xhat1, np.ndarray)

            masked_logits = np.where(legal_mask > 0.0, logits, np.float32(-1e9))
            probs = _softmax(masked_logits)
            d_logits = (probs - target_policy) * legal_mask

            value_logit = float(cache["value_logit"])
            value = math.tanh(value_logit)
            d_value_logit = 2.0 * (value - target_value) * (1.0 - (value * value))

            gWp = np.outer(h2, d_logits)
            gbp = d_logits
            gWv = h2 * d_value_logit
            gbv = np.array(d_value_logit, dtype=np.float32)

            dh2 = (self.params["Wp"] @ d_logits) + (self.params["Wv"] * d_value_logit)

            dn2 = dh2 * (n2 > 0.0)
            dz2, gln2_gamma, gln2_beta = _layernorm_backward(
                dn2,
                xhat2,
                inv2,
                self.params["ln2_gamma"],
            )

            gW2 = np.outer(h1, dz2)
            gb2 = dz2
            dh1 = self.params["W2"] @ dz2

            dn1 = dh1 * (n1 > 0.0)
            dz1, gln1_gamma, gln1_beta = _layernorm_backward(
                dn1,
                xhat1,
                inv1,
                self.params["ln1_gamma"],
            )

            gW1 = np.outer(x, dz1)
            gb1 = dz1

            self._sgd_step("W1", gW1, p_lr)
            self._sgd_step("b1", gb1, p_lr)
            self._sgd_step("ln1_gamma", gln1_gamma, p_lr)
            self._sgd_step("ln1_beta", gln1_beta, p_lr)
            self._sgd_step("W2", gW2, p_lr)
            self._sgd_step("b2", gb2, p_lr)
            self._sgd_step("ln2_gamma", gln2_gamma, p_lr)
            self._sgd_step("ln2_beta", gln2_beta, p_lr)
            self._sgd_step("Wp", gWp, p_lr)
            self._sgd_step("bp", gbp, p_lr)
            self._sgd_step("Wv", gWv, v_lr)
            self._sgd_step("bv", gbv, v_lr)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "__whisk_model_type__": MODEL_TYPE_MARKER,
            "config": {
                "hidden_dim": self.hidden_dim,
                "policy_lr": self.policy_lr,
                "value_lr": self.value_lr,
                "momentum": self.momentum,
                "weight_decay": self.weight_decay,
                "grad_clip": self.grad_clip,
                "seed": self.seed,
                "ln_eps": self.ln_eps,
            },
            "params": self.params,
        }
        with path.open("wb") as f:
            pickle.dump(payload, f)

    @classmethod
    def load(cls, path: Path) -> "WhiskMLPModel":
        _require_numpy()
        with path.open("rb") as f:
            payload = pickle.load(f)

        if not isinstance(payload, dict):
            raise ValueError(f"Invalid MLP checkpoint payload: {path}")
        marker = str(payload.get("__whisk_model_type__", "")).lower()
        if not marker.startswith("mlp"):
            raise ValueError(f"Checkpoint is not an MLP model: {path}")

        cfg = dict(payload.get("config", {}))
        model = cls(
            hidden_dim=int(cfg.get("hidden_dim", HIDDEN_DIM)),
            policy_lr=float(cfg.get("policy_lr", 3e-3)),
            value_lr=float(cfg.get("value_lr", 1e-3)),
            momentum=float(cfg.get("momentum", 0.9)),
            weight_decay=float(cfg.get("weight_decay", 1e-4)),
            grad_clip=float(cfg.get("grad_clip", 1.0)),
            seed=int(cfg.get("seed", 0)),
            ln_eps=float(cfg.get("ln_eps", 1e-5)),
        )

        params = payload.get("params", {})
        if not isinstance(params, dict):
            raise ValueError(f"Checkpoint missing params: {path}")

        for key, current in model.params.items():
            if key not in params:
                raise ValueError(f"Checkpoint missing parameter '{key}': {path}")
            model.params[key] = np.asarray(params[key], dtype=np.float32)
            if model.params[key].shape != current.shape:
                raise ValueError(
                    f"Checkpoint parameter shape mismatch for '{key}': "
                    f"got {model.params[key].shape}, expected {current.shape}"
                )

        model.mom = {name: np.zeros_like(param) for name, param in model.params.items()}
        return model

    def copy(self) -> "WhiskMLPModel":
        new_model = WhiskMLPModel(
            hidden_dim=self.hidden_dim,
            policy_lr=self.policy_lr,
            value_lr=self.value_lr,
            momentum=self.momentum,
            weight_decay=self.weight_decay,
            grad_clip=self.grad_clip,
            seed=self.seed,
            ln_eps=self.ln_eps,
        )
        new_model.params = {name: np.copy(param) for name, param in self.params.items()}
        new_model.mom = {name: np.copy(momentum) for name, momentum in self.mom.items()}
        return new_model

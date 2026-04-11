"""Lightweight policy-value model for Whisk self-play training.

This milestone implementation is intentionally simple and dependency-free.
It uses tabular statistics keyed by encoded observations.
"""

from __future__ import annotations

import math
import pickle
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

from .encoding import ActionCodec


StateKey = Tuple[int, ...]
MODEL_TYPE_MARKER = "tabular_v2"


def _softmax(xs: Sequence[float]) -> List[float]:
    if not xs:
        return []
    m = max(xs)
    exps = [math.exp(x - m) for x in xs]
    denom = sum(exps)
    if denom <= 0:
        return [1.0 / len(xs)] * len(xs)
    return [x / denom for x in exps]


@dataclass
class StateStats:
    policy_logits: List[float] = field(default_factory=lambda: [0.0] * ActionCodec.NUM_ACTIONS)
    value_sum: float = 0.0
    value_count: int = 0


class WhiskPolicyValueModel:
    """Tabular policy/value approximator.

    `predict` returns priors over legal actions and a scalar value in [-1, 1].
    `train_on_examples` updates state statistics from self-play targets.
    """

    def __init__(self) -> None:
        self.table: Dict[StateKey, StateStats] = {}

    @staticmethod
    def _legacy_state_key(obs: Dict[str, object]) -> StateKey:
        """Legacy key used by older checkpoints (occupancy + viewer + turn)."""
        board_self = obs["board_self"]
        board_opp = obs["board_opponent"]
        viewer = 1 if obs["viewer_mark"] == "O" else 2
        turn_mod = int(obs["turn"]) % 256

        key: List[int] = [viewer, turn_mod]
        for s, o in zip(board_self, board_opp):
            # 0 empty, 1 self, 2 opp
            if s:
                key.append(1)
            elif o:
                key.append(2)
            else:
                key.append(0)
        return tuple(key)

    @staticmethod
    def state_key(obs: Dict[str, object]) -> StateKey:
        """Feature-rich key used for newer checkpoints.

        Includes pending/reserved/scores/age so online inference can react to
        transient simultaneous-move context.
        """
        board_self = list(obs["board_self"])
        board_opp = list(obs["board_opponent"])
        reserved = list(obs.get("reserved", [0] * ActionCodec.NUM_ACTIONS))
        age_self = list(obs.get("age_self", [0.0] * ActionCodec.NUM_ACTIONS))
        age_opp = list(obs.get("age_opponent", [0.0] * ActionCodec.NUM_ACTIONS))

        viewer = 1 if obs["viewer_mark"] == "O" else 2
        turn_mod = int(obs["turn"]) % 256
        pending_self = int(obs.get("pending_self", 0))
        pending_opp = int(obs.get("pending_opponent", 0))
        score_self = max(0, min(63, int(obs.get("score_self", 0))))
        score_opp = max(0, min(63, int(obs.get("score_opponent", 0))))
        score_diff = max(-63, min(63, score_self - score_opp))

        key: List[int] = [
            viewer,
            turn_mod,
            pending_self,
            pending_opp,
            score_self,
            score_opp,
            score_diff + 63,  # shift to non-negative bucket
        ]

        for i in range(ActionCodec.NUM_ACTIONS):
            if board_self[i]:
                age_bucket = max(0, min(5, int(round(float(age_self[i]) * 5))))
                key.append(1 + age_bucket)  # 1..6
            elif board_opp[i]:
                age_bucket = max(0, min(5, int(round(float(age_opp[i]) * 5))))
                key.append(10 + age_bucket)  # 10..15
            elif reserved[i]:
                key.append(20)
            else:
                key.append(0)
        return tuple(key)

    def predict(self, obs: Dict[str, object]) -> Tuple[List[float], float]:
        legal_mask = list(obs["legal_action_mask"])
        key = self.state_key(obs)
        stats = self.table.get(key)
        if stats is None:
            # Keep compatibility with legacy checkpoints that only encoded
            # committed occupancy/turn features.
            stats = self.table.get(self._legacy_state_key(obs))

        if stats is None:
            legal_count = sum(legal_mask)
            if legal_count == 0:
                priors = [0.0] * ActionCodec.NUM_ACTIONS
            else:
                p = 1.0 / legal_count
                priors = [p if legal_mask[i] else 0.0 for i in range(ActionCodec.NUM_ACTIONS)]
            return priors, 0.0

        masked_logits = [stats.policy_logits[i] if legal_mask[i] else -1e9 for i in range(ActionCodec.NUM_ACTIONS)]
        priors = _softmax(masked_logits)
        value = 0.0 if stats.value_count == 0 else max(-1.0, min(1.0, stats.value_sum / stats.value_count))
        return priors, value

    def train_on_examples(
        self,
        examples: Sequence[Dict[str, object]],
        policy_lr: float = 0.4,
        value_lr: float = 0.2,
    ) -> None:
        for ex in examples:
            obs = ex["obs"]
            target_policy = list(ex["policy_target"])
            target_value = float(ex["value_target"])

            key = self.state_key(obs)
            stats = self.table.setdefault(key, StateStats())

            # Exponential moving update toward visit distribution targets.
            for i in range(ActionCodec.NUM_ACTIONS):
                stats.policy_logits[i] = (1.0 - policy_lr) * stats.policy_logits[i] + policy_lr * target_policy[i]

            # Keep a running average with bounded step size.
            current = 0.0 if stats.value_count == 0 else stats.value_sum / stats.value_count
            updated = (1.0 - value_lr) * current + value_lr * target_value
            stats.value_sum = updated
            stats.value_count = 1

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "__whisk_model_type__": MODEL_TYPE_MARKER,
            "table": self.table,
        }
        with path.open("wb") as f:
            pickle.dump(payload, f)

    @classmethod
    def load(cls, path: Path) -> "WhiskPolicyValueModel":
        model = cls()
        with path.open("rb") as f:
            payload = pickle.load(f)

        if isinstance(payload, dict) and isinstance(payload.get("__whisk_model_type__"), str):
            marker = str(payload.get("__whisk_model_type__", "")).lower()
            if not marker.startswith("tabular"):
                raise ValueError(f"Checkpoint is not a tabular model: {path}")
            table = payload.get("table", {})
        else:
            # Legacy format: raw table dict.
            table = payload

        if not isinstance(table, dict):
            raise ValueError(f"Invalid tabular checkpoint payload: {path}")

        model.table = table
        return model

    def copy(self) -> "WhiskPolicyValueModel":
        other = WhiskPolicyValueModel()
        for key, stats in self.table.items():
            other.table[key] = StateStats(
                policy_logits=list(stats.policy_logits),
                value_sum=stats.value_sum,
                value_count=stats.value_count,
            )
        return other

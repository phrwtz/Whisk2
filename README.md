# Whisk (8x8 simultaneous tic‑tac‑toe variant)

Whisk runs on your own computer, including the computer opponent. It is a web board game inspired by tic‑tac‑toe, with:

- **8×8 board**
- **Simultaneous turns** (each player’s move is hidden until both have moved)
- **Scoring**
  - +1 for each **exact** 3‑in‑a‑row
  - +4 for each **exact** 4‑in‑a‑row
  - +9 for each **exact** 5‑in‑a‑row
  - Lines count **horizontal, vertical, diagonal**
  - Points are added to a **running total** each committed turn
- **Only 5 pieces per player** remain on the board (oldest disappears when a 6th would be added)
- **Fading pieces** to show age:
  - newest: 100% saturation
  - next: 80%
  - then: 60%, 40%, 20%
- Game ends when **one or both** players reach **50+** points.

Backend (Python) is authoritative: it maintains the board, applies the 5‑piece rule, calculates scores, and sends messages.
Frontend (JavaScript) renders the board, fades pieces, collects clicks, and shows messages.

---

## Repo layout

```
whisk2/
  backend/
    app/
      game.py        # core rules + scoring (unit tested)
      main.py        # FastAPI + WebSocket server
    requirements.txt
  frontend/
    index.html
    styles.css
    app.js
  tests/
    test_game.py
    conftest.py
```

---

## Play from GitHub Pages or a local copy

The GitHub Pages site distributes Whisk and opens games on the initiating computer. GitHub Pages is static hosting: a browser cannot start a Python process without an installed local launcher. On the host Mac, download **Whisk.zip** from the Pages site, unzip it, and open **Start Whisk.command** once. Python 3.10–3.12 must be available. The first launch installs dependencies and registers **Whisk Launcher** in `~/Applications`, enabling the `whisk://` mode buttons. Keep the downloaded Whisk folder in place, since the launcher points to it.

When launched from the Pages site, the original browser tab shows a starting message and then switches to the local game. The launcher identifies that exact tab, so unrelated Whisk tabs are left alone. macOS may ask to allow Terminal to control the browser; allow that request to enable the same-tab handoff. Chrome, Safari, Edge, Brave, Chromium, Vivaldi, and Opera are supported. If the original tab was closed or browser access was denied, the launcher prints the local address in Terminal and does not open a duplicate tab.

After that one-time setup, choose a mode on the Pages site or the locally opened game:

- **Local (one computer)** opens a shared board. Blue (O) moves first; red (X) moves next. Each move is committed and shown immediately. There is no simultaneous reveal or move animation in this mode.
- **Remote (two computers)** starts a server on blue’s computer and creates a temporary public HTTPS invitation through an HTTPS relay. Blue’s host window shows **Invite red** with a copyable link. Send that link to the second player, who opens it in any browser and joins automatically as red. The second player does not install Python or Whisk.
- **Play Against Computer** computes both the Search player and the original player locally. Blue is the human; red is the computer. The additional half-second bot pause remains in place.
- **Demo** runs computer play locally.

No player names are requested; scores and messages use Blue and Red. Remote moves remain private until both players move. The board and scores live in the Python process on blue’s computer, not on GitHub Pages or a hosted game backend. Nothing is persisted when that process stops.

Remote internet play uses **localhost.run** as an HTTPS transport relay, through the system OpenSSH client already included on macOS. It needs an internet connection but no relay account or router port forwarding. Whisk pins the relay’s published SSH host key and does not use your private SSH keys or SSH agent. The local server stays bound to loopback; only its game port is forwarded. Stop the host Terminal with Control-C to stop both the game and relay. Keep the host awake while playing. Free relay addresses are temporary and can rotate or expire; start Remote again if an invitation stops working. See the [relay documentation](https://localhost.run/docs) and [host-key verification](https://localhost.run/docs/security).

The host window uses a private host key; invitations contain a separate red-player key. Red cannot take blue’s seat or change the game mode. Treat the invitation like a private game link. Opening it through HTTPS also carries the live game connection through WSS.

## Terminal launch

After dependencies are installed, run from the repository root:

```sh
# Local game and mode picker (loopback only)
.venv/bin/python -B scripts/run_local.py

# Internet game: starts as blue and provides an HTTPS invitation for red
.venv/bin/python -B scripts/run_local.py --mode remote

# Shared-screen game: blue starts, then red, with immediate moves
.venv/bin/python -B scripts/run_local.py --mode local
```

For LAN-only invitations without the HTTPS relay, use `--mode remote --lan`. Both computers must then be able to reach the host’s local-network address; `--advertise-host` can select the correct LAN address on a computer with multiple interfaces. The regular and internet modes bind only to `127.0.0.1`; LAN mode explicitly binds the local network interface.

If port 8000 is occupied, a fresh port is selected and printed rather than silently showing an older server. Keep the Terminal window open. Use its browser window rather than an old hosted bookmark.

## GitHub Pages publishing

`.github/workflows/pages.yml` builds the Pages launcher and its **Whisk.zip** local-host download when changes reach `main`, or when manually dispatched. In GitHub repository Settings → Pages, select **GitHub Actions** as the publishing source. The Pages files use relative asset paths and do not attempt to connect to a nonexistent Pages WebSocket server.

To build and inspect the site locally without publishing:

```sh
.venv/bin/python -B scripts/build_pages.py --out /tmp/whisk-pages
```

The download contains runtime code, instructions, tests, and the released original-player checkpoint. It excludes Git history, virtual environments, training checkpoints, experiments, and logs. The macOS link handler is generated on the host; it accepts only known game modes, validated tab identifiers, and supported browser names, and does not execute commands supplied in a link. Other operating systems can use the Python terminal commands directly; the native `whisk://` handler is currently macOS-only.

---

## Run tests

From the repo root:

```bash
python -m pip install -r backend/requirements-dev.txt
pytest -q
```

### Interruption-Safe Managed Training Session

For long runs that must survive laptop sleep/interruptions, use managed-session mode:

```bash
python scripts/run_train.py \
  --managed-session \
  --session-file artifacts/checkpoints/long_run.session.json \
  --target-total-iterations 400 \
  --max-iterations-per-run 10 \
  --iterations 10 \
  --games-per-iteration 12 \
  --selfplay-simulations 28 \
  --out artifacts/checkpoints/m6_best.pkl \
  --replay artifacts/checkpoints/replay_buffer.pkl
```

Then restart anytime with one short command; it reloads the same parameters and resumes at the next generation:

```bash
python scripts/run_train.py --managed-session --session-file artifacts/checkpoints/long_run.session.json
```

Each launch prints an immediate `[train-runner] boot ...` status line, then a managed-session status line showing completed generations and what this run will execute.

To add a stronger non-random benchmark track in logs, include: `--benchmark-games 24 --benchmark-simulations 112 --benchmark-anchor-gap 24`.

When enabled, per-generation logs add `candidate_vs_anchor`, `best_vs_anchor`, and `anchor_gen`.

### Focused Endgame-Defense Training Pass

Run a short, high-signal tuning pass before a long training run:

```bash
python scripts/run_endgame_defense_pass.py \
  --base-checkpoint artifacts/releases/whiskbot_latest.pkl \
  --iterations 2 \
  --games-per-iteration 12 \
  --selfplay-simulations 28 \
  --comparison-games 24
```

This writes:
- `artifacts/checkpoints/endgame_defense/whiskbot_endgame_defense_test.pkl`
- `artifacts/checkpoints/endgame_defense/replay_endgame_defense.pkl`
- `artifacts/reports/endgame_defense_pass.json`

To only prepare the focused replay buffer (no training):

```bash
python scripts/run_endgame_defense_pass.py --prepare-only
```

For an overnight time-budgeted experiment with cycle-by-cycle diagnostics:

```bash
python scripts/run_endgame_defense_overnight.py --hours 16
```

This writes a continuously updated report to:
- `artifacts/experiments/endgame_defense_overnight/report.json`

### Frontend Bot Harness (Milestone 9+)

You can run a tiny UI regression harness for computer modes (headless Chromium via Playwright):

```bash
pip install playwright
playwright install chromium
python scripts/frontend_bot_harness.py --bot-seed 123 --port 8765
```

This verifies key UI transitions for:
- **Play Against Computer** (`human_vs_bot`)
- **Local**: immediate blue/red moves without names
- **Demo** (`demo`)

It also checks that the active computer player is identified and that no name fields are shown. On macOS, use `--browser-path "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"` to test with an installed Chrome browser.

For a real public HTTPS/WSS connection test (temporarily starts a public relay):

```sh
.venv/bin/python -B scripts/internet_host_harness.py
```

### Release Gate (Milestone 10)

Evaluate training artifacts against configurable readiness thresholds:

```bash
python scripts/run_release_gate.py \
  --manifest artifacts/checkpoints/manifest.json \
  --min-generations 3 \
  --min-promotion-rate 0.40 \
  --min-latest-vs-random 0.55 \
  --min-best-vs-random 0.60 \
  --min-latest-replay-size 100 \
  --strict
```

This writes `artifacts/reports/release_gate.json` and exits non-zero in strict mode when any gate fails.

### Bot Release Promotion (Milestone 11)

Promote the latest gate-approved checkpoint to a stable runtime artifact used by live bot mode:

```bash
python scripts/run_promote_release.py \
  --manifest artifacts/checkpoints/manifest.json \
  --gate artifacts/reports/release_gate.json \
  --out-dir artifacts/releases
```

This writes:
- `artifacts/releases/whiskbot_latest.pkl`
- `artifacts/releases/whiskbot_release.json`

By default the server bot now loads `artifacts/releases/whiskbot_latest.pkl` unless `WHISK_BOT_CHECKPOINT` is set.

---

## How simultaneous turns work

1. Each player clicks a square.
2. The server validates the move:
   - if the square is already occupied (by an existing piece) or **reserved** this turn, the move is rejected.
3. After the first valid move, only the mover sees a private preview of their own pending piece (with aging/score preview). The opponent sees no board or score change yet.
4. When both moves are accepted, the server **commits the turn**, applies both moves, updates running totals, and broadcasts the same updated board/scores to both players.

Turn lifecycle is: `reserve -> wait -> commit -> reveal`.

---

## Computer players

Choose **Search (no training)** or **Original trained player** before clicking **Play Against Computer**. Search starts immediately without a checkpoint; the original player remains available for comparison. See [search player details and benchmarks](SEARCH_PLAYER.md) for settings, methodology, and reproduction commands.

## Modes

- **Local (one computer)**: blue and red share a screen; blue moves first and every move is shown immediately.
- **Play Against Computer**: a human plays O against a locally computed X.
- **Demo**: watch computer play on this computer.
- **Remote**: blue hosts the game locally and shares an HTTPS invitation with red.

---

## Notes for beginners

- `backend/app/game.py` contains the rules and scoring. It is written so you can test it without needing a browser.
- `backend/app/main.py` is the server that connects players and enforces the “hidden until both moved” rule.
- `frontend/app.js` draws the board and sends moves to the server.
- `backend/Dockerfile` is optional for local container use. The double-click launcher does not need Docker.

---

## License

Add a license if you plan to distribute.

### Same-tab launch checks

```sh
.venv/bin/python -m pytest -q tests/test_browser_handoff.py
.venv/bin/python -B scripts/frontend_launch_harness.py --browser-path "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
```

If using an older downloaded host copy, download the current package and open **Start Whisk.command** once to update its registered browser launcher.

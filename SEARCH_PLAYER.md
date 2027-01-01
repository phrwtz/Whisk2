# Search player and comparison

The application now offers **Search (no training)** and **Original trained player** in the computer-player selector before joining. The selector defaults to Search. Select a player, then click **Play Against Computer**. New Game retains the selection. Refresh to return to setup and choose the other player.

Start the local server by double-clicking **Start Whisk.command**. It opens the current local code directly. If its preferred port is occupied, use the address it prints instead of the links below.

Direct links, when the server is running on port 8000:

- Search: `http://localhost:8000/?bot_engine=search`
- Original: `http://localhost:8000/?bot_engine=legacy`

The original adapter, training implementation, and released checkpoint are unchanged. Existing API clients that omit `bot_engine` continue to use the original player unless `WHISK_BOT_ENGINE=search` is set. Internet Remote games use a locally hosted server and a temporary HTTPS relay; see README.md. Join and set-mode messages accept `bot_engine: "search"` or `"legacy"`. State/lobby messages include the selected engine. The analysis panel identifies search decisions as `search_depth_N`.

## How it works

`backend/app/agents/search.py` uses bit masks and immutable FIFO piece queues. It scores only exact lines containing the newly placed piece, removes the oldest piece after placement, and forbids moving onto an occupied oldest square before it expires. Fast transitions are differential-tested against the authoritative rules.

Search advances both players together in complete turns. Each node constructs a restricted move-pair payoff matrix and uses fictitious play to approximate a zero-sum mixed strategy. It retains every immediate scoring square for either player, supplementing these with positional candidates. Depth one considers all legal own moves against the selected opponent candidates. Deeper levels use a positional beam. Values include accumulated scores, immediate scoring alternatives, and line-completion opportunities computed from pieces that survive future FIFO expiration. Terminal wins/losses have values beyond any positional evaluation.

When both players choose the same square, search averages the two reservation orders and gives the loser a tactically ranked alternate move. This approximates the reservation protocol; it does not solve the complete retry game. Hidden pending coordinates are not used as known opponent responses. Reserved squares are excluded from our legal moves as required by the existing protocol.

Iterative deepening retains the last fully completed root matrix. A timeout during the next iteration cannot mix its partial results into the published decision. If no iteration finishes, a legal age-aware heuristic move is available. The deadline is cooperative: one in-progress primitive evaluation can slightly exceed it. The mixed-strategy solver, candidate restriction, collision retry approximation, and horizon evaluation mean this is a practical selective search, not an optimal-play solver.

Defaults:

| Setting | Default | Meaning |
| --- | --- | --- |
| `WHISK_SEARCH_TIME_SEC` | `1.0` | Computation budget per decision |
| `WHISK_SEARCH_DEPTH` | `5` | Maximum depth in complete turns |
| `WHISK_SEARCH_WIDTH` | `4` | Positional beam width inside the tree; critical moves are added |

Increasing the maximum depth alone does not guarantee deeper search within the time budget. The analysis source reports the deepest completed depth. The engine uses no trained checkpoint and starts playing immediately.

The existing Demo uses alternating single-piece commits and additional presentation behavior. The controlled benchmark below uses the simultaneous rules of human-versus-computer play.

## Reproduce the benchmark

From the repository root:

```sh
.venv/bin/python -B scripts/benchmark_search.py \
  --pairs 4 --search-seconds 0.5 --legacy-seconds 0.5 \
  --out artifacts/reports/search_vs_legacy_equal.json
```

Give the original bot its normal 10-second computation budget:

```sh
.venv/bin/python -B scripts/benchmark_search.py \
  --pairs 1 --search-seconds 1 --legacy-seconds 10 \
  --seed 1401 --out artifacts/reports/search_vs_legacy_full.json
```

The benchmark loads the original released checkpoint explicitly and fails if it cannot load. Each seed supplies two random opening turns; each opening is played from both sides with the marks swapped. Both players decide from the same pre-reservation state. For a collision, the first submitter is chosen randomly and the loser recomputes with the contested square reserved. It records actual terminal results, scores, per-player mean/p95/maximum decision times, completed search depths, legacy decision sources, collisions, and checkpoint SHA-256. The default cutoff is 160 turns; unfinished games are recorded as `truncated` and never awarded to the player ahead on points.

Budgets are search computation limits, not artificial move delays. The legacy player often returns early through its existing tactical overrides and can overshoot a limit inside a helper. Fixed seeds make the openings and random choices reproducible, but wall-clock cutoffs, machine load, and cache warmth can change which search iterations complete.

## Validation

`tests/test_search.py` covers fast transitions and scoring against the authoritative implementation, expiration legality, terminal priorities, mixed strategies, tactical candidate preservation, immediate wins, legal timeout fallback, and player selection. `tests/test_search_server.py` checks host selection, a committed human/bot turn, selection persistence across New Game, and invalid selection rejection. The existing tests continue to exercise the original player.

The server tests require `httpx` in addition to the dependencies currently listed in `backend/requirements.txt`.

## Measured results

The released checkpoint used for these runs has SHA-256 `1c5e12fd2ec1032ce8e66f98f66581b64ceb364bc7954f593d32ad8e252caf6b`. Neither the legacy adapter nor its checkpoint was modified.

| Run | Search budget | Legacy budget | Games | Search wins | Legacy wins | Ties / truncated | Mean final scores (search / legacy) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Equal budgets | 0.5 s | 0.5 s | 8 | 8 | 0 | 0 / 0 | 52.5 / 13.1 |
| Original normal budget | 1 s | 10 s | 2 | 2 | 0 | 0 / 0 | 53.0 / 35.5 |

The equal-budget games used seeds 913–916, each with seats swapped. Their final scores were 51–11, 51–22, 53–12, 58–16, 52–10, 52–9, 51–16, and 52–9. Across 302 search decisions the mean computation time was 0.503 seconds; the legacy mean across 308 decisions was 0.308 seconds. The legacy player often uses an early tactical override, so equal maximum budgets do not imply equal actual time used.

The normal-budget games used seed 1401 with seats swapped and finished 52–20 and 54–51. The legacy bot retained its usual 24-simulation cap, so it often completed before its 10-second deadline. Both players averaged about one second per decision in this run.

All equal-budget search decisions completed depth one. With the one-second budget, 15 of 69 decisions completed depth two and 54 completed depth one. Evaluation also considers age-aware future line opportunities, but these results should not be described as exhaustive five-turn search. Larger/deeper search is supported subject to its budget.

These are ten controlled games across five paired openings, not a human-strength rating or a statistical guarantee. The close 54–51 result also shows the old player remains a useful comparison. Tests ran during parts of the benchmark; timings reflect workstation load and should be rerun in isolation for precise performance comparisons.

Full local reports, including every game's timing, collisions, and completed depths:

- [Equal-budget report](artifacts/reports/search_vs_legacy_equal.json)
- [Original-normal-budget report](artifacts/reports/search_vs_legacy_full.json)

Validation completed with **102 passing tests** and one dependency deprecation warning. An existing test also failed on the unchanged repository version because a newer early override prevented it from reaching its intended post-search filter. Its setup now bypasses that early override explicitly; the original player's behavior was not changed. JavaScript syntax and Git whitespace checks pass.

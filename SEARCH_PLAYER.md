# WhiskBot Search

Search is the only computer player. **Play Against Computer** uses Search for red; **Demo** begins with one uniformly random move for each player, then uses Search for both blue and red. There is no training step, model file, player selector, or machine-learning dependency.

## How it works

`backend/app/agents/search.py` represents positions with bit masks and immutable FIFO piece queues. It removes the oldest piece after placement, scores only exact lines containing the new piece, and forbids occupying a square before its current piece disappears. Fast transitions and scoring are checked against the authoritative game rules.

Search advances both players together in complete turns. Each node constructs a restricted move-pair payoff matrix and uses fictitious play to approximate a zero-sum mixed strategy. Every immediate scoring or blocking square is kept alongside positional candidates. Move ordering also values reducing the opponent’s developing line potential, including threats exposed by FIFO expiration. Up to two of the best pre-emptive defensive squares are retained even when they score nothing immediately. Own points and denied opponent points have equal weight in the balanced move ordering. Depth one considers all legal own moves against selected opponent candidates; deeper levels use a positional beam. Evaluation includes accumulated points, immediate scoring alternatives, and line opportunities formed by pieces that survive future FIFO expiration. Terminal wins and losses outweigh positional estimates.

Contested squares use Demo’s known O-first reservation order, with a tactically ranked retry for the loser. X still searches without seeing O’s chosen square. Other modes, whose arrival order is unknown, average the two reservation orders. This models a legal retry without solving its complete retry game. Hidden pending coordinates are not treated as known opponent responses; reserved squares are excluded from our legal moves.

Iterative deepening retains the last fully completed root matrix. An unfinished deeper iteration cannot overwrite it. If time runs out before an iteration finishes, the age-aware move ordering provides a legal initial choice. If a background search fails, the server uses that same move ordering as a fallback rather than loading another player.

`backend/app/agents/search_adapter.py` is a standalone server adapter. It creates Search sessions directly and has no dependencies on training, checkpoints, policy models, or learned-player helpers.

## Settings

| Setting | Default | Meaning |
| --- | --- | --- |
| `WHISK_SEARCH_TIME_SEC` | `1.0` | Computation budget per decision |
| `WHISK_SEARCH_DEPTH` | `5` | Maximum complete-turn search depth |
| `WHISK_SEARCH_WIDTH` | `4` | Positional beam width; critical moves are added |

A larger depth limit does not guarantee a deeper completed search within the time budget. The `search_depth_N` explanation source reports the deepest completed iteration. The budget is cooperative: one primitive evaluation can slightly overrun it. Fictitious-play ties are spread across equally good responses instead of repeatedly picking the first listed move. Final move sampling remains randomized.

Line prospects are cached by FIFO piece queue and then checked against surviving opponent blockers. This preserves the previous evaluation formula while reusing the expensive line enumeration across different opponents.

Candidate restriction, approximate mixed strategies, collision retries, and horizon evaluation make this practical selective search rather than an optimal-play solver.

The human/computer game retains its extra half-second pause before red submits a move. Demo uses independent sessions with the same balanced own-scoring weight of 1.0 for both O and X. One random opening per player and independent mixed-strategy sampling keep games varied without an extra offence preference. The ordinary computer opponent also stays at 1.0. Winning, losing, and tying retain their original terminal values, and tactical winning/blocking squares are retained for both players.

The random opening follows the same per-player pacing (O: two seconds; X: three) and hidden-move protocol, including uniform random retries for contested squares. After that, Demo searches receive the last jointly committed board and scores, with current pending moves removed. The viewer sees O’s preview before X chooses, but X’s search cannot see it. A rejected contested square permits a legal retry on the unchanged position. Both choices then commit and score together under the Remote rules; the first visible move alone cannot end the game. Refreshing the viewer preserves an unfinished pair of moves. O searches immediately with a two-second budget and a depth limit of eight complete turns; X uses three seconds and a depth limit of ten. The longer interval is spent searching. A player that finishes early waits out the rest of its own interval. The usual computer opponent retains its existing time/depth settings; general search settings and obsolete Demo delay settings do not shorten either Demo budget. Hand animations remain in place.

## Validation

The Search tests cover differential scoring and transitions, FIFO legality, mixed strategies, terminal outcomes, immediate wins, preservation of tactical candidates, timeout behavior, standalone construction, and the legal fallback. Server tests verify computer play, random openings followed by Demo Search decisions for both colors, new games, failure recovery, and unchanged local/remote rules. Browser checks verify the absence of the removed selector and the Local, computer, Demo, invitation, and same-tab launch flows.

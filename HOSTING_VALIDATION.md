# Whisk validation

The current application has one computer player: Search. Training/model implementations, training and promotion scripts, learned-player tests, released model artifacts, and the NumPy dependency have been removed. Historical comparisons remain in Git history, not in the running game or download.

The retained tests cover exact scoring and FIFO expiration, simultaneous private previews, immediate local turns, host/invitation permissions, O/X remote labels, blue/red local colors, board persistence when X reconnects, Search planning and fallback behavior, computer-game resets, same-tab launch validation, deferred internet relay startup, and recovery after relay failure.

Demo starts with one uniformly random move from each color, with random legal retries if both choose the same square, then calls independent Search sessions for both colors from the same completed turn. Both O and X have the balanced own-scoring weight of 1.0, with independent seeds and randomized Search sampling. Tests verify that board, scores, and pending moves passed to the two searches reveal no current opponent choice, including collision retries. Both moves score together; a 50–50 result is a tie, and reconnecting mid-pair preserves the first choice. Demo searches start immediately: O receives two seconds and a depth ceiling of eight; X receives three seconds and a ceiling of ten. Fast decisions and the random openings wait for the remainder of the interval; obsolete delay settings cannot shorten it. Browser checks verify that the turn message changes to X after the first visible move and back to O after the pair, with strategy descriptions hidden. Its normal move path is the same standalone Search session used for Play Against Computer.

Browser harnesses cover Local, computer play, Demo, invitation waiting, and exact-tab launch markers. Rejoining shows the existing board immediately rather than replaying its old moves. Queued Demo animations retain each player’s interval—two seconds before O, three before X—even when state updates arrive in a burst. They check that the opening page offers server setup before game choices, that invitations bypass setup, and that the old computer-player selector is absent. The public HTTPS/WSS harness can verify internet invitations without requiring a hosted game backend.

The macOS native handoff scripts previously compiled against Chrome and Safari, and the installed launcher signature was verified. Its live native confirmation dialog cannot be controlled by the browser test tool; that final OS-level step was not automatically verified. Temporary test servers and public relays are stopped after checks.

Reproduction commands and hosting requirements are in README.md.

Game Options ends the current game, waits for bot cancellation, and retains the server, relay, invitation keys, and browser sockets. Tests cover all mode transitions and invited-player waiting/rejoining. The animation harness pauses O and X hands during travel and checks that board marks remain absent through duplicate state snapshots and queued animations, appear on arrival, and cannot reappear after returning to options. Local and reduced-motion views remain immediate.


The defensive Search update adds checks for coordinate-based equivalence of cached line prospects with FIFO expiration, retaining quiet defensive moves in a narrow search beam, blocking four/five-in-a-row threats ahead of a one-point move, spreading probability across equally good plans, and known first/second reservation-order payoffs. Demo sessions remain independently seeded and equally weighted; no pending opponent move is passed to the initial search.

A preliminary comparison against the previous balanced Search (`18567e6`) played six games with paired opening seeds and swapped colors. Both engines received 0.25 seconds per decision with an eight-turn depth ceiling. Moves used the same hidden board snapshot and authoritative paired scoring; O reserved first and contested moves retried legally. The updated engine won four games and lost two. Six games leave substantial uncertainty about its long-run win rate; normal Demo now uses two seconds for O and three seconds for X.

| Opening seed | Updated color | Updated score | Previous score |
| --- | --- | --- | --- |
| 12 | O | 51 | 30 |
| 12 | X | 51 | 48 |
| 37 | O | 54 | 33 |
| 37 | X | 46 | 54 |
| 81 | O | 53 | 26 |
| 81 | X | 51 | 53 |

In five fixed-position two-second probes, cached line enumeration allowed roughly four to five times as many evaluated positions as the previous implementation while including additional defensive candidates. The updated tests check that the optimization preserves line-potential values, terminal priorities, and legal moves.

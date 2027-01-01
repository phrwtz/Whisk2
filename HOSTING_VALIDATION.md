# Whisk validation

The current application has one computer player: Search. Training/model implementations, training and promotion scripts, learned-player tests, released model artifacts, and the NumPy dependency have been removed. Historical comparisons remain in Git history, not in the running game or download.

The retained tests cover exact scoring and FIFO expiration, simultaneous private previews, immediate local turns, host/invitation permissions, O/X remote labels, blue/red local colors, board persistence when X reconnects, Search planning and fallback behavior, computer-game resets, same-tab launch validation, deferred internet relay startup, and recovery after relay failure.

Demo is checked to call independent Search sessions for both colors from the same initial turn, without a random-opening branch. O has a 1.1 own-scoring weight and X remains at 1.0. Tests verify that board, scores, and pending moves passed to the two searches reveal no current opponent choice, including collision retries. Both moves score together; a 50–50 result is a tie, and reconnecting mid-pair preserves the first choice. Demo searches start immediately during each two-second interval, with a two-second computation budget and a maximum depth of eight. Fast decisions wait for the remainder of the interval; obsolete delay settings cannot shorten it. Browser checks verify that the turn message changes to X after the first visible move and back to O after the pair, with strategy descriptions hidden. Its normal move path is the same standalone Search session used for Play Against Computer.

Browser harnesses cover Local, computer play, Demo, invitation waiting, and exact-tab launch markers. They check that the opening page offers server setup before game choices, that invitations bypass setup, and that the old computer-player selector is absent. The public HTTPS/WSS harness can verify internet invitations without requiring a hosted game backend.

The macOS native handoff scripts previously compiled against Chrome and Safari, and the installed launcher signature was verified. Its live native confirmation dialog cannot be controlled by the browser test tool; that final OS-level step was not automatically verified. Temporary test servers and public relays are stopped after checks.

Reproduction commands and hosting requirements are in README.md.

Game Options ends the current game, waits for bot cancellation, and retains the server, relay, invitation keys, and browser sockets. Tests cover all mode transitions and invited-player waiting/rejoining. The animation harness pauses O and X hands during travel and checks that board marks remain absent through duplicate state snapshots and queued animations, appear on arrival, and cannot reappear after returning to options. Local and reduced-motion views remain immediate.

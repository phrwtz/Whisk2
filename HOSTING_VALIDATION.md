# Whisk validation

The current application has one computer player: Search. Training/model implementations, training and promotion scripts, learned-player tests, released model artifacts, and the NumPy dependency have been removed. Historical comparisons remain in Git history, not in the running game or download.

The retained tests cover exact scoring and FIFO expiration, simultaneous private previews, immediate local turns, host/invitation permissions, blue/red colors, board persistence when red reconnects, Search planning and fallback behavior, computer-game resets, and same-tab launch validation.

Demo is checked to call Search for blue on turn zero and red on turn one, without a random-opening branch or a separate move-adjustment policy. Its normal move path is the same standalone Search session used for Play Against Computer.

Browser harnesses cover Local, computer play, Demo, invitation waiting, and exact-tab launch markers. They check that the old computer-player selector is absent. The public HTTPS/WSS harness can verify internet invitations without requiring a hosted game backend.

The macOS native handoff scripts previously compiled against Chrome and Safari, and the installed launcher signature was verified. Its live native confirmation dialog cannot be controlled by the browser test tool; that final OS-level step was not automatically verified. Temporary test servers and public relays are stopped after checks.

Reproduction commands and hosting requirements are in README.md.

# Local hosting validation

The updated game passed 108 automated tests. The checks cover the original game and AI pipeline, exact scoring and FIFO expiration, local alternating moves, private simultaneous previews, blue/red labels, host/invitation permissions, original/search selection, and keeping the hosted board when red refreshes.

Browser checks with headless Chrome confirmed:

- Local starts without names, blue moves first, red moves second, and pieces appear immediately without move animations.
- Play Against Computer starts the search player locally and displays Blue/Red scores.
- Demo still runs both colors.
- The static Pages site works under a repository subpath, loads relative assets, offers the host download, dispatches mode buttons to the native launcher, and never attempts to open a WebSocket on GitHub Pages.
- A real browser joined as red through a temporary public HTTPS relay, completed a simultaneous turn through WSS, and refreshed without losing the board held on the host.

The Pages download was built and inspected. It includes the executable macOS launcher, hosting code, both computer players, instructions, and tests. Git metadata, virtual environments, training checkpoints, experiments, and logs are excluded. The native macOS link handler was registered and its local code signature verified.

The public relay test also checked that an uninvited browser cannot take blue’s seat, the host key is not included in the red invitation, both sides receive the same committed board, and red cannot change the host’s mode. Temporary test servers and relay processes were stopped afterward.

Reproduction commands are in README.md. Runtime hosting requires a host computer to remain awake; free relay links are temporary. The installed `whisk://` browser launcher is currently macOS-only. Other hosts can use the Python launcher directly.

## Same-tab startup update

Thirteen focused checks passed for validated launch requests, exact-tab correlation, browser selection, and the rule that no extra tab is opened if the original tab cannot be reused. Browser checks passed for the startup message in the existing tab, cancelling back to the original page, and preserving the selected computer player. All five invitation waiting-screen browser checks also passed.

The native Chrome and Safari handoff scripts compiled against the installed scripting interfaces. The updated macOS launcher was registered and its code signature verified. The live native-launch confirmation check was stopped by the browser automation tool at its unsupported confirmation dialog, so that final native UI step was not automatically verified.

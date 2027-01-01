/*
Client-side app for Whisk.

Frontend responsibilities:
- Connect to server via WebSocket
- Render the board using pieces from server "state"
- Send moves and new_game
- Show user messages

IMPORTANT (new simplified model):
- The server decides what each player can see each moment.
- The client DOES NOT invent previews.
- We render exactly what arrives in msg.pieces.
*/

const runtime = window.WHISK_RUNTIME || { local: false, remote: false };
if (runtime.local) document.documentElement.classList.add('server-ready');
const launchParameters = new URLSearchParams(window.location.search);
let launchAutoJoined = false;
for (const key of ['host', 'join']) {
  if (launchParameters.get(key)) sessionStorage.setItem(`whisk-${key}`, launchParameters.get(key));
}
const hostKey = launchParameters.get('host') || sessionStorage.getItem('whisk-host');
const inviteKey = launchParameters.get('join') || sessionStorage.getItem('whisk-join');
let waitingForInvitation = document.documentElement.classList.contains('joining-invitation');
const invitationWaitingEl = document.getElementById('invitationWaiting');
const invitationWaitingMessageEl = document.getElementById('invitationWaitingMessage');

function updateInvitationWait(message) {
  if (waitingForInvitation && invitationWaitingMessageEl) {
    invitationWaitingMessageEl.textContent = message;
  }
}

function finishInvitationWait() {
  if (!waitingForInvitation || !myMark || !modeChosen) return;
  waitingForInvitation = false;
  if (invitationWaitingEl) invitationWaitingEl.setAttribute('aria-busy', 'false');
  document.documentElement.classList.remove('joining-invitation');
  statusEl.textContent = 'Connected. You are X.';
}

const invitationCard = document.getElementById('invitationCard');
const invitationLink = document.getElementById('invitationLink');
const invitationStatus = document.getElementById('invitationStatus');

function showInvitation(url) {
  if (!invitationCard || !url) return;
  invitationLink.value = url;
  invitationCard.classList.remove('hidden');
}

function launchBrowser() {
  const agent = navigator.userAgent;
  if (/Edg\//.test(agent)) return 'edge';
  if (/OPR\//.test(agent)) return 'opera';
  if (/Vivaldi\//.test(agent)) return 'vivaldi';
  if (navigator.brave) return 'brave';
  if (/Chromium\//.test(agent)) return 'chromium';
  if (/Chrome\//.test(agent)) return 'chrome';
  if (/Safari\//.test(agent) && !/Firefox\//.test(agent)) return 'safari';
  return 'auto';
}

let hostLaunchPending = null;
function cancelHostLaunch() {
  if (!hostLaunchPending) return;
  window.history.replaceState(null, '', hostLaunchPending.originalURL);
  hostLaunchPending = null;
  document.documentElement.classList.remove('launching-host');
  document.getElementById('cancelHostLaunchBtn').classList.add('hidden');
  statusEl.textContent = runtime.local ? 'Connected.' : 'Set up the local server to start Whisk.';
  setStatusMessage('Choose a game.');
}

function launchOnThisComputer(mode = 'setup') {
  if (hostLaunchPending) return;
  const action = mode === 'human_vs_bot' ? 'computer' : mode;
  if (!['setup', 'local', 'remote', 'computer', 'demo'].includes(action)) return;
  const bytes = crypto.getRandomValues(new Uint8Array(16));
  const launchID = Array.from(bytes, byte => byte.toString(16).padStart(2, '0')).join('');
  const originalURL = window.location.href;
  const taggedURL = new URL(originalURL);
  taggedURL.hash = `whisk-launch=${launchID}`;
  window.history.replaceState(null, '', taggedURL);
  hostLaunchPending = { launchID, originalURL };
  document.getElementById('connectionWaitingTitle').textContent = 'Starting your server…';
  invitationWaitingMessageEl.textContent = 'Please wait while Whisk starts on your computer. This tab will show the game choices when it is ready. Allow Terminal to control your browser if macOS asks.';
  invitationWaitingEl.setAttribute('aria-busy', 'true');
  document.getElementById('cancelHostLaunchBtn').classList.remove('hidden');
  document.documentElement.classList.add('launching-host');
  statusEl.textContent = 'Starting Whisk…';
  const query = new URLSearchParams({ launch: launchID, browser: launchBrowser() });
  window.location.href = `whisk://${action}?${query}`;
}

const statusEl = document.getElementById('status');
const setupEl = document.getElementById('setup');
const gameEl = document.getElementById('game');

const joinBtn = document.getElementById('joinBtn');
const setupActionsEl = document.getElementById('setupActions');
const instructionsBtnSetup = document.getElementById('instructionsBtnSetup');
const instructionsBtnGame = document.getElementById('instructionsBtnGame');
const instructionsModalEl = document.getElementById('instructionsModal');
const instructionsTitleEl = document.getElementById('instructionsTitle');
const instructionsBodyEl = document.getElementById('instructionsBody');
const closeInstructionsBtn = document.getElementById('closeInstructionsBtn');

const modePicker = document.getElementById('modePicker');
const modeLabel = document.getElementById('modeLabel');
const localBtn = document.getElementById('localBtn');
const remoteBtn = document.getElementById('remoteBtn');
const humanVsBotBtn = document.getElementById('humanVsBotBtn');
const demoBtn = document.getElementById('demoBtn');

const newGameBtn = document.getElementById('newGameBtn');
const celebrationEl = document.getElementById('celebration');
const celebrationGifEl = document.getElementById('celebrationGif');
const celebrationTextEl = document.getElementById('celebrationText');

const boardEl = document.getElementById('board');
const boardCard = document.getElementById('boardCard');
const scoresEl = document.getElementById('scores');
const scoresCard = document.getElementById('scoresCard');
const messagesCard = document.getElementById('messagesCard');
const messagesEl = document.getElementById('messages');
const activeBotPlayerEl = document.getElementById('activeBotPlayer');
const setupNoticeEl = document.getElementById('setupNotice');
const analysisCard = document.getElementById('analysisCard');
const analysisPanelEl = document.getElementById('analysisPanel');

let ws;
let wsHeartbeatTimer = null;
let demoReconnectTimer = null;
let demoReconnectAttempts = 0;
let demoAutoRejoinPending = false;
let skipNextStateAnimations = false;
let myMark = null;              // "O" or "X"
let modeChosen = null;
let selectedJoinMode = null;
let lobbyMode = null;
let lobbyHostName = null;
let localNextMark = 'O';
let scoreFlashTimer = null;
let isScoreFlashActive = false;
let scoreFlashExpiresAt = 0;
let lastScoreFlashSignature = '';
let gameOverMediaUntil = 0;
let visiblePieceKeys = new Set();
let moveAnimationQueue = Promise.resolve();
let moveAnimationGeneration = 0;
let lastDemoAnimationStart = null;
const pendingAnimatedPieces = new Map();
const activeMoveAnimations = new Set();
let suppressOpponentRevealAnimationOnce = false;
const botSeedParam = new URLSearchParams(window.location.search).get('bot_seed');
const botSeed = botSeedParam !== null && botSeedParam !== '' ? Number(botSeedParam) : null;
let botAnalysisHistory = [];
const MODE_LOCAL = 'local';
const MODE_REMOTE = 'remote';
const MODE_HUMAN_VS_BOT = 'human_vs_bot';
const MODE_DEMO = 'demo';
let demoWins = { O: 0, X: 0 };
let demoAutoRestartTimer = null;
const WS_HEARTBEAT_MS = 20000;

let players = { O: null, X: null }; // backend sends strings or null
let scores = { O: 0, X: 0 };        // backend sends {O: number, X: number}
let pendingFlags = { O: false, X: false }; // backend sends booleans

let serverPieces = []; // array of {row,col,mark,age_rank}
let isGameOver = false;
const HIGHLIGHT_COLOR = '#ffe2b4';
let highlightedCells = new Set();

let lastKnownPlayers = { O: null, X: null };
let opponentJoinAnnounced = false;

const LOCAL_INSTRUCTIONS = [
  'Whisk is a variant of Tic Tac Toe with some important differences:',
  'It is played on an 8 by 8, rather than 3 by 3, board.',
  'Players get points for getting 3, 4, or 5 of their icons in a row: 1 point for 3 in a row, 4 points for 4 in a row, and nine points for 5 in a row.',
  'The game ends when either player gets 50 or more points.',
  "Neither player can get more than 5 icons in a row due to a unique feature of Whisk: when a player places a sixth icon on the board, the oldest icon disappears, leaving just the five most recent ones. As a visual reminder of this, the icons will fade progressively as new ones are placed.",
  'You are now playing the game in local mode, meaning that both players are on the same computer. Players alternate moves by clicking on empty squares to place their icon. The first player to move will automatically be assigned blue (O), the second player will be red (X).',
  'Choose a mode to start. No names are needed.',
];

const REMOTE_INSTRUCTIONS = [
  'Whisk is a variant of Tic Tac Toe with some important differences:',
  'It is played on an 8 by 8, rather than 3 by 3, board.',
  'Players get points for getting 3, 4, or 5 of their icons in a row: 1 point for 3 in a row, 4 points for 4 in a row, and nine points for 5 in a row.',
  'The game ends when either player gets 50 or more points.',
  "Neither player can get more than 5 icons in a row due to a unique feature of Whisk: when a player places a sixth icon on the board, the oldest icon disappears, leaving just the five most recent ones. As a visual reminder of this, the icons will fade progressively as new ones are placed.",
  "You are now playing the game in remote mode, meaning that the players are on two different computers and cannot see each other's screen. Whisk takes advantage of this fact to eliminate the advantage that the first player often enjoys in a game of this kind and has the players move, in effect, simultaneously. The first player to make a move sees that move as expected but the second player's screen is not updated until they have made a move. If the second player clicks on the same square that the first player chose, that results in an error message and the player can try again.",
  'The host is O; the invited player is X.',
];

const BOT_INSTRUCTIONS = [
  'Whisk is a variant of Tic Tac Toe with an 8 by 8 board and scoring for 3, 4, or 5 in a row.',
  'You are playing against red (WhiskBot). You are blue, and the bot is red.',
  'Blue and red choose hidden moves; both moves are revealed together.',
  'The game ends when either side reaches 50 or more points.',
  'Choose a computer player, then select Play Against Computer.',
];

const instructionCache = {};

function fallbackInstructions(mode) {
  if (mode === MODE_DEMO) return [];
  if (mode === MODE_LOCAL) return LOCAL_INSTRUCTIONS;
  if (mode === MODE_HUMAN_VS_BOT) return BOT_INSTRUCTIONS;
  return REMOTE_INSTRUCTIONS;
}

async function instructionLinesForMode(mode) {
  if (instructionCache[mode]) return instructionCache[mode];
  try {
    const res = await fetch(`/instructions/${encodeURIComponent(mode)}`);
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const raw = await res.text();
    const parsed = raw
      .split(/\r?\n\r?\n+/)
      .map((line) => line.trim())
      .filter(Boolean);
    if (parsed.length > 0) {
      instructionCache[mode] = parsed;
      return parsed;
    }
  } catch (_) {
    // Fall back to bundled text below.
  }
  const fallback = fallbackInstructions(mode);
  instructionCache[mode] = fallback;
  return fallback;
}

const WIN_VIDEO_URL = '/static/media/Win!.mp4';
const TIE_VIDEO_URL = '/static/media/Tie!.mp4';

function updateJoinButtonState() {
  if (!joinBtn) return;
  const mode = instructionsMode();
  joinBtn.classList.toggle('hidden', !mode || !!myMark);
  joinBtn.disabled = !mode;
  joinBtn.textContent = mode === MODE_REMOTE && lobbyHostName ? 'Join as X' : 'Start game';
  updateInstructionsButtonState();
}

function instructionsMode() {
  const mode = modeChosen || selectedJoinMode || lobbyMode;
  return mode === 'bot' ? MODE_HUMAN_VS_BOT : mode;
}

function updateInstructionsButtonState() {
  const preJoinModeSelected = !!(selectedJoinMode && instructionsMode() && instructionsMode() !== MODE_DEMO);
  const preJoinActive = !myMark && preJoinModeSelected;
  if (instructionsBtnSetup) {
    instructionsBtnSetup.classList.toggle('hidden', !preJoinActive);
    instructionsBtnSetup.disabled = false;
  }

  const inGameActive = !!(myMark && modeChosen && modeChosen !== MODE_DEMO);
  if (instructionsBtnGame) {
    instructionsBtnGame.classList.toggle('hidden', !inGameActive);
    instructionsBtnGame.disabled = !inGameActive;
  }
}

function showSetup() {
  setupEl.classList.remove('hidden');
  gameEl.classList.add('hidden');
  if (newGameBtn) newGameBtn.classList.add('hidden');
  updateJoinButtonState();
}

function showGame() {
  setupEl.classList.add('hidden');
  gameEl.classList.remove('hidden');
  if (newGameBtn) newGameBtn.classList.remove('hidden');
  document.getElementById('gameOptionsBtn').classList.toggle('hidden', myMark !== 'O');
  updateInstructionsButtonState();
}

function wsUrl() {
  const proto = window.location.protocol === 'https:' ? 'wss' : 'ws';
  return `${proto}://${window.location.host}/ws`;
}

function send(obj) {
  // Guard against “CLOSING or CLOSED” errors
  if (!ws || ws.readyState !== WebSocket.OPEN) {
    setStatusMessage('Not connected to server (WebSocket not open). Refresh the page.');
    return;
  }
  ws.send(JSON.stringify(obj));
}

function clearWsHeartbeat() {
  if (wsHeartbeatTimer) {
    window.clearInterval(wsHeartbeatTimer);
    wsHeartbeatTimer = null;
  }
}

function startWsHeartbeat() {
  clearWsHeartbeat();
  wsHeartbeatTimer = window.setInterval(() => {
    if (ws && ws.readyState === WebSocket.OPEN) {
      send({ type: 'lobby' });
    }
  }, WS_HEARTBEAT_MS);
}

function clearDemoReconnectTimer() {
  if (demoReconnectTimer) {
    window.clearTimeout(demoReconnectTimer);
    demoReconnectTimer = null;
  }
}

function wantsDemoReconnect() {
  return (
    modeChosen === MODE_DEMO ||
    selectedJoinMode === MODE_DEMO ||
    lobbyMode === MODE_DEMO
  );
}

function scheduleDemoReconnect() {
  if (!wantsDemoReconnect()) return;
  if (demoReconnectTimer) return;
  const delayMs = Math.min(30000, 1000 * (2 ** Math.min(demoReconnectAttempts, 5)));
  demoReconnectTimer = window.setTimeout(() => {
    demoReconnectTimer = null;
    demoReconnectAttempts += 1;
    if (ws && (ws.readyState === WebSocket.OPEN || ws.readyState === WebSocket.CONNECTING)) {
      return;
    }
    connect();
  }, delayMs);
}

function playerName(mark, fallback) {
  if ([MODE_REMOTE, MODE_DEMO].includes(modeChosen || selectedJoinMode || lobbyMode)) return mark === 'O' || mark === 'X' ? mark : fallback;
  return mark === 'O' ? 'Blue' : mark === 'X' ? 'Red' : fallback;
}

function setScoresUI() {
  if (!scoresEl) return;
  scoresEl.textContent = modeChosen ? `${playerName('O')}: ${scores?.O ?? 0}\n${playerName('X')}: ${scores?.X ?? 0}` : '';
}

function updatePreJoinSetupNotice() {
  if (myMark || !setupNoticeEl) return;
  const mode = instructionsMode();
  if (mode === MODE_LOCAL) setStatusMessage('Blue moves first. Each move is shown immediately.');
  else if (mode === MODE_REMOTE) setStatusMessage(lobbyHostName ? 'Join as X to play O.' : 'Start a game as O and invite X.');
}

function updatePreJoinSetupLayout() {
  if (setupActionsEl) setupActionsEl.classList.remove('hidden');
}

function setStatusMessage(text) {
  const html = formatMessageHtml(text);
  if (!myMark) {
    if (setupNoticeEl) setupNoticeEl.innerHTML = html;
    return;
  }
  if (!messagesEl) return;
  messagesEl.innerHTML = html;
}

function setStatusHtml(html) {
  if (!myMark) {
    if (setupNoticeEl) setupNoticeEl.innerHTML = html;
    return;
  }
  if (!messagesEl) return;
  messagesEl.innerHTML = html;
}

async function openInstructionsModal() {
  if (!instructionsModalEl || !instructionsTitleEl || !instructionsBodyEl) return;
  const activeMode = instructionsMode();
  if (activeMode === MODE_DEMO) return;
  if (!activeMode) {
    instructionsTitleEl.textContent = 'Whisk Instructions';
    const lines = [
      'Choose a mode to start playing Whisk.',
      'You score 1 point for 3 in a row, 4 points for 4 in a row, and 9 points for 5 in a row.',
      'Each player can keep only 5 marks on the board; the oldest mark disappears when a 6th is placed.',
      'First player to 50 points wins.',
    ];
    instructionsBodyEl.innerHTML = lines.map((line) => `<p>${escapeHtml(line)}</p>`).join('');
    instructionsModalEl.classList.remove('hidden');
    return;
  }
  const isLocal = activeMode === MODE_LOCAL;
  const isHumanVsBot = activeMode === MODE_HUMAN_VS_BOT;
  const lines = await instructionLinesForMode(activeMode);
  instructionsTitleEl.textContent = isLocal
    ? 'Local Mode Instructions'
    : (isHumanVsBot ? 'Play Against Computer Instructions' : 'Remote Mode Instructions');
  instructionsBodyEl.innerHTML = lines.map((line) => `<p>${escapeHtml(line)}</p>`).join('');
  instructionsModalEl.classList.remove('hidden');
}

function closeInstructionsModal() {
  if (!instructionsModalEl) return;
  instructionsModalEl.classList.add('hidden');
}

function updateModePanels() {
  if (activeBotPlayerEl) {
    const computerMode = modeChosen === MODE_HUMAN_VS_BOT;
    activeBotPlayerEl.classList.toggle('hidden', !computerMode);
    activeBotPlayerEl.textContent = 'WhiskBot: Search player';
  }
  const hideScores = !modeChosen;
  if (scoresCard) scoresCard.classList.toggle('hidden', hideScores);
  if (messagesCard) messagesCard.classList.remove('hidden');
  if (boardCard) boardCard.classList.remove('hidden');
  if (analysisCard) analysisCard.classList.add('hidden');
}

function resetModeButtons() {
  if (localBtn) localBtn.classList.remove('mode-btn-selected');
  if (remoteBtn) remoteBtn.classList.remove('mode-btn-selected');
  if (humanVsBotBtn) humanVsBotBtn.classList.remove('mode-btn-selected');
  if (demoBtn) demoBtn.classList.remove('mode-btn-selected');
}

function clearDemoAutoRestartTimer() {
  if (demoAutoRestartTimer) {
    window.clearTimeout(demoAutoRestartTimer);
    demoAutoRestartTimer = null;
  }
  clearDemoReconnectTimer();
}

function computeTurnMessage() {
  if (!myMark) return 'Not joined yet.';
  if (isGameOver) return 'Game over. Start a new game to play again.';
  if (modeChosen === MODE_DEMO) {
    const next = localNextMark === 'X' ? 'X' : 'O';
    return `O wins: ${demoWins.O} | X wins: ${demoWins.X} | ${next} to move`;
  }
  if (modeChosen === MODE_LOCAL) {
    const turnName = localNextMark === 'O'
      ? playerName('O', 'Player O')
      : playerName('X', 'Player X');
    return `It is ${turnName}'s turn (${localNextMark}).`;
  }
  if (modeChosen === MODE_HUMAN_VS_BOT) {
    const humanMoved = !!pendingFlags.O;
    const botMoved = !!pendingFlags.X;
    if (!humanMoved && !botMoved) {
      return "Blue and red have not moved yet.";
    }
    if (humanMoved && !botMoved) {
      return "Blue has moved. The move is hidden from red until red moves.";
    }
    if (!humanMoved && botMoved) {
      return "Red has moved. Blue, it is your turn.";
    }
    return "Blue and red have not moved yet.";
  }

  const oName = playerName('O', 'first player');
  const xName = playerName('X', 'second player');

  const youName = (myMark === 'O') ? oName : xName;
  const oppName = (myMark === 'O') ? xName : oName;

  const oppPresent = (myMark === 'O') ? !!players?.X : !!players?.O;
  if (!oppPresent) {
    const youMoved = (myMark === 'O') ? !!pendingFlags.O : !!pendingFlags.X;
    if (youMoved) {
      return `Waiting for ${oppName}’s move.`;
    }
    return `Welcome ${youName}! Waiting for ${oppName} to join.`;
  }

  const youMoved = (myMark === 'O') ? !!pendingFlags.O : !!pendingFlags.X;
  const oppMoved = (myMark === 'O') ? !!pendingFlags.X : !!pendingFlags.O;

  if (!youMoved && !oppMoved) {
    return `It's your move ${youName}, ${oppName} hasn't moved yet.`;
  }
  if (!youMoved && oppMoved) {
    return `It's your move ${youName}, ${oppName} has moved.`;
  }
  if (youMoved && !oppMoved) {
    return `Waiting for ${oppName}'s move.`;
  }
  return `New turn. You haven't moved yet and neither has ${oppName}.`;
}

function escapeHtml(text) {
  return String(text)
    .replaceAll('&', '&amp;')
    .replaceAll('<', '&lt;')
    .replaceAll('>', '&gt;')
    .replaceAll('"', '&quot;')
    .replaceAll("'", '&#39;');
}

function escapeRegExp(text) {
  return text.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
}

function formatMessageHtml(text) {
  let html = escapeHtml(text);
  if (modeChosen !== MODE_REMOTE) return html;

  const oName = players?.O;
  const xName = players?.X;

  if (typeof oName === 'string' && oName.trim()) {
    const safeO = escapeHtml(oName.trim());
    const reO = new RegExp(escapeRegExp(safeO), 'g');
    html = html.replace(reO, `<span class="msg-player-o">${escapeHtml(oName.trim())}</span>`);
  }
  if (typeof xName === 'string' && xName.trim()) {
    const safeX = escapeHtml(xName.trim());
    const reX = new RegExp(escapeRegExp(safeX), 'g');
    html = html.replace(reX, `<span class="msg-player-x">${escapeHtml(xName.trim())}</span>`);
  }
  return html;
}

function playVictoryMotif() {
  const AudioCtx = window.AudioContext || window.webkitAudioContext;
  if (!AudioCtx) return;
  const ctx = new AudioCtx();
  const start = ctx.currentTime;
  const notes = [523.25, 659.25, 783.99, 1046.5];

  notes.forEach((freq, i) => {
    const osc = ctx.createOscillator();
    const gain = ctx.createGain();
    osc.type = 'triangle';
    osc.frequency.setValueAtTime(freq, start + i * 0.15);
    gain.gain.setValueAtTime(0.0001, start + i * 0.15);
    gain.gain.exponentialRampToValueAtTime(0.18, start + i * 0.15 + 0.02);
    gain.gain.exponentialRampToValueAtTime(0.0001, start + i * 0.15 + 0.18);
    osc.connect(gain);
    gain.connect(ctx.destination);
    osc.start(start + i * 0.15);
    osc.stop(start + i * 0.15 + 0.2);
  });
}

function rowLengthFromScore(addedScore) {
  if (addedScore >= 9) return 5;
  if (addedScore >= 4) return 4;
  return 3;
}

function scoreFlashActor(mark) {
  return playerName(mark, 'Player');
}

function scoreFlashLine(mark, addedScore) {
  const actor = scoreFlashActor(mark);
  const getVerb = actor === 'You' ? 'get' : 'gets';
  const scoreVerb = actor === 'You' ? 'score' : 'scores';
  if (addedScore === 2) {
    return `${actor} ${getVerb} 3 in a row two different ways and ${scoreVerb} 2 points!`;
  }
  const rowLen = rowLengthFromScore(addedScore);
  const pointWord = addedScore === 1 ? 'point' : 'points';
  return `${actor} ${getVerb} ${rowLen} in a row and ${scoreVerb} ${addedScore} ${pointWord}!`;
}

function showScoreFlashBatch(entries) {
  const validEntries = Array.isArray(entries)
    ? entries.filter((entry) => entry && (entry.mark === 'O' || entry.mark === 'X') && entry.added > 0)
    : [];
  if (validEntries.length === 0) return;
  const signature = validEntries
    .map((entry) => `${entry.mark}:${entry.added}`)
    .sort()
    .join('|');
  const now = Date.now();
  if (isScoreFlashActive && signature === lastScoreFlashSignature && now < scoreFlashExpiresAt) {
    return;
  }

  const flashHtml = validEntries
    .map((entry) => {
      const cls = entry.mark === 'O' ? 'msg-player-o' : 'msg-player-x';
      return `<span class="${cls}">${escapeHtml(scoreFlashLine(entry.mark, entry.added))}</span>`;
    })
    .join('<br>');
  isScoreFlashActive = true;
  lastScoreFlashSignature = signature;
  setStatusHtml(flashHtml);
  scoreFlashExpiresAt = Date.now() + 3000;
  if (scoreFlashTimer) {
    window.clearTimeout(scoreFlashTimer);
  }
  scoreFlashTimer = window.setTimeout(() => {
    isScoreFlashActive = false;
    if (isGameOver && Date.now() < gameOverMediaUntil) {
      scoreFlashTimer = null;
      return;
    }
    setStatusMessage(computeTurnMessage());
    scoreFlashTimer = null;
  }, 3000);
}

function showScoreFlash(mark, addedScore) {
  showScoreFlashBatch([{ mark, added: addedScore }]);
}

function maybeShowScoreFlashFromState(prevScores, nextScores) {
  if (!myMark || !nextScores) return;
  if (modeChosen === MODE_DEMO) return;

  if (modeChosen === MODE_HUMAN_VS_BOT) {
    const addedO = (nextScores.O ?? 0) - (prevScores.O ?? 0);
    const addedX = (nextScores.X ?? 0) - (prevScores.X ?? 0);
    const entries = [];
    if (addedO > 0) entries.push({ mark: 'O', added: addedO });
    if (addedX > 0) entries.push({ mark: 'X', added: addedX });
    if (entries.length > 0) showScoreFlashBatch(entries);
    return;
  }

  if (modeChosen === MODE_LOCAL) {
    const addedO = (nextScores.O ?? 0) - (prevScores.O ?? 0);
    const addedX = (nextScores.X ?? 0) - (prevScores.X ?? 0);
    if (addedO > 0) {
      showScoreFlash('O', addedO);
    } else if (addedX > 0) {
      showScoreFlash('X', addedX);
    }
    return;
  }

  const mine = myMark;
  const addedMine = (nextScores[mine] ?? 0) - (prevScores[mine] ?? 0);
  if (addedMine > 0) {
    showScoreFlash(mine, addedMine);
  }
}

function showGameOverMedia(kind, text, options = {}) {
  const loop = options.loop === true;
  const src = (kind === 'tie') ? TIE_VIDEO_URL : WIN_VIDEO_URL;
  gameOverMediaUntil = Number.POSITIVE_INFINITY;
  setStatusHtml(
    `<div class="gameover-row">` +
    `<div class="gameover-text">${escapeHtml(text)}</div>` +
    `<video class="gameover-video" src="${src}" autoplay muted ${loop ? 'loop' : ''} playsinline></video>` +
    `</div>`
  );
  if (typeof options.onEnded === 'function') {
    const video = messagesEl?.querySelector('.gameover-video');
    if (video) {
      video.addEventListener('ended', options.onEnded, { once: true });
    } else {
      window.setTimeout(options.onEnded, 9000);
    }
  }
}

function formatBotExplanation(msg) {
  const mark = msg?.mark === 'O' || msg?.mark === 'X' ? msg.mark : null;
  const chosen = msg?.chosen;
  const source = msg?.source || 'bot';
  if (!chosen || typeof chosen.row !== 'number' || typeof chosen.col !== 'number') {
    return 'WhiskBot made its move.';
  }
  const candidates = Array.isArray(msg?.candidates) ? msg.candidates.slice(0, 3) : [];
  const topText = candidates
    .map((c) => `(${c.row},${c.col}) ${Number(c.score).toFixed(2)}`)
    .join(', ');
  const prefix = mark ? `WhiskBot (${mark})` : 'WhiskBot';
  if (topText) {
    return `${prefix} played (${chosen.row},${chosen.col}) using ${source}. Top options: ${topText}.`;
  }
  return `${prefix} played (${chosen.row},${chosen.col}) using ${source}.`;
}

function renderBotAnalysisPanel() {
  if (!analysisPanelEl) return;
  if (botAnalysisHistory.length === 0) {
    analysisPanelEl.innerHTML = '<div class="analysisEntry">Bot explanations will appear here after each move.</div>';
    return;
  }
  analysisPanelEl.innerHTML = botAnalysisHistory
    .map((entry) => (
      `<div class="analysisEntry">` +
      `<div class="analysisSource">Turn ${entry.turn} - ${escapeHtml(entry.source)}</div>` +
      `<div>${escapeHtml(entry.text)}</div>` +
      `</div>`
    ))
    .join('');
}

function resetBotAnalysisPanel() {
  botAnalysisHistory = [];
  renderBotAnalysisPanel();
}

function pieceKey(p) {
  return `${p.mark}:${p.row},${p.col}`;
}

function detectAppearingPieces(nextPieces) {
  const nextKeys = new Set(nextPieces.map(pieceKey));
  const appearing = nextPieces.filter((p) => !visiblePieceKeys.has(pieceKey(p)));
  visiblePieceKeys = nextKeys;
  return appearing;
}

function cancelMoveAnimations() {
  moveAnimationGeneration += 1;
  lastDemoAnimationStart = null;
  for (const entry of activeMoveAnimations) {
    if (entry.animation) entry.animation.cancel();
    entry.layer.remove();
  }
  activeMoveAnimations.clear();
  pendingAnimatedPieces.clear();
  visiblePieceKeys.clear();
  moveAnimationQueue = Promise.resolve();
}

function revealAnimatedPiece(piece, generation) {
  const key = pieceKey(piece);
  if (generation !== moveAnimationGeneration || pendingAnimatedPieces.get(key) !== piece) return;
  pendingAnimatedPieces.delete(key);
  render();
}

async function animateMoveDrop(piece, generation) {
  const {mark, row, col} = piece;
  if (generation !== moveAnimationGeneration || pendingAnimatedPieces.get(pieceKey(piece)) !== piece) return;
  if (modeChosen === MODE_DEMO) {
    // Delayed/batched network updates must not become a fast replay of moves.
    const deadline = lastDemoAnimationStart === null ? performance.now() : lastDemoAnimationStart + (mark === 'X' ? 3000 : 2000);
    while (performance.now() < deadline) {
      await new Promise(resolve => window.setTimeout(resolve, Math.max(1, deadline - performance.now())));
      if (generation !== moveAnimationGeneration || pendingAnimatedPieces.get(pieceKey(piece)) !== piece) return;
    }
    lastDemoAnimationStart = performance.now();
  }
  if (window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches) {
    revealAnimatedPiece(piece, generation);
    return;
  }
  const target = boardEl.querySelector(`.cell[data-row="${row}"][data-col="${col}"]`);
  if (!target) {
    revealAnimatedPiece(piece, generation);
    return;
  }
  const rect = target.getBoundingClientRect();
  const origin = {left: `${mark === 'O' ? 36 : window.innerWidth - 36}px`, top: `${window.innerHeight - 36}px`, opacity: 0.2};
  const destination = {left: `${rect.left + rect.width / 2}px`, top: `${rect.top + rect.height / 2 - 10}px`, opacity: 1};
  const layer = document.createElement('div');
  layer.className = 'move-hand-layer';
  const hand = document.createElement('div');
  hand.className = `move-hand move-hand-${mark}`;
  hand.innerHTML = `<span class="move-hand-emoji">🤏</span><span class="move-hand-token move-hand-token-${mark}">${mark}</span>`;
  hand.style.transform = 'translate(-50%, -50%)';
  layer.appendChild(hand);
  document.body.appendChild(layer);
  const entry = {layer, animation: null};
  activeMoveAnimations.add(entry);
  try {
    entry.animation = hand.animate([origin, destination], {duration: 450, easing: 'ease-out', fill: 'forwards'});
    await entry.animation.finished;
    if (generation !== moveAnimationGeneration) return;
    // Reveal only after the browser has finished moving the hand onto the square.
    hand.classList.add('dropping');
    revealAnimatedPiece(piece, generation);
    await new Promise(resolve => window.setTimeout(resolve, 100));
    if (generation !== moveAnimationGeneration) return;
    hand.classList.remove('dropping');
    entry.animation = hand.animate([destination, {...origin, opacity: 0.1}], {duration: 450, easing: 'ease-in', fill: 'forwards'});
    await entry.animation.finished;
  } catch (_) {
    // A cancelled game must not reveal a mark from its old animation.
    revealAnimatedPiece(piece, generation);
  } finally {
    layer.remove();
    activeMoveAnimations.delete(entry);
  }
}

function queueMoveAnimations(pieces, options = {}) {
  if (modeChosen === MODE_LOCAL || !pieces || pieces.length === 0) return;
  if (modeChosen !== MODE_DEMO && window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches) return;
  const generation = moveAnimationGeneration;
  // Reserve these marks before rendering, including those waiting in the queue.
  for (const p of pieces) pendingAnimatedPieces.set(pieceKey(p), p);
  if (options.simultaneous) {
    moveAnimationQueue = moveAnimationQueue.then(() => Promise.all(pieces.map(p => animateMoveDrop(p, generation))));
  } else {
    for (const p of pieces) moveAnimationQueue = moveAnimationQueue.then(() => animateMoveDrop(p, generation));
  }
}

function lightnessForAgeRank(ageRank) {
  // age_rank 0..4 => darker to lighter
  const mapping = [35, 55, 70, 82, 90];
  if (ageRank < 0 || ageRank > 4) return 35;
  return mapping[ageRank];
}

function markColor(mark, ageRank) {
  // Keep icons visible while getting lighter with age.
  const lightness = lightnessForAgeRank(ageRank);
  if (mark === 'O') return `hsl(210, 100%, ${lightness}%)`; // blue
  return `hsl(0, 100%, ${lightness}%)`; // red
}

function squareBgForAgeRank(ageRank) {
  // Same green hue; lighter and lighter until white.
  if (ageRank >= 4) return '#ffffff';
  const lightness = Math.min(lightnessForAgeRank(ageRank) + 15, 96);
  return `hsl(120, 60%, ${lightness}%)`;
}

function createBoard() {
  boardEl.innerHTML = '';
  for (let r = 0; r < 8; r++) {
    for (let c = 0; c < 8; c++) {
      const cell = document.createElement('button');
      cell.className = 'cell';
      cell.type = 'button';
      cell.dataset.row = String(r);
      cell.dataset.col = String(c);
      cell.addEventListener('click', () => onCellClick(r, c));
      boardEl.appendChild(cell);
    }
  }
}

function render() {
  const cells = boardEl.querySelectorAll('.cell');

  // Clear
  cells.forEach((cell) => {
    cell.textContent = '';
    cell.style.color = '';
    cell.style.backgroundColor = '';
    const existingMark = cell.querySelector('.cell-mark');
    if (existingMark) existingMark.remove();
    cell.disabled = false;
  });

  // Fill from serverPieces only (server controls visibility)
  for (const p of serverPieces) {
    const idx = p.row * 8 + p.col;
    const cell = cells[idx];
    if (!cell) continue;
    cell.disabled = true;
    if (pendingAnimatedPieces.has(pieceKey(p))) continue;

    const markEl = document.createElement('span');
    markEl.className = 'cell-mark';
    markEl.textContent = p.mark;
    markEl.style.color = markColor(p.mark, p.age_rank);
    cell.appendChild(markEl);
    const highlightKey = `${p.row},${p.col}`;
    if (highlightedCells.has(highlightKey)) {
      cell.style.backgroundColor = HIGHLIGHT_COLOR;
    } else {
      cell.style.backgroundColor = squareBgForAgeRank(p.age_rank);
    }
    cell.disabled = true;
  }

  // If not joined or game is over, disable all interactions.
  if (!myMark || isGameOver || (modeChosen === MODE_REMOTE && (!players?.O || !players?.X))) {
    cells.forEach((c) => (c.disabled = true));
  }
}

function onCellClick(r, c) {
  if (!myMark || isGameOver) return;
  if (modeChosen === MODE_DEMO) return;
  if (modeChosen === MODE_REMOTE) {
    const oppMark = myMark === 'O' ? 'X' : 'O';
    suppressOpponentRevealAnimationOnce = !!pendingFlags[oppMark];
  }
  send({ type: 'move', row: r, col: c });
}

function setMode(mode) {
  if (!runtime.local || (mode === MODE_REMOTE && !runtime.remote)) {
    launchOnThisComputer(mode);
    return;
  }
  // Pre-join mode selection is required before enabling Join.
  if (!myMark) {
    if (mode === MODE_DEMO) {
      demoWins = { O: 0, X: 0 };
      clearDemoAutoRestartTimer();
    }
    selectedJoinMode = mode;
    lobbyMode = mode;
    updatePreJoinSetupLayout();
    updateJoinButtonState();
    updatePreJoinSetupNotice();
    if (localBtn) localBtn.classList.toggle('mode-btn-selected', mode === MODE_LOCAL);
    if (remoteBtn) remoteBtn.classList.toggle('mode-btn-selected', mode === MODE_REMOTE);
    if (humanVsBotBtn) humanVsBotBtn.classList.toggle('mode-btn-selected', mode === MODE_HUMAN_VS_BOT);
    if (demoBtn) demoBtn.classList.toggle('mode-btn-selected', mode === MODE_DEMO);
    if ([MODE_LOCAL, MODE_REMOTE, MODE_HUMAN_VS_BOT, MODE_DEMO].includes(mode)) {
      join(mode);
    }
    return;
  }

  if (myMark !== 'O') {
    setStatusMessage(`Only ${playerName('O')} can choose the mode.`);
    return;
  }

  const payload = { type: 'set_mode', mode };
  if (mode === MODE_HUMAN_VS_BOT && Number.isFinite(botSeed)) {
    payload.bot_seed = Math.trunc(botSeed);
  }
  send(payload);
  modePicker.classList.add('hidden');
}

function join(mode = null) {
  const normalizedMode = mode === 'bot' ? MODE_HUMAN_VS_BOT : mode;
  if (!runtime.local) {
    launchOnThisComputer(normalizedMode);
    return;
  }
  const payload = { type: 'join', mode: normalizedMode };
  if (hostKey) payload.host_key = hostKey;
  if (inviteKey) payload.invite_key = inviteKey;
  if (normalizedMode === MODE_HUMAN_VS_BOT && Number.isFinite(botSeed)) {
    payload.bot_seed = Math.trunc(botSeed);
  }
  if (normalizedMode === MODE_REMOTE && !inviteKey) setStatusMessage('Creating your internet invitation… Please wait.');
  send(payload);
}

function updatePreJoinUiFromLobby() {
  if (myMark || waitingForInvitation) return;
  const hostPresent = !!lobbyHostName;

  if (hostPresent) {
    if (modePicker) modePicker.classList.add('hidden');
    if (modeLabel) modeLabel.classList.add('hidden');
    selectedJoinMode = lobbyMode || selectedJoinMode;
    updatePreJoinSetupLayout();
    updateJoinButtonState();
    if (lobbyMode === MODE_LOCAL) {
      setStatusMessage(`${lobbyHostName} is playing Whisk in local mode so you can't join at this time. But you are welcome to play in local mode. Blue moves first on the shared screen.`);
    } else if (lobbyMode === MODE_HUMAN_VS_BOT) {
      setStatusMessage(`${lobbyHostName} is playing against red (the computer) right now.`);
    } else if (lobbyMode === MODE_DEMO) {
      setStatusMessage(`${lobbyHostName} is running Demo mode right now.`);
    } else if (lobbyMode === MODE_REMOTE) {
      setStatusMessage(`Please join ${lobbyHostName} to play Whisk.`);
    }
  } else {
    if (modePicker) modePicker.classList.remove('hidden');
    if (modeLabel) modeLabel.classList.remove('hidden');
    updatePreJoinSetupLayout();
    updateJoinButtonState();
    updatePreJoinSetupNotice();
  }
  updateInstructionsButtonState();
}

function connect() {
  const socket = new WebSocket(wsUrl());
  ws = socket;

  socket.addEventListener('open', () => {
    if (ws !== socket) return;
    clearDemoReconnectTimer();
    demoReconnectAttempts = 0;
    statusEl.textContent = waitingForInvitation ? 'Joining O’s game…' : 'Connected.';
    startWsHeartbeat();
    send({ type: 'lobby' });
    if (demoAutoRejoinPending) {
      demoAutoRejoinPending = false;
      if (selectedJoinMode !== MODE_DEMO) selectedJoinMode = MODE_DEMO;
      skipNextStateAnimations = true;
      window.setTimeout(() => {
        if (ws === socket && socket.readyState === WebSocket.OPEN) {
          join(MODE_DEMO);
        }
      }, 80);
    }
  });

  socket.addEventListener('close', () => {
    if (ws !== socket) return;
    clearWsHeartbeat();
    ws = null;
    if (wantsDemoReconnect()) {
      statusEl.textContent = 'Disconnected. Reconnecting demo...';
      setStatusMessage('Connection dropped. Reconnecting demo...');
      demoAutoRejoinPending = true;
      skipNextStateAnimations = true;
      myMark = null;
      scheduleDemoReconnect();
      return;
    }
    updateInvitationWait('The connection was interrupted. Please refresh this invitation, and make sure O’s game server is still running.');
    statusEl.textContent = 'Disconnected. Refresh to reconnect.';
    setStatusMessage('Disconnected. Refresh to reconnect.');
  });

  socket.addEventListener('message', (evt) => {
    if (ws !== socket) return;
    const msg = JSON.parse(evt.data);
    handleMessage(msg);
  });
}

function handleMessage(msg) {
  switch (msg.type) {
    case 'game_options': {
      clearDemoAutoRestartTimer();
      demoAutoRejoinPending = false;
      if (scoreFlashTimer) window.clearTimeout(scoreFlashTimer);
      scoreFlashTimer = null;
      isScoreFlashActive = false;
      scoreFlashExpiresAt = 0;
      lastScoreFlashSignature = '';
      gameOverMediaUntil = 0;
      cancelMoveAnimations();
      closeInstructionsModal();
      myMark = null;
      modeChosen = selectedJoinMode = lobbyMode = lobbyHostName = null;
      players = {O: null, X: null};
      scores = {O: 0, X: 0};
      pendingFlags = {O: false, X: false};
      serverPieces = [];
      highlightedCells.clear();
      opponentJoinAnnounced = false;
      suppressOpponentRevealAnimationOnce = false;
      invitationCard.classList.add('hidden');
      messagesEl.textContent = '';
      resetBotAnalysisPanel();
      resetModeButtons();
      launchAutoJoined = !!msg.host;
      waitingForInvitation = !msg.host;
      document.documentElement.classList.toggle('joining-invitation', waitingForInvitation);
      if (waitingForInvitation) {
        invitationWaitingEl.setAttribute('aria-busy', 'true');
        updateInvitationWait('O returned to game options. Please wait for O to start another Remote game.');
      }
      showSetup();
      updatePreJoinUiFromLobby();
      setScoresUI();
      render();
      if (msg.host) setStatusMessage('Choose a game. The previous game has ended.');
      break;
    }

    case 'joined': {
      // The first snapshot is the current board, not a stream of new moves.
      skipNextStateAnimations = true;
      myMark = msg.mark;
      if (msg.invitation) showInvitation(msg.invitation);
      if (launchParameters.has('host') || launchParameters.has('join')) {
        window.history.replaceState(null, '', window.location.pathname);
      }
      if (setupNoticeEl) setupNoticeEl.textContent = '';

      opponentJoinAnnounced = false;
      showGame();
      updateInstructionsButtonState();

      setStatusMessage('Joined. Waiting for game state...');
      break;
    }

    case 'lobby': {
      lobbyMode = msg.mode === 'bot' ? MODE_HUMAN_VS_BOT : (msg.mode || null);
      lobbyHostName = msg.players?.O || null;
      if (!myMark) {
        updatePreJoinUiFromLobby();
        const autoMode = inviteKey ? (lobbyMode === MODE_REMOTE && lobbyHostName ? MODE_REMOTE : null) : (launchParameters.get('mode') || (hostKey && lobbyMode === MODE_REMOTE ? MODE_REMOTE : null));
        if (!launchAutoJoined && [MODE_LOCAL, MODE_REMOTE, MODE_HUMAN_VS_BOT, MODE_DEMO].includes(autoMode)) {
          launchAutoJoined = true;
          selectedJoinMode = autoMode;
          join(autoMode);
        }
      }
      break;
    }

    case 'invitation':
      showInvitation(msg.url);
      break;

    case 'need_mode':
      setStatusMessage('Choose Local, Remote, Play Against Computer, or Demo before joining.');
      break;

    case 'mode': {
      const prevMode = modeChosen;
      modeChosen = msg.mode === 'bot' ? MODE_HUMAN_VS_BOT : msg.mode;
      if (prevMode !== MODE_DEMO && modeChosen === MODE_DEMO) {
        demoWins = { O: 0, X: 0 };
      }
      if (prevMode === MODE_DEMO && modeChosen !== MODE_DEMO) {
        clearDemoAutoRestartTimer();
      }
      showGame();
      updateModePanels();
      updateInstructionsButtonState();
      if (modeChosen === MODE_HUMAN_VS_BOT) {
        resetBotAnalysisPanel();
      }
      setStatusMessage(computeTurnMessage());
      break;
    }

    case 'info':
      // Keep this for things like “X has joined” or “You reset the game”
      setStatusMessage(msg.message);
      break;

    case 'error':
      updateInvitationWait(`Unable to join: ${msg.message} Please ask O for a fresh invitation link.`);
      setStatusMessage(`Error: ${msg.message}`);
      break;

    case 'invalid_move': {
      if (msg.message === 'Square already occupied') {
        const opponentName = myMark === 'O'
          ? playerName('X', 'your opponent')
          : myMark === 'X'
            ? playerName('O', 'your opponent')
            : 'your opponent';
        setStatusMessage(
          `Oops! It looks as though ${opponentName} has already gone there. You'll have to pick a different square. 😢`
        );
      } else {
        setStatusMessage(msg.message || 'Invalid move.');
      }
      break;
    }

    case 'pending_ok':
      // Server will also send a 'state' snapshot right after this.
      // We rely on the server's state for what to display.
      pendingFlags = {
        O: (myMark === 'O') ? true : pendingFlags.O,
        X: (myMark === 'X') ? true : pendingFlags.X,
      };
      setStatusMessage(computeTurnMessage());
      break;

    case 'pending_flags':
      if (isGameOver && Date.now() < gameOverMediaUntil) break;
      pendingFlags = {
        O: !!msg.pending?.O,
        X: !!msg.pending?.X,
      };
      if (isScoreFlashActive) break;
      if (modeChosen === MODE_HUMAN_VS_BOT) {
        if (Date.now() >= scoreFlashExpiresAt) {
          setStatusMessage(computeTurnMessage());
        }
        break;
      }
      const oppName = (myMark === 'O') ? playerName('X', 'Player 2') : playerName('O', 'Player 1');
      const youMoved = (myMark === 'O') ? !!pendingFlags.O : !!pendingFlags.X;
      const oppMoved = (myMark === 'O') ? !!pendingFlags.X : !!pendingFlags.O;
    if (!youMoved && oppMoved) {
      if (Date.now() >= scoreFlashExpiresAt) {
        setStatusMessage(`${oppName} has moved. Waiting for you!`);
        break;
      }
      break;
    }
    if (Date.now() >= scoreFlashExpiresAt) {
      setStatusMessage(computeTurnMessage());
    }
      break;

    case 'score_event':
      if (modeChosen === MODE_HUMAN_VS_BOT || modeChosen === MODE_DEMO) break;
      if (msg && typeof msg.mark === 'string' && typeof msg.added === 'number') {
        showScoreFlash(msg.mark, msg.added);
      }
      break;

    case 'bot_explanation':
      if (modeChosen === MODE_HUMAN_VS_BOT) {
        const text = formatBotExplanation(msg);
        const turn = Number.isFinite(msg?.turn) ? msg.turn : '?';
        const source = msg?.source || 'bot';
        if (typeof console !== 'undefined' && typeof console.info === 'function') {
          console.info(`[WhiskBot] turn=${turn} source=${source} ${text}`);
        }
      }
      break;

    case 'demo_move':
      if (modeChosen === MODE_DEMO && typeof console !== 'undefined' && typeof console.info === 'function') {
        const turn = Number.isFinite(msg?.turn) ? msg.turn : '?';
        const mark = typeof msg?.mark === 'string' ? msg.mark : '?';
        const row = Number.isFinite(msg?.row) ? msg.row : '?';
        const col = Number.isFinite(msg?.col) ? msg.col : '?';
        const source = msg?.source || 'unknown';
        const oScore = Number.isFinite(msg?.scores?.O) ? msg.scores.O : '?';
        const xScore = Number.isFinite(msg?.scores?.X) ? msg.scores.X : '?';
        console.info(
          `[Demo] turn=${turn} mark=${mark} move=(${row},${col}) source=${source} score=${oScore}-${xScore}`
        );
      }
      break;

    case 'turn_committed':
      if (isGameOver && Date.now() < gameOverMediaUntil) break;
      // After commit, pending clears; state will follow.
      pendingFlags = { O: false, X: false };
      if (isScoreFlashActive || Date.now() < scoreFlashExpiresAt) break;
      if (myMark && (modeChosen === MODE_LOCAL || modeChosen === MODE_HUMAN_VS_BOT || modeChosen === MODE_DEMO)) {
        setStatusMessage(computeTurnMessage());
      }
      break;

    case 'game_over':
      isGameOver = true;
      if (modeChosen === MODE_DEMO) {
        clearDemoAutoRestartTimer();
        const winner = msg?.winner;
        if (winner === 'O') demoWins.O += 1;
        if (winner === 'X') demoWins.X += 1;
        const tied = winner !== 'O' && winner !== 'X';
        showGameOverMedia(tied ? 'tie' : 'win', tied ? "It's a tie!" : `${winner} wins!`, { loop: true });
        demoAutoRestartTimer = window.setTimeout(() => {
          demoAutoRestartTimer = null;
          if (modeChosen === MODE_DEMO && ws && ws.readyState === WebSocket.OPEN) {
            send({ type: 'new_game' });
          }
        }, 10000);
        render();
        break;
      }
      // Show a big red banner + embedded MP4 in the Messages card.
      if (msg.message && msg.message.toLowerCase().includes('tie')) {
        showGameOverMedia('tie', "It's a tie!");
      } else if (msg.message && (msg.winner === 'O' || msg.message.includes('Blue wins'))) {
        const winner = modeChosen === MODE_HUMAN_VS_BOT ? 'Blue' : playerName('O', 'Player 1');
        showGameOverMedia('win', `${winner} wins!`);
      } else if (msg.message && (msg.winner === 'X' || msg.message.includes('Red wins'))) {
        const winner = modeChosen === MODE_HUMAN_VS_BOT ? 'Red' : playerName('X', 'Player 2');
        showGameOverMedia('win', `${winner} wins!`);
      } else {
        setStatusMessage(msg.message || 'Game over!');
      }
      render();
      break;

    case 'state': {
      const prevScores = { ...scores };

      if (msg.players) {
        const prevO = lastKnownPlayers.O;
        const prevX = lastKnownPlayers.X;

        players = msg.players;
        lastKnownPlayers = { O: players.O ?? null, X: players.X ?? null };

        // Announce when opponent first appears
        if (myMark === 'O' && !opponentJoinAnnounced) {
          if (!prevX && players.X) {
            opponentJoinAnnounced = true;
            setStatusMessage(`${playerName('X', 'Player 2')} has joined the game.`);
          }
        }
        if (myMark === 'X' && !opponentJoinAnnounced) {
          if (!prevO && players.O) {
            opponentJoinAnnounced = true;
            setStatusMessage(`${playerName('O', 'Player 1')} has joined the game.`);
          }
        }
      }

      if (msg.scores) {
        scores = msg.scores;
        maybeShowScoreFlashFromState(prevScores, scores);
      }

      if (msg.pending) {
        pendingFlags = {
          O: !!msg.pending.O,
          X: !!msg.pending.X,
        };
      }

      if (msg.mode) {
        const prevMode = modeChosen;
        modeChosen = msg.mode === 'bot' ? MODE_HUMAN_VS_BOT : msg.mode;
        if (prevMode !== MODE_DEMO && modeChosen === MODE_DEMO) {
          demoWins = { O: 0, X: 0 };
        }
        if (prevMode === MODE_DEMO && modeChosen !== MODE_DEMO) {
          clearDemoAutoRestartTimer();
        }
        updateModePanels();
        updateInstructionsButtonState();
        if (modeChosen !== MODE_HUMAN_VS_BOT) {
          resetBotAnalysisPanel();
        }
      }
      if (msg.local_next_mark) {
        localNextMark = msg.local_next_mark;
      }

      if (typeof msg.game_over === 'boolean') {
        isGameOver = msg.game_over;
        if (!isGameOver) {
          gameOverMediaUntil = 0;
        }
      }

      if (msg.pieces) {
        if (msg.pieces.length === 0) cancelMoveAnimations();
        const currentKeys = new Set(msg.pieces.map(pieceKey));
        for (const key of pendingAnimatedPieces.keys()) {
          if (!currentKeys.has(key)) pendingAnimatedPieces.delete(key);
        }
        let appearing = detectAppearingPieces(msg.pieces);
        if (skipNextStateAnimations) {
          appearing = [];
          skipNextStateAnimations = false;
        }
        // Remote-mode special case: when you're the second mover, the
        // opponent's piece may appear only as a reveal of an already-placed
        // move. Animate only your own newly committed piece.
        if (
          modeChosen === MODE_REMOTE &&
          msg.refresh &&
          myMark &&
          suppressOpponentRevealAnimationOnce
        ) {
          appearing = appearing.filter((p) => p.mark === myMark);
          suppressOpponentRevealAnimationOnce = false;
        }
        serverPieces = msg.pieces;
        const simultaneousReveal =
          modeChosen === MODE_HUMAN_VS_BOT &&
          !!msg.refresh &&
          appearing.length > 1;
        queueMoveAnimations(appearing, { simultaneous: simultaneousReveal });
      }

      setScoresUI();

      highlightedCells = new Set();
      if (Array.isArray(msg.highlight)) {
        msg.highlight.forEach((coord) => highlightedCells.add(`${coord.row},${coord.col}`));
      }

      // Don’t overwrite explicit server info messages like “X has joined” or “You reset”
      // unless we’re in normal play flow.
      if (!isScoreFlashActive && (!msg.refresh || modeChosen === MODE_DEMO) && !isGameOver && (modeChosen || myMark !== 'O')) {
        setStatusMessage(computeTurnMessage());
      }

      // If mode is now known, make sure the game view is visible.
      if (myMark && modeChosen) {
        showGame();
      }

      if (modeChosen === MODE_HUMAN_VS_BOT && msg.turn === 0 && msg.refresh) {
        resetBotAnalysisPanel();
      }

      render();
      finishInvitationWait();
      break;
    }

    default:
      break;
  }
}

// Wire up UI
document.getElementById('startServerBtn').addEventListener('click', () => launchOnThisComputer());
joinBtn.addEventListener('click', () => {
  if (joinBtn.disabled || !(selectedJoinMode || lobbyMode)) return;
  join(selectedJoinMode || lobbyMode);
});
localBtn.addEventListener('click', () => setMode(MODE_LOCAL));
remoteBtn.addEventListener('click', () => setMode(MODE_REMOTE));
if (humanVsBotBtn) humanVsBotBtn.addEventListener('click', () => setMode(MODE_HUMAN_VS_BOT));
if (demoBtn) demoBtn.addEventListener('click', () => setMode(MODE_DEMO));

document.getElementById('gameOptionsBtn').addEventListener('click', () => {
  if (myMark === 'O') send({type: 'game_options'});
});

if (newGameBtn) {
  newGameBtn.addEventListener('click', () => {
    if (!myMark) return;
    send({ type: 'new_game' });
  });
}

if (instructionsBtnSetup) {
  instructionsBtnSetup.addEventListener('click', openInstructionsModal);
}
if (instructionsBtnGame) {
  instructionsBtnGame.addEventListener('click', openInstructionsModal);
}
if (closeInstructionsBtn) {
  closeInstructionsBtn.addEventListener('click', closeInstructionsModal);
}
if (instructionsModalEl) {
  instructionsModalEl.addEventListener('click', (evt) => {
    if (evt.target === instructionsModalEl) closeInstructionsModal();
  });
}

// Init
createBoard();
updateModePanels();
updatePreJoinSetupLayout();
updatePreJoinSetupNotice();
updateJoinButtonState();
updateInstructionsButtonState();
renderBotAnalysisPanel();
document.getElementById('cancelHostLaunchBtn').addEventListener('click', cancelHostLaunch);
const copyInvitationBtn = document.getElementById('copyInvitationBtn');
if (copyInvitationBtn) copyInvitationBtn.addEventListener('click', async () => {
  try {
    await navigator.clipboard.writeText(invitationLink.value);
    invitationStatus.textContent = 'Link copied. Send it to X.';
  } catch (_) {
    invitationLink.select();
    invitationStatus.textContent = 'Select and copy the invitation link, then send it to X.';
  }
});
if (runtime.local) connect();
else statusEl.textContent = 'Set up the local server to start Whisk.';

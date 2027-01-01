"""Live search adapter and explicit legacy/search player selection."""
import os
import random
from pathlib import Path

from .baselines import GreedyScoreAgent
from .human_adapter import BotCandidate, BotDecision, HumanVsAgentSession
from .search import SearchEngine


class SearchSession(HumanVsAgentSession):
    """Reuse server-facing helpers without loading any trained checkpoint."""
    def __init__(self, seed=0, time_limit=None):
        self.rng = random.Random(seed)
        self.model = None
        self.greedy = GreedyScoreAgent()
        self.engine = SearchEngine(
            time_limit=self._env_float('WHISK_SEARCH_TIME_SEC', 1.0, 0.02, 10.0) if time_limit is None else time_limit,
            max_depth=self._env_int('WHISK_SEARCH_DEPTH', 5, 1, 8),
            width=self._env_int('WHISK_SEARCH_WIDTH', 4, 2, 12), seed=seed)

    def choose_decision(self, state, bot_mark):
        (row, col), scores = self.engine.choose(state, bot_mark)
        candidates = [BotCandidate(a // 8, a % 8, value)
                      for a, value in sorted(scores.items(), key=lambda item: -item[1])[:5]]
        return BotDecision(row, col, f'search_depth_{self.engine.last_stats["depth"]}', candidates)


def normalize_engine(value):
    value = str(value).strip().lower()
    if value not in ('legacy', 'search'):
        raise ValueError('Bot engine must be legacy or search')
    return value


def create_bot_session(seed=0, engine=None):
    selected = normalize_engine(engine if engine is not None else os.getenv('WHISK_BOT_ENGINE', 'legacy'))
    return SearchSession(seed) if selected == 'search' else HumanVsAgentSession(seed=seed)

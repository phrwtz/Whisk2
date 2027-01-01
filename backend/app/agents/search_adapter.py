"""Standalone live adapter for Whisk's only computer player: Search."""
from dataclasses import dataclass
import os
import random

from .search import Position, SearchEngine, rank_moves


@dataclass
class BotCandidate:
    row: int
    col: int
    score: float


@dataclass
class BotDecision:
    row: int
    col: int
    source: str
    candidates: list[BotCandidate]


def _env_int(name,default,minimum,maximum):
    try:
        value=int(os.getenv(name,str(default)))
    except ValueError:
        value=default
    return max(minimum,min(maximum,value))


def _env_float(name,default,minimum,maximum):
    try:
        value=float(os.getenv(name,str(default)))
    except ValueError:
        value=default
    return max(minimum,min(maximum,value))


class SearchSession:
    """Choose moves without a trained model, checkpoint, or learning library."""
    def __init__(self,seed=0,time_limit=None,own_score_weight=1.0,max_depth=None,reservation_first=None):
        self.rng=random.Random(seed)
        self.engine=SearchEngine(
            time_limit=_env_float('WHISK_SEARCH_TIME_SEC',1.0,.02,10.0) if time_limit is None else time_limit,
            max_depth=_env_int('WHISK_SEARCH_DEPTH',5,1,8) if max_depth is None else max_depth,
            width=_env_int('WHISK_SEARCH_WIDTH',4,2,12),seed=seed,own_score_weight=own_score_weight,reservation_first=reservation_first)

    def choose_action(self,state,bot_mark):
        decision=self.choose_decision(state,bot_mark)
        return decision.row,decision.col

    def choose_decision(self,state,bot_mark):
        (row,col),scores=self.engine.choose(state,bot_mark)
        candidates=[BotCandidate(a//8,a%8,value)
                    for a,value in sorted(scores.items(),key=lambda item:-item[1])[:5]]
        return BotDecision(row,col,f'search_depth_{self.engine.last_stats["depth"]}',candidates)

    def fallback_decision(self,state,bot_mark):
        """Use Search's age-aware move ordering if a background search fails."""
        if state.pending[bot_mark] is not None:
            raise ValueError('Player has already moved')
        position=Position.from_state(state,bot_mark)
        if position.terminal_value() is not None:
            raise ValueError('The game is over')
        reserved={r*8+c for r,c in state.reserved_squares()}
        ranked,_=rank_moves(position,own_score_weight=self.engine.own_score_weight)
        ranked=[(a,value) for a,value in ranked if a not in reserved]
        if not ranked:
            raise RuntimeError('No legal move')
        action=ranked[0][0]
        return BotDecision(action//8,action%8,'search_fallback',[
            BotCandidate(a//8,a%8,value) for a,value in ranked[:5]
        ])


def create_bot_session(seed=0,own_score_weight=1.0,time_limit=None,max_depth=None,reservation_first=None):
    return SearchSession(seed=seed,own_score_weight=own_score_weight,time_limit=time_limit,max_depth=max_depth,reservation_first=reservation_first)

#!/usr/bin/env python3
"""Paired simultaneous games against the unchanged live legacy adapter.

Both agents see the same pre-reservation position. Collisions randomly select
first submitter; the loser reconsiders with that one square reserved. Truncated
games are reported separately, never counted as wins by score advantage.
"""
from __future__ import annotations
import argparse
from collections import Counter
from copy import deepcopy
import hashlib
import json
import platform
from pathlib import Path
import random
import statistics
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from backend.app.agents.env import WhiskEnv
from backend.app.agents.human_adapter import HumanVsAgentSession
from backend.app.agents.search_adapter import SearchSession
from backend.app.game import Mark


def run_game(pair, search_mark, args):
    seed = args.seed + pair
    rng = random.Random(seed)
    search = SearchSession(seed=seed, time_limit=args.search_seconds)
    legacy = HumanVsAgentSession(checkpoint_path=args.checkpoint, seed=seed)
    if legacy.model is None:
        raise RuntimeError(f'Legacy checkpoint did not load: {args.checkpoint}')
    legacy.move_time_limit_sec = args.legacy_seconds
    agents = {search_mark: search, Mark.X if search_mark == Mark.O else Mark.O: legacy}
    env = WhiskEnv()
    # Identical opening for each pair; board is also identical after swapping
    # marks, so neither player inherits a preferred opening by seat.
    for _ in range(args.opening_turns):
        a, b = rng.sample(env.legal_actions(Mark.O), 2)
        if search_mark == Mark.X:
            a, b = b, a
        env.step_joint(a, b)
    timing = {'search': [], 'legacy': []}
    depths, sources = Counter(), Counter()
    collisions = 0

    def decide(mark, state):
        name = 'search' if mark == search_mark else 'legacy'
        started = time.perf_counter()
        decision = agents[mark].choose_decision(state, mark)
        timing[name].append(time.perf_counter() - started)
        if name == 'search':
            depths[search.engine.last_stats['depth']] += 1
        else:
            sources[decision.source] += 1
        action = (decision.row, decision.col)
        check = WhiskEnv()
        check.state = state
        if action not in check.legal_actions(mark):
            raise RuntimeError(f'{name} returned illegal move {action}')
        return action

    while not env.is_terminal() and env.state.turn < args.max_turns:
        state = deepcopy(env.state)
        actions = {m: decide(m, state) for m in (Mark.O, Mark.X)}
        if actions[Mark.O] == actions[Mark.X]:
            collisions += 1
            first = rng.choice([Mark.O, Mark.X])
            second = Mark.X if first == Mark.O else Mark.O
            env.reserve_move(first, actions[first])
            actions[second] = decide(second, deepcopy(env.state))
            env.reserve_move(second, actions[second])
            env.commit_pending_turn()
        else:
            env.step_joint(actions[Mark.O], actions[Mark.X])
    winner = env.winner()
    result = ('truncated' if not env.is_terminal() else
              'tie' if winner == 'TIE' else
              'search' if winner == search_mark.value else 'legacy')
    def summary(values):
        values = sorted(values)
        return {'moves': len(values), 'mean_sec': statistics.mean(values),
                'p95_sec': values[min(len(values)-1, int(len(values)*.95))], 'max_sec': max(values)}
    return {'pair': pair, 'seed': seed, 'search_mark': search_mark.value,
            'result': result, 'turns': env.state.turn,
            'search_score': env.state.scores[search_mark],
            'legacy_score': env.state.scores[Mark.X if search_mark == Mark.O else Mark.O],
            'collisions': collisions, 'timing': {k: summary(v) for k,v in timing.items()},
            'search_depths': dict(depths), 'legacy_sources': dict(sources)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pairs', type=int, default=4)
    parser.add_argument('--search-seconds', type=float, default=.5)
    parser.add_argument('--legacy-seconds', type=float, default=.5)
    parser.add_argument('--max-turns', type=int, default=160)
    parser.add_argument('--opening-turns', type=int, default=2)
    parser.add_argument('--seed', type=int, default=913)
    parser.add_argument('--checkpoint', type=Path, default=ROOT/'artifacts/releases/whiskbot_latest.pkl')
    parser.add_argument('--out', type=Path, default=ROOT/'artifacts/reports/search_vs_legacy.json')
    args = parser.parse_args()
    if args.pairs < 1 or args.opening_turns < 0 or args.max_turns <= args.opening_turns or min(args.search_seconds,args.legacy_seconds) <= 0:
        parser.error('Require positive pairs/budgets and max-turns > opening-turns >= 0')
    metadata = vars(args).copy()
    metadata['checkpoint'] = str(args.checkpoint.resolve())
    metadata['out'] = str(args.out)
    metadata['checkpoint_sha256'] = hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()
    metadata['search_source_sha256'] = hashlib.sha256((ROOT/'backend/app/agents/search.py').read_bytes()).hexdigest()
    metadata['python_version'] = platform.python_version()
    report = {'config': metadata, 'games': []}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    for pair in range(args.pairs):
        for mark in (Mark.O, Mark.X):
            result = run_game(pair, mark, args)
            report['games'].append(result)
            counts = Counter(g['result'] for g in report['games'])
            report['summary'] = {'games': len(report['games']), 'results': dict(counts),
                                 'wall_seconds': time.perf_counter()-started}
            args.out.write_text(json.dumps(report, indent=2)+'\n')
            print(json.dumps(result), flush=True)
    print(json.dumps(report['summary']), flush=True)


if __name__ == '__main__':
    main()

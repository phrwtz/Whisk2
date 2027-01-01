from collections import deque
from copy import deepcopy
import random
import time

import pytest

from backend.app.agents.env import WhiskEnv
from backend.app.agents.search import Position, SearchEngine, placed, rank_moves, solve_matrix, potential
from backend.app.agents.search_adapter import create_bot_session, SearchSession
from backend.app.game import GameState, Mark, Piece, score_for_move, WINDOW_DEFS


def state_with(ours=(), theirs=(), score=0, opp_score=0):
    state = GameState()
    for mark, actions in ((Mark.O, ours), (Mark.X, theirs)):
        state.pieces[mark] = deque(Piece(mark, a//8, a%8, i) for i,a in enumerate(actions))
    state.scores = {Mark.O: score, Mark.X: opp_score}
    return state


def test_fast_simulator_matches_authoritative_rules():
    rng = random.Random(612)
    env = WhiskEnv()
    for i in range(500):
        if env.is_terminal():
            env.reset()
        a,b = rng.sample(env.legal_actions(Mark.O),2)
        pos = Position.from_state(env.state,Mark.O).joint(a[0]*8+a[1],b[0]*8+b[1])
        env.step_joint(a,b)
        assert pos == Position.from_state(env.state,Mark.O)
        assert Position.from_state(env.state,Mark.X).score == pos.opp_score


def test_fast_scoring_matches_dense_scoring_positions():
    rng = random.Random(31)
    for _ in range(2000):
        q = tuple(rng.sample(range(24),rng.randrange(6)))
        a = rng.choice([a for a in range(24) if a not in q])
        new_q, gain = placed(q,a)
        occ = {divmod(x,8):Mark.O for x in new_q}
        assert gain == score_for_move(occ,Mark.O,divmod(a,8))


def test_oldest_square_cannot_be_reused_until_following_turn():
    state = state_with((0,1,2,3,4))
    pos = Position.from_state(state,Mark.O)
    assert 0 not in pos.legal()
    next_pos = pos.joint(5,63)
    assert next_pos.ours == (1,2,3,4,5)
    assert next_pos.score == 9
    assert 0 in next_pos.legal()
    with pytest.raises(ValueError):
        pos.joint(0,63)


def test_matrix_solver_handles_mixed_and_dominant_strategies():
    p,v = solve_matrix([[1,-1],[-1,1]],iterations=2000)
    assert p == pytest.approx([.5,.5],abs=.02)
    assert v == pytest.approx(0,abs=.02)
    p,v = solve_matrix([[4,3],[1,2]],iterations=2000)
    assert p[0] > .99
    assert v > 2.99


def test_terminal_win_dominates_position_and_score_margin():
    assert Position((0,),(),50,49).terminal_value() == 10000
    assert Position((),(),49,50).terminal_value() == -10000
    assert Position((),(),50,50).terminal_value() == 0


def test_search_takes_uncontested_win_and_preserves_input():
    state = state_with((0,1,2), (56,58), score=46)
    before = deepcopy(state)
    engine = SearchEngine(time_limit=1,max_depth=1,seed=1)
    move,_ = engine.choose(state,Mark.O)
    assert move == (0,3)
    assert state == before
    assert engine.last_stats['depth'] == 1


def test_beam_always_retains_scoring_and_block_squares():
    pos = Position((0,1,2),(56,57,58),0,0)
    ranked,critical = rank_moves(pos)
    assert {3,59} <= critical
    engine = SearchEngine()
    engine.deadline = time.perf_counter()+5
    candidates = engine.candidates(pos,True,2)
    assert critical <= set(candidates)


def test_timeout_returns_legal_move_with_reserved_square_excluded():
    state = state_with((0,1,2),(56,57))
    state.pending[Mark.X] = (0,3)
    engine = SearchEngine(time_limit=.001)
    move,_ = engine.choose(state,Mark.O)
    assert move in WhiskEnvLegal(state,Mark.O)
    assert engine.last_stats['depth'] == 0
    assert engine.last_stats['elapsed_sec'] < .25


def WhiskEnvLegal(state,mark):
    env=WhiskEnv()
    env.state=state
    return env.legal_actions(mark)


def test_search_factory_and_fallback_need_no_model():
    session=create_bot_session(seed=2)
    assert type(session) is SearchSession
    state=state_with((0,1,2),(56,57))
    before=deepcopy(state)
    decision=session.fallback_decision(state,Mark.O)
    assert (decision.row,decision.col)==(0,3)
    assert decision.source=='search_fallback'
    assert state==before
    state.pending[Mark.X]=(0,3)
    decision=session.fallback_decision(state,Mark.O)
    assert (decision.row,decision.col) in WhiskEnvLegal(state,Mark.O)


def test_attacking_profile_prefers_mutual_scoring_but_preserves_terminal_rules():
    # Equal margins: balanced play is indifferent, while the attacking player
    # prefers a turn in which both players score to one in which neither scores.
    aggressive=SearchEngine(own_score_weight=1.1)
    balanced=SearchEngine()
    for engine in (aggressive,balanced):
        engine.deadline=time.perf_counter()+5
        engine.nodes=0
    quiet=Position((),(),10,10)
    mutual_scoring=Position((),(),14,14)
    assert balanced.value(quiet,0)==balanced.value(mutual_scoring,0)
    assert aggressive.value(mutual_scoring,0)>aggressive.value(quiet,0)
    assert aggressive.value(Position((),(),49,50),0)==-10000
    assert aggressive.value(Position((),(),50,49),0)==10000
    assert aggressive.value(Position((),(),50,50),0)==0
    assert create_bot_session().engine.own_score_weight==1.0
    assert create_bot_session(own_score_weight=1.1).engine.own_score_weight==1.1


def test_aggressive_search_keeps_winning_and_blocking_tactics():
    pos=Position((0,1,2),(56,57,58),46,46)
    engine=SearchEngine(own_score_weight=1.1,time_limit=1,max_depth=1,seed=1)
    engine.deadline=time.perf_counter()+5
    assert {3,59}<=set(engine.candidates(pos,True,2))
    # It must still take a certain win instead of trading points for a loss.
    state=state_with((0,1,2),(56,58),score=46)
    before=deepcopy(state)
    move,_=engine.choose(state,Mark.O)
    assert move==(0,3)
    assert state==before


def test_cached_line_prospects_match_coordinate_reference_with_expiration():
    def reference(queue,opponent):
        result=0.0
        for horizon in (1,2,3):
            own={divmod(a,8) for a in queue[max(0,len(queue)+horizon-5):]}
            other={divmod(a,8) for a in opponent[max(0,len(opponent)+horizon-5):]}
            best=0.0
            for length,windows in WINDOW_DEFS.items():
                for cells,before,after in windows:
                    line=set(cells)
                    count=len(line & own)
                    missing=length-count
                    if count and missing<=horizon and not line & other and before not in own and after not in own:
                        value={3:1,4:4,5:9}[length]*(.56**missing)*(.78**(horizon-1))
                        best=max(best,value)
            result+=best
        return result
    rng=random.Random(891)
    for _ in range(200):
        count=rng.randrange(6)
        cells=rng.sample(range(64),count+5)
        ours,theirs=tuple(cells[:count]),tuple(cells[count:])
        assert potential(ours,theirs)==pytest.approx(reference(ours,theirs),abs=1e-12)
        assert potential(theirs,ours)==pytest.approx(reference(theirs,ours),abs=1e-12)


def test_quiet_defensive_move_survives_the_search_beam():
    pos=Position((58,60,9,16),(53,8,46,2,38),10,10)
    # This square disrupts a developing line without denying points this turn.
    assert placed(pos.theirs,11)[1]==0
    new_queue,_=placed(pos.ours,11)
    assert potential(pos.theirs,new_queue)<potential(pos.theirs,pos.ours)
    ranked,critical=rank_moves(pos)
    assert 11 in critical
    engine=SearchEngine()
    engine.deadline=time.perf_counter()+5
    assert 11 in engine.candidates(pos,True,2)


@pytest.mark.parametrize('opponent,block', [((0,1,2),(0,3)),((0,1,2,3),(0,4))])
def test_search_blocks_large_threat_instead_of_taking_one_point(opponent,block):
    state=state_with((16,17),opponent)
    original=deepcopy(state)
    engine=SearchEngine(time_limit=1,max_depth=1,seed=17)
    assert engine.choose(state,Mark.O)[0]==block
    session=SearchSession()
    fallback=session.fallback_decision(state,Mark.O)
    assert (fallback.row,fallback.col)==block
    assert state==original


def test_equal_attacking_and_defensive_plans_share_probability():
    # Two equally good plans plus a clearly weaker plan. Input order must not
    # collapse all deliberate sampling onto the first good plan.
    probabilities,_=solve_matrix([[0,0],[0,0],[-9,-9]],iterations=1000)
    assert probabilities[0]==pytest.approx(probabilities[1],abs=.01)
    assert probabilities[2]<.002


def test_contested_moves_follow_known_order_without_seeing_opponent_choice():
    pos=Position((16,17),(0,1,2),0,0)
    first=SearchEngine(reservation_first=True)
    second=SearchEngine(reservation_first=False)
    unknown=SearchEngine()
    for engine in (first,second,unknown):
        engine.deadline=time.perf_counter()+5
        engine.nodes=0
    moves,replies=[3,18],[3,4]
    wins_reservation=first.value(pos.joint(3,4),0)
    loses_reservation=second.value(pos.joint(18,3),0)
    assert wins_reservation!=loses_reservation
    assert first.matrix(pos,moves,replies,1)[0][0]==wins_reservation
    assert second.matrix(pos,moves,replies,1)[0][0]==loses_reservation
    assert unknown.matrix(pos,moves,replies,1)[0][0]==pytest.approx((wins_reservation+loses_reservation)/2)
    assert create_bot_session().engine.reservation_first is None

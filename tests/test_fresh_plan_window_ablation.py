import json
import sys

import pytest

from perceptbudget.action_events import EventConfig
from perceptbudget.feedback_refresh import review_cues
from tests.test_ordinary_turns import action, runtime


def review(events, *, enabled, reference=None):
    return review_cues(events, prediction_id=2, origin=10, source_step=20,
        period=.05, response_seconds=.575, margin_seconds=.025,
        minimum_steps=20, actions=[action()]*50, reference=reference,
        config=EventConfig(), policy='overlap_pacing_v3',
        fresh_plan_window_enabled=enabled)


def test_disabling_window_restores_only_the_previously_window_filtered_cues():
    events=[dict(kind=k,target_step=s) for k,s in
        [('slowdown',27),('turn',31),('gripper_open',25),('slowdown',44)]]
    old=review(events,enabled=True)
    new=review(events,enabled=False)
    assert new['fresh_plan_window_enabled'] is False
    assert old['fresh_plan_end_step']==new['fresh_plan_end_step']==42
    for before,after in zip(old['events'],new['events']):
        if before['reason']=='fresh_plan_window':
            assert after==dict(before,reason='new_feedback_deadline',suppress=False)
        else:
            assert after==before


@pytest.mark.parametrize('kind',['slowdown','turn','gripper_close','gripper_open'])
def test_prediction_consistency_still_filters_inside_the_disabled_window(kind):
    event=dict(kind=kind,target_step=30)
    reference=dict(prediction_id=1,origin=0,actions=[action()]*50,
        events=[dict(kind=kind,target_step=29)])
    old=review([event],enabled=True,reference=reference)
    new=review([event],enabled=False,reference=reference)
    assert old['events']==new['events']
    assert new['events'][0]['reason']=='consistent_forecast'
    assert new['events'][0]['suppress']


def test_runtime_admits_a_new_slowdown_without_changing_the_h50_limit():
    decisions={}
    actions=[action()]*8+[action(scale=.2)]*42
    for enabled in (True,False):
        r=runtime(50)
        r.feedback_policy='overlap_pacing_v3'
        r.fresh_plan_window_enabled=enabled
        r.committed(dict(prediction_id=2,observation_step=0,
            observation_monotonic=0.,actions=actions),
            dict(commit_step=0,commit_monotonic=0.))
        decisions[enabled]=r.decide(now=0.,step=0,
            queue={i:(a,2,0,i) for i,a in enumerate(actions)},
            rows=[],inflight=False,rtc_delay_steps=5)
        assert r.horizon==50 and r.feedback_minimum==20
    assert decisions[True]['reason']=='buffer'
    assert decisions[False]['reason']=='action_event'
    assert decisions[False]['critical_step']==8
    assert not decisions[False]['feedback_suppressed']


def test_cli_exposes_the_ablation_and_preserves_the_r4_policy(monkeypatch,capsys):
    from scripts import run_m4
    base=['run_m4.py','--acceptance-group','m3','--energy-refresh',
        '--consistent-gripper','--dry-run']
    monkeypatch.setattr(sys,'argv',base+['--no-fresh-plan-window'])
    assert run_m4.main()==0
    result=json.loads(capsys.readouterr().out)
    assert result['fresh_plan_window_enabled'] is False
    assert result['feedback_policy']=='overlap_pacing_v3'
    assert result['feedback_minimum_steps']==20
    assert result['H']==50 and result['N']==5
    monkeypatch.setattr(sys,'argv',base)
    assert run_m4.main()==0
    assert json.loads(capsys.readouterr().out)['fresh_plan_window_enabled'] is True
    monkeypatch.setattr(sys,'argv',['run_m4.py','--no-fresh-plan-window','--dry-run'])
    with pytest.raises(SystemExit):
        run_m4.main()

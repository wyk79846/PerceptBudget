import json
import sys

import pytest

from perceptbudget.action_events import EventConfig
from perceptbudget.feedback_refresh import review_cues
from tests.test_ordinary_turns import runtime,action


def review(events,reference=None,actions=None,policy='overlap_pacing_v1'):
    return review_cues(events,prediction_id=2,origin=10,source_step=20,period=.05,
        response_seconds=.575,margin_seconds=.025,minimum_steps=20,
        actions=actions or [action()]*50,reference=reference,config=EventConfig(),policy=policy)


def test_nearby_ordinary_cues_execute_from_the_fresh_plan_and_far_cues_request_feedback():
    r=review([dict(kind=k,target_step=s) for k,s in
        [('gripper_close',25),('slowdown',27),('turn',31),('gripper_open',42)]])
    assert r['fresh_plan_end_step']==42 and r['earliest_ordinary_request_step']==30
    assert [e['suppress'] for e in r['events']]==[True,True,True,False]


def test_consistent_transition_is_not_automatically_another_feedback_deadline():
    r=review([dict(kind='gripper_close',target_step=44)],
        dict(prediction_id=1,origin=0,actions=[action()]*50,
             events=[dict(kind='gripper_close',target_step=43)]))
    assert r['events'][0]['reason']=='consistent_forecast' and r['events'][0]['suppress']


def test_genuinely_new_gripper_transition_can_interrupt_the_ordinary_window():
    r=review([dict(kind='gripper_close',target_step=25)],
        dict(prediction_id=1,origin=0,actions=[action()]*50,events=[]))
    assert r['events'][0]['reason']=='new_gripper_transition' and not r['events'][0]['suppress']


def test_same_turn_label_with_a_reversed_direction_is_not_consistent():
    r=review([dict(kind='turn',target_step=44)],
        dict(prediction_id=1,origin=0,actions=[action()]*50,
             events=[dict(kind='turn',target_step=44)]),actions=[action(180.)]*50)
    e=r['events'][0]
    assert e['direction_difference_degrees']==180. and not e['suppress']


def test_window_cannot_slide_forward_when_the_control_tick_advances():
    r=runtime(50);r.feedback_policy='overlap_pacing_v1';r.feedback_minimum=20
    actions=[action()]*8+[action(scale=.3,grip=1.)]*32+[action(grip=-1.)]*10
    r.committed(dict(prediction_id=0,observation_step=0,observation_monotonic=0.,actions=actions),
        dict(commit_step=0,commit_monotonic=0.))
    queue={i:(a,0,0,i) for i,a in enumerate(actions)}
    first=r.decide(now=0.,step=0,queue=queue,rows=[],inflight=False,rtc_delay_steps=5)
    assert first['critical_step']==40
    assert {e['kind'] for e in first['feedback_suppressed']}=={'gripper_close','slowdown'}
    later=r.decide(now=.5,step=10,queue=queue,rows=[],inflight=False,rtc_delay_steps=5)
    assert later['feedback_review']==first['feedback_review']
    assert first['feedback_review']['fresh_plan_end_step']==31


def test_buffer_limit_still_starts_a_request_even_when_every_cue_is_suppressed():
    r=runtime(50);r.feedback_policy='overlap_pacing_v1';r.feedback_minimum=20
    actions=[action()]*50
    r.committed(dict(prediction_id=0,observation_step=0,observation_monotonic=0.,actions=actions),
        dict(commit_step=0,commit_monotonic=0.))
    d=r.decide(now=2.,step=40,queue={i:(a,0,0,i) for i,a in enumerate(actions)},
        rows=[],inflight=False,rtc_delay_steps=5)
    assert d['reason']=='buffer' and d['start_now']


def test_full_approach_survives_both_ordinary_and_feedback_filters():
    import math
    r=runtime(50);r.feedback_policy='overlap_pacing_v2';r.feedback_minimum=20;r.full_approach_delta=.1
    actions=[[math.cos(math.radians(a)),0.,-math.sin(math.radians(a)),0.,0.,0.,-1.]
        for a in [0,15,30,45,60,75]+[80]*44]
    r.committed(dict(prediction_id=0,observation_step=0,observation_monotonic=0.,actions=actions),
        dict(commit_step=0,commit_monotonic=0.))
    d=r.decide(now=0.,step=0,queue={i:(a,0,0,i) for i,a in enumerate(actions)},rows=[],inflight=False,rtc_delay_steps=5)
    assert d['critical_step']==4 and 4 in d['full_approach_target_steps']
    assert not any(e['target_step']==4 for e in d['ordinary_turn_suppressed']+d['feedback_suppressed'])
    assert next(e for e in d['feedback_review']['events'] if e['target_step']==4)['reason']=='approach_feedback'


def test_full_approach_cli_is_explicit_and_keeps_model_settings(monkeypatch,capsys):
    from scripts import run_m4
    monkeypatch.setattr(sys,'argv',['run_m4.py','--acceptance-group','m3','--energy-refresh',
        '--full-approach-delta','0.1','--dry-run'])
    assert run_m4.main()==0
    plan=json.loads(capsys.readouterr().out)
    assert plan['full_approach_delta']==.1 and plan['H']==50 and plan['N']==5
    monkeypatch.setattr(sys,'argv',['run_m4.py','--full-approach-delta','0.1','--dry-run'])
    with pytest.raises(SystemExit):run_m4.main()


def test_cli_combines_energy_policy_without_changing_the_model_or_adding_a30_cap(monkeypatch,capsys):
    from scripts import run_m4
    monkeypatch.setattr(sys,'argv',['run_m4.py','--acceptance-group','m3','--task-indices','0',
        '--energy-refresh','--dry-run'])
    assert run_m4.main()==0
    p=json.loads(capsys.readouterr().out)
    assert p['H']==50 and p['N']==5 and p['max_refresh_interval']==50
    assert p['feedback_policy']=='overlap_pacing_v2' and p['feedback_minimum_steps']==20
    assert p['Fast']=='disabled' and p['simplified_refresh']


def test_v2_keeps_first_contact_and_gripper_but_not_every_nearby_motion_cue():
    r=review([dict(kind=k,target_step=s) for k,s in [('slowdown',22),
        ('gripper_close',25),('slowdown',27),('turn',31)]],policy='overlap_pacing_v2')
    # This is not bootstrap, so the ordinary slowdown remains suppressed.
    assert [e['suppress'] for e in r['events']]==[True,False,True,True]
    r=review_cues([dict(kind='slowdown',target_step=32),dict(kind='slowdown',target_step=40)],
        prediction_id=0,origin=0,source_step=0,period=.05,response_seconds=.7,
        margin_seconds=.025,minimum_steps=20,actions=[action()]*50,reference=None,
        config=EventConfig(),policy='overlap_pacing_v2')
    assert r['events'][0]['reason']=='initial_slowdown_feedback' and not r['events'][0]['suppress']


def test_v2_completed_control_stop_credits_a_response_despite_wall_time_lateness():
    r=runtime(50);r.feedback_policy='overlap_pacing_v2';r.feedback_minimum=20
    r.committed(dict(prediction_id=1,observation_step=20,observation_monotonic=1.,
        actions=[action()]*50,m3_timing=dict(reason='action_event',deadline=1.5,
            critical_step=35,candidate_event_kinds=['gripper_close'])),
        dict(commit_step=35,commit_monotonic=1.6))
    assert r.covered_events==[dict(kind='gripper_close',target_step=35)]


@pytest.mark.parametrize('kind',['gripper_close','gripper_open'])
def test_v3_skips_a_matching_gripper_transition_from_the_overlapping_forecast(kind):
    reference=dict(prediction_id=1,origin=0,actions=[action()]*50,
        events=[dict(kind=kind,target_step=29)])
    r=review([dict(kind=kind,target_step=30)],reference,policy='overlap_pacing_v3')
    assert r['events'][0]['suppress']
    assert r['events'][0]['reason']=='consistent_forecast'


@pytest.mark.parametrize('reference_kind,reference_step',[
    ('gripper_close',24),('gripper_open',29),('turn',29)])
def test_v3_keeps_shifted_opposite_and_new_gripper_transitions(reference_kind,reference_step):
    reference=dict(prediction_id=1,origin=0,actions=[action()]*50,
        events=[dict(kind=reference_kind,target_step=reference_step)])
    r=review([dict(kind='gripper_close',target_step=30)],reference,policy='overlap_pacing_v3')
    assert not r['events'][0]['suppress']


def test_v3_does_not_assume_gripper_consistency_without_overlap_or_a_reference():
    event=[dict(kind='gripper_close',target_step=30)]
    assert not review(event,policy='overlap_pacing_v3')['events'][0]['suppress']
    reference=dict(prediction_id=1,origin=0,actions=[action()]*30,
        events=[dict(kind='gripper_close',target_step=29)])
    assert not review(event,reference,policy='overlap_pacing_v3')['events'][0]['suppress']


def test_v3_still_keeps_the_first_slowdown_and_new_gripper_on_bootstrap():
    r=review_cues([dict(kind=k,target_step=s) for k,s in
        [('slowdown',22),('gripper_close',25)]],prediction_id=0,origin=0,source_step=0,
        period=.05,response_seconds=.7,margin_seconds=.025,minimum_steps=20,
        actions=[action()]*50,reference=None,config=EventConfig(),policy='overlap_pacing_v3')
    assert not any(e['suppress'] for e in r['events'])


def test_consistent_gripper_cli_is_explicit_and_legacy_energy_refresh_stays_v2(monkeypatch,capsys):
    from scripts import run_m4
    base=['run_m4.py','--acceptance-group','m3','--energy-refresh','--dry-run']
    monkeypatch.setattr(sys,'argv',base+['--consistent-gripper'])
    assert run_m4.main()==0
    result=json.loads(capsys.readouterr().out)
    assert result['feedback_policy']=='overlap_pacing_v3'
    assert result['H']==50 and result['N']==5
    monkeypatch.setattr(sys,'argv',base)
    assert run_m4.main()==0
    assert json.loads(capsys.readouterr().out)['feedback_policy']=='overlap_pacing_v2'

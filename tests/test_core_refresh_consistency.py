import json,sys
from unittest.mock import patch
import pytest
from perceptbudget.action_events import EventConfig
from perceptbudget.feedback_refresh import review_cues,review_prediction_consistency
from perceptbudget.core_refresh import configure,validate,TURN_CONSISTENCY_POLICY
from perceptbudget.closed_loop import DeadlineRuntime
from tests.test_core_refresh import config
from tests.test_ordinary_turns import action


def test_only_consistency_is_added_to_the_retained_turn_configuration():
    baseline=config();configure(baseline,ordinary_turn=True);candidate=dict(baseline)
    configure(candidate,ordinary_turn=True,forecast_consistency=True)
    assert {k:v for k,v in candidate.items() if baseline.get(k)!=v}==dict(m3_prediction_consistency_enabled=True,m3_core_refresh_policy=TURN_CONSISTENCY_POLICY)
    validate(candidate)
    for field,value in [('m3_phase_refresh',True),('m3_feedback_policy','overlap_pacing_v3'),('m3_critical_wait_phases',True)]:
        with pytest.raises(ValueError):validate(dict(candidate,**{field:value}))


@pytest.mark.parametrize('kind',['gripper_close','gripper_open','slowdown','turn'])
@pytest.mark.parametrize('shift',[-6,0,5,6])
def test_consistency_predicate_matches_original_v3_without_its_window(kind,shift):
    events=[dict(kind=kind,target_step=120)]
    reference=dict(prediction_id=1,origin=80,actions=[action()]*50,events=[dict(kind=kind,target_step=120+shift)])
    kwargs=dict(prediction_id=2,origin=100,source_step=107,actions=[action()]*50,reference=reference,config=EventConfig())
    original=review_cues(events,**kwargs,period=.05,response_seconds=.5,margin_seconds=.025,minimum_steps=10,policy='overlap_pacing_v3')
    isolated=review_prediction_consistency(events,**kwargs)
    assert isolated['events'][0]['suppress']==(original['events'][0]['reason']=='consistent_forecast')
    assert 'fresh_plan_end_step' not in isolated


def test_new_gripper_and_reversed_or_unknown_turns_remain_eligible():
    events=[dict(kind=k,target_step=t) for k,t in [('gripper_close',129),('turn',120)]]
    reference=dict(prediction_id=1,origin=80,actions=[action()]*50,events=[dict(kind=k,target_step=t) for k,t in [('gripper_close',128),('turn',120)]])
    for current in ([action(180.)]*50,[action(scale=0.)]*50):
        result=review_prediction_consistency(events,prediction_id=2,origin=100,source_step=107,actions=current,reference=reference,config=EventConfig())
        assert not any(e['suppress'] for e in result['events'])


def runtime_decision(enabled,close=25,*,ordinary_point_dedup=True,covered=()):
    cfg=config()
    configure(cfg,ordinary_turn=True,forecast_consistency=enabled,ordinary_point_dedup=ordinary_point_dedup)
    r=DeadlineRuntime(cfg)
    old=[action()]*25+[action(grip=1.)]*20+[action()]*5
    r.committed(dict(prediction_id=0,observation_step=0,observation_monotonic=0.,actions=old),dict(commit_step=0,commit_monotonic=0.))
    r.decide(now=0.,step=0,queue={i:(a,0,0,i) for i,a in enumerate(old)},rows=[],inflight=False,rtc_delay_steps=5)
    actions=[action()]*(close-10)+[action(grip=1.)]*(45-close)+[action()]*15
    r.committed(dict(prediction_id=1,observation_step=10,observation_monotonic=.5,actions=actions),dict(commit_step=15,commit_monotonic=.75))
    r.covered_events=list(covered)
    return r.decide(now=.75,step=15,queue={10+i:(a,1,10,i) for i,a in enumerate(actions) if 10+i>=15},rows=[],inflight=False,rtc_delay_steps=5)


def test_actual_scheduler_suppresses_only_repeated_predictions_and_keeps_same_window():
    baseline=runtime_decision(False);candidate=runtime_decision(True)
    assert baseline['critical_step']==25 and candidate['critical_step'] is None
    assert [(e['kind'],e['target_step']) for e in candidate['forecast_consistency_suppressed']]==[('gripper_close',25),('gripper_open',45)]
    assert baseline['core_refresh_review']['window_end_step']==candidate['core_refresh_review']['window_end_step']
    shifted=runtime_decision(True,close=31)
    assert shifted['critical_step']==31 and shifted['candidate_event_kinds']==['gripper_close']
    assert not any(candidate.get(k) for k in ['feedback_review','refresh_phase_history','action_signal_review'])


def test_ablation_skips_completed_ordinary_points_but_still_deduplicates_predictions():
    covered=[dict(kind='gripper_close',target_step=30)]
    baseline=runtime_decision(True,close=31,covered=covered)
    candidate=runtime_decision(True,close=31,covered=covered,ordinary_point_dedup=False)
    assert baseline['critical_step'] is None
    assert candidate['critical_step']==31 and candidate['candidate_event_kinds']==['gripper_close']
    assert candidate['forecast_consistency_suppressed']==baseline['forecast_consistency_suppressed']
    assert [e['kind'] for e in candidate['forecast_consistency_suppressed']]==['gripper_open']
    assert candidate['covered_event_count']==baseline['covered_event_count']==1
    assert 'completed_point_dedup' not in candidate['core_refresh_review']['rules']


@pytest.mark.parametrize('disable_point_dedup',[False,True])
def test_cli_forwards_the_single_addition_to_actual_worker(tmp_path,capsys,disable_point_dedup):
    from scripts import run_m4
    args=['run_m4.py','--acceptance-group','m3','--energy-refresh','--feedback-window-steps','10','--core-refresh-four','--core-refresh-add-turn','--core-refresh-add-consistency']
    if disable_point_dedup:
        args.append('--no-ordinary-point-dedup')
    with patch.object(sys,'argv',args+['--dry-run']):assert run_m4.main()==0
    report=json.loads(capsys.readouterr().out)
    assert report['core_refresh_policy']==TURN_CONSISTENCY_POLICY and report['prediction_consistency_enabled']
    assert report['ordinary_turn_policy']=='context_v1' and not report['phase_refresh_effective']
    assert report['ordinary_point_dedup'] is not disable_point_dedup
    cfg=run_m4.load_config(repo_root=run_m4.ROOT);cfg['output_root']=str(tmp_path);calls=[]
    def before_model(command,*unused,**kwargs):
        calls.append(command)
        if '--worker' in command:raise RuntimeError('before model load')
        return 0
    with patch.object(sys,'argv',args+['--task-indices','0']),patch.object(run_m4,'load_config',return_value=cfg),patch('perceptbudget.clock_access.authorize'),patch('scripts.profile_clock_screen.monitored_worker',side_effect=before_model):
        with pytest.raises(RuntimeError,match='before model load'):run_m4.main()
    worker=next(c for c in calls if '--worker' in c)
    assert '--core-refresh-add-consistency' in worker
    assert ('--no-ordinary-point-dedup' in worker) is disable_point_dedup
    validate(cfg)

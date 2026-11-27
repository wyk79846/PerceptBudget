import json,sys
from unittest.mock import patch
import pytest
from perceptbudget.core_refresh import configure,validate,review
from perceptbudget.closed_loop import DeadlineRuntime
from tests.test_ordinary_turns import action


def config():
    cfg=dict(H=50,m3_critical_forecast='remaining_v1',m3_scheduler_mode='deadline_high',
        m3_timing=dict(service_quantile=.95,safety_margin_seconds=.025,maximum_action_offset=50,maximum_observation_age_seconds=None),
        m3_events={},m3_service_samples={h:[.5]*20 for h in ('hot','short','long')},rtc_initial_control_period_seconds=.05)
    configure(cfg);return cfg


def test_four_rule_config_disables_legacy_filters_and_keeps_phase_evidence_for_mode_selection():
    cfg=config();validate(cfg)
    assert cfg['m3_action_signal_settings'] is None and cfg['m3_feedback_policy'] is None
    assert not cfg['m3_phase_refresh'] and not cfg['m3_critical_wait_phases']
    assert cfg['m3_phase_event_source']=='remaining_v2'
    for key,value in [('m3_phase_refresh',True),('m3_ordinary_turn_policy','context_v1'),('m3_action_signal_settings',{})]:
        with pytest.raises(ValueError):validate(dict(cfg,**{key:value}))


def test_one_motion_window_with_gripper_exemption_and_no_disagreement_cues():
    events=[dict(kind=k,target_step=s) for k,s in [('slowdown',120),('turn',121),('gripper_close',105),('gripper_open',110)]]
    report=review(events,prediction_id=1,origin=100,source_step=107,period=.05,response_seconds=.5,margin_seconds=.025)
    assert report['window_end_step']==121
    assert [r['suppress'] for r in report['events']]==[True,False,False,False]
    assert len(report['rules'])==4
    with pytest.raises(ValueError):review([dict(kind='action_revision',target_step=130)],prediction_id=1,origin=100,source_step=107,period=.05,response_seconds=.5,margin_seconds=.025)


def test_completed_point_dedup_remains_and_core_window_does_not_slide():
    runtime=DeadlineRuntime(config());actions=[action()]*8+[action(scale=.3,grip=1.)]*32+[action(grip=-1.)]*10
    runtime.committed(dict(prediction_id=0,observation_step=0,observation_monotonic=0.,actions=actions),dict(commit_step=0,commit_monotonic=0.))
    queue={i:(a,0,0,i) for i,a in enumerate(actions)}
    first=runtime.decide(now=0.,step=0,queue=queue,rows=[],inflight=False,rtc_delay_steps=5)
    assert first['critical_step']==8 and first['candidate_event_kinds']==['gripper_close']
    assert not first.get('feedback_review') and not first.get('ordinary_turn_review') and not first.get('action_signal_review')
    later=runtime.decide(now=.25,step=5,queue=queue,rows=[],inflight=False,rtc_delay_steps=5)
    assert later['core_refresh_review']==first['core_refresh_review']
    runtime.covered_events=[dict(kind='gripper_close',target_step=8)]
    covered=runtime.decide(now=.25,step=5,queue=queue,rows=[],inflight=False,rtc_delay_steps=5)
    assert covered['critical_step']==40


def test_actual_completed_wait_still_credits_point_and_buffer_still_triggers():
    runtime=DeadlineRuntime(config())
    runtime.committed(dict(prediction_id=0,observation_step=0,observation_monotonic=0.,actions=[action()]*50),dict(commit_step=0,commit_monotonic=0.))
    runtime.committed(dict(prediction_id=1,observation_step=5,observation_monotonic=.25,actions=[action()]*50,
        m3_timing=dict(reason='action_event',deadline=.5,critical_step=8,candidate_event_kinds=['gripper_close'])),
        dict(commit_step=8,commit_monotonic=.8))
    assert dict(kind='gripper_close',target_step=8) in runtime.covered_events
    decision=runtime.decide(now=3.,step=45,queue={i:(action(),1,0,i-5) for i in range(45,55)},rows=[],inflight=False,rtc_delay_steps=5)
    assert decision['reason']=='buffer' and decision['start_now']


def test_cli_and_worker_use_the_effective_core_configuration(tmp_path,capsys):
    from scripts import run_m4
    args=['run_m4.py','--acceptance-group','m3','--energy-refresh','--feedback-window-steps','10','--core-refresh-four']
    with patch.object(sys,'argv',args+['--dry-run']):assert run_m4.main()==0
    report=json.loads(capsys.readouterr().out)
    assert report['core_refresh_policy']=='core_four_v1'
    assert report['feedback_policy'] is None and report['ordinary_turn_policy'] is None
    assert not report['phase_refresh_effective'] and not report['phase_wait_effective']
    assert not report['supplemental_action_signals_enabled']
    cfg=run_m4.load_config(repo_root=run_m4.ROOT);cfg['output_root']=str(tmp_path);calls=[]
    def before_model(command,*unused,**kwargs):
        calls.append(command)
        if '--worker' in command:raise RuntimeError('before model load')
        return 0
    with patch.object(sys,'argv',args+['--task-indices','0']),patch.object(run_m4,'load_config',return_value=cfg),\
         patch('perceptbudget.clock_access.authorize'),patch('scripts.profile_clock_screen.monitored_worker',side_effect=before_model):
        with pytest.raises(RuntimeError,match='before model load'):run_m4.main()
    assert '--core-refresh-four' in next(c for c in calls if '--worker' in c)
    validate(cfg)

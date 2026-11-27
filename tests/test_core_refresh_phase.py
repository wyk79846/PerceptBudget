import json,sys
from unittest.mock import patch
import pytest

from perceptbudget.core_refresh import configure,validate,PHASE_POLICY,PHASE_FIELDS,rules_for
from perceptbudget.closed_loop import DeadlineRuntime
from tests.test_core_refresh import config
from tests.test_ordinary_turns import action


def test_only_phase_coverage_and_its_identity_fields_change():
    baseline=config();candidate=dict(baseline)
    configure(candidate,phase_coverage=True)
    assert {k:v for k,v in candidate.items() if baseline.get(k)!=v}==dict(PHASE_FIELDS,m3_core_refresh_policy=PHASE_POLICY)
    validate(candidate)
    for field,value in [('m3_ordinary_turn_policy','context_v1'),('m3_critical_wait_phases',True),('m3_prediction_consistency_enabled',True)]:
        with pytest.raises(ValueError):validate(dict(candidate,**{field:value}))


def phase_decision(enabled,stop=145):
    cfg=config();configure(cfg,phase_coverage=enabled);runtime=DeadlineRuntime(cfg)
    runtime.committed(dict(prediction_id=0,observation_step=80,observation_monotonic=0.,actions=[action()]*50),dict(commit_step=100,commit_monotonic=0.))
    actions=[action()]*30+[action(grip=1.)]*15+[action()]*5
    response=dict(start_step=120,stop_step=stop,source_prediction_id=0,target_step=121,kinds=['gripper_close'],event_source='remaining_v2')
    runtime.committed(dict(prediction_id=1,observation_step=100,observation_monotonic=1.,actions=actions,
        m3_timing=dict(reason='action_event',deadline=2.,critical_step=121,candidate_event_kinds=['gripper_close'],refresh_phase_response=response)),dict(commit_step=120,commit_monotonic=1.5))
    queue={100+i:(a,1,100,i) for i,a in enumerate(actions) if 100+i>=120}
    return runtime.decide(now=2.,step=120,queue=queue,rows=[],inflight=False,rtc_delay_steps=5)


def test_phase_dedup_suppresses_shifted_same_kind_beyond_point_tolerance_but_retains_opposite():
    baseline=phase_decision(False);candidate=phase_decision(True)
    assert baseline['critical_step']==130 and baseline['candidate_event_kinds']==['gripper_close']
    assert candidate['critical_step']==145 and candidate['candidate_event_kinds']==['gripper_open']
    assert [(e['kind'],e['target_step']) for e in candidate['refresh_phase_suppressed']]==[('gripper_close',130)]
    assert candidate['core_refresh_review']['rules']==rules_for(PHASE_POLICY)
    assert candidate['core_refresh_review']['window_end_step']==baseline['core_refresh_review']['window_end_step']
    assert not candidate.get('feedback_review') and not candidate.get('ordinary_turn_review') and not candidate.get('action_signal_review')


def test_phase_coverage_still_expires_at_its_original_end():
    candidate=phase_decision(True,stop=130)
    assert candidate['critical_step']==130 and not candidate['refresh_phase_suppressed']


def test_add_phase_cli_is_forwarded_into_actual_worker(tmp_path,capsys):
    from scripts import run_m4
    args=['run_m4.py','--acceptance-group','m3','--energy-refresh','--feedback-window-steps','10','--core-refresh-four','--core-refresh-add-phase']
    with patch.object(sys,'argv',args+['--dry-run']):assert run_m4.main()==0
    report=json.loads(capsys.readouterr().out)
    assert report['core_refresh_policy']==PHASE_POLICY and report['phase_refresh_effective']
    assert not report['phase_wait_effective'] and report['ordinary_turn_policy'] is None
    cfg=run_m4.load_config(repo_root=run_m4.ROOT);cfg['output_root']=str(tmp_path);calls=[]
    def before_model(command,*unused,**kwargs):
        calls.append(command)
        if '--worker' in command:raise RuntimeError('before model load')
        return 0
    with patch.object(sys,'argv',args+['--task-indices','0']),patch.object(run_m4,'load_config',return_value=cfg),patch('perceptbudget.clock_access.authorize'),patch('scripts.profile_clock_screen.monitored_worker',side_effect=before_model):
        with pytest.raises(RuntimeError,match='before model load'):run_m4.main()
    assert '--core-refresh-add-phase' in next(c for c in calls if '--worker' in c)
    validate(cfg)

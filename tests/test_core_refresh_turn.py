import json,sys
from unittest.mock import patch
import pytest
from perceptbudget.core_refresh import configure,validate,TURN_POLICY,TURN_FIELDS
from perceptbudget.closed_loop import DeadlineRuntime
from tests.test_core_refresh import config
from tests.test_ordinary_turns import action


def test_only_local_turn_filter_changes_and_phase_coverage_stays_off():
    baseline=config();candidate=dict(baseline);configure(candidate,ordinary_turn=True)
    assert {k:v for k,v in candidate.items() if baseline.get(k)!=v}==dict(TURN_FIELDS,m3_core_refresh_policy=TURN_POLICY)
    validate(candidate)
    for field,value in [('m3_phase_refresh',True),('m3_event_identity','turn_direction_v1'),('m3_critical_wait_phases',True)]:
        with pytest.raises(ValueError):validate(dict(candidate,**{field:value}))
    with pytest.raises(ValueError):configure({},phase_coverage=True,ordinary_turn=True)


def decision(enabled,*,abrupt=False,near_gripper=False):
    cfg=config();configure(cfg,ordinary_turn=enabled);runtime=DeadlineRuntime(cfg)
    actions=([action()]*24+[action(180.)]*26 if abrupt else
             [action()]*20+[action(a) for a in (0,15,30,45,60,75)]+[action(90.)]*24)
    if near_gripper:
        actions=[list(a) for a in actions]
        for a in actions[26:]:a[6]=1.
    runtime.committed(dict(prediction_id=0,observation_step=0,observation_monotonic=0.,actions=actions),dict(commit_step=0,commit_monotonic=0.))
    return runtime.decide(now=0.,step=0,queue={i:(a,0,0,i) for i,a in enumerate(actions)},rows=[],inflight=False,rtc_delay_steps=5)


def test_isolated_smooth_turn_after_the_existing_window_is_filtered():
    baseline=decision(False);candidate=decision(True)
    assert baseline['critical_step']==24 and baseline['candidate_event_kinds']==['turn']
    assert candidate['critical_step'] is None and candidate['reason']=='buffer'
    assert [(e['kind'],e['target_step']) for e in candidate['ordinary_turn_suppressed']]==[('turn',24)]
    assert candidate['core_refresh_review']['window_end_step']==baseline['core_refresh_review']['window_end_step']
    assert not any(candidate.get(k) for k in ['refresh_phase_history','feedback_review','action_signal_review'])


@pytest.mark.parametrize('kwargs',[{'abrupt':True},{'near_gripper':True}])
def test_abrupt_and_near_gripper_turns_stay_actionable(kwargs):
    candidate=decision(True,**kwargs)
    assert candidate['critical_step']==24 and candidate['candidate_event_kinds']==['turn']
    assert not candidate['ordinary_turn_suppressed']


def test_turn_flag_reaches_actual_worker_without_enabling_phase_coverage(tmp_path,capsys):
    from scripts import run_m4
    args=['run_m4.py','--acceptance-group','m3','--energy-refresh','--feedback-window-steps','10','--core-refresh-four','--core-refresh-add-turn']
    with patch.object(sys,'argv',args+['--dry-run']):assert run_m4.main()==0
    report=json.loads(capsys.readouterr().out)
    assert report['core_refresh_policy']==TURN_POLICY and report['ordinary_turn_policy']=='context_v1'
    assert not report['phase_refresh_effective'] and not report['phase_wait_effective']
    cfg=run_m4.load_config(repo_root=run_m4.ROOT);cfg['output_root']=str(tmp_path);calls=[]
    def before_model(command,*unused,**kwargs):
        calls.append(command)
        if '--worker' in command:raise RuntimeError('before model load')
        return 0
    with patch.object(sys,'argv',args+['--task-indices','0']),patch.object(run_m4,'load_config',return_value=cfg),patch('perceptbudget.clock_access.authorize'),patch('scripts.profile_clock_screen.monitored_worker',side_effect=before_model):
        with pytest.raises(RuntimeError,match='before model load'):run_m4.main()
    command=next(c for c in calls if '--worker' in c)
    assert '--core-refresh-add-turn' in command and '--core-refresh-add-phase' not in command
    validate(cfg)

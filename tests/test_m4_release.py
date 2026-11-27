"""Check that the M4 correction removes legacy feedback, not planned events."""
import json
from pathlib import Path

from perceptbudget.action_signal_experiment import validate
from perceptbudget.closed_loop import DeadlineRuntime

ROOT=Path(__file__).resolve().parents[1]


def release_runtime():
    profile=json.loads((ROOT/'m4_final.json').read_text())
    signals=json.loads((ROOT/profile['action_signals']).read_text())
    validate(signals)
    config=dict(H=50,m3_critical_forecast='remaining_v1',m3_phase_event_source='remaining_v2',
        m3_phase_refresh=True,m3_phase_coverage_memory='all_active_v1',
        m3_event_identity='turn_direction_v1',m3_ordinary_turn_policy='context_v1',
        m3_feedback_policy=profile.get('feedback_policy','overlap_pacing_v2'),m3_action_signal_settings=signals,
        m3_scheduler_mode='deadline_high',m3_timing=dict(service_quantile=.95,
            safety_margin_seconds=.025,maximum_action_offset=50,
            maximum_observation_age_seconds=None),m3_events={},
        m3_service_samples={h:[.5]*20 for h in ('hot','short','long')},
        rtc_initial_control_period_seconds=.05)
    return profile,DeadlineRuntime(config)


def test_corrected_runtime_does_not_enable_either_legacy_refresh():
    _,runtime=release_runtime()
    assert not runtime.gripper_lift_feedback
    assert not runtime.post_close_enabled
    assert runtime.critical_freshness_age is None


def test_normal_planned_gripper_event_still_sets_refresh_deadline():
    _,runtime=release_runtime()
    actions=[[.4,0.,0.,0.,0.,0.,-1. if i<20 else 1.] for i in range(50)]
    runtime.committed(dict(prediction_id=0,observation_step=0,
        observation_monotonic=0.,actions=actions),dict(commit_step=0,commit_monotonic=0.))
    queue={i:(action,0,0,i) for i,action in enumerate(actions)}
    decision=runtime.decide(now=0.,step=0,queue=queue,rows=[],inflight=False,rtc_delay_steps=10)
    assert decision['reason']=='action_event'
    assert decision['critical_step']==20


def test_cnn_alarm_and_stop_replan_remain_in_release_arguments():
    profile,_=release_runtime()
    assert '--grip-cnn-model' in profile['arguments']
    assert profile['grip_monitor']['kind']=='cnn_occupancy'
    assert profile['grip_monitor']['response']=='stop_and_replan'
    assert profile['grip_monitor']['interval']==5
    assert profile['grip_monitor']['confirmation']==2


def test_new_release_selects_recovery_budget_and_keeps_pending_status():
    profile,_=release_runtime()
    assert profile['release']=='m4-final-20261112-r4'
    assert profile['previous_release']=='m4-final-20261112-r3'
    assert '--consistent-gripper' in profile['arguments']
    assert profile['feedback_policy']=='overlap_pacing_v3'
    assert '--strict-idle-threshold' in profile['arguments']
    assert profile['arguments'][profile['arguments'].index('--idle-min-ms')+1]=='50'
    assert profile['status']=='corrected_pending_closed_loop'
    assert profile['grip_monitor']['confirmation_policy']=='empty_or_unknown'
    assert profile['arguments'][profile['arguments'].index('--grip-confirmation')+1]=='empty_or_unknown'

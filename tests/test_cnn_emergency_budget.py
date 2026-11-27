import copy,json,sys
from types import SimpleNamespace
from unittest.mock import patch
import pytest

from perceptbudget.cnn_emergency_budget import EmergencyServiceBudget,load_calibration,POLICY
from perceptbudget.three_frequency import ThreeFullRuntime
from scripts.audit_rtc_system import cnn_emergency_budget_valid
from tests.test_three_frequency import config,decision


def calibration():
    return dict(version=POLICY,H=50,N=5,precision='bfloat16',sha256='fixture',samples=[
        dict(entry_profile=p,actual_service_seconds=s,guided=False,compute_profile='baseline',model_mode='Full')
        for p,s in [('baseline',.7),('gpu_emc',.75),('deep_idle',.8)]])


def runtime():
    cfg=dict(config(),m3_short_idle_policy='recovery_budget_v3',
        visual_monitor=dict(mode='refresh',response='stop_and_replan'),m3_cnn_emergency_calibration=calibration())
    return ThreeFullRuntime(cfg)


def test_calibration_uses_complete_unguided_samples_without_double_counting_commit(tmp_path):
    path=tmp_path/'calibration.json';path.write_text(json.dumps(calibration()))
    saved=load_calibration(path);budget=EmergencyServiceBudget(saved)
    assert saved['sha256'] and budget.review('baseline')['service_seconds']==.8
    budget.observe('baseline',1.1)
    assert budget.review('baseline')['service_seconds']==1.1
    assert budget.review('deep_idle')['service_seconds']==.8
    bad=calibration();bad['samples'][0]['guided']=True
    with pytest.raises(ValueError):EmergencyServiceBudget(bad)


@pytest.mark.parametrize('profile',['baseline','gpu_emc','deep_idle'])
def test_emergency_plan_never_reads_ordinary_budget_and_submits_immediately(profile):
    r=runtime();r.clocks=SimpleNamespace(profile=profile,pending=None)
    r.visual_pending=dict(sample_id=1,sample_step=20,request_step=20)
    with patch.object(r,'_high_service_budget',side_effect=AssertionError('ordinary budget used')),patch('perceptbudget.three_frequency.time.monotonic',return_value=10.):
        result=r._visual_high_plan(decision(12.))
    assert result['service_seconds']==.8 and result['start_now'] and result['wait_seconds']==0.
    assert result['latest_start']==10. and result['compute_profile']=='baseline'
    assert result['cnn_emergency_service_budget']['entry_profile']==profile
    assert result['cnn_emergency_service_budget']['ordinary_service_samples_used'] is False


def test_recovery_acknowledgement_keeps_the_original_emergency_budget_and_entry_profile():
    from tests.test_three_frequency import recovery_runtime,recovery_decision
    r,changes=recovery_runtime(profile='deep_idle');r.cnn_emergency_budget=EmergencyServiceBudget(calibration())
    r.visual_pending=dict(sample_id=2,sample_step=20,request_step=20)
    with patch('perceptbudget.three_frequency.time.monotonic',return_value=.2):
        first=r.control_clocks(recovery_decision(r,2.),inflight=False)
        assert r.clocks.pending=='baseline' and not first['start_now']
        proof=first['cnn_emergency_service_budget']
        r.clocks.profile='baseline';r.clocks.pending=None
        ready=r.control_clocks(first,inflight=False)
    assert ready['start_now'] and ready['service_seconds']==.8
    assert ready['cnn_emergency_service_budget']==proof and proof['entry_profile']=='deep_idle'


def snapshot(r):
    return ({k:list(v) for k,v in r.times.samples.items()},list(r.times.recovery_samples),{k:list(v) for k,v in r.low_histories.items()})


def test_emergency_commit_cannot_pollute_ordinary_full_or_mid_histories():
    r=runtime();actions=[[.2,0.,0.,0.,0.,0.,-1.]]*50
    r.committed(dict(prediction_id=0,observation_step=0,observation_monotonic=0.,actions=actions),dict(commit_step=0,commit_monotonic=0.))
    before=snapshot(r)
    timing=dict(reason='buffer',deadline=3.,history='hot',critical_step=None,candidate_event_kinds=[],
        cnn_emergency_service_budget=r.cnn_emergency_budget.review('baseline'))
    request=dict(prediction_id=1,observation_step=20,observation_monotonic=1.,actions=actions,
        m4_compute_profile='baseline',m3_fast_choice=dict(mode='Full'),m3_timing=timing,
        rtc_guidance=dict(visual_stop_replan=True,guidance_enabled=False))
    r.committed(request,dict(commit_step=25,commit_monotonic=1.9))
    assert snapshot(r)==before
    assert r.cnn_emergency_budget.review('baseline')['service_seconds']==pytest.approx(.9)
    assert timing['cnn_emergency_observation']['ordinary_learning_excluded']
    count=r.cnn_emergency_budget.review('baseline')['profile_sample_count']
    r.committed(dict(prediction_id=2,observation_step=30,observation_monotonic=2.,actions=actions,
        m4_compute_profile='baseline',m3_timing=dict(reason='buffer',deadline=4.,history='hot',critical_step=None)),dict(commit_step=35,commit_monotonic=2.6))
    assert snapshot(r)!=before and r.times.samples['hot'][-1]==pytest.approx(.6)
    assert r.cnn_emergency_budget.review('baseline')['profile_sample_count']==count


def test_auditor_ignores_ordinary_samples_and_rejects_tampered_budget_or_inclusion():
    cfg=dict(m3_cnn_emergency_calibration=calibration(),m3_timing=dict(service_quantile=.95))
    budget=EmergencyServiceBudget(calibration());budget.observe('baseline',3.9-3.)
    normal=dict(prediction_id=1,observation_monotonic=1.,rtc_guidance={},m3_timing={})
    prior=dict(prediction_id=2,observation_monotonic=3.,rtc_guidance=dict(visual_stop_replan=True),m3_timing=dict(planning_entry_profile='baseline'))
    timing=dict(planning_entry_profile='baseline',decision_monotonic=4.,service_seconds=budget.review('baseline')['service_seconds'],
        cnn_emergency_service_budget=budget.review('baseline'),cnn_emergency_observation=dict(entry_profile='baseline',actual_service_seconds=4.9-4.,ordinary_learning_excluded=True))
    current=dict(prediction_id=3,observation_monotonic=4.,m3_timing=timing)
    commits=[dict(prediction_id=p,commit_monotonic=t) for p,t in [(1,2.2),(2,3.9),(3,4.9)]]
    assert cnn_emergency_budget_valid(current,[normal,prior,current],commits,cfg)
    changed=copy.deepcopy(current);changed['m3_timing']['service_seconds']=.5
    assert not cnn_emergency_budget_valid(changed,[normal,prior,changed],commits,cfg)
    changed=copy.deepcopy(current);changed['m3_timing']['cnn_emergency_observation']['ordinary_learning_excluded']=False
    assert not cnn_emergency_budget_valid(changed,[normal,prior,changed],commits,cfg)


def test_cli_forwards_emergency_calibration_to_worker(tmp_path,capsys):
    from scripts import run_m4
    path=tmp_path/'budget.json';path.write_text(json.dumps(calibration()))
    args=['run_m4.py','--acceptance-group','m3','--low-full','--three-frequency','--energy-refresh','--visual-monitor','refresh','--visual-response','stop_and_replan','--cnn-emergency-budget',str(path)]
    with patch.object(sys,'argv',args+['--dry-run']):assert run_m4.main()==0
    capsys.readouterr();cfg=run_m4.load_config(repo_root=run_m4.ROOT);cfg['output_root']=str(tmp_path);calls=[]
    def before_model(command,*unused,**kwargs):
        calls.append(command)
        if '--worker' in command:raise RuntimeError('before model load')
        return 0
    with patch.object(sys,'argv',args+['--task-indices','0']),patch.object(run_m4,'load_config',return_value=cfg),patch('perceptbudget.clock_access.authorize'),patch('perceptbudget.three_frequency.transition_costs',return_value=config()['m3_three_frequency_transitions']),patch('scripts.profile_clock_screen.monitored_worker',side_effect=before_model):
        with pytest.raises(RuntimeError,match='before model load'):run_m4.main()
    assert '--cnn-emergency-budget' in next(c for c in calls if '--worker' in c)
    assert cfg['m3_cnn_emergency_calibration']['version']==POLICY

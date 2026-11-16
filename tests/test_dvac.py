from unittest.mock import patch
import json
from pathlib import Path

import numpy as np
import pytest

from perceptbudget.dvac import variance_scores, prefix_decision


def test_variance_compares_same_future_index_across_denoising_steps():
    x=np.zeros((5,4,7))
    x[:,0,0]=[1,1,1,1,1]
    x[:,1,0]=[0,1,2,3,4]
    x[:,2,1]=[0,0,0,0,10]
    v=variance_scores(x)
    assert v.tolist()==pytest.approx([0,2,16,0])
    assert variance_scores(x,tail=3)[1]==pytest.approx(2/3)


def test_variance_does_not_treat_motion_between_future_actions_as_instability():
    x=np.broadcast_to(np.arange(4)[None,:,None],(5,4,7))
    assert np.array_equal(variance_scores(x),np.zeros(4))


def test_prefix_threshold_uses_past_history_and_excludes_consumed_actions():
    history=[np.zeros(5),np.zeros(5)]
    result=prefix_decision(np.array([0,0,0,1,100.]),history,expired=2)
    assert result['threshold']==0 and result['prefix_actions']==3
    assert result['remaining_actions']==1
    assert prefix_decision(np.ones(5),history,expired=3)['remaining_actions']==0
    assert prefix_decision(np.ones(5),[])['warmup']


@pytest.mark.parametrize('shape',[(5,50,32),(1,50,7)])
def test_padded_dimensions_and_insufficient_denoising_steps_rejected(shape):
    with pytest.raises(ValueError):variance_scores(np.zeros(shape))


def test_dvac_dry_run_does_not_load_models_or_launch_processes(capsys):
    from scripts.run_m3 import main
    with patch('sys.argv',['m3','--mode','dvac-probe','--source-run','source','--dry-run']), \
         patch('subprocess.run') as launch:
        assert main()==0
    d=json.loads(capsys.readouterr().out)
    assert d['H']==50 and d['N']==5 and d['model_loads']==1
    assert not d['policy_changed'] and not d['clocks_changed']
    launch.assert_not_called()


def test_revision_aligns_absolute_indices_and_excludes_committed_prefixes():
    from perceptbudget.dvac import aligned_revision
    old=np.zeros((50,32))
    old[:,0]=np.arange(50)
    new=np.zeros_like(old)
    new[:,0]=np.arange(50)+8
    request=dict(observation_step=18,actions_raw=new.tolist(),
        rtc_solver_inputs=dict(delay=5),rtc_guidance=dict(actual_delay_steps=7))
    r=aligned_revision(np.arange(50),old,request,10,9)
    assert r['action_indices']==list(range(15,50))
    assert r['normalized_action_mse']==[0.]*35
    assert r['variance']==list(range(15,50))
    new[:,7:]=9999
    request['actions_raw']=new.tolist()
    assert aligned_revision(np.arange(50),old,request,10,9)['normalized_action_mse']==[0.]*35


def test_rank_correlation_handles_ties_and_constant_scores():
    from perceptbudget.dvac import rank_correlation
    assert rank_correlation([1,1,2,3],[4,4,5,6])==pytest.approx(1.)
    assert rank_correlation([1,1,1],[1,2,3]) is None


def test_tracker_uses_prior_history_and_new_episode_starts_fresh():
    from perceptbudget.dvac import DvacTracker
    x=np.zeros((5,50,7))
    tracker=DvacTracker()
    assert tracker.observe(x)['warmup']
    x[:,12,0]=np.arange(5)
    second=tracker.observe(x)
    assert second['history_count']==1 and second['threshold']==0
    assert second['prefix_actions']==12
    assert DvacTracker().observe(x)['warmup']
    for _ in range(8):tracker.observe(x)
    assert len(tracker.history)==5


def test_paired_dry_run_declares_six_episodes_without_clock_changes(capsys):
    from scripts.run_m3 import main
    with patch('sys.argv',['m3','--mode','dvac-paired','--dry-run']),patch('subprocess.run') as launch:
        assert main()==0
    plan=json.loads(capsys.readouterr().out)
    assert plan['episodes']==6 and plan['model_loads']==1
    assert plan['policy_changed'] and not plan['clocks_changed']
    launch.assert_not_called()


def test_horizon_paired_plan_keeps_model_h50_and_changes_only_offset_candidate(capsys):
    from scripts.run_m3 import main
    with patch('sys.argv',['m3','--mode','dvac-horizon-paired','--dry-run']),patch('subprocess.run') as launch:
        assert main()==0
    plan=json.loads(capsys.readouterr().out)
    assert plan['episodes']==6 and plan['model_loads']==1
    assert plan['H']==50 and plan['N']==5 and plan['state']
    assert plan['action_offset_limits']==[20,50]
    assert plan['maximum_observation_age_seconds']==2.
    assert not plan['clocks_changed']
    launch.assert_not_called()


def test_three_strategy_plan_declares_nine_episodes_h50_and_one_model(capsys):
    from scripts.run_m3 import main
    from perceptbudget.closed_loop import comparison_variants
    assert comparison_variants({'m3_trigger_comparison':True})==('events_only','variance_only','events_and_variance')
    with patch('sys.argv',['m3','--mode','trigger-comparison','--dry-run']),patch('subprocess.run') as launch:
        assert main()==0
    plan=json.loads(capsys.readouterr().out)
    assert plan['episodes']==9 and plan['model_loads']==1
    assert plan['H']==50 and plan['N']==5 and plan['state']
    assert plan['action_offset_limits']==[50] and not plan['clocks_changed']
    launch.assert_not_called()


def test_goal_two_strategy_repeats_are_six_distinct_resident_episodes(capsys):
    from scripts.run_m3 import main
    from perceptbudget.closed_loop import comparison_variants
    labels=comparison_variants(dict(m3_trigger_comparison=True,
        m3_trigger_variants=['variance_only','events_and_variance'],m3_trigger_repeats=3))
    assert len(labels)==len(set(labels))==6
    assert labels[:2]==('variance_only__repeat1','events_and_variance__repeat1')
    with patch('sys.argv',['m3','--mode','trigger-comparison','--trigger-suite','libero_goal',
        '--strategies','variance_only','events_and_variance','--repeats','3','--dry-run']),patch('subprocess.run') as launch:
        assert main()==0
    plan=json.loads(capsys.readouterr().out)
    assert plan['episodes']==6 and plan['tasks']==[['libero_goal',0]]
    assert plan['model_loads']==1 and plan['action_offset_limits']==[50]
    launch.assert_not_called()


def test_no_age_limit_dry_run_is_explicit_and_does_not_change_default(capsys):
    from scripts.run_m3 import main
    with patch('sys.argv',['m3','--mode','trigger-comparison','--strategies','variance_only',
                           '--no-age-limit','--dry-run']),patch('subprocess.run') as launch:
        assert main()==0
    plan=json.loads(capsys.readouterr().out)
    assert plan['maximum_observation_age_seconds'] is None and plan['action_offset_limits']==[50]
    launch.assert_not_called()


def test_no_age_high_and_dvfs_pair_shares_one_model(capsys):
    from scripts.run_m3 import main
    from perceptbudget.closed_loop import comparison_variants
    assert comparison_variants(dict(m3_trigger_comparison=True,m3_trigger_variants=['variance_only'],
        m3_device_comparison=True))==('variance_only__device_high','variance_only__device_dvfs')
    with patch('sys.argv',['m3','--mode','trigger-comparison','--strategies','variance_only',
        '--trigger-suite','libero_spatial','--compare-device','--no-age-limit','--dry-run']),patch('subprocess.run') as launch:
        assert main()==0
    plan=json.loads(capsys.readouterr().out)
    assert plan['episodes']==2 and plan['model_loads']==1 and plan['clocks_changed']
    assert plan['tasks']==[['libero_spatial',0]] and plan['maximum_observation_age_seconds'] is None
    launch.assert_not_called()


def test_long_task0_device_pair_plan_retains_default_three_suites(capsys):
    from scripts.run_m3 import main
    from scripts.eval_q import SUITE_MAX_STEPS
    assert SUITE_MAX_STEPS['libero_10']==520
    with patch('sys.argv',['m3','--mode','trigger-comparison','--strategies','variance_only',
        '--trigger-suite','libero_10','--compare-device','--no-age-limit','--dry-run']),patch('subprocess.run') as launch:
        assert main()==0
    plan=json.loads(capsys.readouterr().out)
    assert plan['tasks']==[['libero_10',0]] and plan['episodes']==2 and plan['model_loads']==1
    assert plan['maximum_observation_age_seconds'] is None and plan['H']==50
    launch.assert_not_called()


def test_long_task1_fixed_q20_vs_dynamic_pair_is_two_episodes_one_model(capsys):
    from scripts.run_m3 import main
    from perceptbudget.closed_loop import comparison_variants
    assert comparison_variants({'m3_static_q':20})==('fixed_q20','variance_only__device_dvfs')
    with patch('sys.argv',['m3','--mode','trigger-comparison','--trigger-suite','libero_10',
        '--trigger-task-id','1','--static-q','20','--no-age-limit','--dry-run']),patch('subprocess.run') as launch:
        assert main()==0
    plan=json.loads(capsys.readouterr().out)
    assert plan['tasks']==[['libero_10',1]] and plan['episodes']==2
    assert plan['static_q']==20 and plan['model_loads']==1 and plan['clocks_changed']
    assert plan['maximum_observation_age_seconds'] is None
    launch.assert_not_called()


def test_nonzero_long_task_settings_load_without_changing_default(tmp_path):
    from perceptbudget.closed_loop import load_settings
    settings=json.loads((Path(__file__).resolve().parents[1]/'m3.json').read_text())
    settings['calibration_tasks']=[['libero_10',1]]
    path=tmp_path/'settings.json';path.write_text(json.dumps(settings))
    assert load_settings(path)['calibration_tasks']==[['libero_10',1]]


@pytest.mark.parametrize('q',[5,10,15,20,25,30,40])
def test_fixed_baseline_disables_dynamic_scheduler_and_preserves_rtc(q):
    from perceptbudget.closed_loop import configure_fixed_baseline
    cfg=dict(m3_scheduler_mode='deadline_dvfs',m3_dvac_enabled=True,
             m3_action_events_enabled=True,H=50,rtc_paper_schedule=True,state_in_prompt=True)
    assert configure_fixed_baseline(cfg,q)==q
    assert cfg['candidate_q']==[q] and cfg['m3_scheduler_mode']=='record_only'
    assert not cfg['m3_dvac_enabled'] and not cfg['m3_action_events_enabled']
    assert cfg['m3_device_profile']=='high'
    assert cfg['H']==50 and cfg['rtc_paper_schedule'] and cfg['state_in_prompt']


@pytest.mark.parametrize('ablation',[False,True])
def test_resident_dedup_pair_has_two_coverage_policies_and_one_model(capsys,ablation):
    from scripts.run_m3 import main
    from perceptbudget.closed_loop import comparison_variants
    assert comparison_variants({'m3_event_dedup_comparison':True})==(
        'events_and_variance__coverage_event_only','events_and_variance__coverage_shared_refresh')
    strategies=['--strategies','events_and_variance','variance_only'] if ablation else []
    if ablation:
        assert comparison_variants(dict(m3_event_dedup_comparison=True,
            m3_trigger_variants=['events_and_variance','variance_only']))[-1]=='variance_only'
    with patch('sys.argv',['m3','--mode','trigger-comparison','--trigger-suite','libero_10',
        '--trigger-task-id','1','--device-dvfs','--compare-event-dedup','--no-age-limit','--dry-run',*strategies]),patch('subprocess.run') as launch:
        assert main()==0
    plan=json.loads(capsys.readouterr().out)
    assert plan['episodes']==(3 if ablation else 2) and plan['model_loads']==1 and plan['exact_bootstrap_pair']
    assert plan['clocks_changed'] and plan['tasks']==[['libero_10',1]]
    launch.assert_not_called()


@pytest.mark.parametrize('changed',[None,'noise','actions_raw','actions','model_state','observation_raw_state','initial'])
@pytest.mark.parametrize('count',[2,3])
@pytest.mark.parametrize('execution_q',[5,30])
def test_bootstrap_pair_rejects_any_starting_input_or_output_difference(tmp_path,changed,count,execution_q):
    import copy
    from perceptbudget.device_quality import audit_paired_bootstraps
    episodes=[]
    request=dict(actions_raw=[[0.]*32]*2,actions=[[0.]*7]*2,model_state=[0.]*8,
        observation_raw_state=[0.]*8,rtc_solver_inputs={'noise':[[0.]*32]*2})
    for i in range(count):
        run=tmp_path/str(i);(run/'rtc').mkdir(parents=True)
        (run/'run.json').write_text(json.dumps({'config_snapshot':{'candidate_q':[execution_q]}}))
        q=copy.deepcopy(request);hashes={'initial_sim_state_sha256':'physics','initial_frames_sha256':'pixels','initial_raw_state_sha256':'state'}
        if i==count-1 and changed:
            if changed=='initial':hashes['initial_sim_state_sha256']='different'
            elif changed=='noise':q['rtc_solver_inputs']['noise'][0][0]=1e-7
            elif changed in ('actions_raw','actions'):q[changed][0][0]=1e-7
            else:q[changed][0]=1e-7
        (run/'rtc'/f'q{execution_q}_requests.json').write_text(json.dumps([q]))
        episodes.append(dict(suite='libero_10',task_id=1,run=str(run),initial={'initial_hashes':hashes}))
    result=audit_paired_bootstraps(episodes)
    assert result['passed']==(changed is None)
    assert len(result['cases'])==count-1


def test_sustained_slowdown_pair_is_one_model_two_exact_start_episodes(capsys):
    from scripts.run_m3 import main
    from perceptbudget.closed_loop import comparison_variants
    strategies=['events_and_variance','events_and_variance_hold3']
    assert comparison_variants(dict(m3_trigger_comparison=True,m3_trigger_variants=strategies))==tuple(strategies)
    with patch('sys.argv',['m3','--mode','trigger-comparison','--trigger-suite','libero_object','--trigger-task-id','6',
        '--strategies',*strategies,'--device-dvfs','--no-age-limit','--dry-run']),patch('subprocess.run') as launch:
        assert main()==0
    plan=json.loads(capsys.readouterr().out)
    assert plan['episodes']==2 and plan['model_loads']==1 and plan['exact_bootstrap_pair']
    assert plan['slowdown_confirmation']==[2,3] and plan['tasks']==[['libero_object',6]]
    launch.assert_not_called()
    with pytest.raises(ValueError):
        comparison_variants(dict(m3_trigger_comparison=True,m3_trigger_variants=strategies[1:]))


def test_open_event_probe_is_object0_single_resident_pair(capsys):
    from scripts.run_m3 import main
    from perceptbudget.closed_loop import comparison_variants
    strategies=['events_and_variance','events_and_variance_open_probe']
    assert comparison_variants(dict(m3_trigger_comparison=True,m3_trigger_variants=strategies))==tuple(strategies)
    with patch('sys.argv',['m3','--mode','trigger-comparison','--trigger-suite','libero_object',
        '--strategies',*strategies,'--device-dvfs','--no-age-limit','--dry-run']),patch('subprocess.run') as launch:
        assert main()==0
    plan=json.loads(capsys.readouterr().out)
    assert plan['episodes']==2 and plan['model_loads']==1 and plan['exact_preintervention_prefix']
    launch.assert_not_called()


def test_earlier_later_and_variance_ablation_is_one_model_three_episodes(capsys):
    from scripts.run_m3 import main
    from perceptbudget.closed_loop import comparison_variants
    strategies=['variance_only','events_and_variance','events_and_variance_latest']
    assert comparison_variants(dict(m3_trigger_comparison=True,m3_trigger_variants=strategies))==tuple(strategies)
    with patch('sys.argv',['m3','--mode','trigger-comparison','--trigger-suite','libero_10','--trigger-task-id','1',
        '--strategies',*strategies,'--device-dvfs','--no-age-limit','--dry-run']),patch('subprocess.run') as launch:
        assert main()==0
    plan=json.loads(capsys.readouterr().out)
    assert plan['episodes']==3 and plan['model_loads']==1 and plan['exact_bootstrap_pair']
    assert plan['signal_policies']==['earliest','latest']
    launch.assert_not_called()


def test_phase_valley_pair_is_two_long_task_episodes_with_exact_bootstrap(capsys):
    from scripts.run_m3 import main
    from perceptbudget.closed_loop import comparison_variants
    strategies=['events_and_variance','events_and_variance_valley']
    assert comparison_variants(dict(m3_trigger_comparison=True,m3_trigger_variants=strategies))==tuple(strategies)
    with patch('sys.argv',['m3','--mode','trigger-comparison','--trigger-suite','libero_10','--trigger-task-id','1',
        '--strategies',*strategies,'--device-dvfs','--no-age-limit','--dry-run']),patch('subprocess.run') as launch:
        assert main()==0
    plan=json.loads(capsys.readouterr().out)
    assert plan['episodes']==2 and plan['model_loads']==1 and plan['exact_bootstrap_pair']
    assert plan['slowdown_detectors']==['drop','valley'] and plan['tasks']==[['libero_10',1]]
    launch.assert_not_called()
    with pytest.raises(ValueError):
        comparison_variants(dict(m3_trigger_comparison=True,m3_trigger_variants=strategies[1:]))


@pytest.mark.parametrize('second',['variance_only','events_and_variance'])
def test_pure_signal_batch_reuses_model_and_alternates_order(capsys,second):
    from scripts.run_m3 import main
    from perceptbudget.closed_loop import comparison_variants,configure_trigger_signals
    strategies=['events_only',second]
    for index in range(3):
        assert comparison_variants(dict(m3_trigger_comparison=True,m3_trigger_variants=strategies,
            m3_trigger_task_index=index))==tuple(strategies if index%2==0 else strategies[::-1])
    for strategy,events,variance in [('events_only',True,False),('variance_only',False,True)]:
        cfg={};configure_trigger_signals(cfg,strategy)
        assert cfg==dict(m3_dvac_enabled=variance,m3_action_events_enabled=events)
    with patch('sys.argv',['m3','--mode','trigger-comparison','--trigger-suite','libero_10',
        '--trigger-task-ids','1','4','7','--strategies',*strategies,'--device-dvfs','--no-age-limit','--dry-run']),patch('subprocess.run') as launch:
        assert main()==0
    plan=json.loads(capsys.readouterr().out)
    assert plan['tasks']==[['libero_10',1],['libero_10',4],['libero_10',7]]
    assert plan['episodes']==6 and plan['model_loads']==1 and plan['exact_bootstrap_pair']
    assert plan['denoising_triggers']==[False,True] and plan['merge_gap_steps']==[None]
    launch.assert_not_called()


def test_events_vs_mixed_task8_pair_checks_bootstrap_and_only_switches_variance(capsys):
    from scripts.run_m3 import main
    from perceptbudget.closed_loop import configure_trigger_signals
    for strategy,enabled in [('events_only',False),('events_and_variance',True)]:
        cfg={}
        configure_trigger_signals(cfg,strategy)
        assert cfg==dict(m3_dvac_enabled=enabled,m3_action_events_enabled=True)
    with patch('sys.argv',['m3','--mode','trigger-comparison','--trigger-suite','libero_10','--trigger-task-id','8',
        '--strategies','events_only','events_and_variance','--device-dvfs','--no-age-limit','--dry-run']):
        assert main()==0
    plan=json.loads(capsys.readouterr().out)
    assert plan['episodes']==2 and plan['model_loads']==1 and plan['exact_bootstrap_pair']
    assert plan['denoising_triggers']==[False,True] and plan['merge_gap_steps']==[None]


def test_events_only_merge_disables_variance_for_both_and_preserves_events(capsys):
    from scripts.run_m3 import main
    from perceptbudget.closed_loop import configure_trigger_signals,comparison_variants,DeadlineRuntime
    strategies=['events_only','events_only_merge']
    for strategy,gap in zip(strategies,(None,8)):
        cfg=dict(H=50,m3_scheduler_mode='deadline_high',m3_trigger_variants=strategies,
            m3_timing=dict(service_quantile=.95,safety_margin_seconds=.05,maximum_action_offset=50,
                maximum_observation_age_seconds=None,margin_updates=False),m3_events={},
            m3_service_samples={h:[.3]*20 for h in ('hot','short','long')},rtc_initial_control_period_seconds=.05)
        configure_trigger_signals(cfg,strategy)
        assert cfg['m3_action_events_enabled'] and not cfg['m3_dvac_enabled']
        assert cfg['m3_merge_slowdown_steps']==gap
        rt=DeadlineRuntime(cfg)
        rt.committed(dict(prediction_id=0,observation_step=0,observation_monotonic=0.,
            actions=[[1.,0.,0.,0.,0.,0.,-1.]]*50,dvac={'prefix_actions':2}),
            dict(commit_step=0,commit_monotonic=.1))
        assert rt.chunks[0]['dvac_step'] is None
    with patch('sys.argv',['m3','--mode','trigger-comparison','--trigger-suite','libero_10','--trigger-task-id','4',
        '--strategies',*strategies,'--device-dvfs','--no-age-limit','--dry-run']),patch('subprocess.run') as launch:
        assert main()==0
    plan=json.loads(capsys.readouterr().out)
    assert plan['episodes']==2 and plan['model_loads']==1 and plan['exact_bootstrap_pair']
    assert plan['denoising_triggers']==[False,False] and plan['merge_gap_steps']==[None,8]
    with pytest.raises(ValueError):comparison_variants(dict(m3_trigger_comparison=True,m3_trigger_variants=strategies[1:]))
    launch.assert_not_called()


def test_nearby_event_merge_is_online_two_episode_resident_pair(capsys):
    from scripts.run_m3 import main
    from perceptbudget.closed_loop import comparison_variants
    strategies=['events_and_variance','events_and_variance_merge']
    with patch('sys.argv',['m3','--mode','trigger-comparison','--trigger-suite','libero_10','--trigger-task-id','4',
        '--strategies',*strategies,'--device-dvfs','--no-age-limit','--dry-run']),patch('subprocess.run') as launch:
        assert main()==0
    plan=json.loads(capsys.readouterr().out)
    assert plan['episodes']==2 and plan['model_loads']==1 and plan['exact_bootstrap_pair']
    assert not plan['exact_preintervention_prefix'] and plan['merge_gap_steps']==[None,8]
    with pytest.raises(ValueError):comparison_variants(dict(m3_trigger_comparison=True,m3_trigger_variants=strategies[1:]))
    launch.assert_not_called()


def test_slowdown_probe_is_a_single_resident_long_task_pair(capsys):
    from scripts.run_m3 import main
    strategies=['events_and_variance','events_and_variance_slowdown_probe']
    with patch('sys.argv',['m3','--mode','trigger-comparison','--trigger-suite','libero_10','--trigger-task-id','4',
        '--strategies',*strategies,'--device-dvfs','--no-age-limit','--dry-run']),patch('subprocess.run') as launch:
        assert main()==0
    plan=json.loads(capsys.readouterr().out)
    assert plan['episodes']==2 and plan['model_loads']==1 and plan['exact_preintervention_prefix']
    launch.assert_not_called()


def test_no_turn_pair_runs_long_task_with_one_model(capsys):
    from scripts.run_m3 import main
    strategies=['events_and_variance','events_and_variance_no_turn']
    with patch('sys.argv',['m3','--mode','trigger-comparison','--trigger-suite','libero_10','--trigger-task-id','2',
        '--strategies',*strategies,'--device-dvfs','--no-age-limit','--dry-run']),patch('subprocess.run') as launch:
        assert main()==0
    plan=json.loads(capsys.readouterr().out)
    assert plan['episodes']==2 and plan['model_loads']==1 and plan['exact_bootstrap_pair']
    assert plan['tasks']==[['libero_10',2]] and plan['signal_policies']==['earliest']
    launch.assert_not_called()

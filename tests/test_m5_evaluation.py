"""Protect trial identity and lossless storage in the 50-state evaluation."""
import gzip
import json
from pathlib import Path

import pytest

from perceptbudget.m5_evaluation import block_complete, block_schedule, compress_trace, remove_frame_spools, trial_key, trial_plan


def test_each_task_is_m4_then_q10_before_next_task():
    plan=dict(suites=['libero_spatial','libero_object'],task_ids=[0,1],methods=['m4_final','q10'])
    assert block_schedule(plan)[:4]==[
        ('libero_spatial',0,'m4_final'),('libero_spatial',0,'q10'),
        ('libero_spatial',1,'m4_final'),('libero_spatial',1,'q10')]


@pytest.mark.parametrize('method,q',[('q10',10),('q15',15),('q20',20),('q25',25),('q30',30),('q40',40)])
def test_fixed_baseline_worker_forwards_actual_q_without_fast_or_cnn(tmp_path,monkeypatch,method,q):
    import sys
    from scripts import run_m4
    from perceptbudget.m5_evaluation import worker
    release=tmp_path/'release';release.mkdir()
    (release/'base_config.json').write_text(json.dumps(dict(output_root=str(tmp_path),screen={})))
    (tmp_path/'plan.json').write_text(json.dumps(dict(seed=8,initial_state_indices=list(range(50)),
        rtc_infeasible_policy='end_episode',retain_trial_artifacts=False,
        release_profile=dict(release_directory=str(release)))))
    captured=[]
    def inspect():
        captured.extend(sys.argv)
        config=run_m4.load_config()
        assert config['evaluation_seed']==8 and config['output_root']==str(tmp_path/method)
        assert config['rtc_infeasible_policy']=='end_episode'
        assert config['m5_retain_trial_artifacts'] is False
        return 0
    monkeypatch.setattr(run_m4,'main',inspect)
    assert worker(tmp_path,method,tmp_path/'worker',task_index=34)==0
    assert captured[captured.index('--fixed-q')+1]==str(q)
    assert captured[captured.index('--task-indices')+1]=='34'
    assert '--ordinary-fast' not in captured and '--visual-monitor' not in captured


def test_completed_failure_is_retained_but_missing_state_is_not_skipped():
    rows=[dict(suite='libero_spatial',task_id=0,initial_state_index=0,outcome='timeout')]
    assert block_complete(rows,'libero_spatial',0,[0])
    assert not block_complete(rows,'libero_spatial',0,[0,1])
    rows.append(dict(suite='libero_spatial',task_id=0,initial_state_index=1,outcome='rtc_infeasible'))
    assert block_complete(rows,'libero_spatial',0,[0,1])


@pytest.mark.parametrize('suite,offset',[('libero_spatial',0),('libero_goal',20)])
@pytest.mark.parametrize('baseline',['q10','q20'])
def test_baseline_only_resume_restarts_before_m4_and_retains_completed_trials(tmp_path,monkeypatch,suite,offset,baseline):
    from types import SimpleNamespace
    from scripts import eval_q as base
    from perceptbudget import m5_evaluation as evaluation,shared_visual_context
    plan=dict(seed=8,suites=[suite],task_ids=[0,1],methods=['m4_final',baseline],
        initial_state_indices=[0],retain_trial_artifacts=False,
        release_profile=dict(environment_model_cache_source='unused'))
    (tmp_path/'plan.json').write_text(json.dumps(plan))
    method=tmp_path/'m4_final';method.mkdir()
    (method/'progress.json').write_text(json.dumps(dict(rows=[dict(
        suite=suite,task_id=0,initial_state_index=0,outcome='timeout')])))
    loads=[];calls=[]
    def load(*unused):
        model=SimpleNamespace(_pipe=SimpleNamespace(_pb_context_only=False))
        loads.append(model)
        return model
    monkeypatch.setattr(base,'_load_and_check_model',load)
    monkeypatch.setattr(shared_visual_context,'wrist_frontend',lambda *a,**kw:object())
    monkeypatch.setattr(evaluation,'prepare_environment_cache',lambda *a,**kw:None)
    def worker(session,method,directory,previous,task_index):
        model=base._load_and_check_model({},None)
        calls.append((method,task_index))
        if method=='m4_final':shared_visual_context.wrist_frontend(model._pipe,None)
        model._pipe._pb_context_only=True
        path=session/method/'progress.json'
        rows=json.loads(path.read_text())['rows'] if path.exists() else []
        rows.append(dict(suite=suite,task_id=task_index-offset,initial_state_index=0,outcome='success'))
        path.write_text(json.dumps(dict(rows=rows)))
        return 0
    monkeypatch.setattr(evaluation,'worker',worker)
    assert evaluation.paired_worker(tmp_path)==evaluation.MIXED_FRONTEND_RESTART
    assert calls==[(baseline,offset)] and len(loads)==1
    assert json.loads((method/'progress.json').read_text())['rows'][0]['outcome']=='timeout'
    assert evaluation.paired_worker(tmp_path)==0
    assert calls==[(baseline,offset),('m4_final',offset+1),(baseline,offset+1)] and len(loads)==2


def test_official_task_and_initial_state_coverage():
    protocol=json.loads((Path(__file__).resolve().parents[1]/'m5_eval.json').read_text())
    tasks=[(suite,task) for suite in protocol['suites'] for task in range(10)]
    trials=trial_plan(tasks,list(range(50)))
    assert len(trials)==len(set(trials))==2000
    assert trials[:50]==[('libero_spatial',0,i) for i in range(50)]
    assert trials[-1]==('libero_10',9,49)


def test_resume_does_not_skip_other_states_of_completed_task():
    row=dict(suite='libero_object',task_id=2,view='full',initial_state_index=0)
    completed={trial_key(row)}
    pending=[t for t in trial_plan([('libero_object',2)],[0,1,2])
             if (*t,'full') not in completed]
    assert pending==[('libero_object',2,1),('libero_object',2,2)]


@pytest.mark.parametrize('states',[[0,0],[-1],[50],[]])
def test_bad_initial_state_plan_rejected(states):
    with pytest.raises(ValueError):
        trial_plan([('libero_spatial',0)],states)


def test_trace_is_preserved_losslessly(tmp_path):
    path=tmp_path/'trace.jsonl'
    raw=b'{"step":1,"outcome":"timeout"}\n'*100
    path.write_bytes(raw)
    compress_trace(path)
    assert not path.exists()
    with gzip.open(tmp_path/'trace.jsonl.gz','rb') as stream:
        assert stream.read()==raw


def test_frame_scratch_is_removed_only_after_a_nonempty_archive_exists(tmp_path):
    rtc=tmp_path/'rtc';rtc.mkdir()
    spool=rtc/'q5_frames_spool.npy';spool.write_bytes(b'scratch')
    assert remove_frame_spools(tmp_path)==0 and spool.exists()
    archive=rtc/'q5_frames.npz';archive.write_bytes(b'')
    assert remove_frame_spools(tmp_path)==0 and spool.exists()
    archive.write_bytes(b'saved frames')
    assert remove_frame_spools(tmp_path)==7 and not spool.exists()
    assert archive.read_bytes()==b'saved frames'


@pytest.mark.parametrize('frequency_ok',[True,False])
@pytest.mark.parametrize('retain_details',[True,False])
def test_power_gap_preserves_outcome_but_does_not_hide_bad_frequency(tmp_path,frequency_ok,retain_details):
    from perceptbudget.m5_evaluation import discard_trial_details, finish_trial
    rtc=tmp_path/'rtc';rtc.mkdir()
    (tmp_path/'run.json').write_text(json.dumps(dict(config_snapshot=dict(candidate_q=[10]))))
    readings=[dict(timestamp_monotonic=t,power_mw=10000,error=None)
              for t in (0,.1,.5,.6,1)]
    power=dict(raw_readings=readings,coverage_fraction=.2,
               missing_count=0,total_energy_mj=None)
    episode=dict(power=power,including_drain_power=power,
        including_drain_start_monotonic=0,including_drain_stop_monotonic=1,commits=[])
    (tmp_path/'summary.json').write_text(json.dumps(dict(episode=episode)))
    request=dict(prediction_id='one',observation_monotonic=0,ready_monotonic=1)
    (rtc/'q10_requests.json').write_text(json.dumps([request]))
    sample=dict(status='SAMPLE',monotonic=.5,
        actual={'class/devfreq/17000000.gpu/cur_freq':1173000000 if frequency_ok else 816000000})
    (rtc/'runtime_clocks.jsonl').write_text(json.dumps(sample)+'\nRESTORED\n')
    row=dict(suite='libero_spatial',task_id=0,outcome='success',steps=246,audit_passed=True)
    config=dict(evaluation_init_state_index=21,evaluation_seed=8,m5_method='q10',
                m5_retain_trial_artifacts=retain_details)
    if not frequency_ok:
        with pytest.raises(RuntimeError,match='frequency/restoration'):
            finish_trial(tmp_path,row,config,[request])
        assert not (tmp_path/'m5_trial.json').exists()
        return
    finish_trial(tmp_path,row,config,[request])
    saved=json.loads((tmp_path/'m5_trial.json').read_text())
    assert saved['outcome']=='success' and saved['initial_state_index']==21
    assert saved['total_energy_j'] is None
    assert (tmp_path/'service_continue_ledger.json').exists() == retain_details
    if retain_details:
        assert saved['energy_status']=='incomplete'
        assert saved['m5_clock_audit']['frequency_passed']
        assert not saved['m5_clock_audit']['passed']
    else:
        assert saved['mean_power_w'] is None
        assert rtc.exists()
        discard_trial_details(tmp_path)
        discard_trial_details(tmp_path)
        assert not rtc.exists()
        assert not (tmp_path/'summary.json').exists()
        assert json.loads((tmp_path/'m5_trial.json').read_text()) == saved


def test_summary_uses_task_power_interval_and_recovers_before_cleaning(tmp_path,monkeypatch):
    from perceptbudget import m4_acceptance
    from perceptbudget.m5_evaluation import (
        LEGACY_SUMMARY_FIELDS, discard_trial_details, finish_trial, reconcile_summary_trials,
    )
    from scripts.probe_delay_buffer import supply_interruptions

    method_root=tmp_path/'q20'
    run=method_root/'M4'/'trial-1'
    rtc=run/'rtc'
    rtc.mkdir(parents=True)
    (rtc/'trace.jsonl').write_text('temporary trace\n')
    rows = [
        dict(step=0, source=None, tick_monotonic=0., action_start_monotonic=0., critical_wait_seconds=0.),
        dict(step=1, source=None, tick_monotonic=.05, action_start_monotonic=.05, critical_wait_seconds=0.),
        dict(step=2, source=0, tick_monotonic=.1, action_start_monotonic=.35, critical_wait_seconds=.25),
        dict(step=3, source=1, tick_monotonic=.4, action_start_monotonic=.9,
             critical_wait_seconds=.5, visual_monitor_wait_seconds=.5),
    ]
    interruptions = dict(buffer=[dict(step=0, steps=2, seconds=.1)],
                         critical=[dict(step=2, seconds=.25)], visual=[dict(step=3, seconds=.5)])
    assert supply_interruptions(rows, .95) == interruptions
    episode=dict(real_seconds=8, power=dict(total_energy_mj=84000), steps=4,
                 underflow_steps=[0,1], supply_interruptions=interruptions)
    (run/'summary.json').write_text(json.dumps(dict(episode=episode)))
    monkeypatch.setattr(m4_acceptance,'clock_audit',lambda _:dict(
        compute_windows=[dict(matches=True)],restored=True))
    row=dict(suite='libero_goal',task_id=3,outcome='timeout',audit_passed=True,
             wall_seconds=10,underflow_steps=31)
    config=dict(evaluation_init_state_index=21,evaluation_seed=8,m5_method='q20',
                m5_retain_trial_artifacts=False)
    with pytest.raises(ValueError,match='committed'):
        discard_trial_details(run)

    finish_trial(run,row,config,[])
    expected=dict(method='q20',evaluation_seed=8,suite='libero_goal',task_id=3,
                  initial_state_index=21,outcome='timeout',total_energy_j=84,mean_power_w=10.5,
                  steps=4,underflow_steps=2,supply_interruptions=interruptions)
    assert row==expected and rtc.exists()
    assert not (method_root/'progress.json').exists()
    legacy = {key:value for key,value in expected.items() if key in LEGACY_SUMMARY_FIELDS}
    legacy['initial_state_index'] = 22
    old_run=method_root/'M4'/'trial-2'
    old_run.mkdir()
    (old_run/'m5_trial.json').write_text(json.dumps(legacy))
    plan=dict(suites=['libero_goal'],task_ids=[3],initial_state_indices=[21,22],seed=8)
    reconcile_summary_trials(method_root,plan,'q20')
    assert list(run.iterdir())==[run/'m5_trial.json']
    restored=json.loads((method_root/'progress.json').read_text())
    assert restored['completed']==2 and restored['successes']==0 and restored['rows']==[expected,legacy]
    reconcile_summary_trials(method_root,plan,'q20')
    assert json.loads((method_root/'progress.json').read_text())==restored


def test_progress_does_not_count_missing_energy_as_zero(tmp_path,monkeypatch):
    from scripts import run_m5
    (tmp_path/'plan.json').write_text(json.dumps(dict(seed=8,methods=['q10'],
        suites=['libero_10'],episodes_per_method=50,total=50)))
    method=tmp_path/'q10';method.mkdir()
    rows=[dict(suite='libero_10',outcome='success',total_energy_j=10,underflow_steps=0,
               supply_interruptions=dict(buffer=[],critical=[dict(step=3,seconds=.1)],visual=[])),
          dict(suite='libero_10',outcome='timeout',total_energy_j=30),
          dict(suite='libero_10',outcome='success',total_energy_j=None)]
    (method/'progress.json').write_text(json.dumps(dict(status='running',
        completed=3,successes=2,rows=rows)))
    monkeypatch.setattr(run_m5,'LIVE_TEXT',tmp_path/'live.txt')
    run_m5.Campaign(tmp_path).progress()
    group=json.loads((tmp_path/'progress.json').read_text())['methods']['q10']
    assert group['success_rate']==2/3 and group['missing_energy_episodes']==1
    assert group['energy_complete_episodes']==2 and group['energy_complete_successes']==1
    assert group['energy_per_success_j']==40
    assert group['underflow_steps'] is None and group['missing_supply_episodes']==2
    assert group['supply_interruptions']['critical']==dict(events=1,seconds=.1)
    assert '1回合能耗缺测' in (tmp_path/'live.txt').read_text()
    assert '2 回合完整断供记录缺测' in (tmp_path/'live.txt').read_text()
    progress_path=tmp_path/'progress.json'
    progress=json.loads(progress_path.read_text())
    progress['methods']['q10']['energy_per_success_j']=None
    progress_path.write_text(json.dumps(progress))
    text=(tmp_path/'progress.md').read_text().replace('|40.00|40.00|','|40.00|--|')
    (tmp_path/'progress.md').write_text(text)
    assert run_m5.refresh_energy_display(tmp_path)=='running'
    updated=json.loads(progress_path.read_text())
    assert updated['methods']['q10']['energy_per_success_j']==40
    assert updated['completed']==3 and updated['methods']['q10']['successes']==2
    live=(tmp_path/'live.txt').read_text()
    assert '|40.00|40.00|' in live and '其中1个成功' in live
    run_m5.refresh_energy_display(tmp_path)
    assert (tmp_path/'live.txt').read_text()==live
    assert json.loads((method/'progress.json').read_text())['rows']==rows


@pytest.mark.parametrize('methods',[['m4_final'],['m4_final','q10'],['q20']])
def test_campaign_progress_handles_single_method_screens_and_paired_runs(tmp_path,monkeypatch,methods):
    from scripts import run_m5
    plan=dict(title='Spatial task5 screen',seed=8,methods=methods,suites=['libero_spatial'],
        episodes_per_method=50,total=50*len(methods))
    (tmp_path/'plan.json').write_text(json.dumps(plan))
    live=tmp_path/'live.txt';monkeypatch.setattr(run_m5,'LIVE_TEXT',live)
    run_m5.Campaign(tmp_path).progress()
    progress=json.loads((tmp_path/'progress.json').read_text())
    assert progress['completed']==0 and set(progress['methods'])==set(methods)
    text=live.read_text()
    assert text.startswith('# Spatial task5 screen')
    assert all('|'+method+'|0/50|' in text for method in methods)
    assert '|libero_spatial|0／0'+('|0／0' if len(methods)==2 else '')+'|' in text

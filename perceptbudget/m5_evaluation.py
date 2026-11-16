"""Official LIBERO initial-state traversal around the frozen M4 evaluator."""
import gzip
import json
import os
from pathlib import Path
import shutil

MIXED_FRONTEND_RESTART = 75


def trial_plan(tasks, initial_states):
    if (not initial_states or len(set(initial_states)) != len(initial_states)
            or any(type(i) is not int or not 0 <= i < 50 for i in initial_states)):
        raise ValueError('Use distinct official initial-state indices in 0..49')
    return [(suite, task, initial) for suite, task in tasks for initial in initial_states]


def trial_key(row):
    return row['suite'], row['task_id'], row['initial_state_index'], row['view']


def compress_trace(path):
    path = Path(path)
    if not path.is_file():
        return
    target = path.with_name(path.name + '.gz')
    temporary = target.with_name(target.name + '.tmp')
    with path.open('rb') as source, gzip.open(temporary, 'wb', compresslevel=1) as dest:
        shutil.copyfileobj(source, dest, length=1024 * 1024)
    os.replace(temporary, target)
    path.unlink()


def remove_frame_spools(run):
    """Retain saved frame archives; discard only their redundant mmap scratch."""
    removed=0
    for spool in (Path(run)/'rtc').glob('q*_frames_spool.npy'):
        archive=spool.with_name(spool.name.replace('_frames_spool.npy','_frames.npz'))
        if archive.is_file() and archive.stat().st_size:
            removed+=spool.stat().st_size
            spool.unlink()
    return removed


def finish_trial(run, row, config, requests):
    """Complete the existing audits before compressing this new trial's logs."""
    from perceptbudget.experiment import _write_json_atomically
    from perceptbudget.m4_acceptance import clock_audit
    from perceptbudget.service_ledger import write_run_ledger
    run = Path(run)
    clock = clock_audit(run)
    clock['frequency_passed'] = (bool(clock['compute_windows'])
        and all(check['matches'] for check in clock['compute_windows'])
        and clock['restored'])
    _write_json_atomically(run / 'm4_clock_audit.json', clock)
    if not clock['frequency_passed']:
        raise RuntimeError('M5 episode frequency/restoration audit failed')
    write_run_ledger(run)
    episode = json.loads((run / 'summary.json').read_text())['episode']
    def energy(report):
        value = report.get('total_energy_mj')
        return None if value is None else value / 1000
    tail = episode.get('terminal_low')
    task_and_drain = tail['task_plus_inference_power'] if tail else episode['including_drain_power']
    row.update(initial_state_index=config['evaluation_init_state_index'],
               evaluation_seed=config['evaluation_seed'],
               m5_clock_audit=clock, m5_service_ledger=str(run / 'service_continue_ledger.json'),
               task_plus_inference_energy_j=energy(task_and_drain),
               measurement_tail_energy_j=energy(tail['power']) if tail else None,
               common_endpoint_energy_j=energy(episode['including_drain_power']) if tail else None,
               requests=len(requests),
               refresh_intervals=episode.get('actual_refresh_intervals_steps', []))
    row['total_energy_j'] = energy(episode['power'])
    row['energy_scope'] = 'module_input_task_start_to_terminal'
    row['energy_status'] = 'complete' if row['total_energy_j'] is not None else 'incomplete'
    row['power_coverage_fraction'] = episode['power']['coverage_fraction']
    if not clock['passed']:
        print('M5_POWER_INCOMPLETE='+json.dumps(dict(run=str(run),
            coverage_fraction=row['power_coverage_fraction'],
            outcome_preserved=True,energy_estimated=False)),flush=True)
    _write_json_atomically(run / 'm5_trial.json', row)
    for path in (run / 'rtc').glob('*.jsonl'):
        compress_trace(path)
    for path in (run / 'rtc').glob('q*_requests.json'):
        compress_trace(path)
    remove_frame_spools(run)


def prepare_environment_cache(source, destination, tasks=None):
    """Reuse existing simulator geometry only; every episode resets its state."""
    source, destination = Path(source), Path(destination)
    report = json.loads((source / 'environment_cache.json').read_text())
    destination.mkdir(parents=True, exist_ok=True)
    if tasks is not None:
        selected=set(map(tuple,tasks))
        report['cases']=[r for r in report['cases'] if (r['suite'],r['task_id']) in selected]
    (destination/'environment_cache.json').write_text(json.dumps(report,indent=2)+'\n')
    def link_or_copy(src, dst):
        try:
            os.link(src, dst)
        except OSError:
            shutil.copy2(src, dst)
    shutil.copytree(source / 'environment_models', destination / 'environment_models',
                    copy_function=link_or_copy)
    return len(report['cases'])


def worker(session, method, directory, resume_record=None, task_index=None):
    """Use the same M4 setup with an explicit 50-state evaluation loop."""
    from unittest.mock import patch
    import sys
    import scripts.run_m4 as runner
    from scripts import eval_q as base
    from perceptbudget import experiment, m4_acceptance, three_frequency
    root = Path(__file__).resolve().parents[1]
    session, directory = Path(session), Path(directory)
    plan = json.loads((session / 'plan.json').read_text())
    release = plan['release_profile']
    release_dir = Path(release['release_directory'])
    frozen = json.loads((release_dir / 'base_config.json').read_text())
    original_manifest, original_seed = m4_acceptance.manifest, base._seed_process
    original_transition_costs = three_frequency.transition_costs
    original_write = experiment._write_json_atomically
    method_root = session / method
    last_count = -1
    last_progress = None

    def load(*args, **kwargs):
        cfg = json.loads(json.dumps(frozen))
        cfg.update(output_root=str(method_root), mapped_prompt_embedding=True,
                   evaluation_seed=plan['seed'], evaluation_init_state_index=0,
                   m3_critical_forecast='remaining_v1', m3_phase_event_source='remaining_v2',
                   m3_max_refresh_interval=None, m3_first_refresh_step=None,
                   m5_initial_state_indices=plan['initial_state_indices'],
                   m5_resume_record=str(resume_record) if resume_record else None,
                   m5_method=method, m5_session=str(session))
        cfg['screen'].update(seed=plan['seed'], init_state_index=0)
        if method != 'm4_final' and plan.get('rtc_infeasible_policy') == 'end_episode':
            cfg['rtc_infeasible_policy'] = 'end_episode'
        return cfg

    def manifest(*args, **kwargs):
        result = original_manifest(*args, **kwargs)
        result.update(seed=plan['seed'], init=0)
        return result

    def seed_process(ignored, np, torch):
        return original_seed(plan['seed'], np, torch)

    def write(path, value):
        nonlocal last_count, last_progress
        original_write(path, value)
        if Path(path).name != 'recording.json' or not isinstance(value, dict):
            return
        rows = value.get('episodes', [])
        count = len(rows)
        trial=value.get('current_trial') or {}
        marker=(count,value['status'],trial.get('suite'),trial.get('task_id'),
                trial.get('initial_state_index'))
        if marker == last_progress:
            return
        last_progress=marker
        compact = [{k:r.get(k) for k in ('suite','task_id','initial_state_index','view',
                   'outcome','steps','wall_seconds','run','total_energy_j','energy_scope',
                   'task_plus_inference_energy_j',
                   'energy_status','power_coverage_fraction',
                   'underflow_steps','requests','refresh_intervals')} for r in rows]
        progress = dict(status=value['status'], method=method, seed=plan['seed'],
                        completed=count, total=plan['episodes_per_method'],
                        successes=sum(r['outcome']=='success' for r in rows),
                        active_run=value.get('active_run'),
                        current_trial=value.get('current_trial'),
                        model_loads=value.get('previous_model_loads',0)+value.get('model_loads',0),
                        error=value.get('error'), rows=compact)
        original_write(method_root / 'progress.json', progress)
        original_write(method_root / 'parent_run.json', dict(run=str(directory)))
        if count != last_count:
            last_count = count
            print('M5_LIVE='+json.dumps({k:v for k,v in progress.items() if k!='rows'},
                                      ensure_ascii=False), flush=True)

    if method == 'm4_final':
        argv = [item.format(project=str(root), release=str(release_dir))
                for item in release['arguments']]
        saved_signals=session/'action_signals.json'
        if saved_signals.exists():
            argv[argv.index('--action-signals')+1]=str(saved_signals)
    else:
        fixed_q={'q10':10,'q15':15,'q20':20,'q25':25,'q30':30,'q40':40}[method]
        argv = ['--acceptance-group','q30','--fixed-q',str(fixed_q),'--all-tasks',
                '--reuse-prefix-graphs','--request-only-images']
    if task_index is not None:
        argv += ['--task-indices',str(task_index)]
    argv += ['--worker', '--run-dir', str(directory)]
    os.environ.update(MUJOCO_GL='egl',MUJOCO_EGL_DEVICE_ID='0',PYOPENGL_PLATFORM='egl',
                      CUBLAS_WORKSPACE_CONFIG=':4096:8')
    with patch.object(runner, 'load_config', load), \
         patch.object(three_frequency,'transition_costs',
                      lambda output:original_transition_costs(frozen['output_root'])), \
         patch.object(m4_acceptance, 'manifest', manifest), \
         patch.object(base, 'SEED', plan['seed']), \
         patch.object(base, 'INIT_STATE_INDEX', 0), \
         patch.object(base, '_seed_process', seed_process), \
         patch.object(experiment, '_write_json_atomically', write), \
         patch.object(sys, 'argv', [str(root/'scripts/run_m4.py'), *argv]):
        return runner.main()


def block_schedule(plan):
    return [(suite,task,method) for suite in plan['suites']
            for task in plan['task_ids'] for method in plan['methods']]


def block_complete(rows,suite,task,initial_states):
    actual={r['initial_state_index'] for r in rows
            if r['suite']==suite and r['task_id']==task}
    return set(initial_states)<=actual


def paired_worker(session):
    """Keep one Full model and reduced-view frontend through task-paired blocks."""
    os.environ.update(MUJOCO_GL='egl',MUJOCO_EGL_DEVICE_ID='0',PYOPENGL_PLATFORM='egl',
                      CUBLAS_WORKSPACE_CONFIG=':4096:8')
    from unittest.mock import patch
    from scripts import eval_q as base
    from perceptbudget import shared_visual_context
    session=Path(session)
    plan=json.loads((session/'plan.json').read_text())
    original_load=base._load_and_check_model
    original_frontend=shared_visual_context.wrist_frontend
    models={}
    frontends={}
    def load(config,torch):
        config['m5_model_reused']='full' in models
        if 'full' not in models:
            models['full']=original_load(config,torch)
        return models['full']
    def frontend(pipe,torch,**kwargs):
        key=json.dumps(kwargs,sort_keys=True)
        if key not in frontends:
            frontends[key]=original_frontend(pipe,torch,**kwargs)
        return frontends[key]
    with patch.object(base,'_load_and_check_model',load), \
         patch.object(shared_visual_context,'wrist_frontend',frontend):
        for index,(suite,task,method) in enumerate(block_schedule(plan)):
            method_root=session/method
            method_root.mkdir(exist_ok=True)
            progress=method_root/'progress.json'
            rows=json.loads(progress.read_text()).get('rows',[]) if progress.exists() else []
            if block_complete(rows,suite,task,plan['initial_state_indices']):
                continue
            if (method=='m4_final' and 'full' in models and not frontends
                    and getattr(models['full']._pipe,'_pb_context_only',False)):
                # A RAM restart may begin on q10, which releases native
                # decoder weights before a Fast frontend exists. Its block
                # is complete; restart here to prepare both shared frontends.
                print('M5_RESIDENT_RESTART='+json.dumps(dict(
                    reason='q10_only_model_needs_full_fast_frontends',
                    next_suite=suite,next_task_id=task,preserve_completed=True)),flush=True)
                return MIXED_FRONTEND_RESTART
            state=dict(active_method=method,suite=suite,task_id=task,
                       block_index=index,total_blocks=len(block_schedule(plan)),
                       full_model_loads=int('full' in models))
            (session/'worker_state.json').write_text(json.dumps(state)+'\n')
            parent=method_root/'parent_run.json'
            previous=(Path(json.loads(parent.read_text())['run'])/'recording.json'
                      if parent.exists() else None)
            attempts=list((method_root/'M4').glob('block-*'))
            directory=method_root/'M4'/f'block-{index:03d}-attempt-{len(attempts)+1:03d}'
            directory.mkdir(parents=True)
            prepare_environment_cache(plan['release_profile']['environment_model_cache_source'],
                                      directory,[(suite,task)])
            (directory/'run.json').write_text(json.dumps(dict(status='running',phase='M5',
                seed=plan['seed'],method=method,suite=suite,task_id=task))+'\n')
            task_index=('libero_spatial','libero_object','libero_goal','libero_10').index(suite)*10+task
            code=worker(session,method,directory,previous,task_index)
            if code:
                return code
            print('M5_BLOCK_DONE='+json.dumps(dict(method=method,suite=suite,task_id=task,
                completed=len(json.loads(progress.read_text())['rows']),
                full_model_loads=1),ensure_ascii=False),flush=True)
    return 0

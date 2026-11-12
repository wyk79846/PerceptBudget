"""M4 frozen evaluation initialization, environment reuse and live progress."""
from contextlib import contextmanager
import hashlib
import json
import os
import shutil
from pathlib import Path
import sys
import time
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
SEED, INIT = 67, 1
TOTAL = 40


def main():
    os.environ.update(MUJOCO_GL='egl',MUJOCO_EGL_DEVICE_ID='0',PYOPENGL_PLATFORM='egl',
        CUBLAS_WORKSPACE_CONFIG=':4096:8')
    plan = json.loads((HERE/'plan.json').read_text())
    import scripts.run_m4 as runner
    from scripts import eval_q as base
    from perceptbudget import m4_acceptance as acceptance, closed_loop, experiment
    original_load = runner.load_config
    original_manifest = acceptance.manifest
    original_seed = base._seed_process
    original_tasks = base._load_tasks
    original_write = experiment._write_json_atomically
    started = time.monotonic()
    last_count = -1
    proof_path = HERE/'task_initialization.json'
    proofs = json.loads(proof_path.read_text()) if proof_path.exists() else {}

    def load(*args, **kwargs):
        cfg = (json.loads(Path(plan['frozen_base_config']).read_text())
               if plan.get('frozen_base_config') else original_load(*args, **kwargs))
        cfg['mapped_prompt_embedding']=True
        cfg['screen'].update(seed=SEED, init_state_index=INIT)
        cfg.update(m3_critical_forecast='remaining_v1', m3_phase_event_source='remaining_v2', m3_max_refresh_interval=None,
            m3_first_refresh_step=None, evaluation_seed=SEED, evaluation_init_state_index=INIT,
            diagnostic_full_approach=dict(plan=str(HERE/'plan.json'),
                seed=SEED, init=INIT, scope=plan['evaluation_scope']))
        return cfg

    def manifest(*args, **kwargs):
        fixed = original_manifest(*args, **kwargs)
        fixed.update(seed=SEED, init=INIT)
        fixed.pop('fingerprint', None)
        fixed['fingerprint'] = hashlib.sha256(json.dumps(fixed, sort_keys=True).encode()).hexdigest()
        return fixed

    def seed_process(seed, np, torch):
        if seed not in (7, SEED):
            raise ValueError('Unexpected seed source in frozen trial')
        return original_seed(SEED, np, torch)

    def tasks(*args, **kwargs):
        selected=original_tasks(*args, **kwargs)
        for task in selected:
            key=task['suite']+':'+str(task['suite_task_id'])
            proofs[key]=dict(seed=SEED,init_state_index=INIT,task_name=task['task_name'])
        original_write(proof_path,proofs)
        return selected

    def write(path, value):
        nonlocal last_count
        original_write(path, value)
        if Path(path).name != 'recording.json' or not isinstance(value, dict):
            return
        original_write(HERE/'parent_run.json',dict(run=str(Path(path).parent)))
        rows = value.get('episodes', [])
        count = len(rows)
        success = sum(r['outcome'] == 'success' for r in rows)
        stats = dict(status=value.get('status'), seed=SEED, init_state_index=INIT,
            completed=count, total=TOTAL, successes=success, failures=count-success,
            success_rate=success/count if count else None,
            model_loads=value.get('previous_model_loads',0)+value.get('model_loads',0),
            active_run=value.get('active_run'), elapsed_seconds=time.monotonic()-started,
            per_suite={suite:dict(completed=sum(r['suite']==suite for r in rows),
                successes=sum(r['suite']==suite and r['outcome']=='success' for r in rows))
                for suite in acceptance.SUITES},
            rows=[{k:r.get(k) for k in ('suite','task_id','outcome','steps','wall_seconds','run','view')} for r in rows])
        original_write(HERE/'progress.json', stats)
        if count != last_count:
            rate=f'{100*success/count:.1f}%' if count else '--'
            last=rows[-1] if rows else None
            message='LIVE_SUCCESS_RATE='+json.dumps(dict(completed=count,total=TOTAL,successes=success,
                failures=count-success,success_rate=rate,last=last),ensure_ascii=False)
            print(message,flush=True)
            with (HERE/'live.log').open('a') as stream:stream.write(message+'\n')
            last_count=count
            lines=[f'# M4终版：seed{SEED}，{TOTAL}任务','',f'seed={SEED}，init={INIT}；仅action_event刷新用高频，保留原准备时刻；普通buffer中频优先，Full32/Fast8、变化16+DivPrune48、晚启动、腕256和原位置保持；每任务测一次。',
                '',f'已完成 **{count}/{TOTAL}**；成功 **{success}**；失败 **{count-success}**；累计成功率 **{rate}**。','',
                '|集合|任务|结果|步数|任务时间s|','|---|---:|---|---:|---:|']
            for r in rows:
                lines.append(f"|{r['suite']}|{r['task_id']}|{r['outcome']}|{r['steps']}|{r['wall_seconds']:.3f}|")
            (HERE/'progress.md').write_text('\n'.join(lines)+'\n')

    @contextmanager
    def preflight(directory, task_plan, cfg):
        # A cached MuJoCo model contains geometry/dynamics, not episode data.
        # The standard worker factory still requires the exact version+XML hash.
        # Initial states below are read afresh; prior outcomes are never reused.
        import mujoco
        source=Path(plan['environment_model_cache_source'])
        saved=json.loads((source/'run.json').read_text())['config_snapshot']['m4_acceptance_manifest']
        current=cfg['m4_acceptance_manifest']
        ignored={'seed','init','fingerprint'}
        if {k:v for k,v in saved.items() if k not in ignored}!={k:v for k,v in current.items() if k not in ignored}:
            raise ValueError('Environment reuse permits seed/init changes only')
        report=json.loads((source/'environment_cache.json').read_text())
        expected={tuple(t) for t in task_plan}
        if (report.get('status')!='passed' or not report.get('frozen')
                or report.get('version')!=mujoco.__version__
                or not expected<={(r['suite'],r['task_id']) for r in report['cases']}
                or not all(r['passed'] for r in report['cases'])):
            raise ValueError('Require the passed40-task XML/binary model cache')
        for suite,tid in task_plan:
            tasks([tid],[suite])
        destination=Path(directory)
        files=list((source/'environment_models').glob('*.mjb'))
        if not files or any(p.stat().st_size==0 for p in files):
            raise ValueError('Missing source binary model')
        def link_or_copy(src,dst):
            try:os.link(src,dst)
            except OSError:shutil.copy2(src,dst)
        shutil.copytree(source/'environment_models',destination/'environment_models',copy_function=link_or_copy)
        report['cases']=[r for r in report['cases'] if (r['suite'],r['task_id']) in expected]
        report['trial_initialization']=dict(seed=SEED,init_state_index=INIT,
            selected_initial_states_verified=len(proofs),initial_state_index_selected=INIT,
            source_binary_cache=str(source),source_validation_seed=saved['seed'],
            source_validation_init=saved['init'],parity_rerun_at_current_initialization=False,
            initial_states_reused=False,episode_outcomes_reused=False,
            scope='Reuse geometry/dynamics only; requested seed/init selected for each task')
        original_write(destination/'environment_cache.json',report)
        print('NEW_INITIALIZATION_ENVIRONMENT_PREFLIGHT='+json.dumps(report['trial_initialization']),flush=True)
        with acceptance.precompiled_environments(destination,task_plan,cfg) as verified:
            yield verified

    runner.__file__=str(Path(__file__).resolve())
    with patch.object(runner,'load_config',load),patch.object(acceptance,'manifest',manifest), \
         patch.object(base,'SEED',SEED),patch.object(base,'INIT_STATE_INDEX',INIT), \
         patch.object(base,'_seed_process',seed_process),patch.object(base,'_load_tasks',tasks), \
         patch.object(closed_loop,'compiled_environments',preflight), \
         patch.object(experiment,'_write_json_atomically',write):
        return runner.main()


if __name__=='__main__':
    raise SystemExit(main())

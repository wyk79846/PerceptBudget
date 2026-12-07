"""Launch the accepted M4 profile with an explicit evaluation seed and init."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]


def profile():
    return json.loads((ROOT/'m4_final.json').read_text())


def arguments(saved, indices=None, *, relayrt_trace=False):
    values=dict(project=str(ROOT),release=saved['release_directory'])
    args=[a.format(**values) for a in saved['arguments']]
    if indices:args+=['--task-indices',*map(str,indices)]
    if relayrt_trace:
        args.append('--relayrt-trace')
    return args


def prepare(folder, seed, init, indices=None, *, relayrt_trace=False):
    saved=profile();folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    if (folder/'plan.json').exists():raise FileExistsError('Select a new output directory; use --resume-from for existing results')
    tasks=[saved['tasks'][i] for i in indices] if indices else saved['tasks']
    wrapper=folder/'candidate.py'
    command=[sys.executable,'-u',str(wrapper),*arguments(saved,indices,relayrt_trace=relayrt_trace)]
    monitor=dict(saved['grip_monitor'])
    monitor['checkpoint']=monitor['checkpoint'].format(release=saved['release_directory'])
    plan=dict(release=saved['release'],seed=seed,init_state_index=init,tasks=tasks,
        episodes=len(tasks),command=command,model=saved['model'],visual_monitor=monitor,
        frozen_base_config=saved['base_config'].format(release=saved['release_directory']),
        environment_model_cache_source=saved['environment_model_cache_source'],
        evaluation_scope='Corrected M4: synchronous CNN, legacy gripper/lift and pre-event renewal disabled, real asynchronous VLA/control')
    (folder/'plan.json').write_text(json.dumps(plan,ensure_ascii=False,indent=2)+'\n')
    wrapper.write_text(
        'from pathlib import Path\nimport sys\n'
        f'sys.path.insert(0,{str(ROOT)!r})\n'
        'from perceptbudget import m4_frozen_runner as runner\n'
        'runner.__file__=__file__;runner.HERE=Path(__file__).resolve().parent\n'
        f'runner.SEED={seed};runner.INIT={init};runner.TOTAL={len(tasks)}\n'
        'if __name__=="__main__":raise SystemExit(runner.main())\n')
    return command


def main():
    saved=profile();parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed',type=int,default=saved['seed_default'])
    parser.add_argument('--init',type=int,default=saved['init_default'])
    parser.add_argument('--task-indices',type=int,nargs='+',choices=range(40))
    parser.add_argument('--output',type=Path)
    parser.add_argument('--resume-from',type=Path)
    parser.add_argument('--dry-run',action='store_true')
    parser.add_argument('--relayrt-trace', action='store_true',
        help='Export RelayRT control and request events after each episode')
    args=parser.parse_args()
    if args.dry_run:
        print(json.dumps(dict(release=saved['release'],seed=args.seed,init=args.init,
            arguments=arguments(saved,args.task_indices,relayrt_trace=args.relayrt_trace),
            model_loaded=False),ensure_ascii=False,indent=2))
        return 0
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S.%fZ')
    folder=args.output or ROOT.parent/'任务产出/perceptbudget/M4'/f'{stamp}-m4-final-seed{args.seed}'
    command=prepare(folder,args.seed,args.init,args.task_indices,relayrt_trace=args.relayrt_trace)
    if args.resume_from:command+=['--resume-from',str(args.resume_from.resolve())]
    print('run_dir='+str(folder),flush=True)
    return subprocess.run(command,cwd=ROOT).returncode


if __name__=='__main__':raise SystemExit(main())

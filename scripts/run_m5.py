#!/usr/bin/env python3
"""Evaluate selected methods over all 50 official states per LIBERO task."""
import argparse
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
PYTHON = '/home/wyk/venvs/lutvla/bin/python'
POINTER = Path('/tmp/perceptbudget-m5-current.json')
LIVE_TEXT = Path('/tmp/perceptbudget-m5-progress.txt')
METHODS = ('m4_final', 'q10', 'q15', 'q20', 'q25', 'q30', 'q40')


def read(path):
    return json.loads(Path(path).read_text())


def output_root():
    return Path(read(ROOT/'config.json')['output_root'])


def write(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    temporary.replace(path)


def energy_summary(rows):
    measured = [row for row in rows if row.get('total_energy_j') is not None]
    successes = sum(row['outcome'] == 'success' for row in measured)
    total = sum(row['total_energy_j'] for row in measured)
    return dict(total_energy_j=total, missing_energy_episodes=len(rows)-len(measured),
                energy_complete_episodes=len(measured), energy_complete_successes=successes,
                energy_per_success_j=total/successes if successes else None)


def supply_summary(rows):
    empty_steps = [row['underflow_steps'] for row in rows if row.get('underflow_steps') is not None]
    measured = [row['supply_interruptions'] for row in rows
                if row.get('supply_interruptions') is not None]
    totals = {}
    if measured:
        for reason in ('buffer', 'critical', 'visual'):
            events = [event for episode in measured for event in episode[reason]]
            totals[reason] = dict(events=len(events), seconds=sum(event['seconds'] for event in events))
    underflow_steps = sum(empty_steps) if empty_steps and len(empty_steps) == len(rows) else None
    return dict(underflow_steps=underflow_steps,
                supply_measured_episodes=len(measured),
                missing_supply_episodes=len(rows)-len(measured), supply_interruptions=totals)


ENERGY_NOTE = '每成功任务能量＝能耗完整回合的总能量（含失败）÷其中成功回合数；成功率仍按全部回合计算。'


def missing_energy_note(method, group):
    return (f"{method}：{group['missing_energy_episodes']}回合能耗缺测；"
            f"能量统计使用{group['energy_complete_episodes']}个完整回合"
            f"（其中{group['energy_complete_successes']}个成功）。")


def refresh_energy_display(folder):
    """Update the running controller's report without touching its GPU worker."""
    folder = Path(folder)
    path = folder/'progress.json'
    original = path.read_text()
    result = json.loads(original)
    for method, group in result['methods'].items():
        rows = read(folder/method/'progress.json').get('rows', [])
        if len(rows) != group['completed']:
            return result['status']
        group.update(energy_summary(rows))
    report = folder/'progress.md'
    lines = report.read_text().splitlines()
    for method, group in result['methods'].items():
        for index, line in enumerate(lines):
            if line.startswith('|'+method+'|'):
                cells = line.split('|')
                cells[-3] = f"{group['total_energy_j']:.2f}"
                cells[-2] = (f"{group['energy_per_success_j']:.2f}"
                             if group['energy_per_success_j'] is not None else '--')
                lines[index] = '|'.join(cells)
        lines = [line for line in lines
                 if not (line.startswith(method+'：') and '回合能耗缺测' in line)]
    if ENERGY_NOTE not in lines:
        lines += ['', ENERGY_NOTE]
    lines += [missing_energy_note(method, group) for method, group in result['methods'].items()
              if group['missing_energy_episodes']]
    live = '\n'.join(lines).rstrip()+'\n'
    if path.read_text() != original:
        return result['status']
    for target, content in ((path, json.dumps(result,ensure_ascii=False,indent=2)+'\n'),
                            (report, live), (LIVE_TEXT, live)):
        if target.read_text() != content:
            temporary = target.with_name(target.name+'.energy.tmp')
            temporary.write_text(content)
            temporary.replace(target)
    return result['status']


def prepare(seed, methods=('m4_final', 'q10'), retain_details=False, *, relayrt_trace=False):
    protocol = read(ROOT / 'm5_eval.json')
    development = read(ROOT / 'mechanism1_development.json')
    if seed in development['all_rule_or_model_training_and_calibration_seeds']:
        raise ValueError('Choose a seed outside the recorded development seeds')
    release=read(ROOT/'m4_final.json')
    arguments=release['arguments']
    signals=Path(arguments[arguments.index('--action-signals')+1].format(
        project=str(ROOT), release=release['release_directory']))
    if not signals.is_absolute():
        signals=ROOT/signals
    methods=list(methods)
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    folder = output_root() / 'M5' / f"{stamp}-official50-seed{seed}-{release['release']}"
    folder.mkdir(parents=True)
    (folder/'action_signals.json').write_bytes(signals.read_bytes())
    plan = dict(seed=seed, initial_state_indices=protocol['initial_state_indices'],
        suites=protocol['suites'], task_ids=protocol['task_ids_per_suite'],
        episodes_per_method=protocol['episodes_per_method'], methods=methods,
        total=protocol['episodes_per_method']*len(methods), created_utc=stamp,
        release_profile=release, max_steps=protocol['max_control_steps'],
        energy_scope='module_input_task_start_to_terminal',
        order='For each task, run init0..49 for each method in the listed order',
        model_lifetime='One resident Full model through all task-paired blocks; restart only for RAM/OOM',
        retain_trial_artifacts=retain_details,
        execution_ready=True,
        parameter_updates=False, environment_hard_reset=True)
    if relayrt_trace:
        plan['relayrt_trace'] = True
    write(folder / 'plan.json', plan)
    write(POINTER, dict(run=str(folder), progress=str(folder/'progress.md'),
                       log=str(folder/'run.log'), seed=seed))
    return folder


class Campaign:
    def __init__(self, folder):
        self.folder = Path(folder)
        self.plan = read(self.folder / 'plan.json')
        self.active = None
        self.mark = None
        self.started = time.monotonic()

    def states(self):
        result = {}
        for method in self.plan['methods']:
            path = self.folder / method / 'progress.json'
            result[method] = read(path) if path.exists() else dict(
                status='not_started', completed=0, successes=0,
                total=self.plan['episodes_per_method'], rows=[])
        return result

    def progress(self, status='running', error=None):
        states = self.states()
        worker_state=self.folder/'worker_state.json'
        if worker_state.exists():
            self.active=read(worker_state)['active_method']
        mark = (status, self.active, error,
                tuple((m,s['completed'],s['status'],str(s.get('current_trial')))
                      for m,s in states.items()))
        if mark == self.mark:
            return
        self.mark = mark
        groups = {}
        for method, state in states.items():
            rows = state.get('rows', [])
            successes = state['successes']
            groups[method] = dict(completed=state['completed'], successes=successes,
                failures=state['completed']-successes,
                success_rate=successes/state['completed'] if state['completed'] else None,
                **energy_summary(rows),
                **supply_summary(rows),
                task_seconds=sum(r.get('wall_seconds',0) or 0 for r in rows),
                infeasible_episodes=sum(r['outcome']=='rtc_infeasible' for r in rows),
                model_loads=state.get('model_loads',0),
                per_suite={suite:dict(completed=sum(r['suite']==suite for r in rows),
                    successes=sum(r['suite']==suite and r['outcome']=='success' for r in rows))
                    for suite in self.plan['suites']})
        result = dict(status=status, seed=self.plan['seed'], active_method=self.active,
            completed=sum(s['completed'] for s in states.values()), total=self.plan['total'],
            methods=groups, elapsed_seconds=time.monotonic()-self.started, error=error)
        result['current_trial'] = states.get(self.active,{}).get('current_trial')
        result['estimated_remaining_seconds'] = (
            result['elapsed_seconds']/result['completed']*(result['total']-result['completed'])
            if result['completed']>=100 else None)
        write(self.folder/'progress.json',result)
        lines = ['# '+self.plan.get('title','M5官方初态完整评测'), '',
            f"seed={self.plan['seed']}；每任务官方初态{self.plan.get('initial_state_indices','0–49')}；H50、N5、BF16、真实异步RTC。", '',
            f"状态：{status}；当前：{self.active}；完成{result['completed']}/{result['total']}。", '',
            '|方法|完成|成功|成功率|总能量J（含失败）|每成功任务能量J|',
            '|---|---:|---:|---:|---:|---:|']
        if result['current_trial']:
            trial=result['current_trial']
            lines[4:4]=[f"当前回合：{trial['suite']} task{trial['task_id']}，init={trial['initial_state_index']}。", '']
        if result['estimated_remaining_seconds'] is not None:
            lines[4:4]=[f"按已完成回合估计剩余{result['estimated_remaining_seconds']/3600:.1f}小时。", '']
        for method, group in groups.items():
            rate=f"{100*group['success_rate']:.2f}%" if group['success_rate'] is not None else '--'
            eps=f"{group['energy_per_success_j']:.2f}" if group['energy_per_success_j'] is not None else '--'
            lines.append(f"|{method}|{group['completed']}/{self.plan['episodes_per_method']}|{group['successes']}|{rate}|{group['total_energy_j']:.2f}|{eps}|")
        labels={'m4_final':'M4','q10':'q10','q20':'q20'}
        methods=self.plan['methods']
        lines += ['', '|集合|'+ '|'.join(labels.get(m,m)+'完成／成功' for m in methods)+'|',
                  '|---|'+ '|'.join('---:' for _ in methods)+'|']
        for suite in self.plan['suites']:
            cells = [groups[m]['per_suite'][suite] for m in methods]
            lines.append('|'+suite+'|'+ '|'.join(f"{c['completed']}／{c['successes']}" for c in cells)+'|')
        energy_scope = '能量主表为任务启动至终止的模块输入积分。'
        if self.plan.get('retain_trial_artifacts'):
            energy_scope += '结束后在途推理的收尾另存。'
        lines += ['', energy_scope,
                  ENERGY_NOTE,
                  '所有成功与失败均保留；功耗缺测不重跑，缺测回合不填零或估算。',
                  '仅RAM/OOM中断自动续测未完成回合。', '',
                  f'[运行日志]({self.folder}/run.log)；[固定计划]({self.folder}/plan.json)']
        for method,group in groups.items():
            if group['missing_energy_episodes']:
                lines += ['', missing_energy_note(method,group)]
            interruptions = group['supply_interruptions']
            if interruptions:
                supply_labels = {'buffer':'缓冲耗尽', 'critical':'关键点停等', 'visual':'视觉报警停等'}
                details = '，'.join(f"{supply_labels[reason]} {value['events']} 次（{value['seconds']:.2f} 秒）"
                                   for reason, value in interruptions.items())
                lines += ['', f"{method}：断供统计覆盖 {group['supply_measured_episodes']}/{group['completed']} 回合，{details}。"]
            if group['missing_supply_episodes']:
                lines += ['', f"{method}：{group['missing_supply_episodes']} 回合完整断供记录缺测。"]
            if group['infeasible_episodes']:
                lines += ['', f"{method}：{group['infeasible_episodes']}回合因RTC预计服务时间超过剩余动作而提前终止，单列为配置不可行；计入非成功回合及终止前实测能量，不冒充实际断供。"]
        if error:
            lines += ['', '错误：'+error]
        live='\n'.join(lines)+'\n'
        (self.folder/'progress.md').write_text(live)
        LIVE_TEXT.write_text(live)
        print('M5_PROGRESS='+json.dumps(result,ensure_ascii=False),flush=True)

    def run_paired(self):
        while sum(s['completed'] for s in self.states().values())<self.plan['total']:
            number=len(list(self.folder.glob('paired-attempt-*.log')))+1
            command=[PYTHON,'-u',str(ROOT/'scripts/guarded_run.py'),'--',
                PYTHON,'-u',str(Path(__file__).resolve()),'--worker','--run-dir',str(self.folder),
                '--paired']
            self.progress()
            log_path=self.folder/f'paired-attempt-{number:03d}.log'
            print(f'START paired attempt={number} log={log_path}',flush=True)
            with log_path.open('w') as log:
                child=subprocess.Popen(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
                try:
                    while child.poll() is None:
                        self.progress()
                        time.sleep(2)
                except BaseException:
                    child.terminate()
                    child.wait()
                    raise
                code=child.wait()
            self.progress()
            completed=sum(s['completed'] for s in self.states().values())
            if code==0 and completed==self.plan['total']:
                return
            from perceptbudget.m5_evaluation import MIXED_FRONTEND_RESTART
            if code==MIXED_FRONTEND_RESTART:
                write(self.folder/'context_restart.json',dict(source=str(log_path),
                    completed=completed,preserve_completed=True,
                    reason='Prepare shared Full/Fast after a q10-only RAM recovery'))
                self.progress('context_recovery')
                continue
            tail=log_path.read_text(errors='replace')[-18000:].lower()
            resource=any(text in tail for text in (
                '可用 ram 降至','低于 600 mib','ram headroom below',
                'cuda out of memory','cuda error: out of memory','outofmemoryerror'))
            if not resource:
                raise RuntimeError(f'Paired worker stopped with exit{code}: {log_path}')
            write(self.folder/'resource_retry.json',dict(source=str(log_path),
                completed=completed,preserve_completed=True,
                retry_reason='RAM/OOM only; task failures are not retried'))
            self.progress('resource_recovery')
            for _ in range(5):
                time.sleep(2)

    def run(self):
        if (self.folder/'stopped.json').exists():
            raise RuntimeError(read(self.folder/'stopped.json')['reason'])
        if self.plan.get('execution_ready') is False:
            raise RuntimeError('Evaluation is on hold; connect the requested resident task-paired order before launching')
        try:
            with (output_root()/'.async_gpu.lock').open('a') as lock:
                fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                subprocess.run(['sudo','-n','/usr/bin/true'],check=True)
                self.run_paired()
                self.active=None
                self.progress('completed')
        except BaseException as exc:
            self.progress('invalid',f'{type(exc).__name__}: {exc}')
            raise


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed',type=int,default=10)
    parser.add_argument('--prepare',action='store_true')
    parser.add_argument('--run-dir',type=Path)
    parser.add_argument('--worker',action='store_true')
    parser.add_argument('--paired',action='store_true')
    parser.add_argument('--watch-energy-display',action='store_true')
    parser.add_argument('--method',choices=METHODS)
    parser.add_argument('--methods',nargs='+',choices=METHODS,
                        help='Select methods for a new evaluation (default: m4_final q10)')
    parser.add_argument('--retain-trial-artifacts',action='store_true',
                        help='Retain detailed episode artifacts for a new evaluation')
    parser.add_argument('--relayrt-trace', action='store_true',
                        help='Retain compact RelayRT events for a new evaluation')
    parser.add_argument('--attempt',type=Path)
    parser.add_argument('--resume-record',type=Path)
    args=parser.parse_args()
    if args.watch_energy_display:
        if not args.run_dir:
            parser.error('--watch-energy-display requires --run-dir')
        while refresh_energy_display(args.run_dir) not in ('completed','invalid'):
            time.sleep(1)
        return 0
    if args.worker:
        if args.paired:
            from perceptbudget.m5_evaluation import paired_worker
            return paired_worker(args.run_dir)
        from perceptbudget.m5_evaluation import worker
        return worker(args.run_dir,args.method,args.attempt,args.resume_record)
    if args.run_dir and (args.methods or args.retain_trial_artifacts or args.relayrt_trace):
        parser.error('An existing evaluation uses the methods, retention, and trace settings in its saved plan')
    if args.methods and len(args.methods) != len(set(args.methods)):
        parser.error('List each method only once')
    folder=args.run_dir or prepare(args.seed,args.methods or ('m4_final','q10'),
                                   args.retain_trial_artifacts,relayrt_trace=args.relayrt_trace)
    print('session_dir='+str(folder),flush=True)
    campaign=Campaign(folder)
    if args.prepare:
        campaign.progress('prepared')
        return 0
    campaign.run()
    return 0


if __name__=='__main__':
    raise SystemExit(main())

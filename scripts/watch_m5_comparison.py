#!/usr/bin/env python3
"""Report an active NX M4 evaluation against its completed seed-matched runs."""

import argparse
from datetime import datetime
import json
from pathlib import Path
import time

from run_m5 import energy_summary, read, write


def trial_id(row):
    return row['suite'], row['task_id'], row['initial_state_index']


def trials(progress, seed):
    if progress['seed'] != seed:
        raise ValueError('Progress seed differs from the frozen plan')
    rows = {trial_id(row): row for row in progress['rows']}
    if len(rows) != len(progress['rows']):
        raise ValueError('Duplicate trial in progress')
    return rows


def terminal_steps(stream):
    """Read the last control step even if the settled trace was unlinked."""
    size = stream.seek(0, 2)
    length = min(size, 16384)
    while length:
        stream.seek(size - length)
        for line in reversed(stream.read(length).splitlines()):
            if line.startswith(b'{"event": "control_step",'):
                return json.loads(line)['step'] + 1
        if length == size:
            break
        length = min(size, length * 2)
    return None


def logged_steps(run):
    """Recover steps printed before the compact writer suppressed that line."""
    results = {}
    for path in run.glob('paired-attempt-*.log'):
        finished = None
        with path.open(errors='replace') as log:
            for line in log:
                if line.startswith('{"q":') and '"tail_execution_steps"' in line:
                    finished = json.loads(line)
                elif finished is not None and line.startswith('quality_episode='):
                    row = json.loads(line.removeprefix('quality_episode='))
                    if row['outcome'] == finished['status']:
                        results[trial_id(row)] = finished['steps']
                    finished = None
    return results


class ExecutionSteps:
    def __init__(self, run, limits):
        self.directory = run/'m4_final'/'M4'
        self.path = run/'comparison-step-totals.json'
        saved = read(self.path) if self.path.exists() else dict(total_steps=0, trial_ids=[])
        self.total = saved['total_steps']
        self.covered = {tuple(key) for key in saved['trial_ids']}
        self.limits = limits
        self.recovered = logged_steps(run)
        self.seen = set()
        self.pending = set()
        self.open_traces = {}
        self.directory_stamp = None

    def update(self, rows):
        previous = len(self.covered)
        for key, row in rows.items():
            if key in self.covered:
                continue
            steps = self.recovered.get(key)
            if row['outcome'] == 'timeout':
                steps = self.limits[key[0]]
            self.record(key, steps)

        stamp = self.directory.stat().st_mtime_ns if self.directory.exists() else None
        if stamp != self.directory_stamp:
            for directory in self.directory.glob('*-record-full-*'):
                if directory not in self.seen:
                    self.seen.add(directory)
                    if not (directory/'m5_trial.json').exists():
                        self.pending.add(directory)
            self.directory_stamp = stamp

        for directory in list(self.pending):
            try:
                self.open_traces[directory] = (directory/'rtc'/'trace.jsonl').open('rb')
            except FileNotFoundError:
                if not ((directory/'m5_trial.json').exists() or (directory/'invalid.json').exists()):
                    continue
            self.pending.remove(directory)

        for directory, stream in list(self.open_traces.items()):
            marker = directory/'m5_trial.json'
            if marker.exists():
                key = trial_id(read(marker))
                if key not in rows:
                    continue
                if key not in self.covered:
                    self.record(key, terminal_steps(stream))
            elif not (directory/'invalid.json').exists():
                continue
            stream.close()
            del self.open_traces[directory]

        if len(self.covered) != previous:
            write(self.path, dict(total_steps=self.total, trial_ids=sorted(self.covered)))

    def record(self, key, steps):
        if steps is not None and 0 < steps <= self.limits[key[0]]:
            self.covered.add(key)
            self.total += steps


def average_power(rows, energy):
    elapsed = 0
    for row in rows:
        power = row.get('mean_power_w')
        duration = row['total_energy_j']/power if power else row.get('wall_seconds')
        if not duration:
            return None
        elapsed += duration
    return energy/elapsed if elapsed else None


def number(value):
    return '--' if value is None else f'{value:.2f}'


def metrics(rows, energy_keys, keys):
    measured = [rows[key] for key in energy_keys]
    result = energy_summary(measured)
    result['successes'] = sum(rows[key]['outcome']=='success' for key in keys)
    result['mean_power'] = average_power(measured, result['total_energy_j'])
    return result


def render(plan, status, current, references, execution):
    groups = {'新版 M4': current, **references}
    keys = sorted(set.intersection(*(set(rows) for rows in groups.values())))
    energy_keys = [key for key in keys if all(rows[key].get('total_energy_j') is not None
                   for rows in groups.values())]
    step_keys = sorted(execution.covered.intersection(keys))
    results = {name: metrics(rows, energy_keys, keys) for name, rows in groups.items()}
    candidate = results['新版 M4']
    completed = len(current)
    trial = status.get('current_trial')
    lines = [
        '# NX seed8 实时对照', '',
        f"新版 M4 已完成 **{completed}/{plan['total']}** 回合，"
        f"成功 **{sum(row['outcome']=='success' for row in current.values())}** 回合。"
        f"状态 `{status['status']}`。"
    ]
    if trial:
        lines.append(f"当前回合 {trial['suite']} task{trial['task_id']}，init {trial['initial_state_index']}。")
    lines += [
        '', f"## 相同回合的对照（成功率 {len(keys)}，能耗 {len(energy_keys)}，"
        f"执行步数 {len(step_keys)} 回合）", '',
        '| 方法 | 成功/回合 | 成功率 | 总能耗 J | 每成功回合 J | 平均功率 W | 平均执行步数 | 新版节能 |',
        '|---|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for name, rows in groups.items():
        item = results[name]
        energy = item['total_energy_j']
        steps = (execution.total if name=='新版 M4' else sum(rows[key]['steps'] for key in step_keys))
        step_mean = steps/len(step_keys) if step_keys else None
        rate = f"{item['successes']/len(keys):.2%}" if keys else '--'
        saving = f"{1-candidate['total_energy_j']/energy:+.2%}" if name!='新版 M4' and energy else '--'
        lines.append(
            f"| {name} | {item['successes']}/{len(keys)} | {rate} | {number(energy if energy_keys else None)} | "
            f"{number(item['energy_per_success_j'])} | {number(item['mean_power'])} | {number(step_mean)} | {saving} |"
        )

    lines += [
        '', '能耗为任务开始到终止的模块输入能量，含失败回合。每成功回合能耗用同一批实测总能量除以其中成功数。'
        '平均功率为同一批总能耗除以总任务时长。',
        '平均执行步数包含成功和失败。四组步数使用同一批有确切步数的回合。',
    ]
    if len(step_keys) < len(keys):
        lines.append(f"新版有 {len(keys)-len(step_keys)} 个已结算回合缺少可恢复的步数，步数均值只使用已覆盖回合。")
    if len(energy_keys) < len(keys):
        lines.append('能耗和功率使用四组都有实测能耗的回合。')
    lines += ['', '## 历史完整评测', '',
              '| 方法 | 成功/2000 | 成功率 | 平均执行步数 |', '|---|---:|---:|---:|']
    for name, rows in references.items():
        successes = sum(row['outcome']=='success' for row in rows.values())
        steps = sum(row['steps'] for row in rows.values())/len(rows)
        lines.append(f'| {name} | {successes}/{len(rows)} | {successes/len(rows):.2%} | {steps:.2f} |')
    lines += ['', f"更新于 {datetime.now().astimezone():%Y-%m-%d %H:%M:%S %Z}。"]
    return '\n'.join(lines) + '\n'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--original', type=Path, required=True)
    parser.add_argument('--q20', type=Path, required=True)
    args = parser.parse_args()
    run = args.run_dir
    plan = read(run/'plan.json')
    fields = ('seed', 'suites', 'task_ids', 'initial_state_indices', 'max_steps', 'episodes_per_method')
    expected = {(suite, task, init) for suite in plan['suites'] for task in plan['task_ids']
                for init in plan['initial_state_indices']}
    references = {}
    for name, folder, method in (('原版 M4', args.original, 'm4_final'),
                                 ('q10', args.original, 'q10'), ('q20', args.q20, 'q20')):
        reference_plan = read(folder/'plan.json')
        if any(reference_plan[field] != plan[field] for field in fields):
            raise ValueError(f'{name} has a different evaluation scope')
        rows = trials(read(folder/method/'progress.json'), plan['seed'])
        if set(rows) != expected or any(row['energy_scope'] != plan['energy_scope'] for row in rows.values()):
            raise ValueError(f'{name} is missing official trials or uses a different energy interval')
        references[name] = rows

    execution = ExecutionSteps(run, plan['max_steps'])
    report_path = run/'comparison.md'
    method_path = run/'m4_final'/'progress.json'
    status_path = run/'progress.json'
    version = None
    while True:
        stamp = (method_path.stat().st_mtime_ns, status_path.stat().st_mtime_ns)
        if stamp != version:
            method = read(method_path)
            current = trials(method, plan['seed'])
            if not current.keys() <= expected:
                raise ValueError('Candidate progress contains trials outside the official plan')
            status = read(status_path)
            if status['status'] == 'running':
                status['current_trial'] = method.get('current_trial')
        size = len(execution.covered)
        execution.update(current)
        if stamp != version or size != len(execution.covered):
            content = render(plan, status, current, references, execution)
            temporary = report_path.with_suffix('.tmp')
            temporary.write_text(content, encoding='utf-8')
            temporary.replace(report_path)
            version = stamp
            if status['status']=='completed' and len(current)==plan['total']:
                return
        time.sleep(0.5)


if __name__ == '__main__':
    main()

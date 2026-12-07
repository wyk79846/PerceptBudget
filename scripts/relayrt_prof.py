#!/usr/bin/env python3
"""Read a RelayRT events file or a saved PerceptBudget episode."""

import argparse
from collections import defaultdict
from html import escape
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from perceptbudget.relayrt_supply import analyze_supply
from perceptbudget.relayrt_trace import import_episode, open_record, write_events


def load_events(source):
    if source.is_dir():
        path = source / "events.jsonl"
        if not path.is_file():
            return import_episode(source)
    else:
        path = source
    with open_record(path) as stream:
        return [json.loads(line) for line in stream if line.strip()]


def _ms(value):
    return "—" if value is None else f"{value:.2f} ms"


def render_report(profile):
    summary = profile["summary"]
    holds = defaultdict(list)
    for hold in profile["holds"]:
        holds[hold["tick"]].append(hold)
    reasons = {"buffer": "缓冲欠载", "critical": "关键动作等待", "visual": "视觉报警等待"}

    def link(request_id):
        if request_id not in profile["requests"]:
            return escape(request_id) if request_id else "—"
        name = escape(request_id)
        return f'<a href="#{name}">{name}</a>'

    tick_rows = []
    for row in profile["controls"]:
        tick = row["tick"]
        request_id = row["request_id"]
        waits = ", ".join(f'{reasons.get(hold["reason"], escape(hold["reason"]))} '
                          f'{hold["duration_ns"] / 1_000_000:.2f} ms'
                          for hold in holds[tick])
        source = (f'{escape(row["chunk_id"])} / {row["action_index"]}'
                  if row["chunk_id"] else "保持")
        origins = ", ".join(f"{escape(name)} {_ms(age)}"
                            for name, age in row["observation_age_by_source_ms"].items())
        waiting = " class='hold'" if holds[tick] else ""
        tick_rows.append(
            f'<tr{waiting}><td>{tick}</td><td>{source}</td><td>{link(request_id)}</td>'
            f'<td>{escape(str(row["observation_step"])) if request_id else "—"}</td>'
            f'<td title="{origins}">{_ms(row["observation_age_ms"])}</td>'
            f'<td>{row["buffer_actions"]}</td><td>{link(row["pending_request_id"])}</td>'
            f'<td>{waits or "—"}</td></tr>'
        )

    request_rows = []
    for request_id, request in profile["requests"].items():
        stages = ", ".join(f'{escape(s["stage_id"])} {_ms(s["duration_ms"])}'
                           for s in request["stages"])
        name = escape(request_id)
        request_rows.append(
            f'<tr id="{name}"><td>{name}</td><td>{_ms(request["request_latency_ms"])}</td>'
            f'<td>{_ms(request["queue_latency_ms"])}</td>'
            f'<td>{_ms(request["ready_to_activation_ms"])}</td>'
            f'<td>{_ms(request["supply_slack_ms"])}</td><td>{stages or "—"}</td></tr>'
        )
    run_id = escape(summary["run_id"])
    age = _ms(summary["observation_age_ms"]["p50"])
    slack = _ms(summary["supply_slack_ms"]["p50"])
    notes = " ".join(f'{label} {summary["holds"][reason]["seconds"]:.3f} s。'
                     for reason, label in reasons.items())
    return f"""<!doctype html>
<html lang="zh-CN">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>RelayRT 动作供应 · {run_id}</title>
<style>
body{{font:16px system-ui,sans-serif;margin:2rem auto;padding:0 1rem;max-width:1120px;color:#213047}}
table{{width:100%;border-collapse:collapse}} th,td{{padding:.5rem;text-align:left;border-bottom:1px solid #e3e9ef}}
th{{background:#f0f4f8;position:sticky;top:0}} .scroll{{overflow:auto;max-height:30rem}}
tr.hold{{background:#fff3db}} tr:target{{background:#e1f1ff}} a{{color:#145fa1}}
</style>
<h1>动作供应报告</h1>
<p>{run_id} · {escape(summary["outcome"] or "结果未记录")}</p>
<p>控制步 {summary["ticks"]}，其中欠载 {summary["hold_ticks"]}。观测年龄 p50 {age}，供应裕量 p50 {slack}。</p>
<p>{notes}</p>
<h2>控制步与动作来源</h2>
<div class="scroll"><table>
<thead><tr><th>控制步</th><th>动作</th><th>来源请求</th><th>观测步</th><th>观测年龄</th>
<th>缓冲</th><th>在途请求</th><th>等待</th></tr></thead>
<tbody>{"".join(tick_rows)}</tbody></table></div>
<h2>请求阶段</h2>
<div class="scroll"><table>
<thead><tr><th>请求</th><th>提交至可用</th><th>排队</th><th>可用至激活</th><th>供应裕量</th>
<th>主机计时阶段</th></tr></thead><tbody>{"".join(request_rows)}</tbody></table></div>
<p>观测年龄以主机读到观测的时刻为准。裕量是按已录制的控制节拍推算的旧缓冲耗尽时刻减去结果可用时刻。</p>
<p>— 表示缺少该指标的记录。</p>
</html>
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("analyze",))
    parser.add_argument("source", type=Path, help="Episode directory or RelayRT events.jsonl")
    parser.add_argument("--output", type=Path, help="New directory for events, JSON analysis and HTML")
    args = parser.parse_args()
    events = load_events(args.source)
    profile = analyze_supply(events)
    if args.output is not None:
        args.output.mkdir(parents=True, exist_ok=False)
        write_events(args.output / "events.jsonl", events)
        (args.output / "report.json").write_text(
            json.dumps(profile, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        (args.output / "report.html").write_text(render_report(profile), encoding="utf-8")
    print(json.dumps(profile["summary"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

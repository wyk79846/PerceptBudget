"""Paired report from compact LIBERO episode records."""
import gzip
import json
import statistics
import sys
from collections import Counter
from pathlib import Path


def metrics(rows):
    wins = sum(r["outcome"] == "success" for r in rows)
    energy = sum(r["total_energy_j"] for r in rows)
    return {"episodes": len(rows), "successes": wins, "energy_j": energy,
            "mean_energy_j": energy / len(rows),
            "joules_per_success": energy / wins if wins else None}


def performance(rows):
    times = {}
    steps = requests = underflows = 0
    for row in rows:
        run = Path(row["run"])
        trial = json.loads((run / "m5_trial.json").read_text())
        steps += trial["steps"]
        requests += trial["requests"]
        underflows += trial["underflow_steps"]
        saved = run / "request_times_ms.json"
        if saved.exists():
            by_stage = json.loads(saved.read_text())
        else:
            by_stage = {}
            with gzip.open(run / "rtc/q10_requests.json.gz", "rt") as source:
                for r in json.load(source):
                    key = r.get("elegant", {}).get("stage", "full")
                    if r["observation_step"] == 0:
                        key = "first"
                    ms = 1000 * (r["inference_ended_monotonic"] - r["inference_started_monotonic"])
                    by_stage.setdefault(key, []).append(ms)
        for k, values in by_stage.items():
            times.setdefault(k, []).extend(values)
    steady = [ms for k, values in times.items() if k != "first" for ms in values]
    return {"steps": steps, "requests": requests, "underflow_steps": underflows,
            "cumulative_inference_s": sum(sum(values) for values in times.values()) / 1000,
            "steady_mean_ms": statistics.mean(steady), "steady_median_ms": statistics.median(steady),
            "stage_median_ms": {k:statistics.median(v) for k,v in times.items()}}


def report(root):
    runs = [json.loads(line) for line in (root / "episodes.jsonl").read_text().splitlines()]
    if not runs:
        raise ValueError("no completed episodes")
    cases = [r["initial_state_index"] for r in runs]
    if len(set(cases)) != len(cases):
        raise ValueError("duplicate initial states")
    result = {"initial_states": cases, "port": metrics(runs)}
    result["port"]["avg_time_s"] = statistics.mean(r["wall_seconds"] for r in runs)
    result["port"]["underflow_steps"] = sum(r["underflow_steps"] for r in runs)
    result["port"]["wait_s"] = sum(r.get("critical_wait_seconds", 0.) for r in runs)
    result["port"]["requests"] = sum(r["requests"] for r in runs)
    result["port"]["stage_counts"] = dict(sum((Counter(r["backbone_counts"]) for r in runs), Counter()))
    result["port"]["head_counts"] = dict(sum((Counter(r["head_counts"]) for r in runs), Counter()))
    result["port"].update(performance(runs))
    methods = ["q10", "m4"]
    if (root / "previous.json").exists():
        methods.append("previous")
    for method in methods:
        refs = {r["initial_state_index"]:r for r in json.loads((root / f"{method}.json").read_text())}
        reference = [refs[i] for i in cases]
        result[method] = metrics(reference)
        if method == "q10":
            result[method].update(performance(reference))
        shared = [(x,y) for x,y in zip(runs, reference) if x["outcome"] == y["outcome"] == "success"]
        deltas = {}
        for name in ("energy_j", "joules_per_success"):
            a,b = result["port"][name], result[method][name]
            deltas[name] = 100 * (1 - a / b) if a is not None and b else None
        deltas["shared_successes"] = len(shared)
        if shared:
            deltas["common_success_energy_pct"] = 100 * (1 - sum(x["total_energy_j"] for x,y in shared) /
                                                         sum(y["total_energy_j"] for x,y in shared))
        if all("wall_seconds" in r for r in reference):
            result[method]["avg_time_s"] = statistics.mean(r["wall_seconds"] for r in reference)
        result[f"savings_vs_{method}"] = deltas
    return result


if __name__ == "__main__":
    print(json.dumps(report(Path(sys.argv[1])), ensure_ascii=False, indent=2))

import argparse
import collections
import json
import os
import sqlite3
import sys
from pathlib import Path

SOURCE = Path.home() / "output/perceptbudget-agx/20261118T163212Z-seed8-spatial-object-goal-window20-no-point-vs-q10"
VENDOR = Path.home() / "workspace/ElegantVLA-AGX"
METHOD = "elegant_pi05_q10"
PREVIOUS = SOURCE.parent / "20261207T060019Z-elegant-pi05-spatial0"


def write(path, data):
    path = Path(path)
    temp = path.with_suffix(".part")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2))
    temp.replace(path)


def compact_trace(run, requests):
    times = {}
    for r in requests:
        key = "first" if r["observation_step"] == 0 else r["elegant"]["stage"]
        ms = 1000 * (r["inference_ended_monotonic"] - r["inference_started_monotonic"])
        times.setdefault(key, []).append(ms)
    write(run / "request_times_ms.json", times)
    for name in ("q10_frames_spool.npy", "q10_frames.npz", "q10_requests.json.gz", "trace.jsonl.gz"):
        (run / "rtc" / name).unlink(missing_ok=True)


def run(out, suite):
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    sys.path.insert(0, str(VENDOR / "ElegantVLA"))
    sys.path.insert(0, str(VENDOR / "policy-deps-py312"))
    from perceptbudget import m5_evaluation as evaluation
    import port
    from perceptbudget.m4_acceptance import SUITES
    source = SOURCE
    if suite == "libero_10":
        source = Path(json.loads((SOURCE / "plan.json").read_text())["previous_completed_long"])
    plan = json.loads((source / "sessions" / f"{suite}-0" / "plan.json").read_text())
    indices = list(range(20))
    assert plan["seed"] == 8 and plan["model"]["N"] == 5
    plan.update(initial_state_indices=indices, episodes_per_method=20,
                elegant_port_revision="motion_history_and_panda_closedness",
                elegant_suite=suite, paired_reference_run=str(source))
    if suite == "libero_spatial":
        plan["previous_port_run"] = str(PREVIOUS)
        previous = [json.loads(line) for line in (PREVIOUS / "episodes.jsonl").read_text().splitlines()]
        assert [r["initial_state_index"] for r in previous] == indices
        write(out / "previous.json", previous)
    write(out / "plan.json", plan)
    with sqlite3.connect(f"file:{source}/trials.sqlite3?mode=ro", uri=True) as db:
        refs = [json.loads(row[0]) for row in db.execute(
            "select row_json from trials where method='m4_final' and suite=?"
            " and task_id=0 and initial_state_index between 0 and 19 order by initial_state_index", (suite,))]
    assert [r["initial_state_index"] for r in refs] == indices
    write(out / "m4.json", refs)
    q10 = [r for r in json.loads((source / "baseline.json").read_text())
           if r["suite"] == suite and r["task_id"] == 0
           and r["initial_state_index"] in indices]
    assert sorted(r["initial_state_index"] for r in q10) == indices
    write(out / "q10.json", q10)
    port.install(VENDOR / "ElegantVLA/checkpoints/gr00t/google_robot", plan["max_steps"][suite])
    blocks = out / METHOD / "M4"
    directory = blocks / f"block-{len(list(blocks.glob('block*'))) + 1:02d}"
    evaluation.prepare_environment_cache(plan["release_profile"]["environment_model_cache_source"], directory,
                                         [(suite, 0)])
    write(directory / "run.json", dict(status="running", method=METHOD, seed=8))
    original = evaluation.finish_trial
    def finish(run_dir, row, config, requests):
        if (row["suite"], row["task_id"]) != (suite, 0):
            raise ValueError(f"unexpected evaluated task: {row['suite']} {row['task_id']}")
        original(run_dir, row, config, requests)
        tags = [r["elegant"] for r in requests]
        if not tags:
            raise ValueError("no scheduler records")
        episode = json.loads((Path(run_dir) / "summary.json").read_text())["episode"]
        record = {k: v for k, v in row.items() if k not in ("m5_clock_audit", "m5_service_ledger")}
        record["backbone_counts"] = dict(collections.Counter(t["stage"] for t in tags))
        record["head_counts"] = dict(collections.Counter(t["head"] for t in tags))
        record["layout_resets"] = sum(t["layout_reset"] for t in tags)
        record["incomplete_motion_windows_after_first_four"] = sum(not t["history_ready"] for t in tags[4:])
        record["out_of_range_gripper_inputs"] = sum(not 0 <= t["gripper_closedness"] <= 1 for t in tags)
        for k, v in episode.items():
            if ("wait" in k or "underflow" in k) and isinstance(v, (int, float)):
                record[k] = v
        with (out / "episodes.jsonl").open("a") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
        compact_trace(Path(run_dir), requests)
    evaluation.finish_trial = finish
    return evaluation.worker(out, METHOD, directory, task_index=10 * SUITES.index(suite))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--suite", choices=("libero_spatial", "libero_10"), default="libero_spatial")
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    write(out / "state.json", {"status":"加载中"})
    try:
        status = run(out, args.suite)
        if status:
            raise RuntimeError(f"worker exited {status}")
        if len((out / "episodes.jsonl").read_text().splitlines()) != 20:
            raise RuntimeError("expected 20 completed episodes")
    except BaseException as e:
        write(out / "state.json", {"status":"中止", "detail":repr(e)})
        raise
    write(out / "state.json", {"status":"完成"})

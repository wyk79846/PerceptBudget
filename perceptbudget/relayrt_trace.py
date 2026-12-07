"""RelayRT 0.1 events derived from the common RTC control-loop records."""

import gzip
import json
import os
from pathlib import Path
import tempfile

SCHEMA_VERSION = "0.1"


def _supply_gaps(rows, stop):
    for index, row in enumerate(rows):
        visual_wait = row.get("visual_monitor_wait_seconds", 0.0)
        if visual_wait:
            yield "visual", row, visual_wait
        elif row["critical_wait_seconds"]:
            yield "critical", row, row["critical_wait_seconds"]
        if row["source"] is None:
            end = rows[index + 1]["tick_monotonic"] if index + 1 < len(rows) else stop
            yield "buffer", row, end - row["action_start_monotonic"]


def supply_interruptions(rows, stop):
    """Keep the evaluation summary's existing pause and empty-buffer counts."""
    events = {"buffer": [], "critical": [], "visual": []}
    for reason, row, seconds in _supply_gaps(rows, stop):
        step = row["step"]
        group = events[reason]
        if reason != "buffer":
            group.append(dict(step=step, seconds=seconds))
            continue
        previous = group[-1] if group else None
        if previous and previous["step"] + previous["steps"] == step:
            previous["steps"] += 1
            previous["seconds"] += seconds
        else:
            group.append(dict(step=step, steps=1, seconds=seconds))
    return events


def _ns(seconds):
    return round(seconds * 1_000_000_000)


def _request_id(prediction_id):
    return None if prediction_id is None else f"request-{prediction_id}"


def _chunk_id(prediction_id):
    return f"chunk-{prediction_id}"


def episode_events(run_id, episode, requests, rows):
    """Export recorded host timing without supplying missing device timestamps."""
    events = []

    def emit(event_type, seconds, **fields):
        if seconds is not None:
            events.append(dict(
                schema_version=SCHEMA_VERSION,
                run_id=run_id,
                event_type=event_type,
                timestamp_ns=_ns(seconds),
                clock_id="host_monotonic",
                source_kind="measured",
                **fields,
            ))

    stop = episode["stop_monotonic"]
    steps = len(rows)
    nominal_period = episode["simulated_seconds"] / steps if steps else None
    emit("ext.episode_started", episode["start_monotonic"],
         episode_id=run_id, task_id=episode["task_id"], q=episode["q"],
         condition=episode.get("condition"), control_period_ns=_ns(nominal_period) if steps else None)

    commits = {commit["prediction_id"]: commit for commit in episode["commits"]}
    policy_waits = {}
    for request in requests:
        prediction_id = request["prediction_id"]
        request_id, chunk_id = _request_id(prediction_id), _chunk_id(prediction_id)
        timing = request.get("relayrt", {})
        snapshot_time = request.get("observation_monotonic")
        observations = timing.get("observations")
        if observations is None:
            observations = {"libero.snapshot_read": snapshot_time}
        observation_ids = []
        for source, seconds in observations.items():
            if seconds is None:
                continue
            observation_id = f"{request_id}/{source}"
            observation_ids.append(observation_id)
            emit("observation_captured", seconds, observation_id=observation_id,
                 source=source, time_semantics="app_read")

        submitted = timing.get("submitted_monotonic")
        identity = dict(request_id=request_id, creation_seq=prediction_id, episode_id=run_id,
                        task_version=0, plan_version=0, observation_ids=observation_ids,
                        observation_step=request["observation_step"],
                        buffer_before_submit=request.get("queue_before_submit_actions"))
        # Older logs have snapshot and inference times but lack the enqueue mark.
        if submitted is None:
            emit("ext.request_identity", snapshot_time, **identity)
        else:
            emit("request_submitted", submitted, **identity)
        emit("request_started", timing.get("worker_started_monotonic"), request_id=request_id)
        emit("ext.snapshot_ready", request.get("input_ready_monotonic"), request_id=request_id)

        started = request.get("inference_started_monotonic")
        ended = request.get("inference_ended_monotonic")
        context_ready = timing.get("context_ready_monotonic")
        stages = (("inference_adapter", started, ended),) if context_ready is None else (
            ("context", started, context_ready),
            ("action_and_postprocess", context_ready, ended),
        )
        for stage_id, start, end in stages:
            if start is not None and end is not None:
                emit("ext.request_stage", start, request_id=request_id, stage_id=stage_id,
                     stop_timestamp_ns=_ns(end), timing_basis="host_elapsed")
        emit("ext.action_ready", timing.get("action_ready_monotonic"), request_id=request_id)

        ready = request.get("ready_monotonic")
        if ready is not None and "actions" in request:
            context = request.get("context_refresh") or request.get("kv_recompute") or {}
            reused = (context.get("current_images_encoded") is False
                      or context.get("mode") == "expert_only")
            emit("result_available", ready, request_id=request_id, chunk_id=chunk_id,
                 reused_context=reused, action_count=len(request["actions"]))
            commit = commits.get(prediction_id)
            if commit is None:
                emit("chunk_rejected", max(stop, ready), request_id=request_id, chunk_id=chunk_id,
                     reason="not_activated_before_episode_end")
            else:
                fields = dict(request_id=request_id, chunk_id=chunk_id, tick=commit["commit_step"],
                              discarded_prefix=commit["expired_new_actions"],
                              replaced_actions=commit["overwritten_old_actions"])
                if commit["new_prediction_remaining_actions"] > 0:
                    emit("chunk_activated", commit["commit_monotonic"], **fields)
                else:
                    emit("chunk_rejected", commit["commit_monotonic"], reason="fully_expired", **fields)

        for reason, name, step_key in (("visual", "visual_stop", "resume_step"),
                                       ("critical", "critical_wait", "step")):
            wait = request.get(name)
            if wait:
                policy_waits[reason, wait[step_key]] = (request_id, wait)

    for row in rows:
        source = row["source"]
        chunk_id = _chunk_id(source["prediction_id"]) if source else None
        index = source["offset"] if source else None
        dispatch = row.get("dispatch_monotonic", row["action_start_monotonic"])
        emit("ext.control_tick", row["tick_monotonic"], tick=row["step"],
             chunk_id=chunk_id, action_index=index, is_hold=source is None,
             dispatch_timestamp_ns=_ns(dispatch), buffer_actions=row["queue_before_pop_actions"],
             pending_request_id=_request_id(row.get("inference_prediction_id_at_action")))
        if source is not None:
            emit("action_dispatched", dispatch, chunk_id=chunk_id, action_index=index)

    for reason, row, seconds in _supply_gaps(rows, stop):
        step = row["step"]
        if reason == "buffer":
            start = row["action_start_monotonic"]
            request_id = _request_id(row.get("inference_prediction_id_at_action"))
            detail = "no_buffer" if row["queue_before_pop_actions"] == 0 else "action_not_admitted"
            basis = "action_start"
        else:
            request_id, wait = policy_waits.get((reason, step), (None, {}))
            start = wait.get("start_monotonic")
            detail = "policy_pause"
            basis = "recorded_wait_start" if start is not None else "tick_association"
        emit("ext.hold", row["tick_monotonic"] if start is None else start, tick=step,
             reason=reason, detail=detail, request_id=request_id, duration_ns=_ns(seconds),
             timing_basis=basis)

    emit("ext.episode_terminal", stop, episode_id=run_id, outcome=episode["status"], ticks=steps)
    return sorted(events, key=lambda event: event["timestamp_ns"])


def write_events(path, events):
    """Commit a compact event stream after the episode's timed interval."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                     delete=False) as stream:
        temporary = Path(stream.name)
        try:
            for event in events:
                stream.write(json.dumps(event, ensure_ascii=False, separators=(",", ":")) + "\n")
            stream.close()
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)
    return path


def open_record(path):
    path = Path(path)
    if path.suffix != ".gz" and not path.is_file():
        path = path.with_name(path.name + ".gz")
    if path.suffix == ".gz":
        return gzip.open(path, "rt", encoding="utf-8")
    return path.open(encoding="utf-8")


def import_episode(run):
    """Convert a detailed M4 or q10 episode from the original format."""
    run = Path(run)
    with open_record(run / "summary.json") as stream:
        episode = json.load(stream)["episode"]
    with open_record(run / "rtc" / f"q{episode['q']}_requests.json") as stream:
        requests = json.load(stream)
    with open_record(run / "rtc" / "trace.jsonl") as stream:
        rows = [row for line in stream if (row := json.loads(line))["event"] == "control_step"]
    if len(rows) != episode["steps"]:
        raise ValueError("The saved control trace is incomplete")
    return episode_events(run.name, episode, requests, rows)

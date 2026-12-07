"""Join RelayRT actions to their requests and analyze action supply."""

from collections import Counter, defaultdict
import math

from perceptbudget.relayrt_trace import SCHEMA_VERSION


def _interval_ms(start, end):
    if start is None or end is None or start["clock_id"] != end["clock_id"]:
        return None
    return (end["timestamp_ns"] - start["timestamp_ns"]) / 1_000_000


def _distribution(samples):
    values = sorted(value for value in samples if value is not None)
    result = dict(n=len(values), p50=None, p95=None, p99=None)
    if values:
        for label, probability in (("p50", .50), ("p95", .95), ("p99", .99)):
            index = probability * (len(values) - 1)
            low, high = math.floor(index), math.ceil(index)
            result[label] = values[low] + (index - low) * (values[high] - values[low])
    return result


def analyze_supply(events):
    """Analyze one episode using only matching clock domains and recorded data."""
    if not events:
        raise ValueError("The RelayRT event stream is empty")
    run_id = events[0]["run_id"]
    buckets = defaultdict(list)
    for event in events:
        if event["schema_version"] != SCHEMA_VERSION or event["run_id"] != run_id:
            raise ValueError("Expected one RelayRT 0.1 run per event stream")
        buckets[event["event_type"]].append(event)

    observations = {event["observation_id"]: event for event in buckets["observation_captured"]}
    ticks = {event["tick"]: event for event in buckets["ext.control_tick"]}
    starts = {event["request_id"]: event for event in buckets["request_started"]}
    ready = {event["request_id"]: event for event in buckets["result_available"]}
    activated = {event["request_id"]: event for event in buckets["chunk_activated"]}
    chunk_requests = {event["chunk_id"]: event["request_id"] for event in ready.values()}
    dispatches = {
        (event["chunk_id"], event["action_index"], event["timestamp_ns"]): event
        for event in buckets["action_dispatched"]
    }
    stages = defaultdict(list)
    for event in buckets["ext.request_stage"]:
        duration = (event["stop_timestamp_ns"] - event["timestamp_ns"]) / 1_000_000
        if duration >= 0:
            stages[event["request_id"]].append(dict(
                stage_id=event["stage_id"], duration_ms=duration,
                timing_basis=event["timing_basis"],
            ))

    identities = {event["request_id"]: event for event in buckets["ext.request_identity"]}
    identities.update((event["request_id"], event) for event in buckets["request_submitted"])
    requests = {}
    for request_id, identity in identities.items():
        result = ready.get(request_id)
        submitted = identity if identity["event_type"] == "request_submitted" else None
        first_step = identity.get("observation_step")
        previous_buffer = identity.get("buffer_before_submit")
        # Use the tick at which the old buffer would have run out under the
        # recorded control timeline. Episode tails can censor this boundary.
        boundary = (first_step + previous_buffer
                    if first_step and previous_buffer is not None else None)
        requests[request_id] = dict(
            observation_ids=identity["observation_ids"],
            observation_step=first_step,
            request_latency_ms=_interval_ms(submitted, result),
            queue_latency_ms=_interval_ms(submitted, starts.get(request_id)),
            ready_to_activation_ms=_interval_ms(result, activated.get(request_id)),
            previous_buffer_end_tick=boundary,
            supply_slack_ms=_interval_ms(result, ticks.get(boundary)),
            stages=stages[request_id],
        )

    controls = []
    for step, tick in sorted(ticks.items()):
        chunk_id, index = tick["chunk_id"], tick["action_index"]
        request_id = chunk_requests.get(chunk_id)
        dispatch = dispatches.get((chunk_id, index, tick["dispatch_timestamp_ns"]))
        ages = {}
        result = ready.get(request_id)
        if request_id in requests and dispatch is not None and not result.get("reused_context", False):
            for observation_id in requests[request_id]["observation_ids"]:
                observation = observations.get(observation_id)
                age = _interval_ms(observation, dispatch)
                if age is not None and age >= 0:
                    ages[observation["source"]] = age
        controls.append(dict(
            tick=step, chunk_id=chunk_id, action_index=index, request_id=request_id,
            observation_step=requests[request_id]["observation_step"] if request_id in requests else None,
            observation_age_by_source_ms=ages, observation_age_ms=max(ages.values(), default=None),
            buffer_actions=tick["buffer_actions"], is_hold=tick["is_hold"],
            pending_request_id=tick.get("pending_request_id"),
        ))

    holds = buckets["ext.hold"]
    counts = Counter(hold["reason"] for hold in holds)
    durations = Counter()
    for hold in holds:
        durations[hold["reason"]] += hold["duration_ns"]
    terminal = next(iter(buckets["ext.episode_terminal"]), {})
    hold_ticks = sum(row["is_hold"] for row in controls)
    active_ticks = len(controls) - hold_ticks
    summary = dict(
        run_id=run_id,
        outcome=terminal.get("outcome"),
        ticks=len(controls),
        hold_ticks=hold_ticks,
        hold_tick_fraction=hold_ticks / len(controls) if controls else None,
        holds={reason: dict(records=counts[reason], seconds=durations[reason] / 1_000_000_000)
               for reason in ("buffer", "critical", "visual")},
        active_ticks_with_request=sum(row["request_id"] is not None for row in controls),
        active_ticks_missing_request=active_ticks - sum(row["request_id"] is not None for row in controls),
        observation_age_ms=_distribution(row["observation_age_ms"] for row in controls),
        request_latency_ms=_distribution(row["request_latency_ms"] for row in requests.values()),
        supply_slack_ms=_distribution(row["supply_slack_ms"] for row in requests.values()),
        observation_time_basis="host read time for the source observation",
        supply_slack_basis="recorded tick at previous buffer end minus result availability",
    )
    return dict(summary=summary, requests=requests, controls=controls, holds=holds)

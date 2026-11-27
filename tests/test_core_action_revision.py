from perceptbudget.closed_loop import DeadlineRuntime
from perceptbudget.core_refresh import configure
from tests.test_core_refresh import config
from tests.test_ordinary_turns import action


def decide_with_revision(enabled, *, ordinary_point_dedup=True, covered=()):
    settings = dict(version='paired_action_signals_v3', minimum_request_steps=20,
        minimum_mean_steps=22, refresh_budget_enabled=False, skip_covered_candidates=True,
        thresholds=dict(translation_change=.2574, translation_disagreement=.7609,
                        rotation_change=.0356, rotation_disagreement=.0767))
    cfg = config()
    configure(cfg, ordinary_turn=True, forecast_consistency=True,
              action_signals=settings if enabled else None, ordinary_point_dedup=ordinary_point_dedup)
    runtime = DeadlineRuntime(cfg)
    older = [action() for _ in range(50)]
    newer = [action() for _ in range(50)]
    for command in newer[15:]:
        command[3] = .2
    for prediction_id, origin, step, actions in [(0, 0, 0, older), (1, 10, 15, newer)]:
        runtime.committed(dict(prediction_id=prediction_id, observation_step=origin,
            observation_monotonic=origin*.05, actions=actions),
            dict(commit_step=step, commit_monotonic=step*.05))
        if prediction_id==1:
            runtime.covered_events=list(covered)
        queue = {origin+i:(a,prediction_id,origin,i) for i,a in enumerate(actions) if origin+i>=step}
        decision = runtime.decide(now=step*.05, step=step, queue=queue, rows=[],
                                  inflight=False, rtc_delay_steps=5)
    return decision


def test_paired_rotation_adds_a_refresh_without_restoring_legacy_window_or_phase_rules():
    baseline = decide_with_revision(False)
    candidate = decide_with_revision(True)
    assert baseline['critical_step'] is None
    assert candidate['critical_step'] == 25
    assert candidate['candidate_event_kinds'] == ['action_revision']
    assert candidate['action_signal_added']
    assert candidate['core_refresh_review'] == baseline['core_refresh_review']
    assert candidate['forecast_consistency_review'] == baseline['forecast_consistency_review']
    assert not any(key in candidate for key in ('feedback_review','refresh_phase_history'))


def test_action_revision_still_skips_completed_candidates_with_ordinary_point_filter_off():
    covered=[dict(kind='action_revision',target_step=25)]
    baseline=decide_with_revision(True,covered=covered)
    candidate=decide_with_revision(True,ordinary_point_dedup=False,covered=covered)
    assert candidate['action_signal_review']==baseline['action_signal_review']
    assert candidate['action_signal_review']['point_rejected']>0
    assert candidate['critical_step']==baseline['critical_step'] is None

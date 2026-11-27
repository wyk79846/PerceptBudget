"""Four explicit refresh rules: events, completed-point dedup, one window, CNN."""
import math

POLICY='core_four_v1'
PHASE_POLICY='core_four_plus_phase_v1'
TURN_POLICY='core_four_plus_turn_v1'
TURN_CONSISTENCY_POLICY='core_four_plus_turn_consistency_v1'
RULES=['confirmed_action_events','completed_point_dedup','observation10_service_window','cnn_feedback']
PHASE_FIELDS={'m3_phase_refresh':True,'m3_phase_coverage_memory':'all_active_v1',
              'm3_event_identity':'turn_direction_v1'}
TURN_FIELDS={'m3_ordinary_turn_policy':'context_v1'}
DISABLED={
    'm3_phase_refresh':False,'m3_phase_coverage_memory':None,
    'm3_event_identity':None,'m3_ordinary_turn_policy':None,'m3_feedback_policy':None,
    'm3_prediction_consistency_enabled':False,'m3_action_signal_settings':None,
    'm3_critical_wait_phases':False,'m3_full_approach_delta':None,
    'm3_post_critical_refresh_steps':None,'m3_feedback_window_after_handoff':False,
    'm3_first_refresh_step':None,'m3_ignore_turn':False,'m3_merge_slowdown_steps':None,
}


def rules_for(policy,*,window_steps=10,ordinary_point_dedup=True):
    if policy not in (POLICY,PHASE_POLICY,TURN_POLICY,TURN_CONSISTENCY_POLICY):
        raise ValueError('Unknown core refresh policy')
    if type(window_steps) is not int or window_steps not in (10,20):
        raise ValueError('Core refresh observation window must be10 or20 steps')
    if type(ordinary_point_dedup) is not bool:
        raise ValueError('Ordinary point deduplication must be a boolean')
    rules=list(RULES)
    rules[2]=f'observation{window_steps}_service_window'
    if not ordinary_point_dedup:
        rules.remove('completed_point_dedup')
    return rules+(['completed_typed_phase_coverage'] if policy==PHASE_POLICY else
                       ['ordinary_turn_filter','prediction_consistency'] if policy==TURN_CONSISTENCY_POLICY else
                       ['ordinary_turn_filter'] if policy==TURN_POLICY else [])


def configure(config,*,phase_coverage=False,ordinary_turn=False,forecast_consistency=False,
              action_signals=None,window_steps=10,ordinary_point_dedup=True):
    if phase_coverage and ordinary_turn:
        raise ValueError('This experiment adds only one component to core-four')
    if forecast_consistency and (not ordinary_turn or phase_coverage):
        raise ValueError('Consistency addition requires the retained standalone turn filter')
    config.update(DISABLED)
    config.update(m3_core_refresh_policy=POLICY,m3_core_refresh_window_steps=window_steps,
        m3_core_refresh_ordinary_point_dedup=ordinary_point_dedup,
        m3_action_events_enabled=True,m3_dvac_enabled=False,m3_fast_enabled=False,
        m3_phase_event_source='remaining_v2',
        m3_event_coverage_mode='event_only',m3_signal_policy='earliest',
        m3_max_refresh_interval=50,m3_critical_wait=True,
        rtc_critical_wait_prefix_policy='committed_stop_v1')
    if phase_coverage:
        config.update(PHASE_FIELDS,m3_core_refresh_policy=PHASE_POLICY)
    if ordinary_turn:
        config.update(TURN_FIELDS,m3_core_refresh_policy=TURN_POLICY)
    if forecast_consistency:
        config.update(m3_prediction_consistency_enabled=True,m3_core_refresh_policy=TURN_CONSISTENCY_POLICY)
    if action_signals is not None:
        config['m3_action_signal_settings']=action_signals
    validate(config)


def validate(config):
    policy=config.get('m3_core_refresh_policy')
    rules_for(policy,window_steps=config.get('m3_core_refresh_window_steps'),
        ordinary_point_dedup=config.get('m3_core_refresh_ordinary_point_dedup',True))
    expected=dict(DISABLED)
    if policy==PHASE_POLICY:
        expected.update(PHASE_FIELDS)
    if policy in (TURN_POLICY,TURN_CONSISTENCY_POLICY):
        expected.update(TURN_FIELDS)
    if policy==TURN_CONSISTENCY_POLICY:
        expected['m3_prediction_consistency_enabled']=True
    signals=config.get('m3_action_signal_settings')
    if signals is not None:
        from perceptbudget.action_signal_experiment import validate as validate_signals,PAIRED_VERSION
        validate_signals(signals)
        if (policy!=TURN_CONSISTENCY_POLICY or signals['version']!=PAIRED_VERSION
                or signals.get('pair_components',True) is not True
                or signals.get('refresh_budget_enabled') is not False
                or any(signals.get(k) for k in ('gripper_conflict','post_close_feedback',
                    'gripper_lift_feedback','critical_freshness_max_age_steps'))):
            raise ValueError('Core refresh supports only the paired action difference supplement')
        expected['m3_action_signal_settings']=signals
    if any(config.get(k)!=value for k,value in expected.items()):
        raise ValueError('Legacy refresh filtering remains enabled in core-four configuration')
    if (not config.get('m3_action_events_enabled') or config.get('m3_dvac_enabled')
            or config.get('m3_fast_enabled') or config.get('m3_event_coverage_mode')!='event_only'
            or config.get('m3_signal_policy')!='earliest' or not config.get('m3_critical_wait')):
        raise ValueError('Core refresh requires original events, completed points and critical handoff waits')


def review(events,*,prediction_id,origin,source_step,period,response_seconds,margin_seconds,
           policy=POLICY,window_steps=10,ordinary_point_dedup=True):
    if period<=0 or response_seconds<=0 or margin_seconds<0:
        raise ValueError('Invalid core refresh timing')
    rules=rules_for(policy,window_steps=window_steps,ordinary_point_dedup=ordinary_point_dedup)
    end=origin+window_steps+math.ceil((response_seconds+margin_seconds)/period-1e-9)
    rows=[]
    for event in events:
        kind=event['kind'];target=event['target_step']
        if kind not in ('gripper_close','gripper_open','slowdown','turn'):
            raise ValueError('Supplemental events are not part of the four-rule policy')
        suppressed=kind in ('slowdown','turn') and target<end
        rows.append(dict(kind=kind,target_step=target,suppress=suppressed,
            reason='core_motion_window' if suppressed else
                   'core_gripper_event' if kind.startswith('gripper_') else 'core_event_after_window'))
    return dict(policy=policy,rules=rules,prediction_id=prediction_id,
        observation_step=origin,source_step=source_step,window_base_steps=window_steps,
        period_seconds=period,response_seconds=response_seconds,margin_seconds=margin_seconds,
        window_end_step=end,window_scope=['slowdown','turn'],gripper_exempt=True,events=rows)

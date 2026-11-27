"""Spend a new Full on new feedback, not every predictable action transition."""
import math


def _forecast_match(event, *, origin, actions, reference, config, policy):
    n=config.confirm_steps;target=event['target_step'];kind=event['kind'];angle=None
    covered=bool(reference and reference['origin']<=target
        and target+n<=reference['origin']+len(reference['actions']))
    candidates=([e for e in reference['events'] if e['kind']==kind
        and abs(e['target_step']-target)<=config.match_steps] if reference else [])
    matched=min(candidates,key=lambda e:abs(e['target_step']-target),default=None)
    consistent=matched is not None
    if policy=='overlap_pacing_v3' and kind.startswith('gripper_'):
        consistent=consistent and covered
    if consistent and kind=='turn':
        def direction(values,index):
            segment=values[index:index+n] if index>=0 else []
            if len(segment)!=n:return None
            vector=[sum(a[k] for a in segment)/n for k in range(3)]
            return vector if sum(x*x for x in vector)>=config.minimum_motion**2 else None
        a=direction(reference['actions'],matched['target_step']-reference['origin'])
        b=direction(actions,target-origin)
        if a is not None and b is not None:
            cosine=sum(x*y for x,y in zip(a,b))/math.sqrt(sum(x*x for x in a)*sum(y*y for y in b))
            angle=math.degrees(math.acos(max(-1.,min(1.,cosine))))
        consistent=angle is not None and angle+1e-9<config.turn_degrees
    return matched,covered,angle,consistent


def review_prediction_consistency(events, *, prediction_id, origin, source_step, actions, reference, config):
    """Only the original V3 consistency predicate; no freshness window."""
    rows=[]
    for event in events:
        matched,covered,angle,consistent=_forecast_match(event,origin=origin,actions=actions,
            reference=reference,config=config,policy='overlap_pacing_v3')
        rows.append(dict(kind=event['kind'],prediction_id=prediction_id,target_step=event['target_step'],
            reference_target_step=matched['target_step'] if matched else None,
            reference_covers_target=covered,direction_difference_degrees=angle,
            suppress=consistent,reason='consistent_forecast' if consistent else 'consistency_not_proven'))
    return dict(policy='consistent_forecast_v3_only',prediction_id=prediction_id,observation_step=origin,
        source_step=source_step,reference_prediction_id=reference['prediction_id'] if reference else None,
        match_steps=config.match_steps,confirm_steps=config.confirm_steps,turn_degrees=config.turn_degrees,events=rows)


def review_cues(events, *, prediction_id, origin, source_step, period,
                response_seconds, margin_seconds, minimum_steps, actions,
                reference, config, policy='overlap_pacing_v1', full_approach_steps=None,
                prediction_consistency_enabled=True):
    """Freeze one feedback window per chunk, anchored to its observation.

    Ordinary cues inside the first useful request time plus a complete Full
    budget are executed from the fresh plan. A gripper transition newly absent
    from an overlapping older forecast can still ask for earlier feedback.
    Buffer/RTC admission is outside this cue filter and is never relaxed.
    """
    if policy not in ('overlap_pacing_v1','overlap_pacing_v2','overlap_pacing_v3'):
        raise ValueError('Unknown feedback policy')
    if (type(minimum_steps) is not int or minimum_steps<1 or period<=0
            or response_seconds<=0 or margin_seconds<0):
        raise ValueError('Invalid feedback window')
    earliest=origin+minimum_steps
    end=earliest+math.ceil((response_seconds+margin_seconds)/period-1e-9)
    first_slowdown=min((e['target_step'] for e in events if e['kind']=='slowdown'),default=None)
    reviews=[]
    for event in events:
        target=event['target_step'];kind=event['kind']
        matched,covered,angle,consistent=_forecast_match(event,origin=origin,actions=actions,
            reference=reference,config=config,policy=policy)
        new_gripper=kind.startswith('gripper_') and covered and matched is None
        # V3 keeps an unmatched/new gripper event, but lets the ordinary
        # same-kind, +/-match_steps consistency check remove a repeat.
        keep_gripper=kind.startswith('gripper_') and (policy=='overlap_pacing_v2'
            or policy=='overlap_pacing_v3' and not consistent)
        first_contact=policy in ('overlap_pacing_v2','overlap_pacing_v3') and prediction_id==0 and kind=='slowdown' and target==first_slowdown
        approach=kind=='turn' and full_approach_steps is not None and target in full_approach_steps
        reason=('approach_feedback' if approach else 'gripper_feedback' if keep_gripper else 'initial_slowdown_feedback' if first_contact
                else 'consistent_forecast' if prediction_consistency_enabled and consistent else 'new_gripper_transition' if new_gripper
                else 'fresh_plan_window' if target<end else 'new_feedback_deadline')
        reviews.append(dict(kind=kind,prediction_id=prediction_id,target_step=target,
            reference_target_step=matched['target_step'] if matched else None,
            reference_covers_target=covered,direction_difference_degrees=angle,
            suppress=reason in ('consistent_forecast','fresh_plan_window'),reason=reason))
    return dict(policy=policy,prediction_id=prediction_id,observation_step=origin,
        source_step=source_step,period_seconds=period,response_seconds=response_seconds,
        margin_seconds=margin_seconds,minimum_request_steps=minimum_steps,
        earliest_ordinary_request_step=earliest,fresh_plan_end_step=end,
        reference_prediction_id=reference['prediction_id'] if reference else None,events=reviews,
        **(dict(prediction_consistency_enabled=False) if not prediction_consistency_enabled else {}),
        **({'full_approach_steps':list(full_approach_steps)} if full_approach_steps is not None else {}))

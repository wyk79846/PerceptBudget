"""M3 recording and Full/Continue refresh scheduling."""
import json
import hashlib
import os
import math
from pathlib import Path
from contextlib import contextmanager
from unittest.mock import patch
from dataclasses import asdict
from statistics import median

from perceptbudget.action_events import EventConfig, analyze_episode, detect_events, merge_nearby_slowdowns
from perceptbudget.deadline_controller import FullServiceTimes, SafetyMargin, timing_plan, percentile
from perceptbudget.experiment import _write_json_atomically


def load_settings(path):
    settings = json.loads(Path(path).read_text())
    if settings['mode'] not in ('record_only','deadline_high','deadline_dvfs') or settings['q'] != 5:
        raise ValueError('Stage one records the unchanged q5 Full policy')
    tasks = settings['calibration_tasks']
    allowed = {'libero_spatial', 'libero_object', 'libero_goal', 'libero_10'}
    if not tasks or len({tuple(t) for t in tasks}) != len(tasks) or any(
            len(t) != 2 or t[0] not in allowed or type(t[1]) is not int or not 0 <= t[1] < 10 for t in tasks):
        raise ValueError('Use distinct suite/task pairs with task IDs 0 through 9')
    EventConfig(**settings['events'])
    return settings


def comparison_variants(config):
    if config.get('m3_margin_scan'):
        margins=config.get('m3_margin_candidates_ms',(50,25,0))
        labels=tuple(f'events_only__repeat{i+1}' for i in range(len(margins)))
        offset=(config.get('m3_trigger_task_index',0)+config.get('m3_margin_round',1)-1)%len(labels)
        return labels[offset:]+labels[:offset]
    if config.get('m3_formal_comparison'):
        from perceptbudget.m3_comparison import group_order
        return group_order(config.get('m3_formal_task_index',0))
    if config.get('m3_watchdog_checks'):
        return ('watchdog_late','watchdog_underflow','watchdog_hang')
    if config.get('m3_event_dedup_comparison'):
        labels=('events_and_variance__coverage_event_only',
                'events_and_variance__coverage_shared_refresh')
        return labels+('variance_only',) if 'variance_only' in (config.get('m3_trigger_variants') or ()) else labels
    if config.get('m3_static_q') is not None:
        q=config['m3_static_q']
        if q not in (5,10,20,30,40):
            raise ValueError('Use an established fixed-q baseline')
        return (f'fixed_q{q}', 'variance_only__device_dvfs')
    if config.get('m3_trigger_comparison'):
        variants=config.get('m3_trigger_variants') or ('events_only','variance_only','events_and_variance')
        repeats=config.get('m3_trigger_repeats',1)
        if (not variants or len(set(variants))!=len(variants) or
                any(v not in ('events_only','events_only_merge','variance_only','events_and_variance','events_and_variance_hold3','events_and_variance_open_probe','events_and_variance_valley','events_and_variance_latest','events_and_variance_no_turn','events_and_variance_slowdown_probe','events_and_variance_merge') for v in variants)
                or type(repeats) is not int or repeats<1):
            raise ValueError('Use distinct trigger strategies and positive repeats')
        if 'events_and_variance_hold3' in variants and (
                tuple(variants)!=('events_and_variance','events_and_variance_hold3')
                or repeats!=1 or config.get('m3_device_comparison')):
            raise ValueError('Sustained slowdown requires a single mixed/hold3 resident pair')
        if 'events_and_variance_open_probe' in variants and (
                tuple(variants)!=('events_and_variance','events_and_variance_open_probe')
                or repeats!=1 or config.get('m3_device_comparison')):
            raise ValueError('Open-event probe requires one baseline/probe resident pair')
        if 'events_and_variance_valley' in variants and (
                tuple(variants)!=('events_and_variance','events_and_variance_valley')
                or repeats!=1 or config.get('m3_device_comparison')):
            raise ValueError('Phase valleys require one baseline/candidate resident pair')
        if 'events_and_variance_latest' in variants and (
                tuple(variants) not in (('events_and_variance','events_and_variance_latest'),
                    ('variance_only','events_and_variance','events_and_variance_latest'))
                or repeats!=1 or config.get('m3_device_comparison')):
            raise ValueError('Latest-signal experiment requires the mixed pair, optionally preceded by variance_only')
        if 'events_and_variance_no_turn' in variants and (
                tuple(variants)!=('events_and_variance','events_and_variance_no_turn')
                or repeats!=1 or config.get('m3_device_comparison')):
            raise ValueError('No-turn experiment requires one baseline/candidate resident pair')
        if 'events_and_variance_slowdown_probe' in variants and (
                tuple(variants)!=('events_and_variance','events_and_variance_slowdown_probe')
                or repeats!=1 or config.get('m3_device_comparison')):
            raise ValueError('Slowdown probe requires one baseline/candidate resident pair')
        if 'events_and_variance_merge' in variants and (
                tuple(variants)!=('events_and_variance','events_and_variance_merge')
                or repeats!=1 or config.get('m3_device_comparison')):
            raise ValueError('Nearby-event merge requires one baseline/candidate resident pair')
        if 'events_only_merge' in variants and (
                tuple(variants)!=('events_only','events_only_merge')
                or repeats!=1 or config.get('m3_device_comparison')):
            raise ValueError('Event-only merge requires one baseline/candidate resident pair')
        labels=tuple(v if repeats==1 else f'{v}__repeat{r}'
                     for r in range(1,repeats+1) for v in variants)
        if (tuple(variants) in (('events_only','variance_only'),('events_only','events_and_variance')) and repeats==1
                and config.get('m3_trigger_task_index',0)%2):
            labels=labels[::-1]
        if config.get('m3_device_comparison'):
            return tuple(f'{v}__device_{device}' for v in labels for device in ('high','dvfs'))
        return labels
    if config.get('m3_dvac_horizon_comparison'):
        return ('dvac_h20','dvac_h50')
    return ('deadline_high','dvac_high')


def configure_trigger_signals(config, strategy):
    """Keep denoising-trigger ablations consistent with their candidate labels."""
    config['m3_dvac_enabled']=strategy not in ('events_only','events_only_merge')
    config['m3_action_events_enabled']=strategy!='variance_only'
    if any(s in (config.get('m3_trigger_variants') or []) for s in ('events_and_variance_merge','events_only_merge')):
        config['m3_merge_slowdown_steps']=8 if strategy in ('events_and_variance_merge','events_only_merge') else None


def configure_fixed_baseline(config, q):
    """Use the original async q counter; do not leave the deadline scheduler active."""
    if q not in (5,10,20,30,40):
        raise ValueError('Use an established fixed-q baseline')
    config.update(candidate_q=[q],m3_scheduler_mode='record_only',
        m3_record_only=True,m3_dvac_enabled=False,m3_action_events_enabled=False,
        execution_mode='m3_fixed_q_actual_async',m3_device_profile='high')
    return q


def recording_session(config, settings, directory, cleanup_gate):
    from perceptbudget.device_quality import resident_quality
    cfg = dict(config, m3_events=settings['events'])
    if settings.get('margin_scan'):
        cfg.update(m3_margin_scan=True,m3_margin_candidates_ms=settings['margin_candidates_ms'],
            m3_margin_long_run=settings['margin_long_run'],m3_margin_round=settings['margin_round'],
            m3_watchdog_path=str(Path(directory)/'request_watchdog.json'),
            m3_request_timeout_seconds=3.)
    if settings.get('watchdog_checks'):
        cfg.update(m3_watchdog_checks=True,m3_action_events_enabled=False,
            m3_watchdog_path=str(Path(directory)/'request_watchdog.json'),m3_request_timeout_seconds=3.)
    if settings.get('formal_comparison'):
        cfg.update(m3_formal_comparison=True,m3_formal_signal=settings['formal']['trigger_strategy'],
            m3_action_events_enabled=settings['formal']['trigger_strategy']!='variance_only',
            m3_dvac_enabled=settings['formal']['trigger_strategy']!='events_only',
            m3_watchdog_path=str(Path(directory)/'request_watchdog.json'),
            m3_request_timeout_seconds=settings['formal']['request_timeout_seconds'])
        _write_json_atomically(Path(directory)/'comparison_plan.json',settings)
    if settings.get('mode','record_only') in ('deadline_high','deadline_dvfs'):
        from perceptbudget import agx_costs
        device=agx_costs.explicit_device_config()
        if device is not None:
            # Explicit AGX runs initialise from the measured first-service
            # trials; the NX M2 summary and recovery calibration files are
            # neither required nor read.
            costs=agx_costs.load_runtime_costs(device)
            period=cfg.get('rtc_initial_control_period_seconds', .05)
            times=agx_costs.initial_service_times(costs,
                probability=settings['timing']['service_quantile'],
                control_period_seconds=period)
            cfg['m3_recovery_calibration']=dict(source=costs['_source'],
                sha256=costs['_sha256'],samples=len(times.recovery_samples),
                initial_estimate_seconds=times.estimate('recovery'),
                ready_to_commit_allowance_seconds=period,
                scope='AGX first-service baseline Full trials: histories use the measured '
                      'service_seconds without the frequency change; recovery uses the '
                      'measured entry_to_ready_seconds; both initial priors add one '
                      'control period for output ready to control commit')
        else:
            times = FullServiceTimes.from_m2_summary(settings['timing']['source_summary'],
                probability=settings['timing']['service_quantile'])
            allowance = cfg.get('m3_nx_initial_full_commit_allowance_seconds', 0.0)
            if allowance:
                # Static NX M2 completes at output readiness. Convert only
                # those priors; the NX M3 recovery archive already ends at commit.
                times = FullServiceTimes(
                    {name: [value + allowance for value in samples]
                     for name, samples in times.samples.items()},
                    probability=times.probability)
            recovery_source=settings['timing'].get('recovery_calibration_source')
            if settings['mode']=='deadline_dvfs' and recovery_source:
                source=Path(recovery_source)
                calibrated=json.loads(source.read_text())
                if calibrated.get('status')!='completed' or not calibrated.get('samples_seconds'):
                    raise ValueError('Require completed measured recovery calibration')
                for seconds in calibrated['samples_seconds']:
                    times.observe('recovery',seconds)
                cfg['m3_recovery_calibration']=dict(source=str(source),
                    sha256=hashlib.sha256(source.read_bytes()).hexdigest(),samples=len(times.recovery_samples),
                    initial_estimate_seconds=times.estimate('recovery'))
        cfg.update(m3_scheduler_mode=settings['mode'], m3_timing=settings['timing'],
                   m3_service_samples={k:list(v) for k,v in times.samples.items()},
                   m3_recovery_samples=list(times.recovery_samples))
    if settings.get('dvac_paired'):
        cfg['m3_dvac_comparison']=True
        cfg['m3_dvac_horizon_comparison']=bool(settings.get('dvac_horizon_paired'))
        cfg['m3_trigger_comparison']=bool(settings.get('trigger_comparison'))
        cfg['m3_trigger_variants']=settings.get('trigger_variants')
        cfg['m3_trigger_repeats']=settings.get('trigger_repeats',1)
        cfg['m3_device_comparison']=bool(settings.get('device_comparison'))
        cfg['m3_static_q']=settings.get('static_q')
        cfg['m3_event_dedup_comparison']=bool(settings.get('event_dedup_comparison'))
    resume=cfg.get('m3_resume_plan')
    preflight_tasks=resume['remaining_tasks'] if resume else settings['calibration_tasks']
    environment_context=compiled_environments
    if cfg.get('m4_precompiled_environments'):
        from perceptbudget.m4_acceptance import precompiled_environments
        environment_context=precompiled_environments
    with environment_context(directory, preflight_tasks, config) as cache:
        record = resident_quality(cfg, directory, 'full', cleanup_gate=cleanup_gate,
                                  task_plan=[tuple(t) for t in settings['calibration_tasks']], record_only=True)
    if cfg.get('m5_initial_state_indices') is not None and not cfg.get('m5_retain_trial_artifacts', True):
        return dict(status=record['status'], episodes=record['episodes'])
    reports = [json.loads(Path(e['action_events']).read_text()) for e in record['episodes']]
    result = summarize(directory, reports, model_loads=record['model_loads'],
                       suffix_loads=record['suffix_loads'], episodes=record['episodes'])
    if resume:
        result.update(resume_source=resume['source'],reused_episodes=len(resume['episodes']),
            retested_original_episodes=resume.get('retested_original_episodes',[]),
            total_model_loads=resume['previous_model_loads']+record['model_loads'])
    result['environment_cache'] = cache
    result['mode'] = settings.get('mode','record_only')
    result['policy_changed'] = result['mode'] != 'record_only'
    result['clocks_changed'] = result['mode'] == 'deadline_dvfs'
    if record.get('diagnostic_status')=='not_applicable':
        result.update(diagnostic_status='not_applicable',skipped_episodes=record['skipped_episodes'],
            scope='Baseline completed; no comparable target, so the intervention was not run')
    if 'paired_bootstrap_audit' in record:
        result['paired_bootstrap_audit']=record['paired_bootstrap_audit']
    if 'open_probe_prefix_audit' in record:
        result['open_probe_prefix_audit']=record['open_probe_prefix_audit']
        result['scope']='Retrospective one-event ablation, not a general online skip policy'
    if settings.get('dvac_paired'):
        result['comparison'] = list(comparison_variants(cfg))
    if settings.get('margin_scan'):
        from perceptbudget.m3_margin import summarize_scan
        result['margin_scan']=summarize_scan(directory,record)
    if settings.get('formal_comparison'):
        from perceptbudget.m3_comparison import summarize_comparison
        result['paired_bootstrap_audit']=record['paired_bootstrap_audit']
        result['formal_summary']=summarize_comparison(directory,record,screen=settings.get('comparison_screen',False))
    _write_json_atomically(Path(directory)/'summary.json', result)
    return result


class DeadlineRuntime:
    """Action hints and denoising variance select time; RTC owns alignment."""
    def __init__(self, config):
        self.settings = config['m3_timing']
        self.fast_selection=bool(config.get('m3_fast_enabled'))
        self.refresh_interval=config.get('m3_max_refresh_interval')
        self.core_refresh_policy=config.get('m3_core_refresh_policy')
        self.core_refresh_window_steps=config.get('m3_core_refresh_window_steps',10)
        self.ordinary_point_dedup = (
            config.get('m3_core_refresh_ordinary_point_dedup',True) if self.core_refresh_policy else True)
        if self.core_refresh_policy:
            from perceptbudget.core_refresh import validate
            validate(config)
        allowed_intervals=(20,30,50) if config.get('m3_ordinary_turn_policy')=='context_v1' or self.core_refresh_policy else (30,)
        if self.refresh_interval is not None and (type(self.refresh_interval) is not int or self.refresh_interval not in allowed_intervals or self.fast_selection):
            raise ValueError('Refresh interval experiment requires Full-only and a supported interval')
        self.phase_refresh=bool(config.get('m3_phase_refresh'))
        self.refresh_phase=None
        if self.phase_refresh and self.fast_selection:raise ValueError('Phase refresh experiment requires M3 without Fast')
        self.first_refresh_step=config.get('m3_first_refresh_step')
        if self.first_refresh_step is not None and (type(self.first_refresh_step) is not int or self.first_refresh_step!=30 or self.fast_selection):
            raise ValueError('First-refresh experiment requires M3 without Fast and step30')
        self.fast_full_only=bool(config.get('m3_fast_full_only',False))
        self.fast_reserve_full=bool(config.get('m3_fast_reserve_full',False))
        self.fast_advance=bool(config.get('m3_fast_advance',False))
        self.key_phase_guard=bool(config.get('m3_fast_key_phases',False))
        self.key_phase_response_policy=config.get('m3_key_phase_response_policy')
        self.key_phase_response_enabled=self.key_phase_guard and self.key_phase_response_policy=='full_once_v1'
        if self.key_phase_guard and not self.fast_advance:raise ValueError('Key phases require V4 Fast policy')
        self.events_config = EventConfig(**config['m3_events'])
        self.times = FullServiceTimes(config['m3_service_samples'],
                                     probability=self.settings['service_quantile'])
        for seconds in config.get('m3_recovery_samples',[]):
            self.times.observe('recovery',seconds)
        self.margin = SafetyMargin(initial=self.settings['safety_margin_seconds'],
            floor=0. if config.get('m3_margin_scan') else .02)
        self.fast_cost_model=config.get('m3_fast_cost_model')
        self.fast_last_mode='Full'
        self.fast_quiet_since=0.
        if self.fast_selection:
            self.fast_times=FullServiceTimes({h:self.fast_cost_model['service']['Fast'][h]['samples_seconds']
                for h in ('hot','short','long')},probability=self.settings['service_quantile'])
        if config.get('m3_fast_selective416'):
            values=config['m3_fast_service_calibration_seconds']
            # Warm probe excludes low->high recovery and commit polling. Use
            # the existing observed Full recovery overhead as an initial prior;
            # subsequent416 recovery samples are measured by committed().
            overhead=max(0.,self.times.estimate('recovery')-self.times.estimate('hot'))
            for history in ('hot','short','long'):
                self.fast_times.samples[history].clear()
                for seconds in values:self.fast_times.observe(history,seconds+(overhead if history!='hot' else 0.))
        self.initial_period = config['rtc_initial_control_period_seconds']
        self.horizon = config.get('H')
        self.events, self.chunks, self.plan = [], {}, None
        self.covered_events = []
        self.open_probe=config.get('m3_open_probe_plan')
        self.open_probe_applied=None
        self.event_coverage_mode=config.get('m3_event_coverage_mode','event_only')
        if self.event_coverage_mode not in ('event_only','shared_refresh'):
            raise ValueError('Unknown action-event coverage policy')
        self.mode = config['m3_scheduler_mode']
        self.dvfs_policy=config.get('m3_dvfs_policy','joint')
        if self.dvfs_policy not in ('joint','independent'):
            raise ValueError('Unknown device preparation policy')
        self.signal_policy=config.get('m3_signal_policy','earliest')
        self.latest_signal_event=None
        if self.signal_policy not in ('earliest','latest'):
            raise ValueError('Unknown signal combination policy')
        self.dvac_enabled = bool(config.get('m3_dvac_enabled'))
        self.action_events_enabled = bool(config.get('m3_action_events_enabled',True))
        self.critical_forecast_version=config.get('m3_critical_forecast')
        if self.critical_forecast_version not in (None,'remaining_v1'):
            raise ValueError('Unknown critical forecast version')
        if self.critical_forecast_version and (self.fast_selection or self.dvac_enabled or not self.action_events_enabled):
            raise ValueError('Remaining-action forecast requires Full and action cues only')
        self.phase_event_source=config.get('m3_phase_event_source')
        if self.phase_event_source not in (None,'remaining_v1','remaining_v2'):
            raise ValueError('Unknown phase event source')
        if self.phase_event_source and (self.critical_forecast_version!='remaining_v1' or not (self.phase_refresh or self.core_refresh_policy)):
            raise ValueError('Shared phase events require remaining_v1 and phase refresh')
        self.phase_coverage_memory=config.get('m3_phase_coverage_memory')
        if self.phase_coverage_memory not in (None,'all_active_v1'):
            raise ValueError('Unknown phase coverage memory')
        if self.phase_coverage_memory and self.phase_event_source!='remaining_v2':
            raise ValueError('Active phase memory requires typed remaining_v2 coverage')
        self.refresh_phase_history=[]
        self.event_identity=config.get('m3_event_identity')
        if self.event_identity not in (None,'turn_direction_v1'):
            raise ValueError('Unknown event identity version')
        if self.event_identity and self.phase_coverage_memory!='all_active_v1':
            raise ValueError('Turn identity requires active typed phase history')
        self.ordinary_turn_policy=config.get('m3_ordinary_turn_policy')
        if self.ordinary_turn_policy not in (None,'context_v1'):
            raise ValueError('Unknown ordinary turn policy')
        if self.ordinary_turn_policy and self.event_identity!='turn_direction_v1':
            from perceptbudget.core_refresh import TURN_POLICY,TURN_CONSISTENCY_POLICY
            if self.core_refresh_policy not in (TURN_POLICY,TURN_CONSISTENCY_POLICY):
                raise ValueError('Ordinary turns require directional event identity or the explicit standalone core-turn experiment')
        self.feedback_policy=config.get('m3_feedback_policy')
        self.feedback_minimum=config.get('m3_feedback_minimum_steps',20)
        self.prediction_consistency_enabled=bool(config.get('m3_prediction_consistency_enabled',True))
        self.full_approach_delta=config.get('m3_full_approach_delta')
        if self.full_approach_delta is not None and (self.ordinary_turn_policy!='context_v1'
                or not math.isfinite(self.full_approach_delta) or not 0<self.full_approach_delta<1):
            raise ValueError('Full approach requires simplified turns and an increase between0 and1')
        if self.feedback_policy not in (None,'overlap_pacing_v1','overlap_pacing_v2','overlap_pacing_v3'):
            raise ValueError('Unknown feedback refresh policy')
        if self.feedback_policy and (self.ordinary_turn_policy!='context_v1'
                or type(self.feedback_minimum) is not int or not 1<=self.feedback_minimum<self.horizon):
            raise ValueError('Feedback refresh requires simplified Full and a valid minimum interval')
        self.action_signal_settings=config.get('m3_action_signal_settings')
        self.action_signal_directory=None
        self.gripper_lift_feedback=bool((self.action_signal_settings or {}).get('gripper_lift_feedback'))
        self.post_close_enabled=bool((self.action_signal_settings or {}).get('post_close_feedback') or self.gripper_lift_feedback)
        self.post_close_cap=None
        self.latest_feedback_observation=-1
        self.critical_freshness_age=(self.action_signal_settings or {}).get('critical_freshness_max_age_steps')
        self.critical_freshness_wait_steps=(self.action_signal_settings or {}).get('critical_freshness_max_wait_steps',0)
        self.critical_freshness_correction_steps=(self.action_signal_settings or {}).get('critical_freshness_correction_steps',0)
        self.critical_freshness_used=[]
        self._skip_critical_freshness=False
        if self.action_signal_settings is not None:
            from perceptbudget.action_signal_experiment import validate
            validate(self.action_signal_settings)
            if self.feedback_policy not in ('overlap_pacing_v2','overlap_pacing_v3') and not self.core_refresh_policy:
                raise ValueError('Budgeted action signals require the existing energy-refresh path')
        self.ignore_turn = bool(config.get('m3_ignore_turn',False))
        self.merge_gap=config.get('m3_merge_slowdown_steps')
        if self.merge_gap is not None and (type(self.merge_gap) is not int or self.merge_gap<1):
            raise ValueError('Use a positive integer event gap')
        self.merged_slowdowns=[]
        self.clocks = None
        self.recovering_plan = None

    def start_clocks(self, directory):
        self.action_signal_directory=Path(directory)
        if self.mode == 'deadline_dvfs':
            self.clocks = RuntimeClocks(directory)
            self.clocks.__enter__()

    def stop_clocks(self):
        if self.clocks is not None:
            self.clocks.close()

    def requested(self, request):
        if self.critical_freshness_age and self.plan and self.plan.get('critical_freshness'):
            self.critical_freshness_used.append(dict(self.plan['critical_freshness'],
                supplemental_observation_step=request['observation_step']))
        if self.post_close_enabled:
            self.latest_feedback_observation=request['observation_step']
        if self.fast_advance and request.get('m3_fast_choice',{}).get('mode')=='Fast' and self.recovering_plan is None:
            raise RuntimeError('Fast requires LOW Continue followed by recovery; hot Fast forbidden')
        if request['observation_step'] and self.plan:
            request['m3_timing'] = dict(self.plan)
            request['m3_timing']['actual_request_monotonic'] = request['observation_monotonic']
            if self.recovering_plan is not None:
                request['m3_timing']['service_start_monotonic'] = self.clocks.last_change['command_monotonic']
                request['m3_timing']['history'] = 'recovery'
                request['m3_timing']['actual_low_dwell_seconds'] = self.clocks.last_change.get('low_dwell_seconds')
                self.recovering_plan = None

    def committed(self, request, commit):
        self.latest_signal_event=None
        pid, origin = request['prediction_id'], request['observation_step']
        if self.fast_selection:
            self.fast_last_mode=request['m3_fast_choice']['mode']
            self.fast_quiet_since=request.get('ready_monotonic',commit['commit_monotonic'])
        previous=max(self.chunks,default=None)
        self.chunks[pid] = dict(origin=origin, observation=request['observation_monotonic'],
            previous_prediction_id=previous,
            context_mode=request.get('m3_fast_choice',{}).get('mode','Full'))
        if self.core_refresh_policy:
            self.chunks[pid]['phase_actions']=request['actions']
            self.chunks[pid]['refresh_phases']=[]
        if self.phase_refresh:
            from perceptbudget.key_phases import absolute_intervals
            if getattr(self,'phase_event_source',None):
                self.chunks[pid]['phase_actions']=request['actions']
                self.chunks[pid]['refresh_phases']=[]
            else:
                self.chunks[pid]['refresh_phases']=absolute_intervals(request['actions'],origin,self.events_config)
            response=request.get('m3_timing',{}).get('refresh_phase_response')
            if response and commit['commit_step']<response['stop_step']:
                self.refresh_phase=dict(response,completed_prediction_id=pid,
                    completed_step=commit['commit_step'])
                if self.phase_coverage_memory:
                    self.refresh_phase_history.append(self.refresh_phase)
        if getattr(self,'key_phase_guard',False):
            from perceptbudget.key_phases import absolute_intervals
            self.chunks[pid]['key_phases']=absolute_intervals(request['actions'],origin,self.events_config)
        signal=request.get('dvac',{})
        prefix=signal.get('prefix_actions') if self.dvac_enabled else None
        self.chunks[pid]['dvac_step']=origin+prefix if prefix is not None else None
        self.events = [dict(e, target_step=origin+e['offset'], prediction_id=pid)
                       for e in detect_events(request['actions'], self.events_config,
                           start_offset=max(0,commit['commit_step']-origin))
                       if not (self.ignore_turn and e['kind']=='turn')] if self.action_events_enabled else []
        self.merged_slowdowns=[]
        if self.merge_gap is not None:
            self.events,self.merged_slowdowns=merge_nearby_slowdowns(self.events,self.merge_gap)
        if self.open_probe is not None and pid==self.open_probe['prediction_id']:
            plan=self.open_probe
            matches=[e for e in self.events if e['kind']==plan['kind'] and e['target_step']==plan['target_step']]
            if (self.open_probe_applied is not None or plan['kind'] not in ('gripper_open','slowdown')
                    or origin!=plan['observation_step'] or commit['commit_step']!=plan['commit_step'] or len(matches)!=1):
                raise RuntimeError('Open probe context changed before intervention; do not count as task failure')
            self.events=[e for e in self.events if e is not matches[0]]
            self.open_probe_applied={k:plan[k] for k in ('prediction_id','commit_step','target_step','kind')}
        timing = request.get('m3_timing')
        if timing:
            if timing.get('key_phase_response') and request.get('m3_fast_choice',{}).get('mode')=='Full':
                timing['key_phase_response_completed']=dict(prediction_id=pid,commit_step=commit['commit_step'],commit_monotonic=commit['commit_monotonic'])
            service_start = timing.get('service_start_monotonic',request['observation_monotonic'])
            actual = commit['commit_monotonic']-service_start
            timing['actual_service_seconds'] = actual
            timing['arrival_lateness_seconds'] = max(0.,commit['commit_monotonic']-timing['deadline'])
            critical=timing.get('critical_step')
            if self.event_coverage_mode=='event_only':
                # Frozen pre-optimization policy, retained only for paired tests.
                if (timing['reason']=='action_event' and (not timing['arrival_lateness_seconds']
                        or self.feedback_policy in ('overlap_pacing_v2','overlap_pacing_v3') or self.core_refresh_policy)
                        and commit['commit_step'] <= timing['critical_step']):
                    self.covered_events.extend(dict(kind=kind,target_step=timing['critical_step'])
                        for kind in timing['candidate_event_kinds'])
            elif (self.action_events_enabled and critical is not None
                    and origin <= commit['commit_step'] <= critical):
                # A variance/buffer-triggered refresh can also cover an action
                # event. Its own (earlier) deadline is not the event deadline.
                # Only match a transition still present near the old forecast;
                # changed direction or a larger shift must remain eligible.
                self.covered_events.extend(dict(kind=kind,target_step=critical)
                    for kind in timing.get('candidate_event_kinds',[])
                    if any(e['kind']==kind and abs(e['target_step']-critical)<=self.events_config.match_steps
                           for e in self.events))
            if self.settings.get('margin_updates'):
                timing['margin_update'] = self.margin.observe(predicted=timing['service_seconds'],actual=actual,
                    start_lateness=max(0.,service_start-timing['latest_start']))
            if not self.fast_selection or request.get('m3_fast_choice',{}).get('mode')=='Full':
                self.times.observe(timing.get('history','hot'), actual)
            else:
                self.fast_times.observe(timing.get('history','hot'), actual)

    def admitted(self, item, step, now):
        if item is None:
            return False
        chunk = self.chunks[item[1]]
        age_limit=self.settings['maximum_observation_age_seconds']
        return (step < chunk['origin']+self.settings['maximum_action_offset'] and
                (age_limit is None or now < chunk['observation']+age_limit))

    def decide(self, *, now, step, queue, rows, inflight, rtc_delay_steps=None):
        item = queue.get(step)
        intervals = [b['action_start_monotonic']-a['action_start_monotonic']-b.get('critical_wait_seconds',0.)
                     for a,b in zip(rows[-17:], rows[-16:])] if len(rows)>=17 else [
                         b['action_start_monotonic']-a['action_start_monotonic']-b.get('critical_wait_seconds',0.) for a,b in zip(rows,rows[1:])]
        period = median(intervals) if intervals else self.initial_period
        end = step
        while end in queue and self.admitted(queue[end],end,now):
            end += 1
        current = self.chunks[item[1]] if item is not None else None
        forecast_proof=None
        if getattr(self,'critical_forecast_version',None) and current is not None:
            from perceptbudget.critical_forecast import forecast
            forecast_proof=current.get('critical_forecast')
            if forecast_proof is None:
                past=rows[-self.events_config.confirm_steps:]
                result=forecast([queue[i][0] for i in range(step,end)],
                    previous_actions=[r['action'] for r in past],current_step=step,now=now,
                    control_period=period,config=self.events_config)
                forecast_proof=dict(version=self.critical_forecast_version,prediction_id=item[1],
                    source_step=step,source_monotonic=now,source_period_seconds=period,
                    history_steps=[r['step'] for r in past],result=result)
                current['critical_forecast']=forecast_proof
                if getattr(self,'phase_event_source',None):
                    from perceptbudget.key_phases import intervals_for_timing
                    current['refresh_phases']=intervals_for_timing(current['phase_actions'],
                        current['origin'],self.events_config,dict(
                            phase_event_source=self.phase_event_source,critical_forecast=forecast_proof))
                if getattr(self,'ordinary_turn_policy',None):
                    from perceptbudget.event_identity import review_ordinary_turn
                    current['ordinary_turn_review']=[review_ordinary_turn(dict(e,prediction_id=item[1]),
                        actions=current['phase_actions'],origin=current['origin'],source_step=step,
                        history={r['step']:r['action'] for r in past},phases=current['refresh_phases'],
                        events=result['events'],config=self.events_config,approach_delta=self.full_approach_delta)
                        for e in result['events'] if e['kind']=='turn']
            # Targets stay fixed while this predicted chunk is active. Moving
            # the history window each tick would slide gradual-motion targets.
            self.events=[dict(e,prediction_id=item[1]) for e in forecast_proof['result']['events']
                         if not (self.ignore_turn and e['kind']=='turn')]
        tolerance = self.events_config.match_steps
        self.covered_events = [e for e in self.covered_events if e['target_step']+tolerance>=step]
        visible = [e for e in self.events if step <= e['target_step'] < end]
        candidates = list(visible)
        if self.ordinary_point_dedup:
            candidates = [e for e in visible if not any(c['kind']==e['kind'] and
                          abs(c['target_step']-e['target_step'])<=tolerance for c in self.covered_events)]
        phase_suppressed=[];identity_reviews=[];coverages=[]
        if self.phase_refresh:
            from perceptbudget.critical_wait import covered_by_phase
            if self.refresh_phase and step>=self.refresh_phase['stop_step']:self.refresh_phase=None
            coverages=[self.refresh_phase] if self.refresh_phase else []
            if self.phase_coverage_memory:
                # Keep each completed response until its original end. A later
                # response of another kind must not erase it or extend it.
                self.refresh_phase_history=[p for p in self.refresh_phase_history if step<p['stop_step']]
                coverages=self.refresh_phase_history
            phase_suppressed=[dict(e) for e in candidates if any(covered_by_phase(e,p) for p in coverages)]
            if self.event_identity:
                from perceptbudget.event_identity import review_turn
                retained=[]
                for event in phase_suppressed:
                    if event['kind']=='turn':
                        review=review_turn(event,coverages,self.chunks,self.events_config)
                        identity_reviews.append(review)
                        if not review['same_event']:continue
                    retained.append(event)
                phase_suppressed=retained
            candidates=[e for e in candidates if e not in phase_suppressed]
        ordinary_suppressed=[]
        if getattr(self,'ordinary_turn_policy',None) and current is not None:
            restored={(r['prediction_id'],r['target_step']) for r in identity_reviews if not r['same_event']}
            ordinary={r['target_step'] for r in current['ordinary_turn_review'] if r['ordinary']}
            ordinary_suppressed=[dict(e) for e in candidates if e['kind']=='turn'
                and e['target_step'] in ordinary and (e['prediction_id'],e['target_step']) not in restored]
            candidates=[e for e in candidates if e not in ordinary_suppressed]
        core_suppressed=[]
        if self.core_refresh_policy and current is not None:
            from perceptbudget.core_refresh import review
            if 'core_refresh_review' not in current:
                response=self.times.estimate('recovery')
                if hasattr(self,'low_histories'):
                    medium=max(percentile(v,self.settings['service_quantile']) for v in self.low_histories.values())
                    response=max(response,medium+period+getattr(self,'transitions',{}).get('medium_seconds',0.))
                current['core_refresh_review']=review(forecast_proof['result']['events'],
                    prediction_id=item[1],origin=current['origin'],source_step=forecast_proof['source_step'],
                    period=forecast_proof['source_period_seconds'],response_seconds=response,
                    margin_seconds=self.margin.seconds,policy=self.core_refresh_policy,
                    window_steps=self.core_refresh_window_steps,
                    ordinary_point_dedup=self.ordinary_point_dedup)
            ignored={(e['kind'],e['target_step']) for e in current['core_refresh_review']['events'] if e['suppress']}
            core_suppressed=[dict(e) for e in candidates if (e['kind'],e['target_step']) in ignored]
            candidates=[e for e in candidates if e not in core_suppressed]
        consistency_suppressed=[]
        from perceptbudget.core_refresh import TURN_CONSISTENCY_POLICY
        if self.core_refresh_policy==TURN_CONSISTENCY_POLICY and current is not None:
            if 'forecast_consistency_review' not in current:
                from perceptbudget.feedback_refresh import review_prediction_consistency
                reference_id=current['previous_prediction_id'];reference=self.chunks.get(reference_id)
                proof=reference.get('critical_forecast') if reference else None
                reference=(dict(prediction_id=reference_id,origin=reference['origin'],
                    actions=reference['phase_actions'],events=proof['result']['events']) if proof else None)
                current['forecast_consistency_review']=review_prediction_consistency(
                    forecast_proof['result']['events'],prediction_id=item[1],origin=current['origin'],
                    source_step=forecast_proof['source_step'],actions=current['phase_actions'],
                    reference=reference,config=self.events_config)
            ignored={(e['kind'],e['target_step']) for e in current['forecast_consistency_review']['events'] if e['suppress']}
            consistency_suppressed=[dict(e) for e in candidates if (e['kind'],e['target_step']) in ignored]
            candidates=[e for e in candidates if e not in consistency_suppressed]
        feedback_suppressed=[]
        if self.feedback_policy and current is not None:
            if 'feedback_review' not in current:
                from perceptbudget.feedback_refresh import review_cues
                reference_id=current['previous_prediction_id']
                reference=self.chunks.get(reference_id)
                proof=reference.get('critical_forecast') if reference else None
                reference=(dict(prediction_id=reference_id,origin=reference['origin'],
                    actions=reference['phase_actions'],events=proof['result']['events']) if proof else None)
                response=self.times.estimate('recovery')
                if hasattr(self,'low_histories'):
                    medium=max(percentile(v,self.settings['service_quantile']) for v in self.low_histories.values())
                    response=max(response,medium+period+getattr(self,'transitions',{}).get('medium_seconds',0.))
                current['feedback_review']=review_cues(forecast_proof['result']['events'],
                    prediction_id=item[1],origin=current['origin'],source_step=forecast_proof['source_step'],
                    period=forecast_proof['source_period_seconds'],response_seconds=response,
                    margin_seconds=self.margin.seconds,minimum_steps=self.feedback_minimum,
                    actions=current['phase_actions'],reference=reference,config=self.events_config,policy=self.feedback_policy,
                    prediction_consistency_enabled=self.prediction_consistency_enabled,
                    full_approach_steps=([r['target_step'] for r in current['ordinary_turn_review']
                        if r.get('full_approach',{}).get('requires_full')] if self.full_approach_delta is not None else None))
            ignored={(e['kind'],e['target_step']) for e in current['feedback_review']['events'] if e['suppress']}
            feedback_suppressed=[dict(e) for e in candidates if (e['kind'],e['target_step']) in ignored]
            candidates=[e for e in candidates if e not in feedback_suppressed]
        signal_packet=None
        if self.action_signal_settings is not None and current is not None:
            from perceptbudget.action_signal_experiment import prepare, apply_candidate, observe_execution
            signal_packet=current.get('action_signal_packet')
            if signal_packet is None:
                old=self.chunks.get(current['previous_prediction_id'])
                reference=(dict(origin=old['origin'],actions=old['phase_actions']) if old else None)
                at=forecast_proof['source_step']
                window_review=current['core_refresh_review' if self.core_refresh_policy else 'feedback_review']
                signal_packet=prepare(actions=current['phase_actions'],origin=current['origin'],
                    source_step=at,history={r['step']:r['action'] for r in rows
                        if at-self.events_config.confirm_steps<=r['step']<at},
                    reference=reference,config=self.events_config,settings=self.action_signal_settings,
                    period=forecast_proof['source_period_seconds'],
                    response_seconds=window_review['response_seconds'],
                    margin_seconds=self.margin.seconds,prediction_count=len(self.chunks),
                    covered_phases=coverages,covered_events=self.covered_events)
                signal_packet['prediction_id']=item[1]
                signal_packet['execution_feedback']=observe_execution(rows[-self.feedback_minimum:])
                current['action_signal_packet']=signal_packet
                if self.action_signal_directory is not None:
                    # Full feature rows are written ONCE per chunk, not copied
                    # into every control-tick decision or image archive.
                    with (self.action_signal_directory/'action_signals.jsonl').open('a') as stream:
                        stream.write(json.dumps(signal_packet,allow_nan=False)+'\n')
            candidates=apply_candidate(candidates,packet=signal_packet,step=step,end=end,
                prediction_id=item[1],covered=self.covered_events,tolerance=tolerance,period=period)
        freshness=None
        if (self.critical_freshness_age and not self._skip_critical_freshness
                and not inflight and current is not None):
            from perceptbudget.critical_freshness import propose
            self.critical_freshness_used=[p for p in self.critical_freshness_used if step<p['stop_step']]
            freshness=propose(events=visible,candidates=candidates,phases=coverages,
                covered=self.covered_events,used=self.critical_freshness_used,
                ordinary_turns={r['target_step'] for r in current.get('ordinary_turn_review',[]) if r['ordinary']},
                observation_step=current['origin'],step=step,end=end,prediction_id=item[1],
                maximum_age=self.critical_freshness_age,tolerance=tolerance)
            if freshness:
                key=(freshness['kind'],freshness['target_step'])
                candidates.append(next(e for e in visible if (e['kind'],e['target_step'])==key))
                phase_suppressed=[e for e in phase_suppressed if (e['kind'],e['target_step'])!=key]
                feedback_suppressed=[e for e in feedback_suppressed if (e['kind'],e['target_step'])!=key]
        fast_window=None
        ignored_events=[]
        if self.fast_selection and current is not None:
            # Freeze once per committed chunk: never slide the exclusion window
            # forward on every tick and swallow a previously actionable event.
            fast_window=current.get('fast_execution_window')
            if fast_window is None:
                seconds=self.times.estimate('recovery')+self.margin.seconds
                fast_window=dict(prediction_id=item[1],start_step=step,start_monotonic=now,
                    full_recovery_seconds=seconds-self.margin.seconds,
                    margin_seconds=self.margin.seconds,period_seconds=period,
                    end_step=step+math.ceil(seconds/period-1e-9))
                current['fast_execution_window']=fast_window
            ignored_events=[dict(e) for e in candidates if e['target_step']<=fast_window['end_step']]
            candidates=[e for e in candidates if e['target_step']>fast_window['end_step']]
        critical = min((e['target_step'] for e in candidates), default=None)
        critical_kinds=sorted({e['kind'] for e in candidates if e['target_step']==critical})
        if self.signal_policy=='latest':
            if self.latest_signal_event is None and critical is not None:
                self.latest_signal_event=dict(step=critical,kinds=critical_kinds)
            if self.latest_signal_event is not None:
                critical=self.latest_signal_event['step']
                critical_kinds=self.latest_signal_event['kinds']
        recovery = self.clocks is not None and (self.clocks.profile!='baseline' or self.clocks.pending is not None)
        age_limit=self.settings['maximum_observation_age_seconds']
        budget_history='recovery' if recovery and self.dvfs_policy=='joint' else 'hot'
        phase_response=None
        if getattr(self,'key_phase_response_enabled',False) and current is not None:
            from perceptbudget.key_phases import full_response
            phase_response=full_response(current.get('key_phases',[]),step=step,
                prediction_id=item[1],mode=current.get('context_mode',self.fast_last_mode))
        plan = timing_plan(now=now,step=step,buffer_end_step=end,period=period,
            critical_step=critical,
            dvac_step=current.get('dvac_step') if current else None,
            observation_deadline=current['observation']+age_limit if current and age_limit is not None else None,
            service_seconds=self.times.estimate(budget_history),margin_seconds=self.margin.seconds,
            signal_policy=self.signal_policy,key_phase_step=phase_response['target_step'] if phase_response else None)
        rtc_latest_submit=None
        rtc_guard_steps=None
        rtc_latest_start=None
        if not inflight and current is not None and rtc_delay_steps is not None:
            if (type(rtc_delay_steps) is not int or self.horizon is None
                    or not 0<=rtc_delay_steps<=self.horizon):
                raise ValueError('Invalid RTC step delay or missing model horizon')
            rtc_latest_submit=current['origin']+self.horizon-rtc_delay_steps
            # A LOW->HIGH acknowledgement is consumed on a later control tick.
            # This is a submission constraint, separate from result arrival.
            rtc_guard_steps=(1 if recovery else 0)+math.ceil(self.margin.seconds/period-1e-9)
            rtc_latest_start=now+(rtc_latest_submit-step-rtc_guard_steps)*period
        self.plan = dict(asdict(plan), admitted_remaining_actions=end-step,
                         decision_monotonic=now,
                         estimated_control_period_seconds=period, critical_step=critical,
                         dvac_step=current.get('dvac_step') if current else None,
                         action_events_enabled=self.action_events_enabled, dvac_enabled=self.dvac_enabled,
                         inflight=inflight, path='low_continue_recovery' if recovery else 'high_frequency',
                         current_profile=self.clocks.profile if self.clocks else 'baseline',
                         covered_event_count=len(self.covered_events),
                         event_coverage_mode=self.event_coverage_mode,
                         signal_policy=self.signal_policy,
                         dvfs_policy=self.dvfs_policy,service_budget_history=budget_history,
                         merged_slowdowns=self.merged_slowdowns,
                         diagnostic_open_probe=self.open_probe_applied,
                         suppressed_event_count=len(visible)-sum(e['kind']!='action_revision' for e in candidates),
                         candidate_event_kinds=critical_kinds)
        if forecast_proof is not None:
            self.plan.update(critical_forecast=forecast_proof,
                critical_time_monotonic=now+(critical-step)*period if critical is not None else None)
            if getattr(self,'phase_event_source',None):
                self.plan['phase_event_source']=self.phase_event_source
        if getattr(self,'ordinary_turn_policy',None) and current is not None:
            self.plan.update(ordinary_turn_policy=self.ordinary_turn_policy,
                ordinary_turn_review=current['ordinary_turn_review'],
                ordinary_turn_suppressed=ordinary_suppressed)
            if self.full_approach_delta is not None:
                self.plan['full_approach_target_steps']=[r['target_step'] for r in current['ordinary_turn_review']
                    if r.get('full_approach',{}).get('requires_full')]
        if self.feedback_policy and current is not None:
            self.plan.update(feedback_review=current['feedback_review'],feedback_suppressed=feedback_suppressed)
        if self.core_refresh_policy and current is not None:
            self.plan.update(core_refresh_review=current['core_refresh_review'],core_refresh_suppressed=core_suppressed)
        if self.core_refresh_policy==TURN_CONSISTENCY_POLICY and current is not None:
            self.plan.update(forecast_consistency_review=current['forecast_consistency_review'],
                forecast_consistency_suppressed=consistency_suppressed)
        if signal_packet is not None:
            self.plan['action_signal_review']=signal_packet['review']
            self.plan['action_signal_added']=any(e['kind']=='action_revision' for e in candidates)
            self.plan['action_signal_activation_step']=signal_packet.get('activation_step')
        if freshness:
            self.plan['critical_freshness']=freshness
        if self.phase_refresh:
            response=next((p for p in current.get('refresh_phases',[]) if p['end_observed']
                and critical is not None and p['start_step']<=critical<p['stop_step']),None) if current else None
            self.plan.update(refresh_phase_covered=self.refresh_phase,
                refresh_phase_suppressed=phase_suppressed,
                refresh_phase_response=dict(start_step=response['start_step'],stop_step=response['stop_step'],
                    source_prediction_id=item[1],target_step=critical,kinds=critical_kinds) if response and self.plan['reason']=='action_event' else None)
            if self.phase_coverage_memory:
                self.plan['refresh_phase_history']=list(self.refresh_phase_history)
            if self.event_identity:
                self.plan['refresh_phase_identity_review']=identity_reviews
            if getattr(self,'phase_event_source',None)=='remaining_v2' and self.plan['refresh_phase_response']:
                self.plan['refresh_phase_response']['event_source']='remaining_v2'
        if getattr(self,'key_phase_response_enabled',False):
            self.plan.update(key_phase_response_policy=self.key_phase_response_policy,key_phase_response=phase_response)
        if getattr(self,'key_phase_guard',False) and current is not None:
            self.plan['fast_phase_guard']=dict(prediction_id=item[1],horizon=self.settings['maximum_action_offset'],
                intervals=current.get('key_phases',[]))
        if self.fast_selection:
            self.plan.update(fast_policy='m3_service_ledger_fast_advance_v4' if self.fast_advance else 'm3_full_fast_execution_window_v3',
                fast_full_only=self.fast_full_only,
                minimum_low_idle_seconds=self.settings.get('minimum_low_idle_seconds',.2),
                fast_reserve_full=self.fast_reserve_full,
                fast_full_reserve_service_seconds=self.times.estimate('recovery'),
                fast_execution_window=fast_window,fast_ignored_events=ignored_events)
        self.plan.update(rtc_delay_steps=rtc_delay_steps,rtc_latest_submit_step=rtc_latest_submit,
                         rtc_submit_guard_steps=rtc_guard_steps,start_constraint='service_deadline')
        if rtc_latest_start is not None and rtc_latest_start<self.plan['latest_start']:
            self.plan.update(latest_start=rtc_latest_start,wait_seconds=max(0.,rtc_latest_start-now),
                             start_now=rtc_latest_start<=now,start_constraint='rtc_prefix')
        periodic=getattr(self,'refresh_interval',None)
        if (current is not None and not inflight and (periodic is not None or
                self.first_refresh_step is not None and item[1]==0 and critical is None)):
            # This caps request submission, not result arrival. Start recovery
            # one control tick earlier; do not subtract Full inference again.
            recovery_ticks=1 if recovery else 0
            request_step=current['origin']+periodic if periodic is not None else self.first_refresh_step
            cap=now+(request_step-step-recovery_ticks)*period
            self.plan['first_refresh_cap']=dict(request_step=request_step,
                recovery_ticks=recovery_ticks,latest_start=cap)
            if periodic is not None:
                # Keep the legacy cap field consumed by frequency selection.
                self.plan['first_refresh_cap'].update(scope='every_observation',
                    source_prediction_id=item[1],observation_step=current['origin'],interval_steps=periodic)
            if cap<self.plan['latest_start']:
                self.plan.update(latest_start=cap,wait_seconds=max(0.,cap-now),
                    start_now=cap<=now,start_constraint='first_refresh')
        if self.post_close_enabled and current is not None:
            from perceptbudget.post_close_feedback import request_cap,saturated_lift_warning
            warning=None
            if self.gripper_lift_feedback:
                upcoming=[queue[s][0] for s in range(step,step+self.events_config.confirm_steps) if s in queue]
                warning=saturated_lift_warning(rows,upcoming,self.events_config)
            if not self.gripper_lift_feedback or warning is not None:
                self.post_close_cap=request_cap(self.plan,rows=rows,step=step,
                    observation_step=max(self.latest_feedback_observation,current['origin']),
                    inflight=inflight,config=self.events_config,
                    full_seconds=self.times.estimate('hot'),previous=self.post_close_cap,
                    existing_wait_seconds=2*period if self.gripper_lift_feedback else None)
                if self.post_close_cap is not None and warning is not None:
                    self.post_close_cap.setdefault('gripper_lift_warning',warning)
            else:
                self.post_close_cap=None
            if self.post_close_cap is not None:
                feedback=self.post_close_cap
                recovery_ticks=1 if recovery else 0
                cap=now+(feedback['request_step']-step-recovery_ticks)*period
                existing=self.plan.get('first_refresh_cap',{}).get('latest_start',math.inf)
                if cap<existing:
                    self.plan['first_refresh_cap']=dict(scope='post_close_feedback',
                        request_step=feedback['request_step'],recovery_ticks=recovery_ticks,
                        latest_start=cap,feedback=dict(feedback))
                    if cap<self.plan['latest_start']:
                        self.plan.update(latest_start=cap,wait_seconds=max(0.,cap-now),
                            start_now=cap<=now,start_constraint='first_refresh')
        if self.fast_selection and not inflight and current is not None:
            from perceptbudget.m3_fast_choice import choose_mode
            quiet_since=self.fast_quiet_since
            if self.clocks is not None and self.clocks.last_change:
                quiet_since=max(quiet_since,self.clocks.last_change['observed_match_monotonic'])
            formula=choose_mode(self.plan,observation_step=step,previous_mode=self.fast_last_mode,
                cost_model=self.fast_cost_model,quiet_age_seconds=max(0.,now-quiet_since),
                quantiles={'Full':self.times.estimate(budget_history),'Fast':self.fast_times.estimate('recovery' if self.fast_advance else budget_history)},
                latest_start_cap=rtc_latest_start)
            selected=formula['selected']
            self.plan.update(m3_fast_formula=formula,service_seconds=selected['service_seconds'],
                latest_start=selected['latest_start'],wait_seconds=max(0.,selected['latest_start']-now),
                start_now=selected['latest_start']<=now,start_constraint=selected['start_constraint'],
                deadline_already_unreachable=now+selected['service_seconds']>self.plan['deadline'])
        return self.plan

    def control_clocks(self, decision, *, inflight):
        if self.clocks is None:
            return decision
        self.clocks.poll()
        if inflight:
            if self.clocks.profile!='baseline' or self.clocks.pending is not None:
                raise RuntimeError('Frequency must stay high during Full inference')
            return decision
        if self.recovering_plan is not None:
            if (getattr(self,'key_phase_guard',False)
                    and self.recovering_plan.get('m3_fast_formula',{}).get('mode')=='Fast'
                    and decision.get('m3_fast_formula',{}).get('candidates',[{},{}])[1].get('key_phase_gate',{}).get('allowed') is False):
                self.recovering_plan=None
                return dict(decision,start_now=False,clock_wait=True)
            if self.clocks.profile=='baseline' and self.clocks.pending is None:
                self.plan = dict(self.recovering_plan,start_now=True,wait_seconds=0.,inflight=False)
                return self.plan
            return dict(decision,start_now=False,clock_wait=True)
        if self.clocks.pending is not None:
            return dict(decision,start_now=False,clock_wait=True)
        if self.clocks.profile=='gpu_emc':
            if decision['start_now']:
                self.recovering_plan = dict(decision)
                self.clocks.switch('baseline')
            return dict(decision,start_now=False,clock_wait=decision['start_now'])
        if self.fast_advance and decision.get('m3_fast_formula',{}).get('mode')=='Fast':
            if not decision['start_now']:
                self.clocks.switch('gpu_emc')
            return decision
        recovery_reserve=(self.times.estimate('recovery')-self.times.estimate('hot')) if self.dvfs_policy=='joint' else 0.
        low_wait = decision['latest_start']-decision['decision_monotonic']-recovery_reserve
        if not decision['start_now'] and low_wait >= self.settings['minimum_low_idle_seconds']:
            self.clocks.switch('gpu_emc')
        return decision


class RuntimeClocks:
    """Reuse the tested stdout reader; switch acknowledgements are nonblocking."""
    def __init__(self, directory):
        from perceptbudget.device_clock_screen import Lease
        class OnlineLease(Lease):
            def command(self):
                from perceptbudget.clock_access import helper_command
                return helper_command('runtime','--seconds','120')
        self.lease = OnlineLease('baseline',Path(directory))
        self.lease.duration = 120
        self.lease.path = Path(directory)/'runtime_clocks.jsonl'
        self.profile, self.pending, self.last_change = 'baseline', None, None
        self.last_low = None
        self.changes = 0

    def __enter__(self):
        self.lease.__enter__()
        return self

    def poll(self):
        import queue
        while True:
            try: event = self.lease.lines.get_nowait()
            except queue.Empty: break
            if event.get('status')=='EOF':
                raise RuntimeError('Runtime clock helper exited during task')
            if event.get('status')=='APPLIED':
                if self.pending != event['profile'] or event['request_index'] != self.changes:
                    raise RuntimeError('Runtime frequency acknowledgement mismatch')
                if event['profile'] in ('gpu_emc','deep_idle'):
                    self.last_low = event['observed_match_monotonic']
                elif self.last_low is not None:
                    event['low_dwell_seconds'] = event['command_monotonic']-self.last_low
                self.profile, self.last_change, self.pending = event['profile'], event, None
                self.changes += 1
        self.lease.ensure(1.)

    def switch(self, profile):
        if profile not in ('baseline','gpu_emc') or self.pending is not None:
            raise ValueError('Use a single high/low request')
        self.lease.proc.stdin.write('HIGH\n' if profile=='baseline' else 'LOW\n')
        self.lease.proc.stdin.flush()
        self.pending = profile

    def close(self):
        import time
        until = time.monotonic()+3.
        while self.pending is not None and self.lease.proc.poll() is None:
            self.poll()
            if time.monotonic() >= until:
                self.lease.proc.stdin.close()
                self.lease.finish()
                raise TimeoutError('Clock change did not finish before task cleanup')
            time.sleep(.002)
        if self.lease.proc.stdin and not self.lease.proc.stdin.closed:
            if self.lease.proc.poll() is None:
                self.lease.proc.stdin.write('STOP\n')
                self.lease.proc.stdin.flush()
            self.lease.proc.stdin.close()
        self.lease.finish()


def clock_preflight(directory):
    """Exercise the exact new online protocol before spending time on weights."""
    import time
    clock = RuntimeClocks(directory)
    result = dict(status='running', model_loaded=False, changes=[])
    entered = False
    try:
        clock.__enter__()
        entered = True
        for profile in ('gpu_emc','baseline'):
            clock.switch(profile)
            limit = time.monotonic()+3.
            while clock.pending is not None:
                clock.poll()
                if time.monotonic() >= limit:
                    raise TimeoutError('Online clock preflight acknowledgement timed out')
                time.sleep(.002)
            result['changes'].append(dict(clock.last_change))
        result['status'] = 'completed'
    except BaseException as exc:
        result.update(status='invalid',error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        try:
            if entered:
                clock.close()
                result['restored'] = True
        except BaseException as exc:
            result.update(status='invalid',error=f'{type(exc).__name__}: {exc}')
            raise
        finally:
            _write_json_atomically(Path(directory)/'clock_preflight.json',result)
    return result


def environment_replay(suite, tid, index):
    """Fixed controls for XML/cache parity only; never used as policy actions."""
    entry=index['cells'].get(f'{suite}_task{tid:02d}_q5_actual_history')
    if entry is None:
        if suite!='libero_10':
            raise ValueError('Missing historical preflight source for '+suite)
        actions=[[x,y,0.,0.,0.,0.,-1. if block<2 else 1.]
                 for block,(x,y) in enumerate(((.02,0.),(0.,.02),(-.02,0.),(0.,-.02)))
                 for _ in range(5)]
        return actions,'fixed20-small-motion-cache-parity'
    source=Path(entry['result']['run'])/'rtc/trace.jsonl'
    actions=[]
    with source.open() as stream:
        for line in stream:
            row=json.loads(line)
            if row.get('event')=='control_step':
                actions.append(row['action'])
                if len(actions)==20:break
    if len(actions)!=20:
        raise ValueError('Incomplete environment preflight controls')
    return actions,str(source)


@contextmanager
def compiled_environments(directory, tasks, config):
    """Compile and verify identical MuJoCo models before loading VLA weights.

    The cache belongs to this process/run. Every load creates fresh model/data;
    fixture handling, hard resets, camera geometry and physics remain unchanged.
    """
    import gc
    import ctypes
    import numpy as np
    os.environ.update(MUJOCO_GL='egl', MUJOCO_EGL_DEVICE_ID='0', PYOPENGL_PLATFORM='egl',
                      CUBLAS_WORKSPACE_CONFIG=':4096:8')
    import mujoco
    import robosuite.utils.binding_utils as binding
    from scripts import eval_q as base
    from scripts.complete_m1_h50 import calibrate
    from perceptbudget.device_quality import install_render_buffer_cleanup
    from perceptbudget.libero_input import raw_libero_state
    from perceptbudget.rtc_memory import memory_record
    directory = Path(directory)
    folder = directory/'environment_models'
    folder.mkdir()
    torch, _ = base._check_cuda_and_native(config)
    torch.use_deterministic_algorithms(True)
    base._patch_egl_cleanup()
    cleanup = install_render_buffer_cleanup(shared_egl=True)
    report = dict(status='preparing', compiled=0, binary_loads=0, frozen=False,
                  version=mujoco.__version__, cases=[], render_cleanup=cleanup)
    original = binding.MjSim.from_xml_string

    def factory(cls, xml):
        key = hashlib.sha256((mujoco.__version__+'\0'+xml).encode()).hexdigest()
        path = folder/(key+'.mjb')
        if path.exists():
            native = mujoco.MjModel.from_binary_path(str(path))
            report['binary_loads'] += 1
            sim = cls(native)
        elif report['frozen']:
            raise RuntimeError('Unprepared environment XML after model loading; '+key)
        else:
            sim = original(xml)
            mujoco.mj_saveModel(sim.model._model, filename=str(path))
            report['compiled'] += 1
        _write_json_atomically(directory/'environment_cache.json', report)
        return sim

    index = json.loads((Path('/home/wyk/workspace/任务产出/perceptbudget/M1')/
        '20261020T160525.143512Z-m1-h50-67126d0b/index.json').read_text())
    with patch.object(binding.MjSim, 'from_xml_string', classmethod(factory)):
        _, cls = base._libero_api()
        for suite, tid in tasks:
            task = base._load_tasks([tid], [suite])[0]
            captures = []
            replay,replay_source=environment_replay(suite,tid,index)
            for repeat in range(2):
                base._seed_process(7, np, torch)
                env = base._make_env(cls, task)
                env._pb_lock_fixtures = True
                try:
                    if not (config.get('experimental_setup_reuse',False)
                            or config.get('m4_skip_eval_calibration',False)):
                        calibrate(env, task, np)
                    # Environment preparation needs one seeded reset. Normal
                    # evaluation uses stored costs and actual control history.
                    observation, _ = base._prepare_env_episode(env, task, np)
                    samples = []
                    for a in [None, *replay]:
                        if a is not None:
                            observation, _, _, _ = env.step(np.asarray(a, dtype=np.float32))
                        samples.append((env.env.sim.get_state().flatten().copy(),
                            raw_libero_state(observation).copy(),
                            np.concatenate((observation['agentview_image'], observation['robot0_eye_in_hand_image']),axis=1).copy(),
                            bool(env.check_success())))
                    captures.append(samples)
                finally:
                    env.close()
                    env = observation = None
                    gc.collect()
                    ctypes.CDLL(None).malloc_trim(0)
            physical = max(float(np.max(np.abs(a[0]-b[0]))) for a,b in zip(*captures))
            state = max(float(np.max(np.abs(a[1]-b[1]))) for a,b in zip(*captures))
            pixels = [np.abs(a[2].astype(np.int16)-b[2].astype(np.int16)) for a,b in zip(*captures)]
            case = dict(suite=suite, task_id=tid, replay_source=replay_source,
                replay_actions=replay,physical_max_abs=physical, state_max_abs=state,
                pixel_max_abs=max(int(x.max()) for x in pixels),
                max_changed_pixels=max(int(np.any(x!=0,axis=-1).sum()) for x in pixels),
                success_equal=all(a[3]==b[3] for a,b in zip(*captures)))
            case['passed'] = physical==0 and state==0 and case['success_equal'] and case['pixel_max_abs']<=1 and case['max_changed_pixels']<=4
            if config.get('m4_acceptance_group'):
                from perceptbudget.m4_acceptance import render_parity
                case['render_parity']=render_parity(case,int(np.prod(pixels[0].shape[:2])))
                case['passed']=case['render_parity']['passed']
            report['cases'].append(case)
            if not case['passed']:
                raise RuntimeError('Compiled environment replay mismatch: '+str(case))
            del captures, pixels
            print('M3_ENVIRONMENT_PREFLIGHT='+json.dumps(case), flush=True)
        report.update(status='passed', frozen=True, memory_before_weights=memory_record(torch,'compiled_environments_ready'))
        _write_json_atomically(directory/'environment_cache.json', report)
        try:
            yield report
        finally:
            _write_json_atomically(directory/'environment_cache.json', report)


def offline_review(directory, sources, settings):
    directory = Path(directory)
    reports = []
    for index, source in enumerate(sources):
        report = analyze_episode(source, EventConfig(**settings['events']))
        _write_json_atomically(directory/f'episode_{index}_events.json', report)
        reports.append(report)
    return summarize(directory, reports, model_loads=0, suffix_loads=0)


def summarize(directory, reports, *, model_loads, suffix_loads, episodes=None):
    rows = []
    for report in reports:
        rows.append(dict(run=report['run'], suite=report['suite'], task_id=report['task_id'],
            q=report['q'], control_steps=report['control_steps'],
            episode_metrics=report.get('episode_metrics',{}), **report['summary']))
    scheduled = any(r['mode'] != 'record_only' for r in reports)
    dvfs = any(r['mode'] == 'deadline_dvfs' for r in reports)
    result = dict(status='completed', stage='M3 deadline DVFS loop' if dvfs else 'M3 deadline high-frequency loop' if scheduled else 'M3 action-event recording', rows=rows,
                  model_loads=model_loads, suffix_loads=suffix_loads,
                  policy_changed=scheduled, clocks_changed=dvfs, thresholds_calibrated=False)
    if episodes is not None:
        result['episodes'] = episodes
    _write_json_atomically(Path(directory)/'summary.json', result)
    lines = ['# M3动作提示与调度记录', '',
             '当前为降频与提前恢复短测。' if dvfs else '当前为高频最晚启动短测，动作提示和缓冲决定刷新时间。' if scheduled else '当前阶段只记录和离线核对，刷新策略与频率保持原状。阈值为校准起点。', '',
             '|集合|任务|q|控制步|已提交chunk|夹爪提示|减速提示|转向提示|',
             '|---|---:|---:|---:|---:|---:|---:|---:|']
    for r in rows:
        c = r['forecast_counts']
        lines.append(f'|{r["suite"]}|{r["task_id"]}|{r["q"]}|{r["control_steps"]}|{r["committed_chunks"]}|'
                     f'{c.get("gripper_open",0)+c.get("gripper_close",0)}|{c.get("slowdown",0)}|{c.get("turn",0)}|')
    lines += ['', '同一个实际事件可能被多个chunk提前提示，表中是预测提示次数，不是独立抓取次数。',
              'action_events记录每次提示的预测位置、当时可知时间、实际命令差、是否被新预测覆盖及独立接触证据。',
              '实际命令对齐与实际接触分开分析。被覆盖的预测尾段没有执行，不作为原chunk的执行真值。',
              '', f'模型加载：{model_loads}次；专家加载：{suffix_loads}次。']
    (Path(directory)/'summary.md').write_text('\n'.join(lines)+'\n')
    return result

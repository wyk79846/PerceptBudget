"""Measured AGX Orin runtime costs for the current three-frequency M4.

This module removes the startup dependency on the historical NX cost files:
when ``PERCEPTBUDGET_DEVICE_CONFIG`` selects the AGX adaptation (see
``perceptbudget.device_config``), the M4 loaders read the AGX runtime-cost
receipt referenced by ``runtime_costs`` instead of the NX tables. Without an
explicit device configuration nothing here is used and the NX flow stays
exactly as it was.

The receipt is only accepted when it is a completed, restored measurement of
the same three profiles, the same H50/N5/bfloat16 model and full sampling
coverage. A missing field, wrong profile, wrong model or partial coverage is
rejected; NX numbers are never silently substituted for missing AGX data.
"""

import hashlib
import json
import math
from pathlib import Path

from perceptbudget import device_config
from perceptbudget.deadline_controller import FullServiceTimes, percentile
from perceptbudget.m4_candidates import AGE_EDGES

SERVICE_PROFILES = ('baseline', 'gpu_emc')
MODES = ('Full', 'Fast')
HISTORIES = ('hot', 'short', 'long')
HOLD_PROFILES = ('baseline', 'gpu_emc', 'deep_idle')
TRANSITION_DIRECTIONS = ('low_to_high', 'low_to_mid', 'high_to_mid')
TRIAL_KEYS = frozenset(('entry_to_ready_seconds', 'service_seconds', 'clock_ack_seconds',
                        'energy_j', 'coverage_fraction', 'missing_count'))
MODEL_KEYS = frozenset(('H', 'N', 'precision', 'checkpoint_provenance_revision', 'rtc_beta'))


def explicit_device_config():
    """The inherited explicit device configuration; None keeps NX behaviour."""
    return device_config.load_device_config()


def _finite_positive(value):
    return (isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(value) and value > 0)


def _measured_samples(values, what, minimum=4):
    if (not isinstance(values, list) or len(values) < minimum
            or any(not _finite_positive(v) for v in values)):
        raise ValueError('Require at least four positive measured samples: ' + what)
    return [float(v) for v in values]


def _measured_sources(values, what):
    if (not isinstance(values, list) or not values
            or any(not isinstance(v, str) or not v for v in values)):
        raise ValueError('Require the actual measured source paths: ' + what)
    return list(values)


def _trial(trial, what):
    if not isinstance(trial, dict) or not TRIAL_KEYS <= set(trial):
        raise ValueError('Incomplete first-service trial fields: ' + what)
    for key in ('entry_to_ready_seconds', 'service_seconds', 'clock_ack_seconds', 'energy_j'):
        if not _finite_positive(trial[key]):
            raise ValueError('Require a positive measured ' + key + ': ' + what)
    if not _finite_positive(trial['coverage_fraction']) or trial['coverage_fraction'] != 1:
        raise ValueError('Incomplete first-service sampling coverage: ' + what)
    if type(trial['missing_count']) is not int or trial['missing_count'] != 0:
        raise ValueError('Missing power samples are not allowed: ' + what)
    return trial


def _validate_steady(steady):
    if not isinstance(steady, dict) or set(steady) != set(SERVICE_PROFILES):
        raise ValueError('Steady costs must cover exactly baseline and gpu_emc')
    for profile in SERVICE_PROFILES:
        modes = steady[profile]
        if not isinstance(modes, dict) or set(modes) != set(MODES):
            raise ValueError('Steady costs must measure Full and Fast: ' + profile)
        for mode in MODES:
            cell = modes[mode]
            if not isinstance(cell, dict) or not {'samples_seconds', 'mean_energy_j', 'sources'} <= set(cell):
                raise ValueError('Invalid steady cost fields: %s %s' % (profile, mode))
            _measured_samples(cell['samples_seconds'], 'steady %s %s' % (profile, mode))
            if not _finite_positive(cell['mean_energy_j']):
                raise ValueError('Require positive measured steady energy: %s %s' % (profile, mode))
            _measured_sources(cell['sources'], 'steady %s %s' % (profile, mode))


def _validate_first_service(first_service):
    if not isinstance(first_service, dict) or set(first_service) != set(SERVICE_PROFILES):
        raise ValueError('First-service costs must cover exactly baseline and gpu_emc')
    for profile in SERVICE_PROFILES:
        modes = first_service[profile]
        if not isinstance(modes, dict) or set(modes) != set(MODES):
            raise ValueError('First-service costs must measure Full and Fast: ' + profile)
        for mode in MODES:
            histories = modes[mode]
            if not isinstance(histories, dict) or set(histories) != set(HISTORIES):
                raise ValueError('First-service costs need hot, short and long: %s %s'
                                 % (profile, mode))
            for history in HISTORIES:
                trials = histories[history]
                if not isinstance(trials, list) or len(trials) < 4:
                    raise ValueError('Require at least four measured first-service trials: '
                                     '%s %s %s' % (profile, mode, history))
                for trial in trials:
                    _trial(trial, '%s %s %s' % (profile, mode, history))


def _validate_holds(holds):
    if not isinstance(holds, dict) or set(holds) != set(HOLD_PROFILES):
        raise ValueError('Hold costs must cover baseline, gpu_emc and deep_idle')
    for profile in HOLD_PROFILES:
        cell = holds[profile]
        if not isinstance(cell, dict) or not {'mean_power_w', 'source'} <= set(cell):
            raise ValueError('Invalid hold cost fields: ' + profile)
        if not _finite_positive(cell['mean_power_w']):
            raise ValueError('Require positive measured hold power: ' + profile)
        if not isinstance(cell['source'], str) or not cell['source']:
            raise ValueError('Require the hold measurement source: ' + profile)


def _validate_transition_samples(samples):
    if not isinstance(samples, dict) or set(samples) != set(TRANSITION_DIRECTIONS):
        raise ValueError('Transition samples need low_to_high, low_to_mid and high_to_mid')
    for direction in TRANSITION_DIRECTIONS:
        _measured_samples(samples[direction], direction)


def load_runtime_costs(device):
    """Read and fully validate the AGX runtime-cost receipt of one measurement."""
    source = Path(device['runtime_costs'])
    data = json.loads(source.read_text())
    if data.get('schema_version') != 1 or data.get('device') != 'jetson_agx_orin':
        raise ValueError('Unsupported AGX runtime cost schema')
    if data.get('status') != 'completed' or data.get('restored') is not True:
        raise ValueError('AGX runtime costs must be completed and restored')
    if data.get('profiles') != device['profiles']:
        raise ValueError('AGX runtime cost profiles do not match the device configuration')
    model = data.get('model')
    if not isinstance(model, dict) or set(model) != MODEL_KEYS:
        raise ValueError('Invalid AGX cost model block')
    if (model['H'] != 50 or model['N'] != 5 or model['precision'] != 'bfloat16'
            or model['rtc_beta'] != 5.0):
        raise ValueError('AGX cost model must keep H50/N5/bfloat16/rtc_beta5')
    if (not isinstance(model['checkpoint_provenance_revision'], str)
            or not model['checkpoint_provenance_revision']):
        raise ValueError('AGX cost model needs the measured checkpoint provenance revision')
    _validate_steady(data.get('steady'))
    _validate_first_service(data.get('first_service'))
    _validate_holds(data.get('holds'))
    _validate_transition_samples(data.get('transition_samples_seconds'))
    _measured_sources(data.get('sources'), 'runtime costs')
    return dict(data, _source=str(source),
                _sha256=hashlib.sha256(source.read_bytes()).hexdigest())


def low_full_costs(costs):
    """Full first-service cells for the existing low/three-frequency consumers.

    ``service_samples_seconds`` uses the measured ``service_seconds`` without
    the frequency change, so three-frequency selection adds the measured
    switch cost separately instead of counting it twice. The wait model is a
    stationary approximation from the same profile's measured hold power; it
    is explicitly labelled and never presented as per-age measurements.
    """
    cells = []
    for profile in SERVICE_PROFILES:
        for history in HISTORIES:
            trials = costs['first_service'][profile]['Full'][history]
            samples = [trial['service_seconds'] for trial in trials]
            cells.append(dict(
                mode='Full', profile=profile, history=history, samples=len(samples),
                from_profile='deep_idle',
                service_samples_seconds=samples,
                mean_service_seconds=sum(samples) / len(samples),
                p95_service_seconds=percentile(samples, .95),
                mean_absolute_service_energy_j=sum(t['energy_j'] for t in trials) / len(trials),
                sources=list(costs['sources']), source=costs['_source'],
                energy_scope='AGX measured first-service trial energy from Continue: '
                             'clock switch, acknowledgement and capture included'))
    waits = {profile: [costs['holds'][profile]['mean_power_w']] * (len(AGE_EDGES) - 1)
             for profile in SERVICE_PROFILES}
    return dict(cells=cells, waits=waits, source=costs['_source'],
                wait_scope='Stationary approximation: the same-profile measured hold power '
                           'repeated for the four wait-age bins, not per-age measurements',
                scope='AGX measured first-service Full costs; service samples exclude the '
                      'frequency change so selection adds the measured switch separately')


def ordinary_fast_costs(costs, config):
    """Steady Full/Fast cells on the measured AGX input geometry."""
    for field in ('H', 'N', 'precision', 'checkpoint_provenance_revision', 'rtc_beta'):
        if costs['model'][field] != config[field]:
            raise ValueError('Fast cost model mismatch: ' + field)
    mode = config.get('m3_ordinary_fast_visual_mode', 'pool2_agent')
    if mode != 'pool2_agent':
        raise ValueError('AGX Fast costs are measured for pool2_agent inputs '
                         '(visual320 = external64 + wrist256) only: ' + mode)
    if config.get('m2_fast_no_state', mode != 'wrist'):
        raise ValueError('AGX Fast costs require the measured stateful Fast input, '
                         'not the NX stateless proxy')
    if config.get('m3_fast_state_dims', 32) != 8:
        raise ValueError('AGX Fast costs require the measured 8-dimensional Fast state')
    if not config.get('m3_ordinary_fast_positions'):
        raise ValueError('AGX Fast costs require the measured original camera and text coordinates')
    cells = {}
    for profile in SERVICE_PROFILES:
        modes = {}
        for name in MODES:
            steady = costs['steady'][profile][name]
            samples = list(steady['samples_seconds'])
            modes[name] = dict(samples_seconds=samples,
                               mean_seconds=sum(samples) / len(samples),
                               mean_energy_j=steady['mean_energy_j'])
        cells[profile] = dict(hold_power_w=costs['holds'][profile]['mean_power_w'], modes=modes)
    return dict(status='completed', restored=True, cells=cells, source=costs['_source'],
                fast_input_contract=dict(visual_mode='pool2_agent', visual_tokens=320,
                                         visual_composition='external64+wrist256',
                                         state_enabled=True,
                                         position_policy='original_camera_and_text_coordinates_v1'),
                cost_geometry_scope='AGX steady measurements with matching Full512/state32 and '
                                    'stateful Fast pool2_agent (external64+wrist256)/state8 inputs '
                                    'in the original camera and text coordinates')


def three_frequency_transitions(costs):
    """Measured readback maxima for the three M4 frequency directions."""
    samples = costs['transition_samples_seconds']
    return dict(medium_seconds=max(samples['low_to_mid']),
                high_seconds=max(samples['low_to_high']),
                high_to_medium_seconds=max(samples['high_to_mid']),
                medium_source=costs['_source'], high_source=costs['_source'],
                scope='AGX measured clock-readback maxima for low->mid, low->high and '
                      'high->mid; the control tick waits for the real bounded readback '
                      'acknowledgement instead of assuming a fixed 25ms acknowledgement')


def initial_service_times(costs, *, probability, control_period_seconds):
    """DeadlineRuntime histories from the measured AGX first-service trials.

    The three Full histories start from ``service_seconds`` (no frequency
    change) and the recovery prior from ``entry_to_ready_seconds`` (clock
    switch, acknowledgement and capture included). Both measurements stop
    at output ready. Reserve one initial control period for the consumer to
    commit those actions, matching the endpoint of online service samples.
    Only these ready-ended priors receive the allowance; committed() already
    observes the complete service and must not add it again.
    """
    if not _finite_positive(control_period_seconds):
        raise ValueError('Require a positive finite control period for commit allowance')
    trials = costs['first_service']['baseline']['Full']
    times = FullServiceTimes(
        {history: [trial['service_seconds'] + control_period_seconds
                   for trial in trials[history]]
         for history in HISTORIES}, probability=probability)
    for history in HISTORIES:
        for trial in trials[history]:
            times.observe('recovery', trial['entry_to_ready_seconds'] + control_period_seconds)
    return times

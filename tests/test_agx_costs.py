"""AGX runtime-cost loader tests with pure fixtures; no NX cost files needed.

Every fixture here is synthetic. The real AGX receipt is produced later by
the coordinator's measurements; these tests only verify that a conforming
receipt passes, nonconforming receipts are rejected, and the NX paths are
untouched without an explicit device configuration.
"""
import contextlib
import json

import pytest

PROFILES = {
    'baseline': dict(gpu_hz=1300500000, emc_hz=3199000000, cpu_khz=2201600),
    'gpu_emc': dict(gpu_hz=1020000000, emc_hz=3199000000, cpu_khz=2201600),
    'deep_idle': dict(gpu_hz=510000000, emc_hz=2133000000, cpu_khz=2035200),
}
REVISION = 'b6bfb493bc0f21c4ab24d816409ea3cebf5e43bd'
FAST_CONFIG = dict(H=50, N=5, precision='bfloat16', checkpoint_provenance_revision=REVISION,
                   rtc_beta=5., m3_ordinary_fast_visual_mode='pool2_agent',
                   m2_fast_no_state=False, m3_ordinary_fast_positions=True,
                   m3_fast_state_dims=8)


def trial(entry_to_ready_seconds, service_seconds, clock_ack_seconds=.012, energy_j=13.5):
    return dict(entry_to_ready_seconds=entry_to_ready_seconds, service_seconds=service_seconds,
                clock_ack_seconds=clock_ack_seconds, energy_j=energy_j,
                coverage_fraction=1, missing_count=0)


def runtime_costs_fixture():
    first_service = {}
    for profile, entry, service in (('baseline', .482, .312), ('gpu_emc', .421, .348)):
        first_service[profile] = {}
        for mode, shift in (('Full', 0.), ('Fast', -.03)):
            first_service[profile][mode] = {
                history: [trial(entry + shift + .001 * i, service + shift + .0005 * i)
                          for i in range(4)]
                for history in ('hot', 'short', 'long')}
    return dict(
        schema_version=1, device='jetson_agx_orin', status='completed', restored=True,
        profiles={name: dict(rates) for name, rates in PROFILES.items()},
        model=dict(H=50, N=5, precision='bfloat16', checkpoint_provenance_revision=REVISION,
                   rtc_beta=5.0),
        steady={profile: {mode: dict(
                    samples_seconds=[.3035 + .001 * i for i in range(4)], mean_energy_j=12.7,
                    sources=['/agx/measured/steady_%s_%s.json' % (profile, mode)])
                for mode in ('Full', 'Fast')}
                for profile in ('baseline', 'gpu_emc')},
        first_service=first_service,
        holds={profile: dict(mean_power_w=13.6 - index,
                             source='/agx/measured/hold_%s.json' % profile)
               for index, profile in enumerate(('baseline', 'gpu_emc', 'deep_idle'))},
        transition_samples_seconds={'low_to_high': [.091, .102, .098, .095],
                                    'low_to_mid': [.071, .068, .073, .070],
                                    'high_to_mid': [.031, .028, .033, .030]},
        sources=['/agx/measured/runtime_costs.json'])


def install_explicit_config(tmp_path, monkeypatch, data):
    costs_path = tmp_path / 'runtime_costs.json'
    costs_path.write_text(json.dumps(data))
    device = dict(schema_version=1, device='jetson_agx_orin',
                  nvpmodel={'name': 'MAXN', 'id': 0},
                  profiles={name: dict(rates) for name, rates in PROFILES.items()},
                  power={'rails': ['VDD_GPU_SOC', 'VDD_CPU_CV', 'VIN_SYS_5V0']},
                  runtime_costs=str(costs_path))
    device_path = tmp_path / 'device_config.json'
    device_path.write_text(json.dumps(device))
    monkeypatch.setenv('PERCEPTBUDGET_DEVICE_CONFIG', str(device_path))
    return costs_path


def test_conforming_receipt_passes_every_loader_without_nx_files(tmp_path, monkeypatch):
    install_explicit_config(tmp_path, monkeypatch, runtime_costs_fixture())
    from perceptbudget.m3_low_full import load_costs as low_full_load
    from perceptbudget.ordinary_fast import load_costs as fast_load
    from perceptbudget.three_frequency import transition_costs

    costs = low_full_load({})  # no absolute_service_source/wait_cost_source needed
    assert {(c['profile'], c['history']) for c in costs['cells']} == {
        (profile, history) for profile in ('baseline', 'gpu_emc')
        for history in ('hot', 'short', 'long')}
    cell = next(c for c in costs['cells'] if c['profile'] == 'gpu_emc' and c['history'] == 'short')
    assert cell['mode'] == 'Full' and cell['from_profile'] == 'deep_idle'
    assert len(cell['service_samples_seconds']) == 4
    assert cell['mean_service_seconds'] == sum(cell['service_samples_seconds']) / 4
    assert cell['p95_service_seconds'] == max(cell['service_samples_seconds'])
    assert set(costs['waits']) == {'baseline', 'gpu_emc'}
    assert all(len(bins) == 4 and all(w > 0 for w in bins) for bins in costs['waits'].values())

    fast = fast_load('/nonexistent/nx/costs.json', dict(FAST_CONFIG))
    assert set(fast['cells']) == {'baseline', 'gpu_emc'}
    for profile in ('baseline', 'gpu_emc'):
        entry = fast['cells'][profile]
        assert entry['hold_power_w'] > 0 and set(entry['modes']) == {'Full', 'Fast'}
        for mode in ('Full', 'Fast'):
            sample = entry['modes'][mode]
            assert len(sample['samples_seconds']) == 4
            assert sample['mean_seconds'] == sum(sample['samples_seconds']) / 4
            assert sample['mean_energy_j'] > 0

    transitions = transition_costs('/nonexistent/output/root')
    assert transitions['medium_seconds'] == .073
    assert transitions['high_seconds'] == .102
    assert transitions['high_to_medium_seconds'] == .033


def test_mid_service_samples_exclude_the_clock_switch(tmp_path, monkeypatch):
    data = runtime_costs_fixture()
    install_explicit_config(tmp_path, monkeypatch, data)
    from perceptbudget.m3_low_full import load_costs
    from perceptbudget.three_frequency import transition_costs

    costs = load_costs({})
    raw = data['first_service']['gpu_emc']['Full']['short']
    cell = next(c for c in costs['cells'] if c['profile'] == 'gpu_emc' and c['history'] == 'short')
    assert cell['service_samples_seconds'] == [t['service_seconds'] for t in raw]
    # The fixture keeps entry-to-ready strictly larger than service plus the
    # acknowledgement, so a double count could not hide behind equal values.
    assert all(t['entry_to_ready_seconds'] > t['service_seconds'] + t['clock_ack_seconds']
               for t in raw)
    transitions = transition_costs(str(tmp_path))
    assert transitions['medium_seconds'] == max(data['transition_samples_seconds']['low_to_mid'])
    assert transitions['high_seconds'] == max(data['transition_samples_seconds']['low_to_high'])
    assert transitions['high_to_medium_seconds'] == max(data['transition_samples_seconds']['high_to_mid'])


def test_enable_profiles_uses_the_explicit_deep_idle(tmp_path, monkeypatch):
    install_explicit_config(tmp_path, monkeypatch, runtime_costs_fixture())
    from perceptbudget import device_clocks, three_frequency
    monkeypatch.setitem(device_clocks.PROFILES, 'deep_idle', device_clocks.PROFILES.get('deep_idle', (306000000,2133000000,1497600)))
    three_frequency.enable_profiles()
    assert device_clocks.PROFILES['deep_idle'] == (510000000, 2133000000, 2035200)


def test_enable_profiles_without_explicit_config_keeps_the_nx_value(monkeypatch):
    monkeypatch.delenv('PERCEPTBUDGET_DEVICE_CONFIG', raising=False)
    from perceptbudget import device_clocks, three_frequency
    monkeypatch.setitem(device_clocks.PROFILES, 'deep_idle', device_clocks.PROFILES.get('deep_idle', (306000000,2133000000,1497600)))
    three_frequency.enable_profiles()
    assert device_clocks.PROFILES['deep_idle'] == (306000000, 2133000000, 1497600)


def test_incomplete_coverage_is_rejected(tmp_path, monkeypatch):
    data = runtime_costs_fixture()
    data['first_service']['baseline']['Full']['hot'][1]['coverage_fraction'] = .5
    install_explicit_config(tmp_path, monkeypatch, data)
    from perceptbudget.m3_low_full import load_costs
    with pytest.raises(ValueError, match='coverage'):
        load_costs({})


def test_missing_power_samples_are_rejected(tmp_path, monkeypatch):
    data = runtime_costs_fixture()
    data['first_service']['gpu_emc']['Fast']['long'][2]['missing_count'] = 1
    install_explicit_config(tmp_path, monkeypatch, data)
    from perceptbudget import agx_costs
    with pytest.raises(ValueError, match='Missing power samples'):
        agx_costs.load_runtime_costs(agx_costs.explicit_device_config())


def test_real_measurement_metadata_is_kept_and_accepted(tmp_path, monkeypatch):
    data = runtime_costs_fixture()
    trial_metadata = dict(source='/agx/measured/raw/trial_0007.json', repeat=3,
                          idle='confirmed', hardware_readback='locked',
                          temperature={'gpu_c': 61.5, 'cpu_c': 58.2},
                          input_contract='H50_N5_bfloat16_full512_state32',
                          scope='first_service', coverage='full_sampling', steps=4)
    data['first_service']['baseline']['Full']['hot'][0].update(trial_metadata)
    data['steady']['gpu_emc']['Fast'].update(
        dict(repeat=6, idle='confirmed', hardware_readback='locked',
             temperature={'gpu_c': 60.0}, input_contract='H50_N5_bfloat16_fast_pool2_agent_state8',
             scope='steady', coverage='full_sampling', steps=6))
    data['holds']['deep_idle'].update(
        dict(repeat=5, idle='deep_idle', hardware_readback='locked',
             temperature={'gpu_c': 52.0}, scope='hold', coverage='full_sampling', steps=5))
    install_explicit_config(tmp_path, monkeypatch, data)
    from perceptbudget import agx_costs
    costs = agx_costs.load_runtime_costs(agx_costs.explicit_device_config())
    kept = costs['first_service']['baseline']['Full']['hot'][0]
    for key, value in trial_metadata.items():
        assert kept[key] == value
    assert costs['steady']['gpu_emc']['Fast']['repeat'] == 6
    assert costs['holds']['deep_idle']['scope'] == 'hold'


def test_missing_required_trial_field_is_rejected_even_with_metadata(tmp_path, monkeypatch):
    data = runtime_costs_fixture()
    del data['first_service']['baseline']['Full']['hot'][0]['energy_j']
    install_explicit_config(tmp_path, monkeypatch, data)
    from perceptbudget import agx_costs
    with pytest.raises(ValueError, match='Incomplete first-service trial fields'):
        agx_costs.load_runtime_costs(agx_costs.explicit_device_config())



def test_wrong_profiles_are_rejected(tmp_path, monkeypatch):
    data = runtime_costs_fixture()
    del data['steady']['gpu_emc']
    install_explicit_config(tmp_path, monkeypatch, data)
    from perceptbudget import agx_costs
    with pytest.raises(ValueError, match='baseline and gpu_emc'):
        agx_costs.load_runtime_costs(agx_costs.explicit_device_config())


def test_profiles_not_matching_the_device_configuration_are_rejected(tmp_path, monkeypatch):
    data = runtime_costs_fixture()
    data['profiles']['deep_idle'] = dict(gpu_hz=306000000, emc_hz=2133000000, cpu_khz=1497600)
    install_explicit_config(tmp_path, monkeypatch, data)
    from perceptbudget import agx_costs
    with pytest.raises(ValueError, match='do not match the device configuration'):
        agx_costs.load_runtime_costs(agx_costs.explicit_device_config())


def test_wrong_model_is_rejected(tmp_path, monkeypatch):
    data = runtime_costs_fixture()
    data['model']['H'] = 25
    install_explicit_config(tmp_path, monkeypatch, data)
    from perceptbudget import agx_costs
    with pytest.raises(ValueError, match='H50/N5'):
        agx_costs.load_runtime_costs(agx_costs.explicit_device_config())


def test_model_mismatching_the_run_configuration_is_rejected(tmp_path, monkeypatch):
    data = runtime_costs_fixture()
    data['model']['checkpoint_provenance_revision'] = 'another-checkpoint'
    install_explicit_config(tmp_path, monkeypatch, data)
    from perceptbudget.ordinary_fast import load_costs
    with pytest.raises(ValueError, match='Fast cost model mismatch: checkpoint_provenance_revision'):
        load_costs('/nonexistent', dict(FAST_CONFIG))


def test_unrestored_receipt_is_rejected(tmp_path, monkeypatch):
    data = runtime_costs_fixture()
    data['restored'] = False
    install_explicit_config(tmp_path, monkeypatch, data)
    from perceptbudget import agx_costs
    with pytest.raises(ValueError, match='completed and restored'):
        agx_costs.load_runtime_costs(agx_costs.explicit_device_config())


def test_missing_history_is_rejected(tmp_path, monkeypatch):
    data = runtime_costs_fixture()
    del data['first_service']['baseline']['Full']['long']
    install_explicit_config(tmp_path, monkeypatch, data)
    from perceptbudget import agx_costs
    with pytest.raises(ValueError, match='hot, short and long'):
        agx_costs.load_runtime_costs(agx_costs.explicit_device_config())


def test_ordinary_fast_rejects_unmeasured_input_geometry(tmp_path, monkeypatch):
    install_explicit_config(tmp_path, monkeypatch, runtime_costs_fixture())
    from perceptbudget.ordinary_fast import load_costs
    with pytest.raises(ValueError, match='stateful'):
        load_costs('/nonexistent', dict(FAST_CONFIG, m2_fast_no_state=True))
    with pytest.raises(ValueError, match='pool2_agent'):
        load_costs('/nonexistent', dict(FAST_CONFIG, m3_ordinary_fast_visual_mode='selective320'))
    with pytest.raises(ValueError, match='pool2_agent'):
        load_costs('/nonexistent', dict(FAST_CONFIG, m3_ordinary_fast_visual_mode='wrist'))
    with pytest.raises(ValueError, match='8-dimensional'):
        load_costs('/nonexistent', dict(FAST_CONFIG, m3_fast_state_dims=32))
    with pytest.raises(ValueError, match='original camera and text coordinates'):
        load_costs('/nonexistent', dict(FAST_CONFIG, m3_ordinary_fast_positions=False))


def test_without_explicit_config_the_nx_paths_are_kept(tmp_path, monkeypatch):
    monkeypatch.delenv('PERCEPTBUDGET_DEVICE_CONFIG', raising=False)
    from perceptbudget.m3_low_full import load_costs as low_full_load
    from perceptbudget.ordinary_fast import load_costs as fast_load
    from perceptbudget.three_frequency import transition_costs
    with pytest.raises(FileNotFoundError):
        low_full_load({'absolute_service_source': str(tmp_path / 'missing.json')})
    with pytest.raises(FileNotFoundError):
        fast_load(str(tmp_path / 'missing.json'), dict(FAST_CONFIG))
    with pytest.raises(FileNotFoundError):
        transition_costs(str(tmp_path))


@pytest.mark.parametrize('configured_period', [None, .064])
def test_recording_session_initialises_from_agx_first_service(tmp_path, monkeypatch, configured_period):
    data = runtime_costs_fixture()
    costs_path = install_explicit_config(tmp_path, monkeypatch, data)
    from perceptbudget import closed_loop
    captured = {}

    def fake_quality(cfg, directory, kind, *, cleanup_gate, task_plan, record_only):
        captured['config'] = cfg
        return dict(episodes=[], model_loads=1, suffix_loads=0)

    @contextlib.contextmanager
    def fake_environments(directory, tasks, config):
        yield {'prepared': len(tasks)}

    monkeypatch.setattr('perceptbudget.device_quality.resident_quality', fake_quality)
    monkeypatch.setattr(closed_loop, 'compiled_environments', fake_environments)
    settings = dict(mode='deadline_dvfs', events={},
                    timing={'service_quantile': .95, 'safety_margin_seconds': .025},
                    calibration_tasks=[])
    config = dict(H=50)
    if configured_period is not None:
        config['rtc_initial_control_period_seconds'] = configured_period
    period = .05 if configured_period is None else configured_period
    closed_loop.recording_session(config, settings, tmp_path, None)
    cfg = captured['config']
    assert cfg['m3_scheduler_mode'] == 'deadline_dvfs'
    for history in ('hot', 'short', 'long'):
        assert cfg['m3_service_samples'][history] == [
            t['service_seconds'] + period
            for t in data['first_service']['baseline']['Full'][history]]
    assert cfg['m3_recovery_samples'] == [
        t['entry_to_ready_seconds'] + period for history in ('hot', 'short', 'long')
        for t in data['first_service']['baseline']['Full'][history]]
    calibration = cfg['m3_recovery_calibration']
    assert calibration['ready_to_commit_allowance_seconds'] == period
    assert calibration['source'] == str(costs_path) and calibration['samples'] == 12
    entries = cfg['m3_recovery_samples']
    assert calibration['initial_estimate_seconds'] == max(entries)
    assert (tmp_path / 'summary.json').exists()


@pytest.mark.parametrize('period', [.05, .064])
def test_initial_commit_allowance_is_applied_once_without_mutating_costs(period):
    import copy
    from perceptbudget.agx_costs import initial_service_times

    costs = runtime_costs_fixture()
    original = copy.deepcopy(costs)
    for _ in range(2):
        times = initial_service_times(costs, probability=.95, control_period_seconds=period)
        assert times.estimate('hot') == pytest.approx(.3135 + period)
        assert times.estimate('recovery') == pytest.approx(.485 + period)
    assert costs == original


@pytest.mark.parametrize('period', [0, -.05, float('nan'), float('inf'), True, None, '.05'])
def test_initial_commit_allowance_rejects_invalid_control_period(period):
    from perceptbudget.agx_costs import initial_service_times

    with pytest.raises(ValueError, match='positive finite control period'):
        initial_service_times(runtime_costs_fixture(), probability=.95,
                              control_period_seconds=period)


@pytest.mark.parametrize('history', ['hot', 'recovery'])
def test_online_full_service_keeps_measured_commit_endpoint_without_extra_allowance(history):
    from perceptbudget.agx_costs import initial_service_times
    from perceptbudget.closed_loop import DeadlineRuntime

    times = initial_service_times(runtime_costs_fixture(), probability=.95,
                                  control_period_seconds=.05)
    config = dict(H=50, m3_scheduler_mode='deadline_high', m3_events={},
                  rtc_initial_control_period_seconds=.05,
                  m3_timing=dict(service_quantile=.95, safety_margin_seconds=.025,
                                 maximum_action_offset=50,
                                 maximum_observation_age_seconds=None),
                  m3_service_samples={h: list(v) for h, v in times.samples.items()},
                  m3_recovery_samples=list(times.recovery_samples))
    runtime = DeadlineRuntime(config)
    request = dict(prediction_id=1, observation_step=10, observation_monotonic=10.1,
                   actions=[[.1, 0., 0., 0., 0., 0., -1.]] * 50,
                   m3_timing=dict(history=history, deadline=11., reason='buffer',
                                  service_start_monotonic=10. if history == 'recovery' else 10.1))
    runtime.committed(request, dict(commit_step=18, commit_monotonic=10.5))
    samples = runtime.times.recovery_samples if history == 'recovery' else runtime.times.samples['hot']
    assert samples[-1] == pytest.approx(.5 if history == 'recovery' else .4)
    # Earlier ready-ended priors retain their one allowance after online updates.
    assert runtime.times.samples['hot'][0] == pytest.approx(.362)
    assert runtime.times.recovery_samples[0] == pytest.approx(.532)


def test_recording_session_without_explicit_config_still_reads_the_m2_summary(tmp_path, monkeypatch):
    monkeypatch.delenv('PERCEPTBUDGET_DEVICE_CONFIG', raising=False)
    from perceptbudget import closed_loop
    settings = dict(mode='deadline_dvfs', events={},
                    timing={'service_quantile': .95,
                            'source_summary': str(tmp_path / 'missing_m2_summary.json')})
    with pytest.raises(FileNotFoundError):
        closed_loop.recording_session({}, settings, tmp_path, None)

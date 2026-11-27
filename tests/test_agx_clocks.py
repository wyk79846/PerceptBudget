"""CPU tests for the explicit AGX device-configuration clock path.

Covers: NX defaults untouched without a configuration, the three-alias
PROFILES sync shared by parent and helper, parent/child CLI agreement of
--device-config, asynchronous exact CPU bounds readback, bandwidth-manager
save/restore (including failure of other domains) and validate-before-write.
"""
import importlib.util
import itertools
import json
import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

from perceptbudget import device_clocks
from perceptbudget.device_clocks import PROFILES

APP_ROOT = Path(__file__).resolve().parents[1]
RATE_KEYS = ('gpu_hz', 'emc_hz', 'cpu_khz')
AGX_PROFILES = {
    'baseline': {'gpu_hz': 1300500000, 'emc_hz': 3199000000, 'cpu_khz': 2201600},
    'gpu_emc': {'gpu_hz': 1020000000, 'emc_hz': 3199000000, 'cpu_khz': 2201600},
    'deep_idle': {'gpu_hz': 510000000, 'emc_hz': 2133000000, 'cpu_khz': 2035200},
}
NX_BASELINE = (1173000000, 3199000000, 1497600)
NX_GPU_EMC = (816000000, 2133000000, 1497600)
NX_BALANCED = (1020000000, 3199000000, 1497600)


def write_device_config(tmp_path):
    path = tmp_path / 'device.json'
    path.write_text(json.dumps({
        'schema_version': 1, 'device': 'jetson_agx_orin',
        'nvpmodel': {'name': 'MAXN', 'id': 0},
        'profiles': AGX_PROFILES,
        'power': {'rails': ['VDD_GPU_SOC', 'VDD_CPU_CV', 'VIN_SYS_5V0']},
        'runtime_costs': str(tmp_path / 'costs.json')}))
    return path


def probe_import_profiles(extra_env):
    """Import device_clocks in a fresh interpreter with a controlled env."""
    env = {k: v for k, v in os.environ.items() if k != 'PERCEPTBUDGET_DEVICE_CONFIG'}
    env.update(extra_env)
    env['PYTHONPATH'] = str(APP_ROOT) + os.pathsep + env.get('PYTHONPATH', '')
    code = ('import json; from perceptbudget.device_clocks import PROFILES; '
            'print(json.dumps(PROFILES))')
    return json.loads(subprocess.check_output([sys.executable, '-c', code], env=env))


def agx_tuple(name):
    return tuple(AGX_PROFILES[name][key] for key in RATE_KEYS)


def test_without_config_import_keeps_nx_defaults():
    profiles = probe_import_profiles({})
    assert profiles['baseline'] == list(NX_BASELINE)
    assert profiles['gpu_emc'] == list(NX_GPU_EMC)
    assert profiles['balanced'] == list(NX_BALANCED)
    assert 'deep_idle' not in profiles


def test_explicit_config_replaces_only_the_three_aliases(tmp_path):
    path = write_device_config(tmp_path)
    profiles = probe_import_profiles({'PERCEPTBUDGET_DEVICE_CONFIG': str(path)})
    for name in ('baseline', 'gpu_emc', 'deep_idle'):
        assert profiles[name] == list(agx_tuple(name))
    # NX screening candidates are not part of the AGX contract and stay put.
    assert profiles['balanced'] == list(NX_BALANCED)
    assert profiles['cpu1190'] == [1173000000, 3199000000, 1190400]


def test_apply_explicit_profiles_updates_the_live_mapping_reversibly(tmp_path):
    path = write_device_config(tmp_path)
    original = {name: PROFILES[name] for name in ('baseline', 'gpu_emc')}
    try:
        config = device_clocks.apply_explicit_profiles(str(path))
        assert config['_source'] == str(path)
        for name in ('baseline', 'gpu_emc', 'deep_idle'):
            assert PROFILES[name] == agx_tuple(name)
    finally:
        PROFILES.update(original)
        PROFILES.pop('deep_idle', None)
    assert 'PERCEPTBUDGET_DEVICE_CONFIG' not in os.environ
    assert device_clocks.apply_explicit_profiles() is None
    assert PROFILES['baseline'] == NX_BASELINE and 'deep_idle' not in PROFILES


def load_helper_module():
    spec = importlib.util.spec_from_file_location(
        'control_device_clocks_under_test', APP_ROOT / 'scripts/control_device_clocks.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_helper_command_carries_the_config_the_helper_parses(tmp_path, monkeypatch):
    from perceptbudget import clock_access
    path = write_device_config(tmp_path)
    monkeypatch.setenv('PERCEPTBUDGET_DEVICE_CONFIG', str(path))
    monkeypatch.setattr(clock_access, 'INSTALLED', tmp_path / 'absent')
    command = clock_access.helper_command('runtime3', '--seconds', '120')
    assert command[:4] == ['sudo', '-n', '/usr/bin/python3',
                           str(clock_access.ROOT / 'scripts/control_device_clocks.py')]
    assert command[4:6] == ['--device-config', str(path)]
    assert command[6:] == ['runtime3', '--seconds', '120']
    helper = load_helper_module()
    assert helper._device_config_flag(command[4:]) == str(path)
    assert helper._device_config_flag(command[6:]) is None


def test_explicit_config_bypasses_the_installed_helper(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from perceptbudget import clock_access

    class Protected:
        def is_file(self): return True
        def is_symlink(self): return False
        def stat(self): return SimpleNamespace(st_uid=0, st_mode=0o100755)
        def __str__(self): return '/usr/local/sbin/perceptbudget-clocks'
    path = write_device_config(tmp_path)
    monkeypatch.setenv('PERCEPTBUDGET_DEVICE_CONFIG', str(path))
    monkeypatch.setattr(clock_access, 'INSTALLED', Protected())
    command = clock_access.helper_command('inspect')
    assert '/usr/local/sbin/perceptbudget-clocks' not in command
    assert command[4:6] == ['--device-config', str(path)]


@pytest.fixture
def agx_sysfs(tmp_path):
    data = {
        'class/devfreq/17000000.gpu/min_freq': '1300500000',
        'class/devfreq/17000000.gpu/max_freq': '1300500000',
        'class/devfreq/17000000.gpu/cur_freq': '1300500000',
        'class/devfreq/17000000.gpu/available_frequencies':
            '306000000 510000000 1020000000 1300500000',
        'kernel/debug/bpmp/debug/clk/emc/rate': '3199000000',
        'kernel/debug/bpmp/debug/clk/emc/min_rate': '204000000',
        'kernel/debug/bpmp/debug/clk/emc/max_rate': '3199000000',
        'kernel/debug/bpmp/debug/clk/emc/mrq_rate_locked': '1',
        'kernel/debug/bpmp/debug/clk/emc/dvfs_table':
            'vdd_core 2133000000 1\nvdd_core 3199000000 1',
        'kernel/debug/bpmp/debug/bwmgr/bwmgr_halt': '0',
    }
    for policy in ('policy0', 'policy4'):
        prefix = 'devices/system/cpu/cpufreq/' + policy + '/'
        for name in ('scaling_min_freq', 'scaling_max_freq', 'scaling_cur_freq'):
            data[prefix + name] = '2201600'
        data[prefix + 'scaling_available_frequencies'] = '2035200 2201600'
    root = tmp_path / 'sys'
    for name, value in data.items():
        node = root / name
        node.parent.mkdir(parents=True, exist_ok=True)
        node.write_text(value)
    return root


@pytest.fixture
def agx_control(agx_sysfs):
    from perceptbudget.agx_clocks import AGXClockControl
    instance = AGXClockControl({name: dict(rates) for name, rates in AGX_PROFILES.items()},
                               sys_root=str(agx_sysfs))
    writes = []
    def write(path, value):
        assert path.exists()
        writes.append((path.name, int(value)))
        path.write_text(str(int(value)))
    with patch.object(instance, 'write', side_effect=write):
        yield instance, writes


def test_apply_halts_bandwidth_and_restore_returns_original_state(agx_control):
    c, writes = agx_control
    saved = c.snapshot()
    assert saved['kernel/debug/bpmp/debug/bwmgr/bwmgr_halt'] == 0
    c.apply('deep_idle')
    assert c.read(c.bandwidth_node) == 1
    assert c.read(c.gpu / 'min_freq') == 510000000
    assert c.read(c.emc / 'rate') == 2133000000
    assert all(c.read(p / 'scaling_max_freq') == 2035200 for p in c.cpus)
    assert writes.index(('bwmgr_halt', 1)) < writes.index(('rate', 2133000000))
    c.restore(saved)
    assert c.snapshot() == saved
    assert c.read(c.bandwidth_node) == 0


def test_cpu_bounds_wait_for_asynchronous_exact_readback(agx_control):
    c, _ = agx_control
    policy = c.cpus[0]
    node = policy / 'scaling_max_freq'
    stale = int(node.read_text())
    remaining = [2]
    def delayed(path):
        value = int(Path(path).read_text().strip())
        if path == node and remaining[0] > 0:
            remaining[0] -= 1
            return stale
        return value
    with patch.object(c, 'read', side_effect=delayed):
        c.bounds(policy / 'scaling_min_freq', node, 2035200, 2035200)
    assert remaining[0] == 0
    assert int(node.read_text()) == 2035200


def test_unsettled_bounds_fail_within_the_bounded_half_second(agx_control):
    c, _ = agx_control
    policy = c.cpus[0]
    node = policy / 'scaling_max_freq'
    stale = int(node.read_text())
    def stuck(path):
        return stale if path == node else int(Path(path).read_text().strip())
    clock = itertools.count()
    with patch.object(c, 'read', side_effect=stuck), \
         patch('time.monotonic', side_effect=lambda: next(clock)):
        with pytest.raises(RuntimeError, match='settle'):
            c.bounds(policy / 'scaling_min_freq', node, 2035200, 2035200)


def test_bandwidth_manager_restored_even_when_clock_restore_fails(agx_control):
    c, _ = agx_control
    saved = c.snapshot()
    c.apply('gpu_emc')
    assert c.read(c.bandwidth_node) == 1
    real_write = c.write
    def fail_emc_rate(path, value):
        if path == c.emc / 'rate':
            raise OSError('injected EMC failure')
        real_write(path, value)
    with patch.object(c, 'write', side_effect=fail_emc_rate):
        with pytest.raises(RuntimeError):
            c.restore(saved)
    assert c.read(c.bandwidth_node) == 0
    assert all(c.read(p / 'scaling_min_freq') == 2201600 for p in c.cpus)


def test_unknown_profile_rejected_before_any_write(agx_control):
    c, writes = agx_control
    with pytest.raises(ValueError, match='Unknown profile'):
        c.apply('nonexistent')
    assert writes == []


def test_unadvertised_rate_rejected_before_any_write(agx_sysfs):
    from perceptbudget.agx_clocks import AGXClockControl
    bad = {name: dict(rates) for name, rates in AGX_PROFILES.items()}
    bad['unadvertised'] = {'gpu_hz': 612000000, 'emc_hz': 3199000000, 'cpu_khz': 2201600}
    bad['bad_cpu'] = {'gpu_hz': 1020000000, 'emc_hz': 3199000000, 'cpu_khz': 1497600}
    bad['bad_emc'] = {'gpu_hz': 1020000000, 'emc_hz': 2750000000, 'cpu_khz': 2201600}
    control = AGXClockControl(bad, sys_root=str(agx_sysfs))
    writes = []
    with patch.object(control, 'write', side_effect=lambda path, value: writes.append(path.name)):
        for profile in ('unadvertised', 'bad_cpu', 'bad_emc'):
            with pytest.raises(ValueError):
                control.apply(profile)
    assert writes == []


def test_restore_requires_the_bandwidth_node_in_the_snapshot(agx_control):
    c, writes = agx_control
    saved = c.snapshot()
    del saved['kernel/debug/bpmp/debug/bwmgr/bwmgr_halt']
    with pytest.raises(ValueError):
        c.restore(saved)
    assert writes == []

"""Explicit, process-inherited device configuration; unset preserves NX defaults."""
import json
import os
from pathlib import Path

ENV = 'PERCEPTBUDGET_DEVICE_CONFIG'
PROFILE_NAMES = ('baseline', 'gpu_emc', 'deep_idle')
RATE_KEYS = ('gpu_hz', 'emc_hz', 'cpu_khz')
AGX_RAILS = ('VDD_GPU_SOC', 'VDD_CPU_CV', 'VIN_SYS_5V0')


def load_device_config(path=None):
    source = path if path is not None else os.environ.get(ENV)
    if not source:
        return None
    source = Path(source)
    if not source.is_absolute():
        raise ValueError('Device configuration must be an absolute path')
    data = json.loads(source.read_text())
    if data.get('schema_version') != 1 or data.get('device') != 'jetson_agx_orin':
        raise ValueError('Unsupported explicit device configuration')
    if data.get('nvpmodel') != {'name': 'MAXN', 'id': 0}:
        raise ValueError('AGX adaptation requires the measured MAXN mode0')
    profiles = data.get('profiles')
    if not isinstance(profiles, dict) or set(profiles) != set(PROFILE_NAMES):
        raise ValueError('Require the three explicitly measured device profiles')
    for name, rates in profiles.items():
        if not isinstance(rates, dict) or set(rates) != set(RATE_KEYS):
            raise ValueError('Invalid rate mapping: ' + name)
        if any(type(rates[k]) is not int or rates[k] <= 0 for k in RATE_KEYS):
            raise ValueError('Rates must be positive exact integers: ' + name)
    if tuple(data.get('power', {}).get('rails', [])) != AGX_RAILS:
        raise ValueError('Require the AGX module rails without DDR double counting')
    costs = data.get('runtime_costs')
    if not isinstance(costs, str) or not Path(costs).is_absolute():
        raise ValueError('Runtime costs must have an explicit absolute path')
    return dict(data, _source=str(source))


def profile_tuples(config):
    return {name: tuple(config['profiles'][name][key] for key in RATE_KEYS)
            for name in PROFILE_NAMES}

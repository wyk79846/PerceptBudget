"""AGX Orin 64GB clock control driven by the explicit device configuration.

The logic reuses the device-verified 2026-11-12 frequency-selection
experiment (experiments/20261112T082052Z-m4-integration/reference):
whole-profile validation and the explicit profile table come from
AGXClockControl in agx_probe_support.py, while the asynchronous 0.5s
settled-bounds readback and the bandwidth-manager halt/restore handling
come from settled_bounds/restore_state in clock_lease.py. The NX root
lease protocol (snapshot paths, lock, signals, RESTORED audit) is
inherited from ClockControl unchanged; this module never reads or writes
the global PROFILES table.
"""
import time

from perceptbudget.device_clocks import ClockControl

_PROFILE_KEYS = ('gpu_hz', 'emc_hz', 'cpu_khz')
BOUNDS_SETTLE_SECONDS = .5


class AGXClockControl(ClockControl):
    """ClockControl for explicit AGX ``{name: {'gpu_hz','emc_hz','cpu_khz'}}``.

    GPU/EMC rates are Hz and CPU rates kHz, matching the sysfs units of the
    inherited control. Profile values must be exact ints (bool is a
    deliberate int look-alike and is rejected). validate() checks the whole
    profile read-only before any write: an unadvertised rate raises
    ValueError, nothing is rounded and nothing above the device's current
    MAXN advertisement is written. On AGX, CPU limit writes settle
    asynchronously, so bounds() waits for the exact readback with the same
    bounded 0.5s deadline verified on the device. Holding a fixed EMC rate
    additionally requires temporarily halting the bandwidth manager; the
    original halt state travels inside the clock snapshot and restore()
    always puts it back, even when another domain fails.
    """

    def __init__(self, profiles, sys_root='/sys'):
        normalized = {}
        for name, spec in profiles.items():
            if not isinstance(name, str) or not name:
                raise ValueError('Profile names must be non-empty strings')
            if not isinstance(spec, dict) or set(spec) != set(_PROFILE_KEYS):
                raise ValueError(
                    'Profile %r must be a dict with exactly %s' % (name, list(_PROFILE_KEYS)))
            values = []
            for key in _PROFILE_KEYS:
                value = spec[key]
                if type(value) is not int or value <= 0:  # bool is not int here
                    raise ValueError(
                        'Profile %r field %s must be a positive int, got %r' % (name, key, value))
                values.append(value)
            normalized[name] = tuple(values)
        if not normalized:
            raise ValueError('At least one profile is required')
        super().__init__(sys_root=sys_root)
        self.profiles = normalized
        self.bandwidth_node = self.root / 'kernel/debug/bpmp/debug/bwmgr/bwmgr_halt'

    def validate(self, name):
        """Full read-only validation of one profile against this device."""
        if name not in self.profiles:
            raise ValueError('Unknown profile %r; available: %s' % (name, sorted(self.profiles)))
        gpu, emc, cpu = self.profiles[name]
        advertised_gpu = [int(rate) for rate in
                          (self.gpu / 'available_frequencies').read_text().split()]
        if gpu not in advertised_gpu:
            raise ValueError('GPU rate %d Hz is not advertised by this device '
                             '(max advertised %d Hz); refusing to round or exceed MAXN'
                             % (gpu, max(advertised_gpu)))
        for policy in self.cpus:
            advertised_cpu = [int(rate) for rate in
                              (policy / 'scaling_available_frequencies').read_text().split()]
            if cpu not in advertised_cpu:
                raise ValueError('CPU rate %d kHz is not advertised by %s '
                                 '(max advertised %d kHz); refusing to round or exceed MAXN'
                                 % (cpu, policy.name, max(advertised_cpu)))
        table = (self.emc / 'dvfs_table').read_text().splitlines()
        rates = {int(line.split()[1]) for line in table
                 if line.strip().startswith('vdd_core ') and len(line.split()) >= 3}
        minimum, maximum = self.read(self.emc / 'min_rate'), self.read(self.emc / 'max_rate')
        if emc not in rates or not minimum <= emc <= maximum:
            raise ValueError('EMC rate %d Hz is outside the advertised dvfs table / '
                             '[%d, %d] Hz range; refusing to round or exceed MAXN'
                             % (emc, minimum, maximum))
        return gpu, emc, cpu

    def bounds(self, low, high, minimum, maximum):
        """CPU/GPU limits settle asynchronously; wait for the exact readback."""
        if minimum > maximum:
            raise ValueError('Reversed clock limits')
        if minimum > self.read(high):
            self.write(high, maximum)
            self.write(low, minimum)
        else:
            self.write(low, minimum)
            self.write(high, maximum)
        until = time.monotonic() + BOUNDS_SETTLE_SECONDS
        while (self.read(low), self.read(high)) != (minimum, maximum):
            if time.monotonic() >= until:
                raise RuntimeError('Clock bounds did not settle within0.5seconds')
            time.sleep(.002)

    def fix_bandwidth(self):
        """Temporarily halt the bandwidth manager so the fixed EMC rate holds."""
        self.write(self.bandwidth_node, 1)
        if self.read(self.bandwidth_node) != 1:
            raise RuntimeError('Could not fix the bandwidth-manager state')

    def apply(self, name):
        gpu, emc, cpu = self.validate(name)  # all validation before first write
        self.bounds(self.gpu / 'min_freq', self.gpu / 'max_freq', gpu, gpu)
        self.fix_bandwidth()
        # Match installed NVIDIA jetson_clocks: lock BEFORE setting rate.
        self.write(self.emc / 'mrq_rate_locked', 1)
        self.write(self.emc / 'rate', emc)
        self.wait_emc(emc)
        for policy in self.cpus:
            self.bounds(policy / 'scaling_min_freq', policy / 'scaling_max_freq', cpu, cpu)

    def apply_changed(self, name):
        """Three-state helper: skip unchanged domains, validate all first."""
        gpu, emc, cpu = self.validate(name)
        if (self.read(self.gpu / 'min_freq'), self.read(self.gpu / 'max_freq')) != (gpu, gpu):
            self.bounds(self.gpu / 'min_freq', self.gpu / 'max_freq', gpu, gpu)
        # The bandwidth manager must stay halted for the whole lease, so a
        # matching-but-unhalted EMC state is still (re)fixed here.
        if (self.read(self.emc / 'rate') != emc or self.read(self.emc / 'mrq_rate_locked') != 1
                or self.read(self.bandwidth_node) != 1):
            self.fix_bandwidth()
            self.write(self.emc / 'mrq_rate_locked', 1)
            self.write(self.emc / 'rate', emc)
            self.wait_emc(emc)
        for policy in self.cpus:
            if (self.read(policy / 'scaling_min_freq'), self.read(policy / 'scaling_max_freq')) != (cpu, cpu):
                self.bounds(policy / 'scaling_min_freq', policy / 'scaling_max_freq', cpu, cpu)

    def paths(self):
        # The bandwidth-manager halt state is part of the same single root
        # snapshot, so the inherited audit covers it without a second lease.
        return super().paths() + [self.bandwidth_node]

    def restore(self, saved):
        expected = {str(p.relative_to(self.root)) for p in self.paths()}
        if set(saved) != expected or any(type(v) is not int for v in saved.values()):
            raise ValueError('Snapshot node set or types mismatch')
        value = lambda p: saved[str(p.relative_to(self.root))]
        lock_key = str((self.emc / 'mrq_rate_locked').relative_to(self.root))
        errors = []
        operations = [(self.bounds, (self.gpu / 'min_freq', self.gpu / 'max_freq',
                       value(self.gpu / 'min_freq'), value(self.gpu / 'max_freq')))]
        operations += [(self.write, (self.emc / 'mrq_rate_locked', 1)),
                       (self.write, (self.emc / 'rate', value(self.emc / 'rate')))]
        if value(self.emc / 'mrq_rate_locked') == 1:
            operations.append((self.wait_emc, (value(self.emc / 'rate'),)))
        operations.append((self.write, (self.emc / 'mrq_rate_locked', value(self.emc / 'mrq_rate_locked'))))
        for p in self.cpus:
            operations.append((self.bounds, (p / 'scaling_min_freq', p / 'scaling_max_freq',
                               value(p / 'scaling_min_freq'), value(p / 'scaling_max_freq'))))
        # Released last, and its write is attempted even when the clock
        # restoration above already failed (errors are collected, not raised).
        operations.append((self.write, (self.bandwidth_node, value(self.bandwidth_node))))
        for fn, args in operations:
            try:
                fn(*args)
            except Exception as exc:
                errors.append(str(exc))
        # Unlocked EMC may immediately change rate; verify lock, not that rate.
        current = self.snapshot()
        for key, wanted in saved.items():
            if key.endswith('/rate') and saved[lock_key] == 0:
                continue
            if current[key] != wanted:
                errors.append(f'Restore mismatch: {key}')
        if errors:
            raise RuntimeError('; '.join(errors))

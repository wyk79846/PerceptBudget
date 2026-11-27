#!/usr/bin/env python3
"""Root-only bounded clock lease; model inference remains an ordinary user."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from perceptbudget.device_clocks import ClockControl, PROFILES, MATRIX_PROFILES, cycle_trace, recovery_trace, runtime_trace

STATE = Path('/run/perceptbudget-clocks')


def _device_config_flag(argv):
    """Resolve the optional global --device-config before subparser choices."""
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument('--device-config')
    known, _ = pre.parse_known_args(argv)
    return known.device_config


def main():
    config_path = _device_config_flag(sys.argv[1:])
    config = None
    if config_path is not None:
        # Sync the same three global aliases the parent process gets from
        # PERCEPTBUDGET_DEVICE_CONFIG; sudo does not preserve the environment.
        from perceptbudget import device_clocks
        config = device_clocks.apply_explicit_profiles(config_path)
        if config is None:
            raise RuntimeError('Explicit --device-config could not be loaded')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device-config', metavar='PATH',
                        help='Explicit AGX device configuration (absolute path, before the subcommand)')
    sub = parser.add_subparsers(dest='command', required=True)
    sub.add_parser('inspect')
    lease = sub.add_parser('lease')
    lease.add_argument('--profile', required=True, choices=PROFILES)
    lease.add_argument('--seconds', type=int, default=120, choices=range(1, 601))
    lease.add_argument('--trace', action='store_true', help='Print actual frequency samples every 0.2s')
    lease.add_argument('--trace-interval', type=float, default=.2, choices=(.02, .2))
    cycles = sub.add_parser('cycles', help='Five fixed static low/high cycles, three seconds per phase')
    cycles.add_argument('--profile', required=True, choices=('baseline', 'gpu_emc', 'gpu_emc_cpu'))
    recovery = sub.add_parser('recovery', help='Five bounded RUN/DONE exchanges for prepared-input recovery')
    recovery.add_argument('--profile', required=True, choices=MATRIX_PROFILES)
    recovery.add_argument('--serve-profile', default='baseline', choices=MATRIX_PROFILES)
    recovery.add_argument('--idle-seconds', type=float, required=True, choices=(0., .2, 1.))
    paired = sub.add_parser('paired-idle', help='Five command-origin matched idle/recovery exchanges')
    paired.add_argument('--profile', required=True, choices=('baseline', 'gpu_emc'))
    paired.add_argument('--idle-seconds', type=float, required=True, choices=(.05, .1, .15, .2, 1., 2.))
    runtime = sub.add_parser('runtime', help='Bounded HIGH/LOW/STOP commands for one real task')
    runtime.add_argument('--seconds', type=int, default=120, choices=range(1,601))
    runtime.set_defaults(profile='baseline')
    runtime3 = sub.add_parser('runtime3', help='Opt-in HIGH/MID/IDLE/STOP three-state protocol')
    runtime3.add_argument('--seconds',type=int,default=120,choices=range(1,601))
    runtime3.set_defaults(profile='baseline')
    sub.add_parser('restore')
    args = parser.parse_args()
    if os.geteuid() != 0:
        parser.error('Run this tool with sudo; never run the model as root')
    if args.command=='runtime3' and config is None:
        # NX literal only; an explicit AGX configuration supplies deep_idle
        # through apply_explicit_profiles above and must not be overridden.
        PROFILES['deep_idle']=(306000000,2133000000,1497600)
    os.umask(0o077)
    STATE.mkdir(mode=0o700, exist_ok=True)
    if STATE.is_symlink() or STATE.stat().st_uid != 0 or STATE.stat().st_mode & 0o077:
        raise RuntimeError('Unsafe root state directory')
    with (STATE/'lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if config is not None:
            from perceptbudget.agx_clocks import AGXClockControl
            control = AGXClockControl(config['profiles'])
        else:
            control = ClockControl()
        snapshot = STATE/'original.json'
        if args.command == 'inspect':
            print(json.dumps(dict(settings=control.snapshot(), actual=control.actual(),
                                  candidates=PROFILES), indent=2), flush=True)
            return
        if args.command == 'restore':
            control.restore(json.loads(snapshot.read_text()))
            snapshot.unlink()  # remove only after successful readback
            print('RESTORED', flush=True)
            return
        if snapshot.exists():
            raise RuntimeError('Unrestored snapshot exists; run restore first')
        mode = subprocess.run(['/usr/sbin/nvpmodel', '-q'], capture_output=True,
                              text=True, check=True, timeout=10).stdout.strip().splitlines()
        if config is not None:
            # AGX only verifies the already selected mode; nvpmodel is never
            # called to switch it. The measured profiles require MAXN mode0.
            if len(mode) < 2 or mode[-1].strip() != '0' or 'MAXN' not in mode[0]:
                raise RuntimeError('AGX requires the already selected MAXN mode0; refusing clock changes')
        elif len(mode) < 2 or mode[-1].strip() != '4' or '40W' not in mode[0]:
            raise RuntimeError('Expected fixed 40W mode4; refusing clock changes')
        control.validate(args.profile)
        if args.command in ('cycles', 'recovery', 'paired-idle'):
            control.validate('baseline')
        if args.command in ('runtime','runtime3'):
            control.validate('gpu_emc')
        if args.command=='runtime3':
            control.validate('deep_idle')
        if args.command == 'paired-idle':
            args.serve_profile = 'baseline'
        if args.command in ('recovery', 'paired-idle'):
            control.validate(args.serve_profile)
        saved = control.snapshot()
        with snapshot.open('x') as out:
            json.dump(saved, out)
            out.flush()
            os.fsync(out.fileno())
        def interrupted(signum, frame):
            raise KeyboardInterrupt(f'signal {signum}')
        for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
            signal.signal(sig, interrupted)
        try:
            if args.command in ('runtime','runtime3'):
                if args.command=='runtime3':control.apply=control.apply_changed
                control.apply('baseline')
                print(json.dumps(dict(status='READY',monotonic=time.monotonic(),profile='baseline',
                    settings=control.snapshot(),actual=control.actual(),lease_seconds=args.seconds)),flush=True)
                runtime_trace(control,lambda e:print(json.dumps(e),flush=True),sys.stdin.fileno(),seconds=args.seconds,
                    tokens={b'HIGH':'baseline',b'MID':'gpu_emc',b'IDLE':'deep_idle'} if args.command=='runtime3' else None)
                return
            if args.command in ('cycles', 'recovery', 'paired-idle'):
                control.apply(args.serve_profile if args.command in ('recovery', 'paired-idle') else 'baseline')
                print(json.dumps(dict(status='READY', monotonic=time.monotonic(),
                                      profile=args.profile, settings=control.snapshot(),
                                      actual=control.actual(), lease_seconds=40)), flush=True)
                emit = lambda event: print(json.dumps(event), flush=True)
                if args.command == 'cycles':
                    cycle_trace(control, args.profile, emit)
                else:
                    recovery_trace(control, args.profile, args.idle_seconds, emit, sys.stdin.fileno(),
                                   serve_profile=args.serve_profile, paired_idle=args.command == 'paired-idle')
                return
            control.apply(args.profile)
            print(json.dumps(dict(status='READY', profile=args.profile,
                                  monotonic=time.monotonic(),
                                  settings=control.snapshot(), actual=control.actual(),
                                  lease_seconds=args.seconds)), flush=True)
            end = time.monotonic() + args.seconds
            while time.monotonic() < end:
                if args.trace:
                    print(json.dumps(dict(status='SAMPLE', monotonic=time.monotonic(),
                                          actual=control.actual())), flush=True)
                time.sleep(min(args.trace_interval, max(0, end-time.monotonic())))
        finally:
            # Prevent a second normal signal from interrupting restoration.
            for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
                signal.signal(sig, signal.SIG_IGN)
            control.restore(saved)
            snapshot.unlink()
            print('RESTORED', flush=True)


if __name__ == '__main__':
    main()

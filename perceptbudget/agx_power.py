"""Read-only AGX Orin module-rail power reading.

Sums exactly the three module rails VDD_GPU_SOC + VDD_CPU_CV + VIN_SYS_5V0,
each as INA3221 hwmon ``voltage_mv * current_ma / 1000`` in mW. NVIDIA
documents DDR VDDQ as already supplied from VIN_SYS_5V0 on AGX Orin, so
VDDQ_VDD2_1V8AO is never added, and "sum of shunt voltages" (a voltage, not
a power rail with a current channel) is never treated as mW.

Every read is all-or-nothing: each rail must have exactly one usable hwmon
channel with finite non-negative mV/mA values. A missing rail, a duplicated
rail, an unreadable input or an illegal value makes the whole sample missing
(``power_mw=None`` at the PowerMonitor level) instead of a partial sum,
a zero or a fabricated 100% coverage figure.
"""

import math
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

INA3221_DRIVERS = Path("/sys/bus/i2c/drivers")

RAIL_LABELS: Tuple[str, ...] = ("VDD_GPU_SOC", "VDD_CPU_CV", "VIN_SYS_5V0")

RAIL_EXCLUSIONS: Dict[str, str] = {
    "VDDQ_VDD2_1V8AO": "DDR VDDQ is supplied from VIN_SYS_5V0 on AGX Orin "
                        "(NVIDIA power documentation); adding it double-counts "
                        "memory power",
    "sum of shunt voltages": "shunt-voltage sum is not a power rail and has no "
                             "current channel; it must never be treated as mW",
}

_LABEL_PATTERN = re.compile(r"in([0-9]+)_label\Z")


def scan_rail_channels(
    driver_root=INA3221_DRIVERS,
) -> Dict[str, List[Dict[str, str]]]:
    """Read-only INA3221 channel map per target rail label.

    Rediscovered on every call so a rail that disappears or duplicates
    between samples is detected instead of silently reused.
    """
    found: Dict[str, List[Dict[str, str]]] = {label: [] for label in RAIL_LABELS}
    for driver in sorted(Path(driver_root).glob("ina3221*")):
        if not driver.is_dir():
            continue  # device entries under /sys/bus/i2c/drivers are symlinks
        for label_path in sorted(driver.glob("*/hwmon/hwmon*/in*_label")):
            match = _LABEL_PATTERN.fullmatch(label_path.name)
            if match is None:
                continue
            try:
                label = label_path.read_text(encoding="ascii").strip()
            except OSError:
                continue  # an unreadable label simply cannot be matched
            if label in found:
                found[label].append(
                    {"hwmon": str(label_path.parent), "channel": match.group(1)}
                )
    return found


def measure_rails(
    driver_root=INA3221_DRIVERS,
) -> Tuple[Optional[float], Dict[str, Dict[str, object]], Optional[str]]:
    """One all-or-nothing rail read: ``(total_mw|None, details, error|None)``.

    ``details`` maps each successfully read rail to its hwmon directory,
    channel, raw mV/mA and rail mW. When the total is None the details are
    diagnostic only: they are a partial view and must never be summed.
    """
    channels = scan_rail_channels(driver_root)
    rails: Dict[str, Dict[str, object]] = {}
    problems: List[str] = []
    for label in RAIL_LABELS:
        hits = channels[label]
        if len(hits) != 1:
            problems.append(
                "%s: expected exactly one channel, found %d" % (label, len(hits))
            )
            continue
        hwmon = Path(hits[0]["hwmon"])
        channel = hits[0]["channel"]
        try:
            voltage_mv = float(
                (hwmon / ("in{}_input".format(channel)))
                .read_text(encoding="ascii").strip()
            )
            current_ma = float(
                (hwmon / ("curr{}_input".format(channel)))
                .read_text(encoding="ascii").strip()
            )
        except (OSError, ValueError) as exc:
            problems.append("%s: %s" % (label, exc))
            continue
        if (
            not math.isfinite(voltage_mv) or not math.isfinite(current_ma)
            or voltage_mv < 0 or current_ma < 0
        ):
            problems.append(
                "%s: invalid voltage/current (%r mV, %r mA)"
                % (label, voltage_mv, current_ma)
            )
            continue
        rail_mw = voltage_mv * current_ma / 1000.0
        if not math.isfinite(rail_mw):
            problems.append("%s: non-finite rail power" % label)
            continue
        rails[label] = {
            "hwmon": str(hwmon),
            "channel": channel,
            "voltage_mv": voltage_mv,
            "current_ma": current_ma,
            "rail_mw": rail_mw,
        }
    if problems or len(rails) != len(RAIL_LABELS):
        detail = "; ".join(problems) or "incomplete rail set"
        return None, rails, detail
    total_mw = sum(rails[label]["rail_mw"] for label in RAIL_LABELS)
    if not math.isfinite(total_mw):
        return None, rails, "non-finite total rail power"
    return total_mw, rails, None


def read_rails_mw(driver_root=INA3221_DRIVERS) -> float:
    """Return the three-rail module sum in mW; raise on any rail problem."""
    total_mw, _rails, error = measure_rails(driver_root)
    if error is not None:
        raise OSError("无法读取 AGX 三轨功率：" + error)
    return total_mw


def boundary_metadata() -> Dict[str, object]:
    """Real measurement boundary for reports: rails, units, scope, exclusions."""
    return {
        "rails": list(RAIL_LABELS),
        "units": "mW per reading (per rail mV * mA / 1000), mJ for energy",
        "scope": "AGX Orin module rail sum VDD_GPU_SOC + VDD_CPU_CV + "
                 "VIN_SYS_5V0; not wall-plug and not GPU-only power",
        "formula": "total_mw = sum over rails of voltage_mv * current_ma / 1000",
        "excluded": dict(RAIL_EXCLUSIONS),
        "source": "NVIDIA Jetson AGX Orin power documentation "
                  "(VDDQ inside VIN_SYS_5V0)",
    }

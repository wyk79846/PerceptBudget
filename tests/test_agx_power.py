import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from perceptbudget import agx_power, device_config
from perceptbudget.power import PowerMonitor


AGX_CONFIG = {
    "schema_version": 1,
    "device": "jetson_agx_orin",
    "power": {"rails": list(agx_power.RAIL_LABELS)},
}

# Base rail values: GPU 5000 mW, CPU 4000 mW, 5V0 10000 mW -> 19000 mW total.
BASE_RAILS = {
    ("gpu", "in0_label"): "VDD_GPU_SOC",
    ("gpu", "in0_input"): "5000",
    ("gpu", "curr0_input"): "1000",
    ("cpu", "in1_label"): "VDD_CPU_CV",
    ("cpu", "in1_input"): "8000",
    ("cpu", "curr1_input"): "500",
    ("rail5v0", "in0_label"): "VIN_SYS_5V0",
    ("rail5v0", "in0_input"): "5000",
    ("rail5v0", "curr0_input"): "2000",
    # Present on the device but deliberately excluded from the sum.
    ("gpu", "in2_label"): "VDDQ_VDD2_1V8AO",
    ("gpu", "in2_input"): "1800",
    ("gpu", "curr2_input"): "3000",
}


class AgxPowerTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        temp_root = Path(self.temporary.name)
        self.driver_root = temp_root / "sys/bus/i2c/drivers"
        driver = self.driver_root / "ina3221x"
        driver.mkdir(parents=True)
        self.hwmon = {}
        for name, address in (("gpu", "1-0040"), ("rail5v0", "1-0041")):
            device = temp_root / ("sys/devices/platform/ina3221/" + address)
            (driver / address).symlink_to(device, target_is_directory=True)
            hwmon = device / "hwmon/hwmon0"
            hwmon.mkdir(parents=True)
            self.hwmon[name] = hwmon
        self.hwmon["cpu"] = self.hwmon["gpu"]  # two channels on the same INA3221
        for (name, file_name), value in BASE_RAILS.items():
            (self.hwmon[name] / file_name).write_text(str(value), encoding="ascii")
        # Keep the inherited-environment probe deterministic either way.
        env_patch = patch.dict(os.environ)
        env_patch.start()
        self.addCleanup(env_patch.stop)
        os.environ.pop(device_config.ENV, None)

    def _write(self, name, file_name, value):
        (self.hwmon[name] / file_name).write_text(str(value), encoding="ascii")

    def _write_config_file(self):
        config = {
            "schema_version": 1,
            "device": "jetson_agx_orin",
            "nvpmodel": {"name": "MAXN", "id": 0},
            "profiles": {
                profile: {"gpu_hz": 1000, "emc_hz": 1000, "cpu_khz": 1000}
                for profile in device_config.PROFILE_NAMES
            },
            "power": {"rails": list(agx_power.RAIL_LABELS)},
            "runtime_costs": str(Path(self.temporary.name) / "costs.json"),
        }
        path = Path(self.temporary.name) / "device.json"
        path.write_text(json.dumps(config), encoding="ascii")
        return str(path)

    def _record_sample(self, monitor, timestamp, *, missing=False, total_mw=None):
        if missing:
            (self.hwmon["gpu"] / "curr0_input").unlink()
        elif total_mw is not None:
            # Constant GPU rail 2000 mW; split the remainder across the others.
            remainder = total_mw - 2000.0
            self._write("gpu", "curr0_input", 400)
            self._write("cpu", "curr1_input", remainder / 2 / 8.0)
            self._write("rail5v0", "curr0_input", remainder / 2 / 5.0)
        with patch("perceptbudget.power.time.monotonic", return_value=timestamp):
            return monitor.sample()

    def test_sums_three_rails_and_excludes_vddq_and_shunt_sum(self):
        total_mw, rails, error = agx_power.measure_rails(self.driver_root)

        self.assertIsNone(error)
        self.assertAlmostEqual(total_mw, 19000.0)
        self.assertEqual(sorted(rails), sorted(agx_power.RAIL_LABELS))
        self.assertAlmostEqual(rails["VDD_GPU_SOC"]["rail_mw"], 5000.0)
        self.assertAlmostEqual(rails["VDD_CPU_CV"]["rail_mw"], 4000.0)
        self.assertAlmostEqual(rails["VIN_SYS_5V0"]["rail_mw"], 10000.0)
        self.assertNotIn("VDDQ_VDD2_1V8AO", rails)
        self.assertAlmostEqual(
            agx_power.read_rails_mw(self.driver_root), 19000.0
        )

        metadata = agx_power.boundary_metadata()
        self.assertEqual(metadata["rails"], list(agx_power.RAIL_LABELS))
        self.assertIn("VDDQ_VDD2_1V8AO", metadata["excluded"])
        self.assertIn("sum of shunt voltages", metadata["excluded"])

    def test_missing_rail_is_recorded_missing_not_a_partial_sum(self):
        (self.hwmon["rail5v0"] / "in0_label").unlink()

        with self.assertRaises(OSError) as raised:
            agx_power.read_rails_mw(self.driver_root)
        self.assertIn("VIN_SYS_5V0", str(raised.exception))

        monitor = PowerMonitor(0.1, driver_root=self.driver_root,
                               device_config=AGX_CONFIG)
        reading = monitor.sample()
        self.assertIsNone(reading.power_mw)
        self.assertIn("VIN_SYS_5V0", reading.error)
        report = monitor.integrate_report(
            reading.timestamp - 1.0, reading.timestamp + 1.0,
        )
        self.assertIsNone(report.energy_mj)
        self.assertEqual(report.coverage_fraction, 0.0)
        self.assertGreaterEqual(report.missing_count, 1)
        self.assertIsNone(report.total_energy_mj)

    def test_duplicate_rail_channel_is_recorded_missing(self):
        self._write("gpu", "in3_label", "VIN_SYS_5V0")
        self._write("gpu", "in3_input", "5000")
        self._write("gpu", "curr3_input", "2000")

        total_mw, rails, error = agx_power.measure_rails(self.driver_root)
        self.assertIsNone(total_mw)
        self.assertIn("VIN_SYS_5V0", error)
        self.assertIn("found 2", error)
        self.assertNotIn("VIN_SYS_5V0", rails)  # never a partial sum

        monitor = PowerMonitor(0.1, driver_root=self.driver_root,
                               device_config=AGX_CONFIG)
        self.assertIsNone(monitor.sample().power_mw)

    def test_illegal_current_or_voltage_is_recorded_missing(self):
        for file_name, value in (
            ("curr0_input", "-1000"),   # negative current
            ("curr0_input", "nan"),     # non-finite current
            ("in0_input", "nan"),       # non-finite voltage
        ):
            with self.subTest(file_name=file_name, value=value):
                original = (self.hwmon["gpu"] / file_name).read_text(
                    encoding="ascii")
                self._write("gpu", file_name, value)
                try:
                    total_mw, _rails, error = agx_power.measure_rails(
                        self.driver_root)
                    self.assertIsNone(total_mw)
                    self.assertIsNotNone(error)
                    monitor = PowerMonitor(
                        0.1, driver_root=self.driver_root,
                        device_config=AGX_CONFIG,
                    )
                    reading = monitor.sample()
                    self.assertIsNone(reading.power_mw)
                    self.assertIsNotNone(reading.error)
                finally:
                    self._write("gpu", file_name, original.strip())

    def test_monitor_integrates_full_window_in_agx_mode(self):
        monitor = PowerMonitor(0.1, driver_root=self.driver_root,
                               max_gap_seconds=20.0, device_config=AGX_CONFIG)
        self._record_sample(monitor, 0.0, total_mw=2000.0)
        self._record_sample(monitor, 10.0, total_mw=6000.0)

        report = monitor.integrate_report(0.0, 10.0)

        self.assertAlmostEqual(report.energy_mj, 40000.0)
        self.assertAlmostEqual(report.coverage_seconds, 10.0)
        self.assertAlmostEqual(report.coverage_fraction, 1.0)
        self.assertEqual(report.missing_count, 0)
        self.assertAlmostEqual(report.total_energy_mj, 40000.0)
        self.assertEqual(monitor.rail_labels, agx_power.RAIL_LABELS)
        self.assertEqual(
            monitor.boundary_metadata["rails"], list(agx_power.RAIL_LABELS)
        )

    def test_agx_mode_gap_inside_window_reports_no_total(self):
        monitor = PowerMonitor(0.1, driver_root=self.driver_root,
                               max_gap_seconds=20.0, device_config=AGX_CONFIG)
        self._record_sample(monitor, 0.0, total_mw=2000.0)
        self._record_sample(monitor, 1.0, missing=True)
        self._record_sample(monitor, 2.0, total_mw=2000.0)
        self._record_sample(monitor, 3.0, total_mw=2000.0)

        report = monitor.integrate_report(0.0, 3.0)

        self.assertAlmostEqual(report.energy_mj, 2000.0)
        self.assertAlmostEqual(report.coverage_fraction, 1.0 / 3.0)
        self.assertEqual(report.missing_count, 1)
        self.assertIsNone(report.total_energy_mj)

    def test_unset_config_keeps_nx_vdd_in(self):
        self._write("gpu", "in3_label", "VDD_IN")
        self._write("gpu", "in3_input", "5000")
        self._write("gpu", "curr3_input", "1200")

        monitor = PowerMonitor(0.01, driver_root=self.driver_root)
        reading = monitor.sample()

        self.assertAlmostEqual(reading.power_mw, 6000.0)
        self.assertIsNone(reading.error)
        self.assertEqual(monitor.rail_labels, ("VDD_IN",))
        self.assertEqual(monitor.boundary_metadata["rails"], ["VDD_IN"])

    def test_explicit_none_overrides_set_environment_and_keeps_nx(self):
        os.environ[device_config.ENV] = self._write_config_file()
        self._write("gpu", "in3_label", "VDD_IN")
        self._write("gpu", "in3_input", "5000")
        self._write("gpu", "curr3_input", "1200")

        monitor = PowerMonitor(0.01, driver_root=self.driver_root,
                               device_config=None)
        reading = monitor.sample()

        self.assertAlmostEqual(reading.power_mw, 6000.0)
        self.assertEqual(monitor.rail_labels, ("VDD_IN",))

    def test_environment_config_file_selects_agx_rail_mode(self):
        os.environ[device_config.ENV] = self._write_config_file()

        monitor = PowerMonitor(0.01, driver_root=self.driver_root)
        reading = monitor.sample()

        self.assertAlmostEqual(reading.power_mw, 19000.0)
        self.assertIsNone(reading.error)
        self.assertEqual(monitor.rail_labels, agx_power.RAIL_LABELS)
        metadata = monitor.boundary_metadata
        self.assertIn("VDDQ_VDD2_1V8AO", metadata["excluded"])
        self.assertIn("scope", metadata)


if __name__ == "__main__":
    unittest.main()

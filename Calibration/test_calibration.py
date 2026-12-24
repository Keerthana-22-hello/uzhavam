
"""
MODULE 1: SOIL CALIBRATION TESTING

Tests the calibration functions independently
and verifies the integrated calibration pipeline.
"""

import unittest
import math

from calibration import (
    calibrate_ph,
    calibrate_ec,
    calibrate_moisture,
    calibrate_temperature,
    calibrate_soil,
    PH_REFERENCES,
    EC_REFERENCES,
    MOISTURE_DRY_REFERENCE,
    MOISTURE_WET_REFERENCE,
    TEMP_REFERENCE,
    TEMP_RAW_AT_REFERENCE
)


class TestPHCalibration(unittest.TestCase):

    def test_reference_points(self):
        for raw, expected in PH_REFERENCES:
            self.assertAlmostEqual(
                calibrate_ph(raw),
                expected,
                places=2
            )

    def test_normal_reading(self):
        result = calibrate_ph(6.65)
        self.assertAlmostEqual(result, 7.11, places=2)

    def test_minimum_boundary(self):
        self.assertGreaterEqual(calibrate_ph(0), 0)

    def test_maximum_boundary(self):
        self.assertLessEqual(calibrate_ph(14), 14)

    def test_negative_input(self):
        with self.assertRaises(ValueError):
            calibrate_ph(-1)

    def test_non_numeric_input(self):
        with self.assertRaises(ValueError):
            calibrate_ph("invalid")


class TestECCalibration(unittest.TestCase):

    def test_reference_points(self):
        for raw, expected in EC_REFERENCES:
            self.assertAlmostEqual(
                calibrate_ec(raw),
                expected,
                places=2
            )

    def test_normal_reading(self):
        result = calibrate_ec(1350)
        self.assertAlmostEqual(result, 1392.37, places=2)

    def test_zero_reading(self):
        self.assertEqual(calibrate_ec(0), 0)

    def test_negative_input(self):
        with self.assertRaises(ValueError):
            calibrate_ec(-100)


class TestMoistureCalibration(unittest.TestCase):

    def test_dry_reference(self):
        self.assertEqual(
            calibrate_moisture(MOISTURE_DRY_REFERENCE),
            0
        )

    def test_wet_reference(self):
        self.assertEqual(
            calibrate_moisture(MOISTURE_WET_REFERENCE),
            100
        )

    def test_normal_reading(self):
        self.assertAlmostEqual(
            calibrate_moisture(1850),
            63.89,
            places=2
        )

    def test_below_dry_boundary(self):
        self.assertEqual(calibrate_moisture(3500), 0)

    def test_above_wet_boundary(self):
        self.assertEqual(calibrate_moisture(500), 100)

    def test_negative_input(self):
        with self.assertRaises(ValueError):
            calibrate_moisture(-100)


class TestTemperatureProcessing(unittest.TestCase):

    def test_reference_temperature(self):
        self.assertEqual(
            calibrate_temperature(TEMP_RAW_AT_REFERENCE),
            TEMP_REFERENCE
        )

    def test_normal_reading(self):
        self.assertEqual(
            calibrate_temperature(28.5),
            29.3
        )

    def test_non_numeric_input(self):
        with self.assertRaises(ValueError):
            calibrate_temperature("hot")



class TestIntegratedCalibration(unittest.TestCase):

    def setUp(self):
        self.raw = {
            "ph": 6.65,
            "ec": 1350.0,
            "moisture": 1850.0,
            "temperature": 28.5
        }

    def test_complete_calibration(self):

        result = calibrate_soil(self.raw)

        measurements = result["calibrated_measurements"]
        metadata = result["metadata"]

        self.assertAlmostEqual(measurements["ph"], 7.11, places=2)
        self.assertAlmostEqual(measurements["ec_us_cm"], 1392.37, places=2)
        self.assertAlmostEqual(measurements["moisture_percent"], 63.89, places=2)
        self.assertAlmostEqual(measurements["temperature_c"], 29.3, places=2)

        self.assertEqual(metadata["status"], "SUCCESS")

    def test_raw_values_preserved(self):

        result = calibrate_soil(self.raw)

        self.assertEqual(
            result["raw_measurements"],
            self.raw
        )

    def test_missing_sensor(self):

        with self.assertRaises(ValueError):
            calibrate_soil({"ph": 6.65, "ec": 1350})

    def test_invalid_input_structure(self):

        with self.assertRaises(ValueError):
            calibrate_soil("invalid")

    def test_invalid_sensor_value(self):

        invalid_input = self.raw.copy()
        invalid_input["ph"] = "invalid"

        with self.assertRaises(ValueError):
            calibrate_soil(invalid_input)



if __name__ == "__main__":
    unittest.main(verbosity=2)

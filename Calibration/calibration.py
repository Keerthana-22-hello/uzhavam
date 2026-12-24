
"""
MODULE 1: SOIL CALIBRATION
Standalone Python prototype.

No hardware communication or external libraries required.
All input readings and calibration references are simulated.
"""

import math


from calibration_config import (
    PH_REFERENCES,
    EC_REFERENCES,
    MOISTURE_DRY_REFERENCE,
    MOISTURE_WET_REFERENCE,
    TEMP_REFERENCE,
    TEMP_RAW_AT_REFERENCE,
    DECIMAL_PLACES,
    RAW_INPUT_LIMITS,
    PH_MIN,
    PH_MAX,
    MOISTURE_MIN,
    MOISTURE_MAX,
        CALIBRATION_VERSION,
    CALIBRATION_MODE
)


def validate_reference_points(reference_points, name):

    if len(reference_points) < 2:
        raise ValueError(
            f"{name} requires at least two reference points."
        )

    previous_raw = None

    for raw, reference in reference_points:

        raw = validate_reading(raw, f"{name} raw reference")
        reference = validate_reading(
            reference, f"{name} known reference"
        )

        if previous_raw is not None and raw <= previous_raw:
            raise ValueError(
                f"{name} raw reference points must be increasing."
            )

        previous_raw = raw


def validate_reading(value, name):

    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be numeric.")

    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite.")

    return float(value)


def validate_sensor_range(value, sensor):

    lower, upper = RAW_INPUT_LIMITS[sensor]

    if not lower <= value <= upper:
        raise ValueError(
            f"{sensor} reading {value} is outside "
            f"the configured range ({lower}, {upper})."
        )

# ==========================================================
# 2. INPUT VALIDATION
# ==========================================================

def validate_reading(value, name):
    """Check whether an input is a valid finite number."""

    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a numeric value.")

    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite.")

    return float(value)


# ==========================================================
# 3. GENERIC LINEAR INTERPOLATION
# ==========================================================

def linear_calibration(raw, reference_points):
    """
    Convert raw readings using calibration reference pairs.

    Each pair contains:
        (raw_sensor_value, known_reference_value)

    Uses piecewise linear interpolation.
    """

    points = sorted(reference_points, key=lambda p: p[0])

    if len(points) < 2:
        raise ValueError("At least two calibration points required.")

    for i in range(len(points) - 1):
        x1, y1 = points[i]
        x2, y2 = points[i + 1]

        if x1 == x2:
            raise ValueError("Duplicate raw calibration points.")

    # Find the appropriate calibration segment.
    if raw <= points[0][0]:
        x1, y1 = points[0]
        x2, y2 = points[1]

    elif raw >= points[-1][0]:
        x1, y1 = points[-2]
        x2, y2 = points[-1]

    else:
        for i in range(len(points) - 1):
            x1, y1 = points[i]
            x2, y2 = points[i + 1]

            if x1 <= raw <= x2:
                break

    # Linear calibration equation:
    # y = y1 + ((raw - x1) / (x2 - x1)) * (y2 - y1)

    calibrated = y1 + (
        (raw - x1) / (x2 - x1)
    ) * (y2 - y1)

    return calibrated


# ==========================================================
# 4. pH CALIBRATION
# ==========================================================

def calibrate_ph(raw_ph):
    raw_ph = validate_reading(raw_ph, "pH")
    validate_sensor_range(raw_ph, "ph")

    calibrated_ph = linear_calibration(
        raw_ph,
        PH_REFERENCES
    )

    return round(
        max(PH_MIN, min(PH_MAX, calibrated_ph)),
        DECIMAL_PLACES
    )


# ==========================================================
# 5. EC CALIBRATION
# ==========================================================

def calibrate_ec(raw_ec):
    raw_ec = validate_reading(raw_ec, "EC")

    validate_sensor_range(raw_ec, "ec")

    calibrated_ec = linear_calibration(
        raw_ec,
        EC_REFERENCES
    )

    return round(max(0.0, calibrated_ec), DECIMAL_PLACES)


# ==========================================================
# 6. SOIL MOISTURE CALIBRATION
# ==========================================================

def calibrate_moisture(raw_moisture):
    raw_moisture = validate_reading(
        raw_moisture,
        "Soil moisture"
    )

    validate_sensor_range(raw_moisture, "moisture")

    moisture = (
        (MOISTURE_DRY_REFERENCE - raw_moisture)
        /
        (MOISTURE_DRY_REFERENCE - MOISTURE_WET_REFERENCE)
    ) * 100

    moisture = max(
        MOISTURE_MIN,
        min(MOISTURE_MAX, moisture)
    )

    return round(moisture, DECIMAL_PLACES)


# ==========================================================
# 7. TEMPERATURE PROCESSING
# ==========================================================

def calibrate_temperature(raw_temperature):
    raw_temperature = validate_reading(
        raw_temperature,
        "Temperature"
    )
    validate_sensor_range(raw_temperature, "temperature")

    # Calculate correction offset using reference reading.
    temperature_offset = (
        TEMP_REFERENCE - TEMP_RAW_AT_REFERENCE
    )

    calibrated_temperature = (
        raw_temperature + temperature_offset
    )

    return round(calibrated_temperature, DECIMAL_PLACES)


# ==========================================================
# 8. MAIN CALIBRATION FUNCTION
# ==========================================================


def calibrate_soil(raw_readings):
    """
    Main soil calibration pipeline.

    Input:
        Dictionary containing four raw sensor readings.

    Output:
        Dictionary containing raw measurements,
        calibrated measurements and metadata.
    """

    # Validate calibration configuration
    validate_calibration_config()

    # Validate input structure
    if not isinstance(raw_readings, dict):
        raise ValueError("Input must be a dictionary.")

    required_sensors = [
        "ph",
        "ec",
        "moisture",
        "temperature"
    ]

    missing = [
        sensor for sensor in required_sensors
        if sensor not in raw_readings
    ]

    if missing:
        raise ValueError(
            f"Missing sensor readings: {missing}"
        )

    # Preserve original raw readings
    raw_measurements = {
        sensor: validate_reading(
            raw_readings[sensor], sensor
        )
        for sensor in required_sensors
    }

    # Perform calibration
    calibrated_measurements = {
        "ph": calibrate_ph(raw_measurements["ph"]),

        "ec_us_cm": calibrate_ec(
            raw_measurements["ec"]
        ),

        "moisture_percent": calibrate_moisture(
            raw_measurements["moisture"]
        ),

        "temperature_c": calibrate_temperature(
            raw_measurements["temperature"]
        )
    }

    # Standardized output
    return {
        "raw_measurements": raw_measurements,

        "calibrated_measurements": calibrated_measurements,

        "metadata": {
            "calibration_version": CALIBRATION_VERSION,
            "calibration_mode": CALIBRATION_MODE,
            "status": "SUCCESS"
        }
    }

def validate_calibration_config():

    validate_reference_points(PH_REFERENCES, "pH")
    validate_reference_points(EC_REFERENCES, "EC")

    if MOISTURE_DRY_REFERENCE <= MOISTURE_WET_REFERENCE:
        raise ValueError("Invalid moisture calibration references")

    validate_reading(TEMP_REFERENCE, "Temperature reference")
    validate_reading(TEMP_RAW_AT_REFERENCE, "Raw temperature reference")

    for sensor, limits in RAW_INPUT_LIMITS.items():
        minimum, maximum = limits

        validate_reading(minimum, f"{sensor} minimum")
        validate_reading(maximum, f"{sensor} maximum")

        if minimum >= maximum:
            raise ValueError(f"Invalid input limits for {sensor}")

# ==========================================================
# 9. PROGRAM EXECUTION
# ==========================================================


if __name__ == "__main__":

    # Simulated raw sensor input
    raw_readings = {
        "ph": 6.65,
        "ec": 1350.0,
        "moisture": 1850.0,
        "temperature": 28.5
    }

    result = calibrate_soil(raw_readings)

    print("\n========== SOIL CALIBRATION ==========")

    print("\nRAW MEASUREMENTS")

    for key, value in result["raw_measurements"].items():
        print(f"{key}: {value}")

    print("\nCALIBRATED MEASUREMENTS")

    for key, value in result["calibrated_measurements"].items():
        print(f"{key}: {value}")

    print("\nMETADATA")

    for key, value in result["metadata"].items():
        print(f"{key}: {value}")

    print("\n========== COMPLETE ==========")


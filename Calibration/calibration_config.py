
"""
SOILSURE - CALIBRATION CONFIGURATION

Contains simulated calibration references.
These values are placeholders until actual
hardware calibration is performed.
"""

# ------------------------------------------------
# pH CALIBRATION REFERENCES
# (Raw sensor reading, Known standard pH)
# ------------------------------------------------

PH_REFERENCES = [
    (3.72, 4.00),
    (6.55, 7.00),
    (9.38, 10.00)
]
# Simulated raw sensor input limits
RAW_INPUT_LIMITS = {
    "ph": (0.0, 14.0),
    "ec": (0.0, 5000.0),
    "moisture": (0.0, 4095.0),
    "temperature": (-20.0, 80.0)
}

# ------------------------------------------------
# EC CALIBRATION REFERENCES
# (Raw sensor reading, Known EC in µS/cm)
# ------------------------------------------------

EC_REFERENCES = [
    (0.0, 0.0),
    (1370.0, 1413.0)
]


# ------------------------------------------------
# SOIL MOISTURE REFERENCES
# ------------------------------------------------

MOISTURE_DRY_REFERENCE = 3000.0
MOISTURE_WET_REFERENCE = 1200.0


# ------------------------------------------------
# TEMPERATURE CALIBRATION REFERENCES
# ------------------------------------------------

TEMP_REFERENCE = 25.0
TEMP_RAW_AT_REFERENCE = 24.2


# ------------------------------------------------
# OUTPUT CONFIGURATION
# ------------------------------------------------

DECIMAL_PLACES = 2

PH_MIN = 0.0
PH_MAX = 14.0

MOISTURE_MIN = 0.0
MOISTURE_MAX = 100.0

CALIBRATION_VERSION = "1.0"
CALIBRATION_MODE = "SIMULATED"

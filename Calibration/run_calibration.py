
from calibration import calibrate_soil


def get_sensor_readings():

    print("\n========== SOIL SENSOR INPUT ==========")

    readings = {}

    readings["ph"] = float(input("Enter raw pH reading: "))
    readings["ec"] = float(input("Enter raw EC reading (uS/cm): "))
    readings["moisture"] = float(input("Enter raw moisture reading: "))
    readings["temperature"] = float(input("Enter raw temperature reading (C): "))

    return readings


def main():

    try:
        # Step 1: Get raw sensor readings
        raw_readings = get_sensor_readings()

        # Step 2: Calibrate the readings using Module 1
        result = calibrate_soil(raw_readings)

        # Step 3: Display raw readings
        print("\n========== RAW MEASUREMENTS ==========")

        for sensor, value in result["raw_measurements"].items():
            print(f"{sensor}: {value}")

        # Step 4: Display calibrated readings
        print("\n======= CALIBRATED MEASUREMENTS =======")

        for sensor, value in result["calibrated_measurements"].items():
            print(f"{sensor}: {value}")

        # Step 5: Display metadata
        print("\n========== CALIBRATION STATUS ==========")

        for key, value in result["metadata"].items():
            print(f"{key}: {value}")

    except ValueError as error:
        print(f"\nInput/Calibration Error: {error}")


if __name__ == "__main__":
    main()

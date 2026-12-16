
import argparse
import time

import serial

BAUD_RATE = 115200

def parse_packet(line):
    """
    Convert one UART CSV packet into usable sensor measurements.

    Expected format:
    DATA,000001,4250,125600,7800,065
    """

    fields = line.strip().split(",")

    # Check packet structure
    if len(fields) != 6:
        raise ValueError("Incorrect number of fields")

    if fields[0] != "DATA":
        raise ValueError("Invalid packet identifier")

    # Check that numeric fields contain only digits
    numeric_fields = fields[1:]

    if not all(field.isdigit() for field in numeric_fields):
        raise ValueError("Packet contains non-numeric data")

    # Check fixed field widths
    expected_lengths = [6, 4, 6, 4, 3]

    for field, expected_length in zip(
        numeric_fields, expected_lengths
    ):
        if len(field) != expected_length:
            raise ValueError("Incorrect field width")

    # Convert fixed-point values into normal units
    sequence = int(fields[1])
    temperature = int(fields[2]) / 100.0
    ro_frequency = int(fields[3]) / 1000.0
    propagation_delay = int(fields[4]) / 1000.0
    workload = int(fields[5])

    # Basic range validation
    if workload > 100:
        raise ValueError("Workload must be between 0 and 100")

    return {
        "sequence": sequence,
        "temperature_c": temperature,
        "ro_freq_mhz": ro_frequency,
        "prop_delay_ns": propagation_delay,
        "workload_pct": workload
    }

def display_measurements(data):
    print("\n---------- SENSOR DATA ----------")
    print(f"Sequence number     : {data['sequence']}")
    print(f"Temperature         : {data['temperature_c']:.2f} °C")
    print(f"RO frequency        : {data['ro_freq_mhz']:.3f} MHz")
    print(f"Propagation delay   : {data['prop_delay_ns']:.3f} ns")
    print(f"Workload            : {data['workload_pct']} %")
    print("---------------------------------\n")

def run_test():
    """Test valid and invalid UART packets without FPGA hardware."""

    print("\n=================================")
    print("UART RECEIVER VALIDATION TEST")
    print("=================================")

    test_cases = [
        {
            "name": "Valid packet 1",
            "packet": "DATA,000001,4250,125600,7800,065",
            "should_pass": True
        },
        {
            "name": "Valid packet 2",
            "packet": "DATA,000002,4300,125200,7850,070",
            "should_pass": True
        },
        {
            "name": "Invalid packet identifier",
            "packet": "TEMP,000003,4250,125600,7800,065",
            "should_pass": False
        },
        {
            "name": "Missing field",
            "packet": "DATA,000004,4250,125600,7800",
            "should_pass": False
        },
        {
            "name": "Non-numeric temperature",
            "packet": "DATA,000005,ABCD,125600,7800,065",
            "should_pass": False
        },
        {
            "name": "Incorrect field width",
            "packet": "DATA,000006,425,125600,7800,065",
            "should_pass": False
        },
        {
            "name": "Workload above 100",
            "packet": "DATA,000007,4250,125600,7800,105",
            "should_pass": False
        }
    ]

    passed = 0
    failed = 0

    for test in test_cases:
        print(f"\nTEST: {test['name']}")
        print(f"Packet: {test['packet']}")

        try:
            data = parse_packet(test["packet"])

            if test["should_pass"]:
                display_measurements(data)
                print("PASS: Valid packet accepted")
                passed += 1
            else:
                print("FAIL: Invalid packet was accepted")
                failed += 1

        except ValueError as error:

            if not test["should_pass"]:
                print(f"PASS: Invalid packet rejected ({error})")
                passed += 1
            else:
                print(f"FAIL: Valid packet rejected ({error})")
                failed += 1

    print("\n=================================")
    print("VALIDATION TEST SUMMARY")
    print("=================================")
    print(f"Tests passed : {passed}")
    print(f"Tests failed : {failed}")

    if failed == 0:
        print("\nALL VALIDATION TESTS PASSED")
    else:
        print("\nSOME VALIDATION TESTS FAILED")

    print("=================================")

    print("\n=================================")
    print("PARSER TEST COMPLETED")
    print("=================================")

def run_serial(port):
    """Read real UART packets from a serial port."""

    print("\n=================================")
    print("FPGA UART RECEIVER")
    print("=================================")
    print(f"Port      : {port}")
    print(f"Baud rate : {BAUD_RATE}")

    try:
        with serial.Serial(
            port=port,
            baudrate=BAUD_RATE,
            bytesize=serial.EIGHTBITS,
            parity=serial.PARITY_NONE,
            stopbits=serial.STOPBITS_ONE,
            timeout=2
        ) as ser:

            print("\nConnected. Waiting for FPGA packets...")

            # Some USB-UART devices reset when opened.
            time.sleep(2)
            ser.reset_input_buffer()

            while True:
                raw_data = ser.readline()

                if not raw_data:
                    continue

                try:
                    line = raw_data.decode("ascii").strip()

                    data = parse_packet(line)
                    display_measurements(data)

                except UnicodeDecodeError:
                    print("WARNING: Received non-ASCII data")

                except ValueError as error:
                    print(f"WARNING: Invalid packet: {error}")

    except serial.SerialException as error:
        print(f"\nSerial connection error: {error}")
        print("Check the COM port and device connection.")

if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="FPGA UART sensor packet receiver"
    )

    parser.add_argument(
        "--test",
        action="store_true",
        help="Test packet parsing without FPGA hardware"
    )

    parser.add_argument(
        "--port",
        type=str,
        default="COM3",
        help="Serial port, for example COM3"
    )

    args = parser.parse_args()

    if args.test:
        run_test()
    else:
        run_serial(args.port)
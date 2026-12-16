
import joblib
import pandas as pd
from pathlib import Path

from uart_receiver import parse_packet


MODEL_PATH = Path("models/my_model.joblib")

# Load the trained model bundle
if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Model not found: {MODEL_PATH.resolve()}"
    )

bundle = joblib.load(MODEL_PATH)

pipeline = bundle["pipeline"]
features = bundle["features"]
train_ranges = bundle["train_ranges"]


def predict_packet(packet_line):

    # Step 1: Parse UART packet
    measurements = parse_packet(packet_line)

    # Step 2: Arrange features in the exact training order
    input_data = pd.DataFrame(
        [[measurements[feature] for feature in features]],
        columns=features
    )

    # Step 3: Check training ranges
    out_of_range = []

    for feature in features:
        value = measurements[feature]
        minimum, maximum = train_ranges[feature]

        if not minimum <= value <= maximum:
            out_of_range.append(
                {
                    "feature": feature,
                    "value": value,
                    "minimum": minimum,
                    "maximum": maximum
                }
            )

    # Step 4: Withhold prediction if outside training range
    if out_of_range:

        print("\nWARNING: INPUT OUTSIDE TRAINING RANGE")
        print("------------------------------------")

        for item in out_of_range:
            print(
                f"{item['feature']}: {item['value']:.3f} "
                f"(expected training range: "
                f"{item['minimum']:.3f} to "
                f"{item['maximum']:.3f})"
            )

        print("\nML prediction withheld.")
        print("Check sensor calibration and measurement units.")

        return None

    # Step 5: Run model
    prediction = pipeline.predict(input_data)[0]

    probabilities = pipeline.predict_proba(input_data)[0]

    class_probabilities = dict(
        zip(pipeline.classes_, probabilities)
    )

    confidence = max(probabilities)

    # Step 6: Display result
    print("\n========== CHIP HEALTH PREDICTION ==========")

    print(f"Sequence number : {measurements['sequence']}")
    print(f"Temperature     : {measurements['temperature_c']:.2f} C")
    print(f"RO frequency    : {measurements['ro_freq_mhz']:.3f} MHz")
    print(f"Propagation delay: {measurements['prop_delay_ns']:.3f} ns")
    print(f"Workload        : {measurements['workload_pct']} %")

    print("\nPredicted health:", prediction)
    print(f"Model confidence: {confidence:.2%}")

    print("\nClass probabilities:")

    for class_name, probability in class_probabilities.items():
        print(f"{class_name:10s}: {probability:.2%}")

    print("============================================")

    return {
        "measurements": measurements,
        "prediction": prediction,
        "confidence": float(confidence),
        "probabilities": {
            name: float(probability)
            for name, probability in class_probabilities.items()
        }
    }


def run_test():

    print("\n============================================")
    print("UART TO MACHINE LEARNING BRIDGE TEST")
    print("============================================")

    # These are software integration test values,
    # chosen to fall within the model's training ranges.
    test_packets = [
        "DATA,000001,4250,230000,4500,065",
        "DATA,000002,5000,220000,4800,075",

        # This packet should be rejected by the range guard.
        "DATA,000003,4250,125600,7800,065"
    ]

    for packet in test_packets:

        print("\nReceived packet:", packet)

        try:
            result = predict_packet(packet)

            if result is None:
                print("TEST RESULT: RANGE CHECK REJECTED INPUT")
            else:
                print("TEST RESULT: PREDICTION COMPLETED")

        except ValueError as error:
            print("PACKET ERROR:", error)


if __name__ == "__main__":
    run_test()

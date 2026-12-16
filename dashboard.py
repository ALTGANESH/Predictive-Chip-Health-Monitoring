
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt

from pathlib import Path
from uart_receiver import parse_packet


# ============================================================
# 1. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Chip Health Digital Twin",
    page_icon="🔬",
    layout="wide"
)

st.title("🔬 Predictive Chip Health Monitoring")
st.caption("FPGA-based Chip Health Digital Twin | Artix-7")


# ============================================================
# 2. FILE PATHS AND MODEL CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

DATASET_PATH = BASE_DIR / "data" / "my_dataset.csv"
MODEL_PATH = BASE_DIR / "models" / "my_model.joblib"

FEATURES = [
    "temperature_c",
    "ro_freq_mhz",
    "prop_delay_ns",
    "workload_pct"
]

FEATURE_LABELS = {
    "temperature_c": "Temperature (°C)",
    "ro_freq_mhz": "Ring Oscillator Frequency (MHz)",
    "prop_delay_ns": "Propagation Delay (ns)",
    "workload_pct": "Workload (%)"
}

SAMPLE_PACKET = "DATA,000001,4250,230000,4500,065"


# ============================================================
# 3. LOAD TRAINED MODEL
# ============================================================

@st.cache_resource
def load_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH}"
        )

    bundle = joblib.load(MODEL_PATH)

    pipeline = bundle["pipeline"]
    features = bundle["features"]
    train_ranges = bundle["train_ranges"]

    return bundle, pipeline, features, train_ranges


try:
    bundle, pipeline, model_features, train_ranges = load_model()

except Exception as e:
    st.error(f"Unable to load the ML model: {e}")
    st.stop()


# ============================================================
# 4. COMMON HISTORICAL DATA CLEANING FUNCTION
# ============================================================

@st.cache_data
def load_cleaned_dataset():

    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATASET_PATH}"
        )

    df = pd.read_csv(DATASET_PATH)

    # Convert sensor columns to numeric values.
    for col in FEATURES:

        if col not in df.columns:
            raise ValueError(
                f"Required feature '{col}' is missing from dataset."
            )

        df[col] = pd.to_numeric(
            df[col],
            errors="coerce"
        )

        # Convert invalid sentinel values to missing values.
        df[col] = df[col].replace(-999, np.nan)

    # Convert timestamp, if available.
    if "timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(
            df["timestamp"],
            errors="coerce"
        )

    return df


# ============================================================
# 5. TRAINING RANGE VALIDATION
# ============================================================

def get_range_limits(feature):

    limits = train_ranges.get(feature)

    if limits is None:
        return None, None

    # Format: {"min": value, "max": value}
    if isinstance(limits, dict):

        minimum = limits.get("min")
        maximum = limits.get("max")

        return minimum, maximum

    # Format: [minimum, maximum] or (minimum, maximum)
    if isinstance(limits, (list, tuple, np.ndarray)):

        if len(limits) >= 2:
            return limits[0], limits[1]

    return None, None


def check_training_ranges(df):

    valid_mask = pd.Series(
        True,
        index=df.index
    )

    for feature in FEATURES:

        minimum, maximum = get_range_limits(feature)

        if minimum is None or maximum is None:
            continue

        valid_mask &= (
            (df[feature] >= minimum) &
            (df[feature] <= maximum)
        )

    return valid_mask


# ============================================================
# 6. UART PACKET ANALYSIS
# ============================================================

def analyze_uart_packet(packet_line):

    try:

        # Use the existing UART parser.
        parsed = parse_packet(packet_line)

        if parsed is None:
            raise ValueError("Invalid UART packet.")

        if not isinstance(parsed, dict):
            raise ValueError(
                "parse_packet() must return a dictionary. "
                "Check the return format in uart_receiver.py."
            )

        # Extract parsed sensor values.
        sensor_data = {}

        for feature in FEATURES:

            if feature not in parsed:
                raise ValueError(
                    f"UART parser did not return '{feature}'."
                )

            sensor_data[feature] = float(parsed[feature])

        # Reject invalid sensor readings.
        for feature, value in sensor_data.items():

            if not np.isfinite(value) or value == -999:
                raise ValueError(
                    f"Invalid sensor reading: {feature}"
                )

        # Validate individual feature ranges.
        packet_df = pd.DataFrame(
            [sensor_data],
            columns=model_features
        )

        range_mask = check_training_ranges(packet_df)

        if not bool(range_mask.iloc[0]):
            raise ValueError(
                "Sensor readings are outside the model's "
                "training ranges. Prediction withheld."
            )

        # Run ML prediction.
        prediction = pipeline.predict(packet_df)[0]

        probabilities = pipeline.predict_proba(packet_df)[0]

        classes = pipeline.classes_

        probability_data = {
            str(label): float(probability)
            for label, probability in zip(classes, probabilities)
        }

        confidence = float(np.max(probabilities)) * 100

        return {
            "success": True,
            "sensor_data": sensor_data,
            "prediction": str(prediction),
            "confidence": confidence,
            "probabilities": probability_data,
            "sequence": parsed.get("sequence", "N/A")
        }

    except Exception as e:

        return {
            "success": False,
            "error": str(e)
        }


# ============================================================
# 7. SESSION STATE
# ============================================================

if "packet_analysis" not in st.session_state:

    st.session_state.packet_analysis = analyze_uart_packet(
        SAMPLE_PACKET
    )

if "packet_source" not in st.session_state:

    st.session_state.packet_source = "Software sample packet"


# ============================================================
# 8. DASHBOARD STATUS
# ============================================================

st.warning(
    "SOFTWARE DEMONSTRATION MODE: "
    "The dashboard currently uses sample UART data and "
    "historical simulated data. Physical FPGA USB-UART "
    "communication has not yet been validated."
)


# ============================================================
# 9. DASHBOARD TABS
# ============================================================

overview_tab, trends_tab, health_tab, system_tab = st.tabs(
    [
        "📊 Overview",
        "📈 Performance Trends",
        "🧠 Historical ML Health Analysis",
        "⚙️ System Information"
    ]
)


# ============================================================
# TAB 1: OVERVIEW
# ============================================================

with overview_tab:

    st.header("Current Chip Health Overview")

    st.caption(
        f"Data source: {st.session_state.packet_source}"
    )

    result = st.session_state.packet_analysis

    if result and result["success"]:

        sensor_data = result["sensor_data"]

        # Sensor readings.
        col1, col2, col3, col4 = st.columns(4)

        col1.metric(
            "Temperature",
            f"{sensor_data['temperature_c']:.2f} °C"
        )

        col2.metric(
            "RO Frequency",
            f"{sensor_data['ro_freq_mhz']:.3f} MHz"
        )

        col3.metric(
            "Propagation Delay",
            f"{sensor_data['prop_delay_ns']:.3f} ns"
        )

        col4.metric(
            "Workload",
            f"{sensor_data['workload_pct']:.0f}%"
        )

        st.divider()

        st.subheader("ML Health Prediction")

        col1, col2 = st.columns(2)

        with col1:

            prediction = result["prediction"]

            if prediction == "Healthy":
                st.success(f"Health Status: {prediction}")

            elif prediction == "Warning":
                st.warning(f"Health Status: {prediction}")

            else:
                st.error(f"Health Status: {prediction}")

            st.metric(
                "Model Confidence Score",
                f"{result['confidence']:.2f}%"
            )

            st.caption(
                "Confidence is the model's prediction score, "
                "not a verified probability of chip failure."
            )

        with col2:

            st.write("Prediction Score Distribution")

            probability_df = pd.DataFrame(
                {
                    "Health Status": list(
                        result["probabilities"].keys()
                    ),
                    "Score (%)": [
                        value * 100
                        for value in result["probabilities"].values()
                    ]
                }
            )

            probability_df = probability_df.set_index(
                "Health Status"
            )

            st.bar_chart(probability_df)

    else:

        st.warning(
            "No valid packet prediction is available."
        )

        if result:
            st.error(result["error"])

    st.divider()

    st.caption(
        "This section displays the latest software sample "
        "or manually analyzed UART packet. It is not a live "
        "hardware measurement."
    )


# ============================================================
# TAB 2: PERFORMANCE TRENDS
# ============================================================

with trends_tab:

    st.header("Historical Sensor Performance Trends")

    st.write(
        "This section visualizes sensor readings from the "
        "historical dataset after common data cleaning."
    )

    try:

        df = load_cleaned_dataset()

        if "device_id" in df.columns:

            devices = sorted(
                df["device_id"].dropna().unique().tolist()
            )

            selected_device = st.selectbox(
                "Select Device",
                devices,
                key="trend_device"
            )

            device_df = df[
                df["device_id"] == selected_device
            ].copy()

        else:

            device_df = df.copy()

        # Preserve missing-value information.
        missing_counts = device_df[FEATURES].isna().sum()

        st.subheader("Dataset Cleaning Summary")

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Records",
            len(device_df)
        )

        col2.metric(
            "Missing Sensor Values",
            int(missing_counts.sum())
        )

        col3.metric(
            "Complete Records",
            int(device_df[FEATURES].notna().all(axis=1).sum())
        )

        st.caption(
            "Missing values are retained as NaN in the shared "
            "cleaned dataset. Median imputation is used only "
            "to prepare data for graph display."
        )

        # Create a separate copy for plotting.
        plot_df = device_df.copy()

        # Apply the model's fitted imputer for visualization.
        imputer = pipeline.named_steps["impute"]

        plot_df[FEATURES] = imputer.transform(
            plot_df[model_features]
        )

        # Use timestamp if available, otherwise use step.
        if (
            "timestamp" in plot_df.columns and
            plot_df["timestamp"].notna().any()
        ):

            plot_df = plot_df.sort_values("timestamp")

            x_axis = "timestamp"

        elif "step" in plot_df.columns:

            plot_df = plot_df.sort_values("step")

            x_axis = "step"

        else:

            plot_df = plot_df.reset_index(drop=True)

            x_axis = None

        st.subheader("Sensor Performance Graphs")

        graph_col1, graph_col2 = st.columns(2)

        graph_columns = [
            (graph_col1, "temperature_c"),
            (graph_col2, "ro_freq_mhz"),
            (graph_col1, "prop_delay_ns"),
            (graph_col2, "workload_pct")
        ]

        for graph_col, feature in graph_columns:

            with graph_col:

                st.markdown(
                    f"**{FEATURE_LABELS[feature]}**"
                )

                if x_axis:

                    chart_data = plot_df[
                        [x_axis, feature]
                    ].dropna().set_index(x_axis)

                    st.line_chart(chart_data)

                else:

                    st.line_chart(
                        plot_df[[feature]].dropna()
                    )

        st.info(
            f"Median imputation was applied for graph display. "
            f"{int(missing_counts.sum())} missing sensor values "
            "were present in the selected device's original records."
        )

    except Exception as e:

        st.error(
            f"Unable to display performance trends: {e}"
        )


# ============================================================
# TAB 3: HISTORICAL ML HEALTH ANALYSIS
# ============================================================

with health_tab:

    st.header("Historical ML Health Analysis")

    st.write(
        "The trained Random Forest model analyzes historical "
        "sensor readings and classifies chip health."
    )

    st.caption(
        "Predictions are generated only for records that have "
        "complete sensor readings and fall within the model's "
        "individual training feature ranges."
    )

    try:

        # Use the SAME shared cleaning function.
        df = load_cleaned_dataset()

        if "device_id" in df.columns:

            devices = sorted(
                df["device_id"].dropna().unique().tolist()
            )

            selected_device = st.selectbox(
                "Select Device for Health Analysis",
                devices,
                key="health_device"
            )

            device_df = df[
                df["device_id"] == selected_device
            ].copy()

        else:

            device_df = df.copy()

        # Step 1: Identify records with missing sensor values.
        complete_mask = device_df[FEATURES].notna().all(axis=1)

        # Step 2: Check training ranges.
        range_mask = check_training_ranges(device_df)

        # Step 3: Only complete and in-range records can be predicted.
        valid_mask = complete_mask & range_mask

        valid_df = device_df.loc[valid_mask].copy()

        missing_count = int((~complete_mask).sum())

        out_of_range_count = int(
            (complete_mask & ~range_mask).sum()
        )

        withheld_count = int((~valid_mask).sum())

        # Summary metrics.
        st.subheader("Analysis Summary")

        col1, col2, col3, col4 = st.columns(4)

        col1.metric(
            "Total Records",
            len(device_df)
        )

        col2.metric(
            "Valid Records",
            len(valid_df)
        )

        col3.metric(
            "Missing Records",
            missing_count
        )

        col4.metric(
            "Withheld Records",
            withheld_count
        )

        st.caption(
            f"Records outside training ranges: {out_of_range_count}"
        )

        # Step 4: Predict health only for valid records.
        if len(valid_df) > 0:

            X = valid_df[model_features]

            predictions = pipeline.predict(X)

            valid_df["predicted_health"] = predictions

            # Store prediction probabilities.
            probabilities = pipeline.predict_proba(X)

            classes = pipeline.classes_

            for index, class_name in enumerate(classes):

                valid_df[
                    f"score_{class_name}"
                ] = probabilities[:, index]

            st.divider()

            st.subheader("Predicted Health Distribution")

            health_counts = (
                valid_df["predicted_health"]
                .value_counts()
                .reindex(
                    ["Healthy", "Warning", "Critical"],
                    fill_value=0
                )
            )

            distribution_df = pd.DataFrame({
                "Health Status": health_counts.index,
                "Number of Records": health_counts.values
            })

            st.bar_chart(
                distribution_df.set_index("Health Status")
            )

            # Step 5: Health trend.
            st.subheader("Historical Health Trend")

            if "timestamp" in valid_df.columns:

                valid_df = valid_df.sort_values("timestamp")

                x_axis = "timestamp"

            elif "step" in valid_df.columns:

                valid_df = valid_df.sort_values("step")

                x_axis = "step"

            else:

                valid_df = valid_df.reset_index(drop=True)

                x_axis = None

            health_mapping = {
                "Healthy": 0,
                "Warning": 1,
                "Critical": 2
            }

            valid_df["health_level"] = (
                valid_df["predicted_health"]
                .map(health_mapping)
            )

            if x_axis:

                health_chart = valid_df[
                    [x_axis, "health_level"]
                ].dropna().set_index(x_axis)

                st.line_chart(health_chart)

            else:

                st.line_chart(
                    valid_df[["health_level"]]
                )

            st.caption(
                "Health level: 0 = Healthy, 1 = Warning, "
                "2 = Critical."
            )

            # Step 6: Recent predictions.
            st.subheader("Recent ML Predictions")

            display_columns = []

            if "step" in valid_df.columns:
                display_columns.append("step")

            if "timestamp" in valid_df.columns:
                display_columns.append("timestamp")

            display_columns.extend(FEATURES)

            display_columns.append("predicted_health")

            recent_df = valid_df[
                display_columns
            ].tail(15)

            st.dataframe(
                recent_df,
                use_container_width=True,
                hide_index=True
            )

        else:

            st.warning(
                "No records are eligible for ML prediction "
                "for this device. Check missing values and "
                "training feature ranges."
            )

        # Explain withheld records.
        with st.expander("Why are some records excluded?"):

            st.write(
                f"""
                - **Missing sensor readings:** {missing_count}
                - **Complete but outside training ranges:** {out_of_range_count}
                - **Total records withheld:** {withheld_count}

                Records with missing values or readings outside
                the model's training ranges are excluded from
                historical ML prediction.
                """
            )

    except Exception as e:

        st.error(
            f"Unable to perform historical health analysis: {e}"
        )


# ============================================================
# TAB 4: SYSTEM INFORMATION
# ============================================================

with system_tab:

    st.header("System Information")

    st.subheader("FPGA Hardware")

    col1, col2 = st.columns(2)

    with col1:

        st.write("**FPGA Board:** Digilent Nexys 4 DDR")

        st.write("**FPGA Family:** Xilinx Artix-7")

        st.write("**FPGA Device:** XC7A100T-CSG324-1")

        st.write("**Clock Frequency:** 100 MHz")

    with col2:

        st.write("**Communication:** USB-UART Serial")

        st.write("**Baud Rate:** 115200")

        st.write("**Data Format:** 8 Data Bits, No Parity, 1 Stop Bit")

        st.write("**Packet Format:** DATA CSV")

    st.divider()

    st.subheader("Machine Learning Model")

    st.write(
        f"**Model:** {bundle.get('model_name', 'Random Forest')}"
    )

    st.write(
        f"**Training Label Source:** "
        f"{bundle.get('label_source', 'Not specified')}"
    )

    st.write("**Features Used:**")

    for feature in model_features:
        st.write(f"- {feature}")

    st.write("**Model Classes:**")

    st.write(
        ", ".join(
            str(value)
            for value in pipeline.classes_
        )
    )

    st.divider()

    st.subheader("Training Feature Ranges")

    range_rows = []

    for feature in FEATURES:

        minimum, maximum = get_range_limits(feature)

        range_rows.append({
            "Feature": FEATURE_LABELS[feature],
            "Minimum": minimum,
            "Maximum": maximum
        })

    st.dataframe(
        pd.DataFrame(range_rows),
        use_container_width=True,
        hide_index=True
    )

    st.divider()

    st.subheader("Dataset Information")

    st.write("**Dataset:** data/my_dataset.csv")

    st.write("**Model Bundle:** models/my_model.joblib")

    st.write(
        "**Historical data:** Simulated sensor dataset; "
        "not real chip-aging ground truth."
    )

    st.warning(
        "Physical FPGA hardware communication and real sensor "
        "measurements still need to be tested."
    )


    # --------------------------------------------------------
    # DEVELOPER TOOLS: UART PACKET ANALYZER
    # --------------------------------------------------------

    with st.expander("🛠️ Developer Tools – UART Packet Analyzer"):

        st.subheader("UART Packet Analyzer")

        st.write(
            "Test UART packet parsing, sensor extraction, "
            "training-range validation and ML health prediction."
        )

        # Sample packets
        sample_packets = {
            "Healthy-like sample": 
                "DATA,000001,4250,230000,4500,065",

            "Warning-like sample":
                "DATA,000002,6500,210000,4800,075",

            "Critical-like sample":
                "DATA,000003,7800,190000,5200,090",

            "Out-of-range sample":
                "DATA,000004,4250,125600,7800,065"
        }

        packet_mode = st.radio(
            "Select Packet Input Mode",
            [
                "Use Sample Packet",
                "Enter Manual Packet"
            ],
            horizontal=True
        )

        if packet_mode == "Use Sample Packet":

            selected_sample = st.selectbox(
                "Choose a Sample Packet",
                list(sample_packets.keys())
            )

            packet_input = st.text_input(
                "Selected UART Packet",
                value=sample_packets[selected_sample],
                disabled=True
            )

        else:

            packet_input = st.text_input(
                "Enter UART Packet Manually",
                value="DATA,000001,4250,230000,4500,065",
                placeholder="DATA,000001,4250,230000,4500,065"
            )

        st.caption(
            "Packet format: DATA,Sequence,Temperature,RO Frequency,"
            "Propagation Delay,Workload"
        )

        st.code(
            "DATA,000001,4250,230000,4500,065",
            language="text"
        )

        # Analyze packet
        if st.button(
            "Analyze UART Packet",
            type="primary",
            use_container_width=True
        ):

            result = analyze_uart_packet(packet_input)

            st.session_state.packet_analysis = result

            st.session_state.packet_source = (
                "Sample UART packet"
                if packet_mode == "Use Sample Packet"
                else "Manually entered UART packet"
            )

            st.divider()

            if result["success"]:

                st.success("UART Packet Parsed Successfully")

                st.subheader("Extracted Sensor Readings")

                sensor_data = result["sensor_data"]

                c1, c2, c3, c4 = st.columns(4)

                c1.metric(
                    "Temperature",
                    f"{sensor_data['temperature_c']:.2f} °C"
                )

                c2.metric(
                    "RO Frequency",
                    f"{sensor_data['ro_freq_mhz']:.3f} MHz"
                )

                c3.metric(
                    "Propagation Delay",
                    f"{sensor_data['prop_delay_ns']:.3f} ns"
                )

                c4.metric(
                    "Workload",
                    f"{sensor_data['workload_pct']:.0f}%"
                )

                st.divider()

                st.subheader("Machine Learning Prediction")

                prediction = result["prediction"]

                if prediction == "Healthy":
                    st.success(f"Health Status: {prediction}")

                elif prediction == "Warning":
                    st.warning(f"Health Status: {prediction}")

                else:
                    st.error(f"Health Status: {prediction}")

                st.metric(
                    "Model Confidence Score",
                    f"{result['confidence']:.2f}%"
                )

                probability_df = pd.DataFrame({
                    "Health Status": list(
                        result["probabilities"].keys()
                    ),
                    "Score (%)": [
                        value * 100
                        for value in result["probabilities"].values()
                    ]
                })

                st.bar_chart(
                    probability_df.set_index("Health Status")
                )

                st.info(
                    "Open the Overview tab to see this packet's "
                    "updated readings and prediction."
                )

            else:

                st.error("UART Packet Analysis Failed")

                st.write(result["error"])

        st.divider()

        st.caption(
            "Note: Sample and manual packet analysis tests the "
            "software UART parser and ML pipeline. It does not "
            "represent physical FPGA communication."
        )



# ============================================================
# 10. FOOTER
# ============================================================

st.divider()

st.caption(
    "Chip Health Digital Twin | FPGA + UART + Machine Learning "
    "| Software Demonstration"
)

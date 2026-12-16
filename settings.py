from pathlib import Path
import numpy as np
import pandas as pd

BASE = Path(__file__).parent
DATA_FILE = BASE / "data" / "my_dataset.csv"
MODEL_FILE = BASE / "models" / "my_model.joblib"
REPORT_DIR = BASE / "reports"

FEATURES = [
    "temperature_c",
    "ro_freq_mhz",
    "prop_delay_ns",
    "workload_pct"
]

CLASSES = ["Healthy", "Warning", "Critical"]

VALID_RANGE = {
    "temperature_c": (-20.0, 125.0),
    "ro_freq_mhz": (1.0, 1000.0),
    "prop_delay_ns": (0.1, 100.0),
    "workload_pct": (0.0, 100.0)
}

DEG_WARN, DEG_CRIT = 0.30, 0.60

TEMP_WARN, TEMP_CRIT = 75.0, 90.0


def make_label(deg, temp):
    if deg >= DEG_CRIT or temp >= TEMP_CRIT:
        return "Critical"

    if deg >= DEG_WARN or temp >= TEMP_WARN:
        return "Warning"

    return "Healthy"

def clean_features(df):
    out = df.copy()

    for col, (lo, hi) in VALID_RANGE.items():
        if col not in out.columns:
            out[col] = np.nan

        out[col] = pd.to_numeric(
            out[col], errors="coerce"
        )

        out.loc[
            (out[col] < lo) | (out[col] > hi),
            col
        ] = np.nan

    return out
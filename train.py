
import json
import joblib
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    classification_report,
    confusion_matrix,
    f1_score
)
from sklearn.model_selection import (
    GroupKFold,
    GroupShuffleSplit,
    cross_val_score,
    train_test_split
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from settings import (
    CLASSES,
    DATA_FILE,
    FEATURES,
    MODEL_FILE,
    REPORT_DIR,
    clean_features
)

SEED = 42

REPORT_DIR.mkdir(exist_ok=True)
MODEL_FILE.parent.mkdir(exist_ok=True)

df = clean_features(pd.read_csv(DATA_FILE))

print("Rows:", len(df))
print("Missing values after cleaning:")
print(df[FEATURES].isna().sum())
print("\nHealth label distribution:")
print(df["health_label"].value_counts())

X = df[FEATURES]
y = df["health_label"]
groups = df["device_id"]



splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.25,
    random_state=SEED
)

train_idx, test_idx = next(splitter.split(X, y, groups))

X_train = X.iloc[train_idx]
X_test = X.iloc[test_idx]

y_train = y.iloc[train_idx]
y_test = y.iloc[test_idx]

g_train = groups.iloc[train_idx]

assert set(groups.iloc[train_idx]).isdisjoint(
    set(groups.iloc[test_idx])
)

print("\nTraining devices:", g_train.nunique())
print("Testing devices:", groups.iloc[test_idx].nunique())

print("\nTraining labels:")
print(y_train.value_counts())

print("\nTesting labels:")
print(y_test.value_counts())



def build_pipe(model):
    return Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
        ("model", model),
    ])


# Baseline model
dummy = DummyClassifier(strategy="most_frequent")
dummy.fit(X_train, y_train)

dummy_f1 = f1_score(
    y_test,
    dummy.predict(X_test),
    average="macro"
)

print("\nDummy baseline macro-F1:", round(dummy_f1, 3))


# Models to compare
candidates = {
    "LogisticRegression": LogisticRegression(
        max_iter=1000,
        class_weight="balanced"
    ),

    "RandomForest": RandomForestClassifier(
        n_estimators=200,
        class_weight="balanced",
        random_state=SEED
    ),

    "GradientBoosting": GradientBoostingClassifier(
        random_state=SEED
    ),
}


# Cross-validation by device
cv_scores = {}

for name, model in candidates.items():

    scores = cross_val_score(
        build_pipe(model),
        X_train,
        y_train,
        groups=g_train,
        cv=GroupKFold(n_splits=5),
        scoring="f1_macro"
    )

    cv_scores[name] = (
        float(scores.mean()),
        float(scores.std())
    )

    print(
        f"{name}: "
        f"CV macro-F1 = {scores.mean():.3f} "
        f"+/- {scores.std():.3f}"
    )


# Select the best model
best_name = max(
    cv_scores,
    key=lambda name: cv_scores[name][0]
)

print("\nSelected model:", best_name)



# Train the selected model on all training devices
final_pipe = build_pipe(candidates[best_name])

final_pipe.fit(X_train, y_train)

# Predict health labels for unseen test devices
pred = final_pipe.predict(X_test)

# Detailed classification report
report = classification_report(
    y_test,
    pred,
    labels=CLASSES,
    digits=3,
    zero_division=0
)

print("\nFINAL TEST CLASSIFICATION REPORT")
print(report)

# Confusion matrix
cm = confusion_matrix(
    y_test,
    pred,
    labels=CLASSES
)

print("Confusion Matrix:")
print(cm)

# Save confusion matrix image
ConfusionMatrixDisplay(
    cm,
    display_labels=CLASSES
).plot(values_format="d")

plt.title(f"{best_name} - Test Devices")
plt.tight_layout()

plt.savefig(
    REPORT_DIR / "my_confusion_matrix.png",
    dpi=150
)

plt.close()


# Experiment 1: Compare random-row split with device split
Xr_train, Xr_test, yr_train, yr_test = train_test_split(
    X,
    y,
    test_size=0.25,
    random_state=SEED,
    stratify=y
)

leaky = build_pipe(candidates[best_name])
leaky.fit(Xr_train, yr_train)

leaky_pred = leaky.predict(Xr_test)

leaky_f1 = f1_score(
    yr_test,
    leaky_pred,
    average="macro"
)

honest_f1 = f1_score(
    y_test,
    pred,
    average="macro"
)

print("\nDATA LEAKAGE EXPERIMENT")
print("Random-row split macro-F1:", round(leaky_f1, 3))
print("Device split macro-F1:", round(honest_f1, 3))


# Experiment 2: Feature importance
imp = permutation_importance(
    final_pipe,
    X_test,
    y_test,
    n_repeats=10,
    random_state=SEED,
    scoring="f1_macro"
)

importance = dict(
    zip(
        FEATURES,
        imp.importances_mean.round(4).tolist()
    )
)

print("\nFEATURE IMPORTANCE")
print(importance)



# Experiment 1: Compare random-row split with device split
Xr_train, Xr_test, yr_train, yr_test = train_test_split(
    X,
    y,
    test_size=0.25,
    random_state=SEED,
    stratify=y
)

leaky = build_pipe(candidates[best_name])
leaky.fit(Xr_train, yr_train)

leaky_pred = leaky.predict(Xr_test)

leaky_f1 = f1_score(
    yr_test,
    leaky_pred,
    average="macro"
)

honest_f1 = f1_score(
    y_test,
    pred,
    average="macro"
)

print("\nDATA LEAKAGE EXPERIMENT")
print("Random-row split macro-F1:", round(leaky_f1, 3))
print("Device split macro-F1:", round(honest_f1, 3))


# Experiment 2: Feature importance
imp = permutation_importance(
    final_pipe,
    X_test,
    y_test,
    n_repeats=10,
    random_state=SEED,
    scoring="f1_macro"
)

importance = dict(
    zip(
        FEATURES,
        imp.importances_mean.round(4).tolist()
    )
)

print("\nFEATURE IMPORTANCE")
print(importance)



# Healthy baseline regression
train_df = df.iloc[train_idx]

healthy = train_df[
    train_df["health_label"] == "Healthy"
].dropna(subset=FEATURES)

baseline = {}

for target in ["ro_freq_mhz", "prop_delay_ns"]:

    lr = LinearRegression().fit(
        healthy[["temperature_c", "workload_pct"]],
        healthy[target]
    )

    baseline[target] = {
        "coef": lr.coef_.tolist(),
        "intercept": float(lr.intercept_)
    }


# Save everything needed by the dashboard
bundle = {
    "pipeline": final_pipe,
    "features": FEATURES,
    "baseline": baseline,
    "train_ranges": {
        c: [
            float(X_train[c].min()),
            float(X_train[c].max())
        ]
        for c in FEATURES
    },
    "model_name": best_name,
    "label_source": "SIMULATED rule (not real chip-aging ground truth)"
}

joblib.dump(bundle, MODEL_FILE)


# Save a text report
(REPORT_DIR / "my_report.txt").write_text(
    f"Model: {best_name}\n"
    f"Dummy macro-F1: {dummy_f1:.3f}\n"
    f"CV: {cv_scores}\n\n"
    f"{report}\n"
    f"Confusion matrix {CLASSES}:\n{cm}\n"
    f"Importance: {importance}\n"
    f"Random-row split F1: {leaky_f1:.3f} | "
    f"Device split F1: {honest_f1:.3f}\n"
)

print("\nModel saved successfully:", MODEL_FILE)
print("Report saved successfully:", REPORT_DIR / "my_report.txt")


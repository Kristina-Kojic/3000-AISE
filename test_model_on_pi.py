"""
DS3000 Group 1: run our saved final model on the Raspberry Pi and evaluate it on the test set.

What this script does:
  1. Loads our locked final model checkpoint (models/final_model.joblib):
     the tuned XGBoost model, the StandardScaler fitted on the training set,
     and the feature order. Reads the locked decision threshold (0.43) from
     models/final_model_config.json.
  2. Loads the dataset (data/cardio.arff) and applies the SAME cleaning and
     feature engineering as the notebook (Sections 4-5).
  3. Rebuilds the SAME 60/20/20 stratified split as the notebook (Section 6,
     random_state = 42) and keeps only the TEST set (13,718 patients the model
     never saw during training or tuning).
  4. Makes predictions for every test patient on the Pi and computes accuracy,
     precision, recall, F1 and the confusion matrix.
  5. Compares these scores with the final test scores in the notebook
     (Table 9, Section 27). If they match, the model works on the Pi exactly
     as it did in Colab.

Nothing is retrained: the model is only loaded and used for inference.

Run it from the repository folder:
    python3 test_model_on_pi.py
"""

import json
import os
import time

import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split

MODEL_PATH = "models/final_model.joblib"
CONFIG_PATH = "models/final_model_config.json"
DATA_PATH = "data/cardio.arff"
SEED = 42

# Final test scores reported in the notebook (Table 9, row "FINAL: XGBoost (tuned), threshold 0.43")
NOTEBOOK_TEST_SCORES = {"Accuracy": 0.727, "Precision": 0.708, "Recall": 0.763, "F1": 0.734}
NOTEBOOK_TEST_SIZE = 13718


def load_and_prepare_data(path):
    """Load the dataset and apply the same cleaning and feature engineering as the notebook."""
    column_names = ["id", "age", "gender", "height", "weight", "ap_hi", "ap_lo",
                    "cholesterol", "gluc", "smoke", "alco", "active", "cardio"]
    df = pd.read_csv(path, skiprows=47, header=None, names=column_names)   # skip the ARFF header

    # Section 4: cleaning
    df = df.drop(columns=["id"])
    df = df.drop_duplicates()
    df["age_years"] = df["age"] / 365.25
    df = df.drop(columns=["age"])
    df["gender"] = df["gender"].map({1: 0, 2: 1})
    plausible = (
        df["ap_hi"].between(70, 250) &
        df["ap_lo"].between(40, 150) &
        (df["ap_lo"] < df["ap_hi"]) &
        df["height"].between(120, 220) &
        df["weight"].between(30, 200)
    )
    df = df[plausible]

    # Section 5: feature engineering
    df["bmi"] = (df["weight"] / (df["height"] / 100) ** 2).round(1)
    df["pulse_pressure"] = df["ap_hi"] - df["ap_lo"]
    return df


def main():
    # 1. Load the checkpoint and the locked threshold
    start = time.perf_counter()
    checkpoint = joblib.load(MODEL_PATH)
    model, scaler, features = checkpoint["model"], checkpoint["scaler"], checkpoint["features"]
    with open(CONFIG_PATH) as f:
        config = json.load(f)
    threshold = config["decision_threshold"]
    print(f"Loaded model:       {config['model_name']} ({os.path.getsize(MODEL_PATH) / 1024:.0f} KB) "
          f"in {time.perf_counter() - start:.2f} s")
    print(f"Decision threshold: {threshold}")

    # 2. Load and prepare the data exactly as in the notebook
    clean_df = load_and_prepare_data(DATA_PATH)
    X = clean_df.drop(columns=["cardio"])
    y = clean_df["cardio"]

    # 3. Same split as the notebook: 60% train, 20% validation, 20% test (we only keep the test set)
    _, X_temp, _, y_temp = train_test_split(X, y, test_size=0.40, stratify=y, random_state=SEED)
    _, X_test, _, y_test = train_test_split(X_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=SEED)
    print(f"Test set:           {len(X_test):,} patients ({y_test.mean():.1%} with disease)\n")

    # 4. Inference on the Pi
    start = time.perf_counter()
    X_test_ready = scaler.transform(X_test[features])            # scaler fitted on the training set only
    probabilities = model.predict_proba(X_test_ready)[:, 1]
    predictions = (probabilities >= threshold).astype(int)
    elapsed = time.perf_counter() - start
    print(f"Predicted {len(X_test):,} patients in {elapsed:.2f} s "
          f"({elapsed / len(X_test) * 1000:.3f} ms per patient)\n")

    # 5. Scores on the Pi vs the notebook
    pi_scores = {
        "Accuracy": accuracy_score(y_test, predictions),
        "Precision": precision_score(y_test, predictions),
        "Recall": recall_score(y_test, predictions),
        "F1": f1_score(y_test, predictions),
    }
    print(f"{'Metric':<10} | {'Raspberry Pi':>12} | {'Notebook':>8} | Match")
    print("-" * 45)
    all_match = len(X_test) == NOTEBOOK_TEST_SIZE
    for metric, value in pi_scores.items():
        match = round(value, 3) == NOTEBOOK_TEST_SCORES[metric]
        all_match = all_match and match
        print(f"{metric:<10} | {value:>12.3f} | {NOTEBOOK_TEST_SCORES[metric]:>8.3f} | {'yes' if match else 'NO'}")

    tn, fp, fn, tp = confusion_matrix(y_test, predictions).ravel()
    print("\nConfusion matrix (test set)")
    print(f"                     Predicted no disease | Predicted disease")
    print(f"  Actual no disease  {tn:>20,} | {fp:>17,}")
    print(f"  Actual disease     {fn:>20,} | {tp:>17,}")

    # A few example predictions: the first 5 patients of the test set
    examples = X_test.head(5).copy()
    examples["true"] = y_test.head(5).map({0: "No disease", 1: "Disease"}).values
    examples["probability"] = probabilities[:5].round(3)
    examples["prediction"] = pd.Series(predictions[:5]).map({0: "No disease", 1: "Disease"}).values
    examples["age_years"] = examples["age_years"].round(0).astype(int)
    print("\nExample predictions (first 5 patients of the test set)")
    print(examples[["age_years", "ap_hi", "ap_lo", "cholesterol", "bmi", "true", "probability", "prediction"]]
          .to_string(index=False))

    if all_match:
        print("\nSUCCESS: the saved model runs on the Raspberry Pi and reproduces the notebook's test results.")
    else:
        print("\nWARNING: the results differ from the notebook. Check that the Pi has compatible versions "
              "of scikit-learn and xgboost (pip install -r requirements.txt).")


if __name__ == "__main__":
    main()

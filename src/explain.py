import shap
import joblib
import pandas as pd
import numpy as np
import os
from features import add_features

# ----------------------------------
# SAFE PATH SETUP (prevents errors)
# ----------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(BASE_DIR, "../models/student_model.pkl")
COLS_PATH = os.path.join(BASE_DIR, "../models/train_columns.pkl")

# ----------------------------------
# LOAD MODEL
# ----------------------------------
model = joblib.load(MODEL_PATH)

# load training column structure
if os.path.exists(COLS_PATH):
    train_cols = joblib.load(COLS_PATH)
else:
    # fallback if columns file not saved
    train_cols = getattr(model, "feature_names_in_", None)

# ----------------------------------
# CREATE SHAP EXPLAINER
# ----------------------------------
explainer = shap.TreeExplainer(model)


def explain_prediction(data_dict):
    df = pd.DataFrame([data_dict])

    # apply same feature engineering used in training
    df = add_features(df)

    # align columns with training structure
    if train_cols is not None:
        df = df.reindex(columns=train_cols, fill_value=0)

    shap_values = explainer.shap_values(df)

    return df, shap_values


# ----------------------------------
# TEST RUN
# ----------------------------------
if __name__ == "__main__":

    sample_student = {
        "gender": 1,
        "raisedhands": 30,
        "VisITedResources": 40,
        "AnnouncementsView": 15,
        "Discussion": 12,
        "ParentAnsweringSurvey": 1,
        "ParentschoolSatisfaction": 1,
        "StudentAbsenceDays": 0
    }

    df, shap_vals = explain_prediction(sample_student)

    print("\nPrediction Explanation Ready")

    # ----------------------------------
    # NORMALIZE SHAP OUTPUT FORMAT
    # ----------------------------------
    if isinstance(shap_vals, list):
        # binary classifier → class 1 importance
        vals = shap_vals[1][0]

    elif isinstance(shap_vals, np.ndarray):
        if shap_vals.ndim == 3:
            # shape: (samples, features, classes)
            vals = shap_vals[0, :, 1]
        else:
            # shape: (samples, features)
            vals = shap_vals[0]
    else:
        raise ValueError("Unexpected SHAP output format")

    # ----------------------------------
    # SORT FEATURE IMPACT
    # ----------------------------------
    impact = sorted(
        zip(df.columns, vals),
        key=lambda x: abs(float(x[1])),
        reverse=True
    )

    print("\nTop factors influencing prediction:\n")

    for feature, value in impact[:10]:
        print(f"{feature}: {value:.4f}")

    # ----------------------------------
    # OPTIONAL VISUALIZATION (NOTEBOOK ONLY)
    # ----------------------------------
    # shap.plots.waterfall(shap.Explanation(vals, feature_names=df.columns))
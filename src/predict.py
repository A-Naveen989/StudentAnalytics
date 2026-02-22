import joblib
import pandas as pd
import os
from src.features import add_features

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(BASE_DIR, "../models/student_model.pkl")
COLS_PATH = os.path.join(BASE_DIR, "../models/train_columns.pkl")

model = joblib.load(MODEL_PATH)

if os.path.exists(COLS_PATH):
    train_cols = joblib.load(COLS_PATH)
else:
    train_cols = getattr(model, "feature_names_in_", None)


def predict_student(data_dict):
    df = pd.DataFrame([data_dict])

    df = add_features(df)

    if train_cols is not None:
        df = df.reindex(columns=train_cols, fill_value=0)

    pred = model.predict(df)[0]
    prob = model.predict_proba(df)[0][1]

    return pred, prob
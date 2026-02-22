from preprocess import preprocess
from features import add_features
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score
import joblib
import os

# ---------------------------
# LOAD & PREPARE DATA
# ---------------------------
df = preprocess()
df = add_features(df)

X = df.drop('risk', axis=1)
y = df['risk']

# ---------------------------
# TRAIN TEST SPLIT
# ---------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# ---------------------------
# MODEL
# ---------------------------
model = RandomForestClassifier(
    n_estimators=300,
    max_depth=12,
    random_state=42,
    n_jobs=-1
)

model.fit(X_train, y_train)

# ---------------------------
# EVALUATION
# ---------------------------
pred = model.predict(X_test)

print("\nModel Performance:\n")
print("Accuracy:", accuracy_score(y_test, pred))
print(classification_report(y_test, pred))

# ---------------------------
# SAVE MODEL + FEATURE SCHEMA
# ---------------------------
os.makedirs("../models", exist_ok=True)

joblib.dump(model, "../models/student_model.pkl")

# ⭐ CRITICAL LINE (prevents prediction errors)
joblib.dump(X.columns.tolist(), "../models/train_columns.pkl")

print("\nModel & feature columns saved successfully.")
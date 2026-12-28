import warnings
warnings.filterwarnings("ignore")

import sys
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import (
    accuracy_score, roc_auc_score, classification_report,
    confusion_matrix, f1_score
)

try:
    from imblearn.over_sampling import SMOTE
except (ModuleNotFoundError, ImportError):
    subprocess.check_call([sys.executable, "-m", "pip", "install", "imbalanced-learn==0.14.2"])
    from imblearn.over_sampling import SMOTE

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent


def resolve_path(path_str: str) -> Path:
    path = Path(path_str)
    if not path.is_absolute():
        return PROJECT_ROOT / path
    return path

import os


class DiabetesPredictor:
    """Train and serve a diabetes risk model from PIMA clinical data."""

    RAW_FEATURES = [
        "Pregnancies", "Glucose", "BloodPressure",
        "SkinThickness", "Insulin", "BMI",
        "DiabetesPedigreeFunction", "Age",
    ]

    # Columns where 0 is not physiologically valid -> treat as missing
    ZERO_AS_MISSING = ["Glucose", "BloodPressure", "SkinThickness", "Insulin"]

    def __init__(self):
        self.scaler = StandardScaler()
        self.model = GradientBoostingClassifier(
            n_estimators=200,
            learning_rate=0.05,
            max_depth=4,
            subsample=0.8,
            random_state=42,
        )
        self.engineered_feature_names = None

    def _add_engineered_features(self, df):
        df = df.copy()
        df["Glucose_BMI_Ratio"] = df["Glucose"] / (df["BMI"] + 1)
        df["Age_BMI_Interaction"] = df["Age"] * df["BMI"]
        df["Risk_Score"] = (
            (df["Glucose"] > 140).astype(int)
            + (df["BMI"] > 30).astype(int)
            + (df["Age"] > 45).astype(int)
            + (df["DiabetesPedigreeFunction"] > 0.5).astype(int)
        )
        return df

    def load_and_preprocess(self, filepath="data/raw/diabetes.csv", use_smote=True):
        filepath = resolve_path(filepath)
        df = pd.read_csv(filepath)
        print(f"Dataset: {df.shape[0]} samples, {df.shape[1]} columns")
        print(f"Class distribution:\n{df['Outcome'].value_counts()}")

        # Handle invalid zeros (medically impossible) -> NaN -> median impute
        zero_counts = {}
        for col in self.ZERO_AS_MISSING:
            n_zero = int((df[col] == 0).sum())
            zero_counts[col] = n_zero
            df[col] = df[col].replace(0, np.nan)
            df[col] = df[col].fillna(df[col].median())

        print("\nZero-values treated as missing & imputed with median:")
        for col, n in zero_counts.items():
            print(f"  {col}: {n} zeros")

        # Feature engineering
        df = self._add_engineered_features(df)
        X = df.drop("Outcome", axis=1)
        y = df["Outcome"]

        self.engineered_feature_names = list(X.columns)

        if use_smote:
            smote = SMOTE(random_state=42)
            X, y = smote.fit_resample(X, y)
            print(f"\nAfter SMOTE: {X.shape[0]} samples "
                  f"(class balance: {pd.Series(y).value_counts().to_dict()})")

        return X, y

    def train(self, filepath="data/raw/diabetes.csv"):
        filepath = resolve_path(filepath)
        X, y = self.load_and_preprocess(filepath)

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )

        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)

        self.model.fit(X_train_scaled, y_train)

        cv_scores = cross_val_score(self.model, X_train_scaled, y_train, cv=5, scoring='roc_auc')
        y_pred = self.model.predict(X_test_scaled)
        y_prob = self.model.predict_proba(X_test_scaled)[:, 1]

        print("\n" + "=" * 55)
        print("DIABETES PREDICTION RESULTS (real PIMA dataset)")
        print("=" * 55)
        print(f"Accuracy:      {accuracy_score(y_test, y_pred):.4f}")
        print(f"F1-score:      {f1_score(y_test, y_pred):.4f}")
        print(f"ROC-AUC (test): {roc_auc_score(y_test, y_prob):.4f}")
        print(f"ROC-AUC (5-fold CV): {cv_scores.mean():.4f} +/- {cv_scores.std():.4f}")
        print(f"\n{classification_report(y_test, y_pred, target_names=['No Diabetes', 'Diabetes'])}")
        print("Confusion Matrix:")
        print(confusion_matrix(y_test, y_pred))

        # Feature importance
        importances = pd.Series(
            self.model.feature_importances_, index=self.engineered_feature_names
        ).sort_values(ascending=False)
        print("\nTop feature importances:")
        print(importances.head(8).to_string())

        # Save model artifacts
        os.makedirs("models", exist_ok=True)
        joblib.dump(self.model, "models/diabetes_model.pkl")
        joblib.dump(self.scaler, "models/diabetes_scaler.pkl")
        joblib.dump(self.engineered_feature_names, "models/diabetes_feature_names.pkl")
        print("\nModel saved to models/")

        return self.model

    def predict_risk(self, patient_data: dict, model_dir="models"):
        """Predict diabetes risk for a new patient.
        patient_data must contain: Pregnancies, Glucose, BloodPressure,
        SkinThickness, Insulin, BMI, DiabetesPedigreeFunction, Age
        """
        model = joblib.load(os.path.join(model_dir, "diabetes_model.pkl"))
        scaler = joblib.load(os.path.join(model_dir, "diabetes_scaler.pkl"))
        feature_names = joblib.load(os.path.join(model_dir, "diabetes_feature_names.pkl"))

        missing = [f for f in self.RAW_FEATURES if f not in patient_data]
        if missing:
            raise ValueError(f"Missing required fields: {missing}")

        # Build DataFrame with original raw features only
        features = pd.DataFrame([patient_data])[self.RAW_FEATURES]
        features = self._add_engineered_features(features)
        features = features[feature_names]   # ensure correct column order
        features_scaled = scaler.transform(features)

        probability = model.predict_proba(features_scaled)[0][1]

        if probability < 0.3:
            risk_level = "LOW RISK"
        elif probability < 0.6:
            risk_level = "MODERATE RISK"
        else:
            risk_level = "HIGH RISK"

        return {
            "probability": round(probability * 100, 2),
            "risk_level": risk_level,
            "recommendation": self._get_recommendation(probability),
        }

    @staticmethod
    def _get_recommendation(prob):
        if prob < 0.3:
            return "Maintain healthy lifestyle. Annual checkup."
        elif prob < 0.6:
            return "Consult doctor. Diet modification advised."
        else:
            return "Urgent: Consult endocrinologist for further testing."


if __name__ == "__main__":
    predictor = DiabetesPredictor()
    predictor.train()

    print("\n" + "=" * 55)
    print("EXAMPLE INFERENCE")
    print("=" * 55)

    sample_patient = {
        "Pregnancies": 2,
        "Glucose": 168,
        "BloodPressure": 74,
        "SkinThickness": 32,
        "Insulin": 130,
        "BMI": 36.5,
        "DiabetesPedigreeFunction": 0.72,
        "Age": 45,
    }
    result = predictor.predict_risk(sample_patient)
    print(f"Patient: {sample_patient}")
    print(f"Result: {result}")
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import joblib
import shap
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .diabetes_predictor import DiabetesPredictor
import os


class HealthcareExplainer:
    """Explain model predictions for healthcare transparency using SHAP."""

    def __init__(self, model_dir="models"):
        self.model = joblib.load(os.path.join(model_dir, "diabetes_model.pkl"))
        self.scaler = joblib.load(os.path.join(model_dir, "diabetes_scaler.pkl"))
        self.feature_names = joblib.load(os.path.join(model_dir, "diabetes_feature_names.pkl"))
        self.explainer = shap.TreeExplainer(self.model)

    def _prepare_real_data(self, filepath="data/raw/diabetes.csv", n_samples=100):
        """Load REAL (non-SMOTE) patient data for explanation, so we're
        explaining the model's behavior on genuine patients, not synthetic
        oversampled ones."""
        predictor = DiabetesPredictor()
        X, y = predictor.load_and_preprocess(filepath, use_smote=False)
        X = X[self.feature_names]   # ensure correct column order
        if len(X) > n_samples:
            X = X.sample(n_samples, random_state=42)
        X_scaled = self.scaler.transform(X)
        return X, X_scaled

    def global_summary(self, save_path="reports/shap_summary.png", n_samples=200):
        """Bar chart of overall feature importance across many patients."""
        X_raw, X_scaled = self._prepare_real_data(n_samples=n_samples)
        shap_values = self.explainer.shap_values(X_scaled)

        plt.figure(figsize=(9, 6))
        shap.summary_plot(
            shap_values, X_scaled, feature_names=self.feature_names,
            plot_type="bar", show=False
        )
        plt.tight_layout()
        plt.savefig(save_path, dpi=150)
        plt.close()
        print(f"Saved global feature importance plot -> {save_path}")

        # Also print as text
        mean_abs_shap = np.abs(shap_values).mean(axis=0)
        importance = pd.Series(mean_abs_shap, index=self.feature_names).sort_values(ascending=False)
        print("\nGlobal SHAP feature importance (mean |impact|):")
        print(importance.round(4).to_string())
        return importance

    def explain_patient(self, patient_data: dict, save_path="reports/shap_patient.png"):
        """Explain a single patient's prediction with a waterfall plot + text report."""
        predictor = DiabetesPredictor()
        raw_df = pd.DataFrame([patient_data])[predictor.RAW_FEATURES]
        engineered = predictor._add_engineered_features(raw_df)
        engineered = engineered[self.feature_names]
        X_scaled = self.scaler.transform(engineered)

        shap_values = self.explainer.shap_values(X_scaled)[0]
        base_value = self.explainer.expected_value
        if isinstance(base_value, (list, np.ndarray)):
            base_value = base_value[0] if len(np.shape(base_value)) > 0 else base_value

        prediction_prob = self.model.predict_proba(X_scaled)[0][1]

        # Waterfall plot
        plt.figure(figsize=(9, 6))
        shap.waterfall_plot(
            shap.Explanation(
                values=shap_values,
                base_values=base_value,
                data=engineered.iloc[0].values,
                feature_names=self.feature_names,
            ),
            show=False,
        )
        plt.tight_layout()
        plt.savefig(save_path, dpi=150)
        plt.close()
        print(f"Saved patient explanation waterfall -> {save_path}")

        # Text report
        feature_impact = sorted(
            zip(self.feature_names, shap_values, engineered.iloc[0].values),
            key=lambda x: abs(x[1]), reverse=True
        )

        report_lines = [
            "=" * 55,
            "AI HEALTHCARE EXPLANATION REPORT",
            "=" * 55,
            f"Predicted diabetes probability: {prediction_prob * 100:.1f}%",
            "-" * 55,
            "Top contributing factors:",
        ]
        for feat, impact, val in feature_impact[:6]:
            direction = "increases" if impact > 0 else "decreases"
            report_lines.append(
                f"  {feat} = {val:.2f}  ->  {direction} risk (impact: {impact:.3f})"
            )
        report_lines.append("=" * 55)
        report = "\n".join(report_lines)
        print("\n" + report)
        return report, prediction_prob


if __name__ == "__main__":
    # Ensure reports directory exists
    os.makedirs("reports", exist_ok=True)

    explainer = HealthcareExplainer()

    print("STEP 1: Global feature importance across patients\n")
    explainer.global_summary()

    print("\n\nSTEP 2: Explain one specific patient's prediction\n")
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
    explainer.explain_patient(sample_patient)
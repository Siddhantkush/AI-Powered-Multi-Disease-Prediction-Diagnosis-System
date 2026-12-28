import os
import joblib
import numpy as np
import pandas as pd


class DiseasePredictorInference:
    def __init__(self, model_dir="models/"):
        script_dir = os.path.dirname(os.path.abspath(__file__))
        candidate_dirs = [
            os.path.normpath(model_dir),
            os.path.normpath(os.path.join(script_dir, model_dir)),
            os.path.normpath(os.path.join(script_dir, "..", "models")),
            os.path.normpath(os.path.join(script_dir, "..", "..", "models")),
            os.path.normpath(os.path.join(os.getcwd(), "models")),
        ]

        required_files = [
            "disease_predictor.pkl",
            "label_encoder.pkl",
            "feature_names.pkl",
        ]

        model_dir = None
        for candidate in candidate_dirs:
            if all(os.path.exists(os.path.join(candidate, fname)) for fname in required_files):
                model_dir = candidate
                break

        if model_dir is None:
            raise FileNotFoundError(
                "Could not locate model files. Checked: " + ", ".join(candidate_dirs)
            )

        self.model = joblib.load(os.path.join(model_dir, "disease_predictor.pkl"))
        self.label_encoder = joblib.load(os.path.join(model_dir, "label_encoder.pkl"))
        self.feature_names = joblib.load(os.path.join(model_dir, "feature_names.pkl"))

    def predict(self, symptoms: list, top_k: int = 3):
        """
        symptoms: list of symptom strings (must match column names used in training)
        top_k: how many top disease predictions to return with probabilities
        """
        input_vec = pd.DataFrame(np.zeros((1, len(self.feature_names))), columns=self.feature_names)
        unknown = []

        for s in symptoms:
            s = s.strip()
            if s in self.feature_names:
                input_vec.at[0, s] = 1
            else:
                unknown.append(s)

        if unknown:
            print(f"Warning: these symptoms were not recognized and ignored: {unknown}")

        if hasattr(self.model, "predict_proba"):
            probs = self.model.predict_proba(input_vec)[0]
            top_idx = np.argsort(probs)[::-1][:top_k]
            results = [
                {
                    "disease": self.label_encoder.inverse_transform([i])[0],
                    "confidence": round(float(probs[i]) * 100, 2),
                }
                for i in top_idx
            ]
        else:
            pred = self.model.predict(input_vec)[0]
            results = [
                {
                    "disease": self.label_encoder.inverse_transform([pred])[0],
                    "confidence": None,
                }
            ]

        return results


if __name__ == "__main__":
    predictor = DiseasePredictorInference(model_dir=os.path.normpath(os.path.join(os.getcwd(), "models")))

    test_symptoms = ["continuous_sneezing", "chills", "cough", "high_fever", "runny_nose"]
    print(f"Input symptoms: {test_symptoms}\n")

    predictions = predictor.predict(test_symptoms, top_k=5)
    print("Top predictions:")
    for p in predictions:
        if p["confidence"] is not None:
            print(f"  {p['disease']}: {p['confidence']}%")
        else:
            print(f"  {p['disease']}")
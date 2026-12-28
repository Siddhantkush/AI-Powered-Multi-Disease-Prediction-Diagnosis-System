import os
import warnings
warnings.filterwarnings("ignore")
import joblib
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import cross_val_score, GridSearchCV
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from data_preprocessing import SymptomDataProcessor


class DiseasePredictor:
    """Train and compare multiple ML models for disease prediction."""

    def __init__(self):
        self.models = {
            "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42),
            "SVM": SVC(kernel="rbf", probability=True, random_state=42),
            "KNN": KNeighborsClassifier(n_neighbors=5, n_jobs=-1),
            "Naive Bayes": GaussianNB(),
            "Decision Tree": DecisionTreeClassifier(random_state=42),
            "Gradient Boosting": GradientBoostingClassifier(n_estimators=150, random_state=42),
        }
        self.results = {}
        self.best_model = None
        self.best_model_name = None

    def train_and_evaluate(self, X_train, X_test, y_train, y_test):
        print("=" * 60)
        print("TRAINING & EVALUATION")
        print("=" * 60)

        for name, model in self.models.items():
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)

            accuracy = accuracy_score(y_test, y_pred)
            f1 = f1_score(y_test, y_pred, average="weighted")
            cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring="accuracy", n_jobs=-1)

            self.results[name] = {
                "accuracy": accuracy,
                "f1_score": f1,
                "cv_mean": cv_scores.mean(),
                "cv_std": cv_scores.std(),
                "model": model,
            }

            print(f"\n{name}")
            print(f"   Accuracy: {accuracy:.4f}")
            print(f"   F1-Score: {f1:.4f}")
            print(f"   CV Score: {cv_scores.mean():.4f} +/- {cv_scores.std():.4f}")

        self.best_model_name = max(self.results, key=lambda x: self.results[x]["cv_mean"])
        self.best_model = self.results[self.best_model_name]["model"]

        print(f"\n{'=' * 60}")
        print(f"BEST MODEL: {self.best_model_name}")
        print(f"   CV Accuracy: {self.results[self.best_model_name]['cv_mean']:.4f}")
        print(f"{'=' * 60}")
        return self.results

    def hyperparameter_tuning(self, X_train, y_train):
        param_grid = {
            "Random Forest": {
                "n_estimators": [100, 200],
                "max_depth": [None, 20],
                "min_samples_split": [2, 5],
            },
            "Gradient Boosting": {
                "n_estimators": [100, 150],
                "learning_rate": [0.05, 0.1],
                "max_depth": [3, 5],
            },
        }

        if self.best_model_name in param_grid:
            print(f"\nTuning {self.best_model_name}...")
            grid_search = GridSearchCV(
                self.best_model,
                param_grid[self.best_model_name],
                cv=3,
                scoring="accuracy",
                n_jobs=-1,
                verbose=1,
            )
            grid_search.fit(X_train, y_train)

            print(f"\nBest Params: {grid_search.best_params_}")
            print(f"Best CV Score: {grid_search.best_score_:.4f}")
            self.best_model = grid_search.best_estimator_
            return grid_search.best_estimator_

        print(f"\nNo hyperparameter tune configuration for {self.best_model_name}.")
        return self.best_model

    def detailed_evaluation(self, X_test, y_test, label_encoder):
        if self.best_model is None:
            raise ValueError("No trained model available. Call train_and_evaluate first.")

        y_pred = self.best_model.predict(X_test)
        print("\nDetailed Classification Report:")
        print(classification_report(y_test, y_pred, target_names=label_encoder.classes_))
        return confusion_matrix(y_test, y_pred)

    def save_model(self, label_encoder, feature_names, path="models/"):
        os.makedirs(path, exist_ok=True)
        joblib.dump(self.best_model, os.path.join(path, "disease_predictor.pkl"))
        joblib.dump(label_encoder, os.path.join(path, "label_encoder.pkl"))
        joblib.dump(feature_names, os.path.join(path, "feature_names.pkl"))
        print(f"\nModel saved to {path}")


if __name__ == "__main__":
    script_dir = os.path.dirname(os.path.abspath(__file__))
    default_path = os.path.normpath(os.path.join(script_dir, "..", "data", "raw", "symptoms_dataset.csv"))
    processor = SymptomDataProcessor(default_path)
    X_train, X_test, y_train, y_test, le = processor.preprocess()
    predictor = DiseasePredictor()
    predictor.train_and_evaluate(X_train, X_test, y_train, y_test)
    predictor.hyperparameter_tuning(X_train, y_train)
    predictor.detailed_evaluation(X_test, y_test, le)
    predictor.save_model(le, feature_names=list(X_train.columns))
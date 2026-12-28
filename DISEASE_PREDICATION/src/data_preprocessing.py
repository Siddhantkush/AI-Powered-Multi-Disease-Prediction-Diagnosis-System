import os
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder


class SymptomDataProcessor:
    """Preprocess symptom-disease dataset."""

    def __init__(self, filepath):
        self.filepath = filepath
        self.label_encoder = LabelEncoder()
        self.df = None

    def load_data(self):
        self.df = pd.read_csv(self.filepath)
        print(f"Dataset Shape: {self.df.shape}")
        print(f"Diseases: {self.df['prognosis'].nunique()}")
        return self.df

    def check_quality(self):
        """Basic data quality checks."""
        report = {
            "missing_values": int(self.df.isnull().sum().sum()),
            "duplicates": int(self.df.duplicated().sum()),
            "num_classes": self.df["prognosis"].nunique(),
            "min_class_count": int(self.df["prognosis"].value_counts().min()),
            "max_class_count": int(self.df["prognosis"].value_counts().max()),
        }
        print("\nData Quality Report:")
        for key, val in report.items():
            print(f"  {key}: {val}")
        return report

    def preprocess(self, test_size=0.2, random_state=42):
        """Full preprocessing pipeline: load -> clean -> encode -> split."""
        df = self.load_data()
        self.check_quality()

        # Remove exact duplicate rows
        before = len(df)
        df = df.drop_duplicates()
        print(f"\nDropped {before - len(df)} duplicate rows")

        # Encode target labels
        df = df.reset_index(drop=True)
        df["prognosis_encoded"] = self.label_encoder.fit_transform(df["prognosis"])

        X = df.drop(["prognosis", "prognosis_encoded"], axis=1)
        y = df["prognosis_encoded"]

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )

        print(f"\nTraining samples: {X_train.shape[0]}")
        print(f"Testing samples:  {X_test.shape[0]}")
        print(f"Features:         {X_train.shape[1]}")
        return X_train, X_test, y_train, y_test, self.label_encoder


if __name__ == "__main__":
    script_dir = os.path.dirname(os.path.abspath(__file__))
    default_path = os.path.join(script_dir, "..", "data", "raw", "symptoms_dataset.csv")
    default_path = os.path.normpath(default_path)
    processor = SymptomDataProcessor(default_path)
    X_train, X_test, y_train, y_test, le = processor.preprocess()
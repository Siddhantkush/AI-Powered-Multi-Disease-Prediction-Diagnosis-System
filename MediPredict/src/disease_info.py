import os
import pandas as pd

class DiseaseInfo:

    def __init__(self):
        root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
        description_path = os.path.join(root, 'data', 'raw', 'symptom_Description.csv')
        precaution_path = os.path.join(root, 'data', 'raw', 'symptom_precaution.csv')
        severity_path = os.path.join(root, 'data', 'raw', 'Symptom-severity.csv')

        self.description = pd.read_csv(description_path)
        self.precaution = pd.read_csv(precaution_path)
        self.severity = pd.read_csv(severity_path)

    def get_description(self, disease):

        result = self.description[
            self.description['Disease'] == disease
        ]

        if len(result):
            return result.iloc[0]['Description']

        return 'Description not found.'

    def get_precautions(self, disease):

        result = self.precaution[
            self.precaution['Disease'] == disease
        ]

        if len(result):
            precautions = result.iloc[0][1:].dropna().astype(str).str.strip()
            return [p for p in precautions.tolist() if p]

        return []

    def get_symptom_severity(self, symptom):

        result = self.severity[
            self.severity['Symptom'] == symptom
        ]

        if len(result):
            weight = result.iloc[0]['weight']
            try:
                return int(weight)
            except (TypeError, ValueError):
                return None

        return None
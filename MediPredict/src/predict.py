import argparse
import json
import os
import pickle
import re
import sys
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.disease_info import DiseaseInfo

TARGET_COLUMN = 'Disease'
PROCESSED_DATA_FILE = os.path.join(ROOT, 'data', 'processed', 'processed_dataset.csv')
MODEL_FILE = os.path.join(ROOT, 'models', 'disease_model.pkl')


def load_artifact():
    if not os.path.exists(MODEL_FILE):
        raise FileNotFoundError(f'Model file not found: {MODEL_FILE}')

    with open(MODEL_FILE, 'rb') as model_file:
        artifact = pickle.load(model_file)

    if not isinstance(artifact, dict) or 'model' not in artifact or 'label_mapping' not in artifact:
        raise ValueError('Model artifact is missing the expected model and label_mapping.')

    return artifact


def get_feature_columns():
    if not os.path.exists(PROCESSED_DATA_FILE):
        raise FileNotFoundError(f'Processed dataset not found: {PROCESSED_DATA_FILE}')

    df = pd.read_csv(PROCESSED_DATA_FILE, nrows=1)
    return [col for col in df.columns if col not in {TARGET_COLUMN, 'Disease_name'}]


def prepare_input_data(input_data, feature_columns=None):
    if feature_columns is None:
        feature_columns = get_feature_columns()

    if isinstance(input_data, dict):
        input_df = pd.DataFrame([input_data])
    elif isinstance(input_data, list):
        input_df = pd.DataFrame([input_data], columns=feature_columns)
    else:
        raise TypeError('Input data must be a dict or a list.')

    input_df = input_df.reindex(columns=feature_columns, fill_value=0)
    input_df = input_df.apply(pd.to_numeric, errors='coerce').fillna(0).astype(int)
    return input_df


def predict_single(input_data):
    artifact = load_artifact()
    model = artifact['model']
    label_mapping = artifact['label_mapping']
    feature_columns = get_feature_columns()
    input_df = prepare_input_data(input_data, feature_columns=feature_columns)

    prediction = model.predict(input_df)
    predicted_code = int(prediction[0])
    disease_name = label_mapping.get(predicted_code, str(predicted_code))

    disease_info = DiseaseInfo()
    description = disease_info.get_description(disease_name)
    precautions = disease_info.get_precautions(disease_name)

    return {
        'disease': disease_name,
        'description': description,
        'precautions': precautions,
    }


def normalize_symptom_term(symptom):
    symptom = str(symptom).strip().lower()
    symptom = re.sub(r'[^a-z0-9_ ]+', '', symptom)
    return symptom.replace(' ', '_') if symptom else ''


def parse_symptom_list(symptom_text, feature_columns):
    symptom_text = str(symptom_text).strip()
    if not symptom_text:
        return {
            'features': {feature: 0 for feature in feature_columns},
            'recognized': [],
            'ignored': [],
        }

    normalized_terms = [normalize_symptom_term(term) for term in symptom_text.split(',') if term.strip()]
    normalized_terms = [term for term in normalized_terms if term]

    selected = set()
    recognized = []
    ignored = []
    lower_columns = [feature.lower() for feature in feature_columns]
    for original_term, term in zip([term.strip() for term in symptom_text.split(',') if term.strip()], normalized_terms):
        exact_matches = [feature for feature, lower in zip(feature_columns, lower_columns) if lower == term]
        if exact_matches:
            selected.update(exact_matches)
            recognized.append(original_term)
            continue

        fuzzy_matches = [feature for feature, lower in zip(feature_columns, lower_columns) if term in lower or lower in term]
        if fuzzy_matches:
            selected.update(fuzzy_matches)
            recognized.append(original_term)
            continue

        ignored.append(original_term)

    feature_map = {feature: 1 if feature in selected else 0 for feature in feature_columns}
    return {
        'features': feature_map,
        'recognized': recognized,
        'ignored': ignored,
    }


def prompt_symptoms(feature_columns):
    print('Enter symptoms you have, separated by commas.')
    print('Valid symptoms are:')
    for feature in feature_columns:
        print(f'  - {feature}')
    symptom_text = input('Symptoms: ').strip()
    return parse_symptom_list(symptom_text, feature_columns)


def main():
    parser = argparse.ArgumentParser(description='Predict disease from feature data.')
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        '--input',
        type=str,
        help='JSON string or path to JSON file containing feature values.',
    )
    group.add_argument(
        '--symptoms',
        type=str,
        help='Comma-separated symptom names, e.g. "depression, insomnia".',
    )
    args = parser.parse_args()

    feature_columns = get_feature_columns()

    if args.input:
        try:
            if os.path.exists(args.input):
                with open(args.input, 'r', encoding='utf-8') as input_file:
                    input_data = json.load(input_file)
            else:
                input_data = json.loads(args.input)
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(
                'Invalid input. Provide a JSON string or a path to a JSON file with feature values.'
            ) from exc
    elif args.symptoms is not None:
        parsed = parse_symptom_list(args.symptoms, feature_columns)
        input_data = parsed['features']
        print('Recognized symptoms:', parsed['recognized'])
        print('Ignored symptoms:', parsed['ignored'])
    else:
        parsed = prompt_symptoms(feature_columns)
        input_data = parsed['features']
        print('Recognized symptoms:', parsed['recognized'])
        print('Ignored symptoms:', parsed['ignored'])

    result = predict_single(input_data)
    print('Predicted disease:', result['disease'])
    print('Description:', result['description'])
    print('Precautions:')
    for precaution in result['precautions']:
        print('  -', precaution)


if __name__ == '__main__':
    main()

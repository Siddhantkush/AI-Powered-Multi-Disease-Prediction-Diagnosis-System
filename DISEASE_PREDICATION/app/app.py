import argparse
import json
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.data_preprocessing import preprocess
from src.model_training import train_model
from src.predict import get_feature_columns, parse_symptom_list, predict_single, prompt_symptoms


def load_input_data(args, feature_columns):
    if args.input:
        try:
            if os.path.exists(args.input):
                with open(args.input, 'r', encoding='utf-8') as input_file:
                    return json.load(input_file)
            return json.loads(args.input)
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(
                'Invalid input. Provide a JSON string or a path to JSON file with feature values.'
            ) from exc

    if args.symptoms is not None:
        parsed = parse_symptom_list(args.symptoms, feature_columns)
        if args.debug:
            print('Recognized symptoms:', parsed['recognized'])
            print('Ignored symptoms:', parsed['ignored'])
        return parsed['features']

    parsed = prompt_symptoms(feature_columns)
    if args.debug:
        print('Recognized symptoms:', parsed['recognized'])
        print('Ignored symptoms:', parsed['ignored'])
    return parsed['features']


def run_prediction(args):
    feature_columns = get_feature_columns()
    input_data = load_input_data(args, feature_columns)
    result = predict_single(input_data)

    print('\nPredicted disease:', result['disease'])
    print('Description:', result['description'])
    print('Precautions:')
    for precaution in result['precautions']:
        print('  -', precaution)


def main():
    parser = argparse.ArgumentParser(description='MediPredict app runner.')
    parser.add_argument('--preprocess', action='store_true', help='Run preprocessing on the raw dataset.')
    parser.add_argument('--train', action='store_true', help='Train or retrain the disease model.')
    parser.add_argument('--predict', action='store_true', help='Run a prediction using symptom input.')
    parser.add_argument('--symptoms', type=str, help='Comma-separated symptom names, e.g. "itching, skin_rash".')
    parser.add_argument('--input', type=str, help='JSON string or path to JSON file of feature values.')
    parser.add_argument('--debug', action='store_true', help='Print recognized and ignored symptom terms during prediction.')
    args = parser.parse_args()

    if args.preprocess:
        print('Starting preprocessing...')
        preprocess()
        print('Preprocessing finished.')

    if args.train:
        print('Starting training...')
        train_model()
        print('Training finished.')

    if args.predict:
        run_prediction(args)

    if not any([args.preprocess, args.train, args.predict]):
        parser.print_help()


if __name__ == '__main__':
    main()


if __name__ == "__main__":
    main()
# DISEASE_PREDICATION

A medical prediction pipeline (DISEASE_PREDICATION) using preprocessing, model training, evaluation, and prediction support.

## Usage

1. Train the model:

```powershell
python src\model_training.py
```

2. Evaluate the saved model:

```powershell
python src\model_evaluation.py
```

3. Run prediction with interactive symptom prompts:

```powershell
python src\predict.py
```

4. Run prediction with a comma-separated symptom list:

```powershell
python src\predict.py --symptoms "depression, insomnia"
```

5. Run prediction with custom feature input using JSON:

```powershell
python src\predict.py --input "{\"anxiety and nervousness\": 0, \"depression\": 1, \"shortness of breath\": 0, \"depressive or psychotic symptoms\": 0, \"sharp chest pain\": 0, \"dizziness\": 0, \"insomnia\": 1, \"abnormal involuntary movements\": 0, \"chest tightness\": 0, \"palpitations\": 0, \"irregular heartbeat\": 0, \"breathing fast\": 0}"
```

6. Or provide a JSON file path (sample file included):

```powershell
python src\predict.py --input sample_input.json
```

## Quick start

Run training, evaluation, and prediction in sequence:

```powershell
python src\model_training.py
python src\model_evaluation.py
python src\predict.py --input sample_input.json
```

## Automation

A lightweight automation helper and CI workflow are included to keep the project eco-friendly and reproducible.

- Run the automation script locally:

```powershell
python run_auto.py
```

- The script installs required dependencies, creates `models/` and `reports/` folders, and compiles project sources.

- GitHub Actions CI is configured in `.github/workflows/ci.yml` to lint and compile Python files on push and pull requests.

## Notes

- The model artifact is saved to `models\disease_model.pkl`.
- The prediction script reads feature names from `data\processed\processed_dataset.csv` and ignores `Disease` / `Disease_name` columns.
- Make sure `data\processed\processed_dataset.csv` exists before training or prediction.

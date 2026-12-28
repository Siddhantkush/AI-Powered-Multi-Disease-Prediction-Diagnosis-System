import os
import pandas as pd
import numpy as np
import random

random.seed(42)
np.random.seed(42)

# Base path for relative data files.
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_RAW_DIR = os.path.join(BASE_DIR, "data", "raw")

# ── Load the full symptom vocabulary the user provided ──
SYMPTOM_LIST_CANDIDATES = [
    os.path.join(DATA_RAW_DIR, "symptoms_list.csv"),
    os.path.join(DATA_RAW_DIR, "symptoms.csv"),
]
SYMPTOM_LIST_PATH = next((path for path in SYMPTOM_LIST_CANDIDATES if os.path.exists(path)), None)
if SYMPTOM_LIST_PATH is None:
    raise FileNotFoundError(
        "Could not find symptom vocabulary file. "
        f"Expected one of: {SYMPTOM_LIST_CANDIDATES}"
    )

symptoms_df = pd.read_csv(SYMPTOM_LIST_PATH)
if "symptom" not in symptoms_df.columns:
    raise ValueError(
        f"Symptom vocabulary file must contain a 'symptom' column. "
        f"Found columns: {list(symptoms_df.columns)}"
    )

ALL_SYMPTOMS = [s.strip() for s in symptoms_df["symptom"].dropna().tolist()]
ALL_SYMPTOMS = list(dict.fromkeys(ALL_SYMPTOMS))  # de-duplicate, preserve order
print(f"Loaded {len(ALL_SYMPTOMS)} unique symptoms from {SYMPTOM_LIST_PATH}")

# ── Disease -> core symptom mapping (general clinical knowledge) ──
# Each disease has 4-9 "core" symptoms that define it.
DISEASE_SYMPTOMS = {
    "Fungal infection": ["itching", "skin_rash", "nodal_skin_eruptions", "discharge"],
    "Allergy": ["continuous_sneezing", "shivering", "chills", "watering_from_eyes"],
    "GERD": ["stomach_pain", "acidity", "ulcers_on_tongue", "vomiting", "cough"],
    "Chronic cholestasis": ["itching", "vomiting", "yellowish_skin", "nausea", "abdominal_pain"],
    "Drug Reaction": ["itching", "skin_rash", "stomach_pain", "burning_micturition", "high_fever"],
    "Peptic ulcer disease": ["vomiting", "loss_of_appetite", "abdominal_pain", "indigestion", "heartburn"],
    "AIDS": ["muscle_wasting", "patches_in_throat", "high_fever", "extra_marital_contacts", "weight_loss"],
    "Diabetes": ["fatigue", "weight_loss", "restlessness", "increased_appetite", "polyuria"],
    "Gastroenteritis": ["vomiting", "sunken_eyes", "dehydration", "diarrhoea", "abdominal_pain"],
    "Bronchial Asthma": ["fatigue", "cough", "high_fever", "breathlessness", "wheezing"],
    "Hypertension": ["headache", "chest_pain", "dizziness", "loss_of_balance", "blurred_vision"],
    "Migraine": ["headache", "blurred_and_distorted_vision", "irritability", "vomiting", "sensitivity_to_light"],
    "Cervical spondylosis": ["back_pain", "weakness_in_limbs", "neck_pain", "difficulty_walking", "pain_between_shoulder_blades"],
    "Paralysis (brain hemorrhage)": ["weakness_of_one_body_side", "altered_sensorium", "headache", "loss_of_consciousness", "nausea"],
    "Jaundice": ["itching", "vomiting", "fatigue", "weight_loss", "high_fever", "yellowish_skin"],
    "Malaria": ["chills", "vomiting", "high_fever", "sweating", "headache", "nausea"],
    "Chicken pox": ["itching", "skin_rash", "fatigue", "high_fever", "headache", "red_spots_over_body"],
    "Dengue": ["high_fever", "headache", "nausea", "vomiting", "fatigue", "skin_rash"],
    "Typhoid": ["chills", "vomiting", "fatigue", "high_fever", "headache", "nausea"],
    "Hepatitis A": ["joint_pain", "vomiting", "yellowish_skin", "dark_urine", "abdominal_pain"],
    "Hepatitis B": ["itching", "fatigue", "yellowish_skin", "dark_urine", "loss_of_appetite"],
    "Hepatitis C": ["fatigue", "yellowish_skin", "nausea", "loss_of_appetite", "abdominal_pain"],
    "Hepatitis D": ["joint_pain", "vomiting", "fatigue", "yellowish_skin", "abdominal_pain"],
    "Hepatitis E": ["joint_pain", "vomiting", "fatigue", "high_fever", "yellowish_skin"],
    "Alcoholic hepatitis": ["vomiting", "yellowish_skin", "abdominal_pain", "swollen_legs", "loss_of_appetite"],
    "Tuberculosis": ["chills", "fatigue", "weight_loss", "cough", "high_fever", "night_sweats"],
    "Common Cold": ["continuous_sneezing", "chills", "fatigue", "cough", "high_fever"],
    "Pneumonia": ["chills", "fatigue", "cough", "high_fever", "breathlessness", "sweating"],
    "Dimorphic hemmorhoids(piles)": ["constipation", "pain_during_bowel_movement", "blood_in_stool", "itching", "swelling"],
    "Heart attack": ["vomiting", "breathlessness", "sweating", "chest_pain", "fear_of_death"],
    "Varicose veins": ["fatigue", "cramps", "bruising", "swollen_legs", "swollen_blood_vessels"],
    "Hypothyroidism": ["fatigue", "weight_gain", "cold_hands_and_feets", "mood_swings", "constipation"],
    "Hyperthyroidism": ["fatigue", "mood_swings", "weight_loss", "restlessness", "heat_intolerance"],
    "Hypoglycemia": ["vomiting", "fatigue", "anxiety", "sweating", "headache"],
    "Osteoarthristis": ["joint_pain", "neck_pain", "knee_pain", "hip_joint_pain", "morning_stiffness"],
    "Arthritis": ["muscle_weakness", "stiff_neck", "swelling_joints", "movement_stiffness", "joint_pain"],
    "(vertigo) Paroymsal  Positional Vertigo": ["headache", "dizziness", "spinning_movements", "loss_of_balance", "nausea"],
    "Acne": ["skin_rash", "pus_filled_pimples", "blackheads", "scurring", "silver_like_dusting"],
    "Urinary tract infection": ["burning_micturition", "bladder_discomfort", "frequent_urination", "lower_abdominal_pain", "fever"],
    "Psoriasis": ["skin_rash", "joint_pain", "skin_peeling", "silver_like_dusting", "red_sore_around_nose"],
    "Impetigo": ["skin_rash", "high_fever", "blister", "red_sore_around_nose", "itching"],
}

print(f"Defined symptom patterns for {len(DISEASE_SYMPTOMS)} diseases")

# sanity check: warn about any symptom in mapping not present in ALL_SYMPTOMS
all_mapped = set(s for syms in DISEASE_SYMPTOMS.values() for s in syms)
missing = all_mapped - set(ALL_SYMPTOMS)
if missing:
    print(f"WARNING: {len(missing)} symptoms in mapping not found in vocab list: {sorted(missing)}")

SYMPTOM_SET = set(ALL_SYMPTOMS)


def generate_patient_row(disease, core_symptoms):
    """Generate one synthetic patient record for a given disease."""
    row = {s: 0 for s in ALL_SYMPTOMS}
    # Core symptoms present with high probability (85-97%), simulating
    # that not every patient shows every textbook symptom
    for s in core_symptoms:
        if s in SYMPTOM_SET and random.random() < np.random.uniform(0.85, 0.97):
            row[s] = 1

    # Small chance of 1-2 unrelated "noise" symptoms (comorbidities, overlap)
    n_noise = np.random.choice([0, 1, 2], p=[0.6, 0.3, 0.1])
    noise_candidates = [s for s in ALL_SYMPTOMS if s not in core_symptoms]
    if n_noise > 0 and len(noise_candidates) >= n_noise:
        noise_symptoms = random.sample(noise_candidates, n_noise)
        for s in noise_symptoms:
            row[s] = 1

    row["prognosis"] = disease
    return row


# ── Generate dataset: ~120 samples per disease ──
SAMPLES_PER_DISEASE = 120
rows = []
for disease, core_syms in DISEASE_SYMPTOMS.items():
    for _ in range(SAMPLES_PER_DISEASE):
        rows.append(generate_patient_row(disease, core_syms))

df = pd.DataFrame(rows)
# ensure column order: symptoms then prognosis
df = df[ALL_SYMPTOMS + ["prognosis"]]
# shuffle rows
df = df.sample(frac=1, random_state=42).reset_index(drop=True)
output_path = os.path.join(DATA_RAW_DIR, "symptoms_dataset.csv")
df.to_csv(output_path, index=False)
print(f"\nGenerated dataset: {df.shape[0]} rows x {df.shape[1]} columns")
print(f"Diseases: {df['prognosis'].nunique()}")
print(f"Saved to: {output_path}")
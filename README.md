# 🏥 AI-Powered Multi-Disease Prediction & Diagnosis System

An **AI-powered healthcare prediction system** developed using Python, Machine Learning, and Deep Learning to predict diseases based on symptoms and analyze chest X-ray images.

> ⚠️ **Disclaimer:** This project is developed for educational and research purposes only. It is not a substitute for professional medical diagnosis.

🚀 **[Launch the live app](https://ai-powered-multi-disease-prediction-diagnosis-system-m6zdsbfbz.streamlit.app/)**

---

## 📌 Project Overview

The **AI-Powered Multi-Disease Prediction & Diagnosis System** combines Machine Learning and Deep Learning techniques to provide two major prediction functionalities:

### 🩺 Symptom-Based Disease Prediction

The user provides symptoms, and the trained Machine Learning model analyzes the selected symptoms to predict the most likely disease.

The system provides:

* Predicted disease
* Disease description
* Recommended precautions
* Prediction result through a Python-based interface

### 🩻 Chest X-Ray Analysis

The system also supports chest X-ray image analysis using Deep Learning.

The user can upload a chest X-ray image, which is preprocessed and passed through the trained model to generate a prediction.

---

## ✨ Key Features

* 🤖 AI-powered healthcare prediction
* 🩺 Disease prediction based on symptoms
* 🩻 Chest X-ray image analysis
* 🧠 Machine Learning model integration
* 🔬 Deep Learning image classification
* 📊 Disease descriptions and precautions
* 💻 Python-based graphical user interface
* 📁 Saved trained models
* 🧹 Dataset preprocessing
* 🔄 Automated prediction pipeline

---

## 🛠️ Technologies Used

### Programming Language

* Python

### Machine Learning

* Scikit-learn
* Pickle

### Deep Learning

* PyTorch
* Torchvision
* Convolutional Neural Networks (CNN)

### Data Processing

* Pandas
* NumPy

### Image Processing

* Pillow (PIL)
* Torchvision Transforms

### User Interface

* Python GUI

### Development Tools

* VS Code
* Jupyter Notebook
* Git
* GitHub

---

## 📂 Project Structure

```text
AI-Powered-Multi-Disease-Prediction-Diagnosis-System/
│
├── data/
│   └── raw/
│       └── chest_xray/
│
├── models/
│   ├── Machine Learning models
│   └── Deep Learning models
│
├── MediPredict/
│   └── src/
│       ├── prediction scripts
│       ├── preprocessing scripts
│       └── application files
│
├── reports/
│
├── DISEASE_PREDICATION/
│
├── requirements.txt
│
└── README.md
```

---

# ⚙️ Installation

## 1. Clone the Repository

```bash
git clone https://github.com/Siddhantkush/AI-Powered-Multi-Disease-Prediction-Diagnosis-System.git
```

## 2. Open the Project Directory

```bash
cd AI-Powered-Multi-Disease-Prediction-Diagnosis-System
```

---

## 3. Create a Virtual Environment

### Windows

```bash
python -m venv venv
```

Activate the environment:

```bash
venv\Scripts\activate
```

### Linux / macOS

```bash
python3 -m venv venv
source venv/bin/activate
```

---

## 4. Install Required Libraries

```bash
pip install -r requirements.txt
```

---

# ▶️ Running the Project

Navigate to the source directory:

```bash
cd MediPredict/src
```

Run the main Python application:

```bash
python app.py
```

The Python-based application interface will open.

---

# 🔄 System Workflow

## 🩺 Symptom-Based Disease Prediction

```text
User Symptoms
      ↓
Data Preprocessing
      ↓
Symptom Encoding
      ↓
Machine Learning Model
      ↓
Disease Prediction
      ↓
Disease Information
      ↓
Precautions
```

---

## 🩻 Chest X-Ray Prediction

```text
Chest X-Ray Image
        ↓
Image Upload
        ↓
Image Preprocessing
        ↓
Resize & Normalization
        ↓
CNN Model
        ↓
Image Classification
        ↓
Prediction Result
```

---

# 📊 Dataset

The project uses healthcare datasets containing information such as:

* Disease names
* Symptoms
* Symptom severity
* Disease descriptions
* Disease precautions
* Chest X-ray images

The datasets are cleaned and preprocessed before being used for model training.

---

# 🧠 Machine Learning Pipeline

```text
Disease Dataset
       ↓
Data Cleaning
       ↓
Data Preprocessing
       ↓
Feature Encoding
       ↓
Train/Test Split
       ↓
Model Training
       ↓
Model Evaluation
       ↓
Model Saving (.pkl)
       ↓
Disease Prediction
```

The trained Machine Learning model is stored using Python **Pickle (`.pkl`)** files.

This allows the application to load the trained model directly without retraining it every time.

---

# 🧠 Deep Learning Pipeline

The chest X-ray module uses a Convolutional Neural Network (CNN).

```text
Chest X-Ray Dataset
        ↓
Image Preprocessing
        ↓
Torchvision Transformations
        ↓
Training / Validation Dataset
        ↓
DataLoader
        ↓
CNN Model
        ↓
Model Training
        ↓
Model Evaluation
        ↓
Saved Model
        ↓
X-Ray Prediction
```

---

# 📦 Main Python Libraries

Install the major libraries manually if required:

```bash
pip install numpy
pip install pandas
pip install scikit-learn
pip install torch torchvision
pip install pillow
```

Or simply use:

```bash
pip install -r requirements.txt
```

---

# 🚀 Future Improvements

Future versions of the project can include:

* More disease prediction models
* Additional medical image analysis
* Improved prediction accuracy
* Patient prediction history
* Doctor recommendation system
* Hospital recommendation
* REST API integration
* Cloud deployment
* Advanced visualization
* Explainable AI (XAI)

---

# ⚠️ Medical Disclaimer

This project is intended **only for educational, academic, and research purposes**.

The predictions generated by this application should **not be considered professional medical advice, diagnosis, or treatment**.

Always consult a qualified healthcare professional for medical concerns.

---

# 👨‍💻 Author

**Siddhant Kushwaha**

GitHub Username: **Siddhantkush**

Project:

**AI-Powered Multi-Disease Prediction & Diagnosis System**

---

# ⭐ Support

If you find this project useful, consider giving the repository a **⭐ Star**.

Contributions, suggestions, and improvements are welcome.

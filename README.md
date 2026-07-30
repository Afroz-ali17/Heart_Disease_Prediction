# 🫀 Cardiac Neural Command Center | AI Heart Disease Prediction System

A production-ready, end-to-end Machine Learning web application and clinical risk assessment platform. Built with a modular Python pipeline, Scikit-Learn / XGBoost models, and a **Bio-Luminescent Command Center** dark theme UI.

---

## 🌟 Project Overview

Heart disease remains a leading cause of mortality worldwide. Early diagnostic telemetry and predictive modeling empower healthcare providers and individuals with timely, actionable insights.

This project delivers a complete machine learning lifecycle:
- Data ingestion and automated validation
- Feature transformation, scaling, and median imputation
- Multi-algorithm model benchmark & automated serialization
- MLflow metric tracking and clinical evaluation
- Interactive **Bio-Luminescent UI** with real-time neural network canvas & ECG telemetry

---

## 🎨 Bio-Luminescent Command Center Interface

The web interface is designed as a futuristic medical AI telemetry deck featuring:

1. **Circuit Board Heart Logo**: An SVG brand emblem formed from glowing electric cyan (`#00F0FF`) circuit traces, digital pathways, and a pulsing central light node.
2. **Neural Network Mesh Canvas**: An interactive, dynamic canvas background overlaying deep obsidian black (`#0A0E1A`) with glowing cyan and bioluminescent teal (`#0ABAB5`) nodes and network connections.
3. **ECG Wave Pattern**: A continuous electric cyan heartbeat monitor with a moving scanline beam.
4. **Clinical Telemetry Controls**: Form fields grouped into logical medical modules (Demographics, Hemodynamic Profiles, ECG & Stress Test, ST Depression & Fluoroscopy) styled with **Space Grotesk** headlines, **DM Sans** body copy, and **JetBrains Mono** data values.
5. **Dynamic Risk Telemetry**: High Risk cases trigger a glowing Crimson Pulse (`#FF2D55`) warning banner, while Low Risk cases generate a Bioluminescent Teal status report.

---

## 📊 Dataset & Diagnostic Attributes

The pipeline evaluates 13 key physiological biomarkers to classify cardiac risk (`0 = Low Risk`, `1 = Elevated Risk`):

| Attribute | Description | Unit / Range |
| :--- | :--- | :--- |
| `age` | Patient Age | Years |
| `sex` | Gender | `1 = Male`, `0 = Female` |
| `cp` | Chest Pain Type | `1 = Typical Angina`, `2 = Atypical Angina`, `3 = Non-anginal`, `4 = Asymptomatic` |
| `trestbps` | Resting Blood Pressure | mm Hg |
| `chol` | Serum Cholesterol | mg/dl |
| `fbs` | Fasting Blood Sugar | `1 = > 120 mg/dl`, `0 = ≤ 120 mg/dl` |
| `restecg` | Resting ECG Results | `0 = Normal`, `1 = ST-T Wave Abnormality`, `2 = LV Hypertrophy` |
| `thalach` | Max Heart Rate Achieved | bpm |
| `exang` | Exercise Induced Angina | `1 = Yes`, `0 = No` |
| `oldpeak` | ST Depression | Relative to rest (mm) |
| `slope` | Slope of Peak Exercise ST | `1 = Upsloping`, `2 = Flat`, `3 = Downsloping` |
| `ca` | Major Vessels Colored by Fluoroscopy | `0 – 3` |
| `thal` | Thalassemia Status | `3 = Normal`, `6 = Fixed Defect`, `7 = Reversible Defect` |

---

## 🏗️ Architecture & Modular Pipeline

```text
Heart-Disease-Prediction/
├── app.py                      # Flask Application Server & Routes
├── requirements.txt            # Python Dependencies
├── setup.py                    # Package Configuration
├── static/
│   └── styles.css              # Bio-Luminescent Command Center Stylesheet
├── templates/
│   ├── index.html              # Main Command Center UI & Neural Canvas
│   ├── result.html             # Telemetry Risk Assessment Report
│   └── error.html              # Error Handling View
├── Artifacts/                  # Serialized Models & Preprocessors
│   ├── Model.pkl
│   └── Preprocessor.pkl
└── src/Heart/                  # Core Engineering Pipeline
    ├── components/
    │   ├── Data_ingestion.py       # Raw Data Loading & Train-Test Splitting
    │   ├── Data_transformation.py  # Pipeline Feature Preprocessing
    │   ├── Model_trainer.py        # Multi-Model Benchmark & Serialization
    │   └── Model_evaluation.py     # Evaluation Metrics & MLflow Tracking
    └── pipeline/
        ├── Training_pipeline.py    # Complete Pipeline Orchestrator
        └── Prediction_pipeline.py  # Real-Time Custom Data Predictor
```

---

## 🛠️ Technology Stack

- **Core Engine**: Python 3.10+
- **Machine Learning**: `scikit-learn`, `xgboost`, `catboost`, `pandas`, `numpy`
- **Experimentation**: `MLflow`
- **Web App**: `Flask`, `Jinja2`, `HTML5`, `Vanilla CSS`
- **Typography**: Google Fonts (`Space Grotesk`, `DM Sans`, `JetBrains Mono`)

---

## 💻 Local Setup & Execution Guide

### 1. Clone the Repository
```bash
git clone https://github.com/your-username/Heart-Disease-Prediction.git
cd Heart-Disease-Prediction
```

### 2. Create Virtual Environment & Install Dependencies
```bash
# Create virtual environment
python -m venv venv

# Activate on Windows:
venv\Scripts\activate
# Activate on macOS/Linux:
source venv/bin/activate

# Install requirements and package in editable mode
pip install -r requirements.txt
pip install -e .
```

### 3. Run Machine Learning Training Pipeline
To re-run data ingestion, preprocessing, and training:
```bash
python src/Heart/pipeline/Training_pipeline.py
```
*Outputs serialized artifacts to `Artifacts/Model.pkl` and `Artifacts/Preprocessor.pkl`.*

### 4. Launch the Web Command Center
```bash
python app.py
```
Open your browser and navigate to:
```
http://127.0.0.1:8080
```

---

## 🚀 Cloud Deployment

This application is ready for cloud deployment on platforms such as **Render**, **Railway**, or **PythonAnywhere**:

### Deploying on Render / Railway
1. Push this repository to your GitHub account.
2. Create a new **Web Service** on Render/Railway.
3. Set the build and start commands:
   - **Build Command**: `pip install -r requirements.txt`
   - **Start Command**: `gunicorn app:app` (or `python app.py`)
4. Set Environment Port to `8080` (or leave default).

---

## 📜 License

Distributed under the MIT License. See `LICENSE` for details.

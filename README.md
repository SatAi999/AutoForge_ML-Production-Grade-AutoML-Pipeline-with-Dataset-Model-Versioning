# 🚀 AutoForge ML

**Production-Grade Automated Machine Learning Pipeline**

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue)](https://www.python.org/)
[![MLflow](https://img.shields.io/badge/MLflow-Experiment%20Tracking-0194E2)](https://mlflow.org/)
[![DVC](https://img.shields.io/badge/DVC-Data%20Versioning-945DD6)](https://dvc.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B)](https://streamlit.io/)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)

> **A recruiter-grade MLOps project demonstrating end-to-end machine learning pipeline with dataset versioning, experiment tracking, model registry, and interactive visualization.**

---

## 📋 Table of Contents

- [Overview](#-overview)
- [Key Features](#-key-features)
- [Architecture](#-architecture)
- [Tech Stack](#-tech-stack)
- [Installation](#-installation)
- [Quick Start](#-quick-start)
- [Usage](#-usage)
- [Project Structure](#-project-structure)
- [MLOps Best Practices](#-mlops-best-practices)
- [Contributing](#-contributing)
- [License](#-license)

---

## 🎯 Overview

**AutoForge ML** is a production-ready automated machine learning system that demonstrates real-world MLOps practices. It automatically trains multiple ML models, tracks experiments with full reproducibility, versions datasets and models, and provides an interactive dashboard for visualization and monitoring.

### What Makes This Special?

✅ **Full Reproducibility** - Every experiment is traceable to exact dataset versions via DVC hashing  
✅ **Production Architecture** - Clean modular design with separation of concerns  
✅ **Automated Pipeline** - One command trains 5+ models and selects the best  
✅ **Model Versioning** - MLflow Model Registry with metadata tagging  
✅ **Interactive Dashboard** - Streamlit UI for non-technical stakeholders  
✅ **Enterprise-Ready** - Follows software engineering best practices  

---

## ✨ Key Features

### 🔬 Automated Model Training
- Trains multiple algorithms automatically:
  - Logistic Regression
  - Random Forest
  - Gradient Boosting
  - XGBoost
  - Support Vector Machine
AutoForge ML - Project Overview
- Consistent preprocessing via sklearn Pipelines

### 📊 Dataset Versioning (DVC)
- SHA256 dataset hashing for reproducibility
- Integration with DVC for data version control
- Every experiment linked to exact dataset version
- Support for remote storage (S3, Azure Blob, GCS)

### 🔍 Experiment Tracking (MLflow)
  - Algorithm name
  - Training date
  - Performance metrics

### 🎯 Model Selection
- Automated comparison based on F1-score
- Leaderboard generation
- Production model promotion

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                     USER INTERFACE                           │
│  CLI (train.py)  │  Streamlit Dashboard (app.py)            │
└────────────────┬─────────────────────────┬──────────────────┘
│  │- Hash Data   │  │  Models      │  │- Train Loop     │   │
│  │- Preprocess  │  │- Pipelines   │  │- Log Artifacts  │   │
│  └──────────────┘  └──────────────┘  └─────────────────┘   │
│  ┌──────────────┐  ┌──────────────┐                         │
                          │
        ┌─────────────────┼─────────────────┐
        ▼                 ▼                 ▼
```

---

## 🛠️ Tech Stack

| Category | Technology | Purpose |
|----------|-----------|---------|
| **Language** | Python 3.8+ | Core development |
| **ML Frameworks** | scikit-learn, XGBoost | Model training |
| **Experiment Tracking** | MLflow | Tracking, versioning, registry |
| **Data Versioning** | DVC | Dataset version control |
| **Dashboard** | Streamlit | Interactive UI |

## 📥 Installation

```

### Step 2: Create Virtual Environment
```bash
# Windows
python -m venv venv
venv\Scripts\activate

# Linux/Mac
python3 -m venv venv
source venv/bin/activate
```

### Step 3: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 4: Initialize DVC (Optional)
```bash
dvc init
```

### Step 5: Verify Installation
```bash
python -c "import mlflow, streamlit, dvc, sklearn, xgboost; print('✅ All dependencies installed!')"
```

---

## 🚀 Quick Start

### Option 1: CLI Training

```bash
# Train on your dataset
python train.py --data data/dataset.csv --target target_column

# Auto-detect target column
python train.py --data data/dataset.csv

# Custom configuration
python train.py --data data/dataset.csv --test-size 0.3 --random-seed 123
```

### Option 2: Streamlit Dashboard

```bash
# Launch interactive dashboard
streamlit run app.py
```

Then:
1. Upload your CSV dataset
2. Select target column (or auto-detect)
3. Click **"Start Automated Training"**
4. View results in real-time

### Option 3: MLflow UI

```bash
# Start MLflow tracking server
mlflow ui

# Access at: http://localhost:5000
```

---

## 📖 Usage

### Complete Workflow Example

#### 1️⃣ Prepare Your Data
```bash
# Place your CSV in data/ folder
cp your_dataset.csv data/dataset.csv

# (Optional) Version with DVC
dvc add data/dataset.csv
git add data/dataset.csv.dvc .gitignore
git commit -m "Add dataset version 1"
```

#### 2️⃣ Train Models
```bash
python train.py --data data/dataset.csv
```

**What happens:**
- ✅ Dataset is loaded and hashed (SHA256)
- ✅ Data is split (train/test) with fixed seed
- ✅ 5+ models are trained automatically
- ✅ Each run is logged to MLflow
- ✅ Best model is selected based on F1-score
- ✅ Best model is registered to Model Registry
- ✅ Model is promoted to "Production" stage

#### 3️⃣ View Results

**Terminal Output:**
```
🏆 MODEL LEADERBOARD (Ranked by F1-Score)
===============================================================================
   Model                Accuracy  Precision   Recall  F1-Score  Training Time
1  RandomForest         0.9200    0.9180      0.9200  0.9190    2.34s
2  XGBoost              0.9150    0.9140      0.9150  0.9145    1.87s
3  GradientBoosting     0.9100    0.9090      0.9100  0.9095    3.12s
...
```

**MLflow UI:**
```bash
mlflow ui
# Visit: http://localhost:5000
```

**Streamlit Dashboard:**
```bash
streamlit run app.py
# Visit: http://localhost:8501
```

#### 4️⃣ Load Production Model

```python
import mlflow

# Load production model
model = mlflow.sklearn.load_model("models:/AutoForge_Best_Model/Production")

# Make predictions
predictions = model.predict(new_data)
```

---

## 📂 Project Structure

```
AutoForge ML/
├── src/                          # Core modules
│   ├── data_loader.py           # Data loading & versioning
│   ├── model_factory.py         # Model creation factory
│   ├── trainer.py               # Training orchestration
│   ├── evaluator.py             # Model evaluation
│   └── registry.py              # Model registry management
│
├── data/                         # Dataset storage (DVC tracked)
│   ├── .gitkeep
│   └── dataset.csv              # Your data (gitignored, DVC tracked)
│
├── models/                       # Model artifacts
│   └── .gitkeep
│
├── notebooks/                    # Jupyter notebooks (exploration)
│
├── mlruns/                       # MLflow tracking data
├── mlartifacts/                  # MLflow artifacts
│
├── train.py                      # CLI training script
├── app.py                        # Streamlit dashboard
├── config.yaml                   # Configuration file
├── requirements.txt              # Python dependencies
├── .gitignore                    # Git ignore rules
├── .dvcignore                    # DVC ignore rules
└── README.md                     # This file
```

---

## 🎓 MLOps Best Practices Implemented

### 1. **Reproducibility**
- ✅ Fixed random seeds across all operations
- ✅ Dataset versioning via DVC hashing
- ✅ Experiment tracking with MLflow
- ✅ Git + DVC for code + data versioning

**Every experiment is reproducible using:**
```
Git commit + DVC dataset hash + MLflow run ID = Exact reproduction
```

### 2. **Modular Architecture**
- ✅ Separation of concerns (data, models, training, evaluation)
- ✅ Factory pattern for model creation
- ✅ Pipeline pattern for preprocessing
- ✅ Clean interfaces between modules

### 3. **Experiment Tracking**
- ✅ All hyperparameters logged
- ✅ All metrics tracked
- ✅ Artifacts saved (models, plots, configs)
- ✅ Dataset version linked to each run

### 4. **Model Lifecycle Management**
```
Training → Evaluation → Registration → Staging → Production → Monitoring
```

### 5. **CI/CD Ready**
- ✅ Modular code for easy testing
- ✅ Configuration via YAML
- ✅ CLI for automation
- ✅ Model registry for deployment

### 6. **Collaboration**
- ✅ Streamlit dashboard for non-technical users
- ✅ MLflow UI for data scientists
- ✅ DVC for dataset collaboration
- ✅ Git for code collaboration

---

## 🔑 Key Components Explained

### Data Loader (`src/data_loader.py`)
**Responsibilities:**
- Load CSV datasets
- Compute SHA256 hash (dataset fingerprint)
- Auto-detect target column
- Handle missing values
- Create train-test splits
- Build preprocessing pipelines

**Why it matters:** Ensures every experiment uses the exact same data version.

### Model Factory (`src/model_factory.py`)
**Responsibilities:**
- Create models using Factory pattern
- Manage hyperparameters
- Build sklearn Pipelines (preprocessor + model)
- Support multiple algorithms

**Why it matters:** Makes it easy to add new models without changing core logic.

### Trainer (`src/trainer.py`)
**Responsibilities:**
- Orchestrate training loop
- Log experiments to MLflow
- Track dataset versions
- Generate leaderboard
- Select best model

**Why it matters:** Central orchestrator that ensures consistent tracking.

### Evaluator (`src/evaluator.py`)
**Responsibilities:**
- Compute comprehensive metrics
- Generate confusion matrices
- Create classification reports
- Compare models

**Why it matters:** Standardized evaluation across all models.

### Registry (`src/registry.py`)
**Responsibilities:**
- Register models to MLflow Registry
- Auto-increment versions
- Add metadata tags
- Manage model lifecycle (Staging/Production)

**Why it matters:** Enables production deployment and versioning.

---

## 🎨 Customization

### Add New Models

Edit `src/model_factory.py`:

```python
from sklearn.ensemble import AdaBoostClassifier

# Add to MODEL_REGISTRY
MODEL_REGISTRY = {
    ...
    'AdaBoost': AdaBoostClassifier,
}

# Add default params
def get_default_params(model_name: str):
    defaults = {
        ...
        'AdaBoost': {
            'n_estimators': 50,
            'random_state': 42
        }
    }
```

### Customize Hyperparameters

Edit `config.yaml`:

```yaml
training:
  models:
    - name: "RandomForest"
      params:
        n_estimators: 200  # Increase trees
        max_depth: 15      # Deeper trees
        random_state: 42
```

### Change Evaluation Metric

Edit `config.yaml`:

```yaml
training:
  scoring_metric: "accuracy"  # or "f1_macro", "roc_auc", etc.
```

---

## 📊 Sample Output

### CLI Output
```bash
================================================================================
🚀 AUTOFORGE ML - AUTOMATED MACHINE LEARNING PIPELINE
================================================================================

📊 STEP 1: DATA LOADING & PREPROCESSING
--------------------------------------------------------------------------------
📊 Dataset Hash: a3f8d9e2b1c4... (for DVC tracking)
✅ Loaded dataset: 1000 rows, 15 columns
🎯 Auto-detected target column: 'target'
🏷️  Encoded target classes: ['Class A', 'Class B', 'Class C']
📂 Train set: 800 samples
📂 Test set: 200 samples
🔧 Preprocessor created:
   - Numeric features: 12
   - Categorical features: 2

🔬 STEP 2: INITIALIZING MLFLOW EXPERIMENT TRACKING
--------------------------------------------------------------------------------
✅ Using existing MLflow experiment: 'AutoForge_ML_Experiments'

🤖 STEP 3: AUTOMATED MODEL TRAINING
--------------------------------------------------------------------------------
📋 Training 5 models: LogisticRegression, RandomForest, GradientBoosting...

============================================================
🚀 Training: RandomForest
============================================================
⏳ Fitting model...
✅ Training completed in 2.34s
📊 Test Accuracy: 0.9200
📊 Test F1-Score: 0.9190

🏆 MODEL LEADERBOARD (Ranked by F1-Score)
================================================================================
   Model                Accuracy  Precision   Recall  F1-Score  Time (s)
1  RandomForest         0.9200    0.9180      0.9200  0.9190    2.34
2  XGBoost              0.9150    0.9140      0.9150  0.9145    1.87
3  GradientBoosting     0.9100    0.9090      0.9100  0.9095    3.12
4  LogisticRegression   0.8900    0.8880      0.8900  0.8890    0.45
5  SVM                  0.8850    0.8840      0.8850  0.8845    4.21
================================================================================

🥇 Best Model: RandomForest (F1-Score: 0.9190)
```

---

## 🧪 Testing

```bash
# Run all tests
pytest tests/

# Test specific module
pytest tests/test_data_loader.py

# With coverage
pytest --cov=src tests/
```

---

## 🤝 Contributing

Contributions are welcome! Please follow these steps:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

---

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

## 👨‍💻 Author

**MLOps Engineer**  
Building production-grade ML systems with passion 🚀

[![LinkedIn](https://img.shields.io/badge/LinkedIn-Connect-blue)](https://linkedin.com/in/yourprofile)
[![GitHub](https://img.shields.io/badge/GitHub-Follow-black)](https://github.com/yourusername)
[![Email](https://img.shields.io/badge/Email-Contact-red)](mailto:your.email@example.com)

---

## 🌟 Acknowledgments

- **MLflow** team for excellent experiment tracking
- **DVC** team for data versioning tools
- **Streamlit** team for the amazing dashboard framework
- **scikit-learn** community for robust ML algorithms

---

## 📚 Additional Resources

- [MLflow Documentation](https://mlflow.org/docs/latest/index.html)
- [DVC Documentation](https://dvc.org/doc)
- [Streamlit Documentation](https://docs.streamlit.io/)
- [scikit-learn Documentation](https://scikit-learn.org/stable/)

---

<div align="center">

### ⭐ If you find this project useful, please star it! ⭐

**Made with ❤️ for the MLOps community**

</div>

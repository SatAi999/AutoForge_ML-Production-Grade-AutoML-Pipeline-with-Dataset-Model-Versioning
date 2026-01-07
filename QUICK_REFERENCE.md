# ⚡ AutoForge ML - Quick Reference

## 🚀 Installation (30 seconds)

```bash
# Clone and setup
git clone <repo-url>
cd "AutoForge ML"
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # Linux/Mac
pip install -r requirements.txt
```

---

## 📊 Generate Sample Data

```bash
# Create test datasets
python generate_sample_data.py

# Creates:
# - data/loan_approval.csv
# - data/customer_churn.csv
# - data/simple_classification.csv
# - data/multiclass_classification.csv
```

---

## 🎯 Quick Start (3 options)

### Option 1: CLI Training (Fastest)
```bash
python train.py --data data/loan_approval.csv
```

### Option 2: Streamlit Dashboard (Most Interactive)
```bash
streamlit run app.py
# Open http://localhost:8501
```

### Option 3: MLflow UI (View Results)
```bash
mlflow ui
# Open http://localhost:5000
```

---

## 💻 Common Commands

### Training
```bash
# Basic training
python train.py --data data/dataset.csv

# Specify target
python train.py --data data/dataset.csv --target price

# Custom split
python train.py --data data/dataset.csv --test-size 0.3

# Skip model registration
python train.py --data data/dataset.csv --no-register
```

### Viewing Results
```bash
# Start MLflow UI
mlflow ui

# Start Streamlit dashboard
streamlit run app.py

# View experiments programmatically
python -c "import mlflow; print(mlflow.search_runs())"
```

### DVC Workflow
```bash
# Initialize DVC
dvc init

# Track dataset
dvc add data/dataset.csv
git add data/dataset.csv.dvc .gitignore
git commit -m "Add dataset v1"

# Update dataset
# ... modify data/dataset.csv ...
dvc add data/dataset.csv
git add data/dataset.csv.dvc
git commit -m "Update dataset v2"
```

---

## 📂 Project Structure at a Glance

```
AutoForge ML/
├── src/
│   ├── data_loader.py      # Load & preprocess data
│   ├── model_factory.py    # Create models
│   ├── trainer.py          # Train & track experiments
│   ├── evaluator.py        # Evaluate models
│   └── registry.py         # Model versioning
├── train.py                # CLI training script
├── app.py                  # Streamlit dashboard
├── config.yaml             # Configuration
└── data/                   # Your datasets
```

---

## 🔧 Configuration (config.yaml)

```yaml
# Quick edits for common use cases

# Change train/test split
data:
  test_size: 0.2  # 80/20 split

# Change experiment name
mlflow:
  experiment_name: "My_Experiment"

# Modify model parameters
training:
  models:
    - name: "RandomForest"
      params:
        n_estimators: 200  # More trees
        max_depth: 15      # Deeper trees
```

---

## 🎓 Python API Examples

### Load Production Model
```python
import mlflow

model = mlflow.sklearn.load_model(
    "models:/AutoForge_Best_Model/Production"
)
predictions = model.predict(new_data)
```

### Custom Training
```python
from src.data_loader import DataLoader
from src.trainer import MLflowTrainer

# Load data
loader = DataLoader()
X_train, X_test, y_train, y_test, features = loader.load_data(
    "data/dataset.csv"
)

# Train
trainer = MLflowTrainer()
results = trainer.train_all_models(
    X_train, X_test, y_train, y_test,
    preprocessor=loader.create_preprocessor(X_train),
    dataset_hash=loader.dataset_hash,
    feature_names=features
)

# Get best
best = trainer.get_best_model_info()
print(f"Best: {best['model_name']}")
```

### Add New Model
```python
# In src/model_factory.py

from sklearn.ensemble import AdaBoostClassifier

MODEL_REGISTRY = {
    ...
    'AdaBoost': AdaBoostClassifier,  # Add this
}

def get_default_params(model_name):
    defaults = {
        ...
        'AdaBoost': {
            'n_estimators': 50,
            'random_state': 42
        }
    }
```

---

## 📊 Key Files & Their Purpose

| File | Purpose | When to Edit |
|------|---------|--------------|
| `config.yaml` | Settings | Change parameters, experiment names |
| `src/model_factory.py` | Model creation | Add new ML algorithms |
| `src/data_loader.py` | Data handling | Custom preprocessing |
| `train.py` | CLI training | Modify workflow |
| `app.py` | Dashboard | Add visualizations |
| `requirements.txt` | Dependencies | Add new libraries |

---

## 🐛 Troubleshooting

### Issue: Module not found
```bash
# Activate virtual environment
venv\Scripts\activate  # Windows
source venv/bin/activate  # Linux/Mac

# Reinstall
pip install -r requirements.txt
```

### Issue: MLflow UI won't start
```bash
# Kill existing process
taskkill /F /IM mlflow.exe  # Windows
pkill -f mlflow  # Linux/Mac

# Restart
mlflow ui
```

### Issue: Streamlit port busy
```bash
# Use different port
streamlit run app.py --server.port 8502
```

### Issue: XGBoost installation fails
```bash
# Use conda instead
conda install -c conda-forge xgboost
```

---

## 📈 Workflow Examples

### Typical Development Workflow
```bash
# 1. Generate sample data
python generate_sample_data.py

# 2. Train models
python train.py --data data/loan_approval.csv

# 3. View results
mlflow ui &  # Background
streamlit run app.py

# 4. Version dataset (if using DVC)
dvc add data/loan_approval.csv
git add data/loan_approval.csv.dvc
git commit -m "Add loan dataset"
```

### Production Deployment Workflow
```bash
# 1. Train on production data
python train.py --data data/production.csv

# 2. Verify best model in MLflow UI
mlflow ui

# 3. Model is automatically registered and promoted

# 4. Load in production code
# Python:
# model = mlflow.sklearn.load_model("models:/AutoForge_Best_Model/Production")
```

---

## 🎯 Customization Quick Tips

### Change Scoring Metric
```yaml
# config.yaml
training:
  scoring_metric: "accuracy"  # or "f1_macro", "roc_auc"
```

### Add Custom Preprocessing
```python
# src/data_loader.py - in create_preprocessor()

from sklearn.preprocessing import MinMaxScaler

numeric_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', MinMaxScaler())  # Changed from StandardScaler
])
```

### Change Model Hyperparameters
```yaml
# config.yaml
training:
  models:
    - name: "RandomForest"
      params:
        n_estimators: 500    # More trees
        max_depth: 20        # Deeper
        min_samples_split: 2 # More aggressive
```

---

## 📚 Documentation Files

- **README.md** - Complete project overview
- **SETUP.md** - Detailed installation guide
- **DVC_GUIDE.md** - Data versioning walkthrough
- **PROJECT_SUMMARY.md** - For recruiters
- **This file** - Quick reference

---

## ⚡ One-Liners

```bash
# Train + View
python train.py --data data/loan_approval.csv && mlflow ui

# Generate data + Train
python generate_sample_data.py && python train.py --data data/loan_approval.csv

# Full stack (3 terminals)
# Terminal 1:
python train.py --data data/dataset.csv
# Terminal 2:
mlflow ui
# Terminal 3:
streamlit run app.py
```

---

## 🎓 Next Steps

1. **Learn**: Read through `README.md`
2. **Experiment**: Run `python generate_sample_data.py`
3. **Train**: Try `python train.py --data data/loan_approval.csv`
4. **Explore**: Launch `streamlit run app.py`
5. **Customize**: Edit `config.yaml`
6. **Extend**: Add new models to `src/model_factory.py`

---

## 💡 Pro Tips

- **Always activate venv** before running commands
- **Use MLflow UI** to compare experiments
- **Version datasets** with DVC for reproducibility
- **Check logs** if something fails
- **Start simple** with generated datasets
- **Read docstrings** in source code for details

---

## 🆘 Need Help?

1. Check error message carefully
2. Verify virtual environment is activated
3. Ensure all dependencies installed
4. Review configuration file (config.yaml)
5. Check documentation files
6. Review code comments (heavily documented)

---

**Remember**: This is production-grade code. Take time to understand the architecture! 🚀

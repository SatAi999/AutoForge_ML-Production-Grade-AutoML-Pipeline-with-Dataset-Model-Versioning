# AutoForge ML - Setup & Usage Guide

## 🚀 Quick Start Guide

### Prerequisites Installation

#### Windows
```powershell
# 1. Install Python 3.8+
# Download from: https://www.python.org/downloads/

# 2. Verify installation
python --version
pip --version

# 3. Install Git
# Download from: https://git-scm.com/download/win
```

#### Linux/Mac
```bash
# Install Python
sudo apt-get update  # Ubuntu/Debian
sudo apt-get install python3 python3-pip

# Or use Homebrew on Mac
brew install python
```

---

## 📦 Installation Steps

### 1. Clone or Download Project
```bash
# If using Git
git clone <your-repo-url>
cd AutoForge\ ML

# Or download ZIP and extract
```

### 2. Create Virtual Environment
```bash
# Windows
python -m venv venv
venv\Scripts\activate

# Linux/Mac
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

This installs:
- scikit-learn, XGBoost (ML models)
- MLflow (experiment tracking)
- DVC (data versioning)
- Streamlit (dashboard)
- Pandas, NumPy (data processing)

### 4. Initialize DVC (Optional)
```bash
dvc init
git add .dvc .dvcignore
git commit -m "Initialize DVC"
```

---

## 📊 Prepare Your Dataset

### Dataset Requirements
- **Format:** CSV file
- **Structure:** Rows = samples, Columns = features
- **Target:** One column should be the prediction target

### Example Dataset Structure
```csv
feature1,feature2,feature3,target
1.2,0.5,3.4,A
2.1,1.3,2.8,B
...
```

### Add Your Dataset
```bash
# Place dataset in data/ folder
cp your_data.csv data/dataset.csv

# (Optional) Version with DVC
dvc add data/dataset.csv
git add data/dataset.csv.dvc .gitignore
git commit -m "Add dataset"
```

---

## 🎯 Usage Options

### Option 1: Command Line Interface (CLI)

#### Basic Usage
```bash
python train.py --data data/dataset.csv
```

#### Specify Target Column
```bash
python train.py --data data/dataset.csv --target price
```

#### Custom Configuration
```bash
python train.py \
  --data data/dataset.csv \
  --target price \
  --test-size 0.3 \
  --random-seed 123
```

#### Skip Model Registration
```bash
python train.py --data data/dataset.csv --no-register
```

### Option 2: Streamlit Dashboard (Recommended for Beginners)

#### Launch Dashboard
```bash
streamlit run app.py
```

**Then in your browser:**
1. Navigate to `http://localhost:8501`
2. Upload CSV file
3. Select target column (or auto-detect)
4. Click "Start Automated Training"
5. View results in real-time

---

## 📈 View Experiment Results

### MLflow UI
```bash
# Start MLflow server
mlflow ui

# Access at: http://localhost:5000
```

**In MLflow UI you can:**
- View all experiment runs
- Compare model metrics
- Download trained models
- See confusion matrices
- Track hyperparameters

### Streamlit Dashboard
```bash
streamlit run app.py
```

**Dashboard features:**
- Model leaderboard
- Performance visualization
- Best model details
- Experiment history

---

## 🔧 Configuration

### Edit `config.yaml` for customization:

```yaml
# Data settings
data:
  test_size: 0.2        # Change train/test split
  random_seed: 42       # Change random seed

# MLflow settings
mlflow:
  experiment_name: "My_Experiment"
  model_registry_name: "My_Best_Model"

# Model hyperparameters
training:
  models:
    - name: "RandomForest"
      params:
        n_estimators: 200  # Modify this
        max_depth: 15      # Or this
```

---

## 📚 Example Workflows

### Workflow 1: Quick Experiment
```bash
# 1. Activate environment
venv\Scripts\activate  # Windows
# source venv/bin/activate  # Linux/Mac

# 2. Train models
python train.py --data data/dataset.csv

# 3. View results
mlflow ui
```

### Workflow 2: Full MLOps Pipeline
```bash
# 1. Version dataset
dvc add data/dataset.csv
git add data/dataset.csv.dvc
git commit -m "Dataset v1"

# 2. Train models
python train.py --data data/dataset.csv

# 3. View experiments
mlflow ui

# 4. Register best model (automatic)
# Check MLflow UI > Models tab

# 5. Deploy (production ready)
# Model is now in "Production" stage
```

### Workflow 3: Interactive Experimentation
```bash
# Launch Streamlit
streamlit run app.py

# In browser:
# 1. Upload dataset
# 2. Train models
# 3. Compare performance
# 4. Download best model
```

---

## 🐍 Programmatic Usage

### Load and Use Production Model
```python
import mlflow
import pandas as pd

# Load production model
model = mlflow.sklearn.load_model(
    "models:/AutoForge_Best_Model/Production"
)

# Load new data
new_data = pd.read_csv("new_data.csv")

# Make predictions
predictions = model.predict(new_data)
print(predictions)
```

### Custom Training Script
```python
from src.data_loader import DataLoader
from src.trainer import MLflowTrainer
from src.model_factory import ModelConfig

# Load data
loader = DataLoader(random_seed=42)
X_train, X_test, y_train, y_test, features = loader.load_data(
    filepath="data/dataset.csv"
)

# Create preprocessor
preprocessor = loader.create_preprocessor(X_train)

# Train models
trainer = MLflowTrainer()
results = trainer.train_all_models(
    X_train, X_test, y_train, y_test,
    preprocessor=preprocessor,
    dataset_hash=loader.dataset_hash,
    feature_names=features
)

# Get best model
best_model = trainer.get_best_model_info()
print(f"Best: {best_model['model_name']}")
```

---

## 🔍 Troubleshooting

### Problem: Module not found
```bash
# Solution: Ensure virtual environment is activated
venv\Scripts\activate  # Windows
source venv/bin/activate  # Linux/Mac

# Reinstall dependencies
pip install -r requirements.txt
```

### Problem: XGBoost installation fails
```bash
# Windows: Install Visual C++ Build Tools
# Download from: https://visualstudio.microsoft.com/downloads/

# Or use conda
conda install -c conda-forge xgboost
```

### Problem: DVC command not found
```bash
# Ensure DVC is installed
pip install dvc

# Verify
dvc version
```

### Problem: MLflow UI doesn't start
```bash
# Kill existing process
# Windows
taskkill /F /IM mlflow.exe

# Linux/Mac
pkill -f mlflow

# Restart
mlflow ui
```

### Problem: Streamlit port already in use
```bash
# Use different port
streamlit run app.py --server.port 8502
```

---

## 📝 Best Practices

### 1. Dataset Management
```bash
# Always version datasets
dvc add data/dataset.csv
git add data/dataset.csv.dvc
git commit -m "Dataset version X"

# Use descriptive names
data/
  ├── customer_churn_v1.csv
  ├── customer_churn_v2.csv
```

### 2. Experiment Naming
```yaml
# In config.yaml
mlflow:
  experiment_name: "Customer_Churn_Prediction_2024"
  # Not just "experiment1"
```

### 3. Model Registry
```python
# Add descriptive tags when registering
registry.promote_best_model(
    run_id=run_id,
    model_name="RandomForest",
    description="Production model for customer segmentation"
)
```

### 4. Reproducibility Checklist
- ✅ Fixed random seed
- ✅ Dataset version tracked
- ✅ Git commit recorded
- ✅ MLflow run ID saved
- ✅ Hyperparameters logged

---

## 🎓 Learning Path

### Beginner
1. Use Streamlit dashboard
2. Upload sample dataset
3. Train models
4. Explore results

### Intermediate
1. Use CLI for training
2. Customize hyperparameters in config.yaml
3. Explore MLflow UI
4. Understand experiment tracking

### Advanced
1. Integrate DVC for data versioning
2. Set up remote MLflow tracking server
3. Implement CI/CD pipeline
4. Deploy models to production
5. Add custom models to factory

---

## 📞 Support

### Documentation
- Check `README.md` for detailed information
- Review code comments (all modules documented)

### Common Issues
- See Troubleshooting section above
- Check GitHub Issues (if repository available)

### Community
- MLflow: https://mlflow.org/
- DVC: https://dvc.org/
- Streamlit: https://streamlit.io/

---

## 🎉 Success Checklist

After setup, verify everything works:

- [ ] Virtual environment activated
- [ ] Dependencies installed (`pip list`)
- [ ] Can run: `python train.py --help`
- [ ] Can run: `streamlit run app.py`
- [ ] Can run: `mlflow ui`
- [ ] Dataset in `data/` folder
- [ ] Training completes successfully
- [ ] Models appear in MLflow UI

---

**🚀 You're ready to build production ML pipelines!**

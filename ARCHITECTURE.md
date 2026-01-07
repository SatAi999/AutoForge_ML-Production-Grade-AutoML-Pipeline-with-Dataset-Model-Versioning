# 🎨 AutoForge ML - Visual System Architecture

## System Overview Diagram

```
┌────────────────────────────────────────────────────────────────────────────┐
│                           AUTOFORGE ML SYSTEM                               │
│                  Production-Grade MLOps Pipeline v1.0.0                     │
└────────────────────────────────────────────────────────────────────────────┘

┌──────────────────────────────── USER LAYER ────────────────────────────────┐
│                                                                              │
│  ┌────────────┐      ┌──────────────────┐      ┌──────────────────┐       │
│  │    CLI     │      │    STREAMLIT     │      │    MLFLOW UI     │       │
│  │            │      │    DASHBOARD     │      │                  │       │
│  │ train.py   │      │     app.py       │      │   localhost:5000 │       │
│  │            │      │                  │      │                  │       │
│  │ • Upload   │      │ • Upload CSV     │      │ • Experiments    │       │
│  │ • Config   │      │ • Train models   │      │ • Comparisons    │       │
│  │ • Train    │      │ • Visualize      │      │ • Artifacts      │       │
│  └─────┬──────┘      └────────┬─────────┘      └────────┬─────────┘       │
│        │                      │                          │                 │
└────────┼──────────────────────┼──────────────────────────┼─────────────────┘
         │                      │                          │
         └──────────────────────┴──────────────────────────┘
                                │
┌───────────────────────────────┼─────── ORCHESTRATION LAYER ────────────────┐
│                               ▼                                             │
│                    ┌─────────────────────┐                                 │
│                    │   MLflowTrainer     │                                 │
│                    │   (trainer.py)      │                                 │
│                    │                     │                                 │
│                    │  Main Orchestrator  │                                 │
│                    │  • Training loop    │                                 │
│                    │  • Experiment log   │                                 │
│                    │  • Model selection  │                                 │
│                    │  • Leaderboard gen  │                                 │
│                    └──────────┬──────────┘                                 │
│                               │                                             │
└───────────────────────────────┼─────────────────────────────────────────────┘
                                │
         ┌──────────────────────┼──────────────────────┐
         │                      │                      │
         ▼                      ▼                      ▼
┌────────────────┐  ┌───────────────────┐  ┌──────────────────┐
│  DataLoader    │  │  ModelFactory     │  │  ModelEvaluator  │
│ (data_loader)  │  │ (model_factory)   │  │  (evaluator.py)  │
├────────────────┤  ├───────────────────┤  ├──────────────────┤
│ • Load CSV     │  │ • Create models   │  │ • Compute metrics│
│ • Hash data    │  │ • Pipelines       │  │ • Confusion mtx  │
│ • Auto-detect  │  │ • Hyperparams     │  │ • Visualizations │
│ • Preprocess   │  │ • 5+ algorithms   │  │ • Reports        │
│ • Train/test   │  │                   │  │                  │
└────────┬───────┘  └───────┬───────────┘  └────────┬─────────┘
         │                  │                        │
         └──────────────────┴────────────────────────┘
                            │
┌───────────────────────────┼─────── MODEL REGISTRY LAYER ───────────────────┐
│                           ▼                                                 │
│                 ┌────────────────────┐                                      │
│                 │  ModelRegistry     │                                      │
│                 │  (registry.py)     │                                      │
│                 │                    │                                      │
│                 │ • Register models  │                                      │
│                 │ • Version mgmt     │                                      │
│                 │ • Metadata tags    │                                      │
│                 │ • Lifecycle mgmt   │                                      │
│                 │ • Production promo │                                      │
│                 └─────────┬──────────┘                                      │
└───────────────────────────┼─────────────────────────────────────────────────┘
                            │
         ┌──────────────────┼──────────────────┐
         │                  │                  │
         ▼                  ▼                  ▼
┌──────────────┐  ┌──────────────┐  ┌──────────────────┐
│    MLflow    │  │     DVC      │  │   Git/GitHub     │
│  Tracking    │  │  Data Ver.   │  │  Code Version    │
├──────────────┤  ├──────────────┤  ├──────────────────┤
│ • Runs       │  │ • Datasets   │  │ • Source code    │
│ • Metrics    │  │ • Hashes     │  │ • Commits        │
│ • Params     │  │ • Remote     │  │ • Branches       │
│ • Artifacts  │  │ • Versions   │  │ • Tags           │
│ • Registry   │  │              │  │                  │
└──────────────┘  └──────────────┘  └──────────────────┘

┌───────────────────────── STORAGE LAYER ────────────────────────────────────┐
│                                                                              │
│  ┌─────────────┐   ┌──────────────┐   ┌────────────┐   ┌──────────────┐  │
│  │  mlruns/    │   │ mlartifacts/ │   │   data/    │   │   models/    │  │
│  │             │   │              │   │            │   │              │  │
│  │ Experiments │   │  Artifacts   │   │  Datasets  │   │    Models    │  │
│  └─────────────┘   └──────────────┘   └────────────┘   └──────────────┘  │
│                                                                              │
└──────────────────────────────────────────────────────────────────────────────┘
```

---

## Data Flow Diagram

```
┌──────────┐
│  Upload  │
│   CSV    │
└────┬─────┘
     │
     ▼
┌─────────────────────┐
│  DataLoader         │
│                     │
│  1. Compute hash    │─────────┐
│  2. Load & validate │         │ SHA256 Hash
│  3. Auto-detect     │         │ (for DVC tracking)
│  4. Preprocess      │         │
│  5. Train/test      │         │
└────┬────────────────┘         │
     │                          │
     ▼                          ▼
┌────────────────────┐    ┌─────────────┐
│  Preprocessor      │    │  MLflow     │
│  (sklearn)         │    │  Log Params │
└────┬───────────────┘    └─────────────┘
     │
     ▼
┌────────────────────┐
│  ModelFactory      │
│                    │
│  Creates:          │
│  • LogisticReg     │
│  • RandomForest    │
│  • GradBoost       │
│  • XGBoost         │
│  • SVM             │
└────┬───────────────┘
     │
     │  For each model
     ▼
┌────────────────────┐
│  Train Model       │
│                    │
│  1. Fit on train   │
│  2. Predict test   │
│  3. Compute metrics│
└────┬───────────────┘
     │
     ▼
┌────────────────────┐
│  ModelEvaluator    │
│                    │
│  Computes:         │
│  • Accuracy        │
│  • Precision       │
│  • Recall          │
│  • F1-score        │
│  • Confusion mtx   │
└────┬───────────────┘
     │
     ▼
┌────────────────────┐
│  MLflow Logger     │
│                    │
│  Logs:             │
│  • Hyperparams     │
│  • Metrics         │
│  • Model artifact  │
│  • Conf matrix     │
│  • Feature list    │
│  • Dataset hash    │
└────┬───────────────┘
     │
     │  Repeat for all models
     ▼
┌────────────────────┐
│  Compare Models    │
│                    │
│  • Generate        │
│    leaderboard     │
│  • Select best     │
│    (by F1-score)   │
└────┬───────────────┘
     │
     ▼
┌────────────────────┐
│  ModelRegistry     │
│                    │
│  1. Register best  │
│  2. Create version │
│  3. Add tags       │
│  4. Promote to     │
│     Production     │
└────┬───────────────┘
     │
     ▼
┌────────────────────┐
│  Production Model  │
│  Ready for         │
│  Deployment!       │
└────────────────────┘
```

---

## Module Interaction Diagram

```
                    ┌──────────────┐
                    │  config.yaml │
                    └───────┬──────┘
                            │ Load config
                            ▼
                    ┌──────────────┐
                    │   train.py   │
                    │   (or app.py)│
                    └───────┬──────┘
                            │
        ┌───────────────────┼───────────────────┐
        │                   │                   │
        ▼                   ▼                   ▼
┌───────────────┐   ┌──────────────┐   ┌──────────────┐
│  DataLoader   │   │ ModelConfig  │   │ MLflowTrainer│
└───────┬───────┘   └──────┬───────┘   └──────┬───────┘
        │                  │                   │
        │                  │                   │
        │                  └────────┬──────────┘
        │                           │
        │                           ▼
        │                  ┌──────────────┐
        │                  │ModelFactory  │
        │                  └──────┬───────┘
        │                         │
        └─────────┬───────────────┘
                  │
                  ▼
          ┌──────────────┐
          │  Pipeline    │
          │  (sklearn)   │
          └──────┬───────┘
                 │
                 ▼
          ┌──────────────┐
          │ Train & Test │
          └──────┬───────┘
                 │
                 ▼
          ┌──────────────┐
          │ModelEvaluator│
          └──────┬───────┘
                 │
                 ▼
          ┌──────────────┐
          │    MLflow    │
          │   Logging    │
          └──────┬───────┘
                 │
                 ▼
          ┌──────────────┐
          │ModelRegistry │
          └──────────────┘
```

---

## Reproducibility Triangle

```
                  FULL REPRODUCIBILITY
                         △
                        ╱ ╲
                       ╱   ╲
                      ╱     ╲
                     ╱       ╲
                    ╱         ╲
                   ╱           ╲
                  ╱   MLflow    ╲
                 ╱   Run ID      ╲
                ╱                 ╲
               ╱___________________╲
              ╱                     ╲
             ╱                       ╲
            ╱                         ╲
           ╱     Git Commit    DVC     ╲
          ╱      (Code Ver)   (Data Ver)╲
         ╱___________________________________╲

Any experiment can be exactly reproduced using:
1. Git commit hash (exact code version)
2. DVC dataset hash (exact data version)
3. MLflow run ID (exact parameters & environment)
```

---

## MLflow Experiment Tracking Flow

```
Training Run Starts
        │
        ▼
    Start Run
    ┌─────────────────────────────────┐
    │ MLflow Context                  │
    │ • Run ID: abc123                │
    │ • Experiment: AutoForge_ML      │
    └─────────────────────────────────┘
        │
        ├─► Log Parameters
        │   • model_type: RandomForest
        │   • n_estimators: 100
        │   • max_depth: 10
        │   • dataset_hash: a3f8d9e2...
        │   • train_samples: 800
        │   • test_samples: 200
        │
        ├─► Log Metrics
        │   • test_accuracy: 0.9200
        │   • test_f1_weighted: 0.9190
        │   • test_precision: 0.9180
        │   • test_recall: 0.9200
        │   • training_time: 2.34s
        │
        ├─► Log Artifacts
        │   • model.pkl
        │   • confusion_matrix.png
        │   • features.txt
        │
        ├─► Log Model
        │   • sklearn_model/
        │     ├─ MLmodel
        │     ├─ model.pkl
        │     └─ conda.yaml
        │
        ▼
    End Run
        │
        ▼
    Results Available in MLflow UI
```

---

## Model Registry Lifecycle

```
Training Complete
        │
        ▼
┌────────────────────┐
│  Best Model        │
│  (F1 = 0.9190)     │
└────────┬───────────┘
         │
         ▼
┌────────────────────┐
│  Register Model    │
│  → Version 1       │
└────────┬───────────┘
         │
         ▼
┌────────────────────┐
│  Add Metadata Tags │
│  • dataset_version │
│  • algorithm       │
│  • training_date   │
│  • metrics         │
│  • author          │
└────────┬───────────┘
         │
         ▼
┌────────────────────┐
│  Stage: None       │
└────────┬───────────┘
         │
         ▼
┌────────────────────┐
│  Stage: Staging    │  ◄── Testing phase
└────────┬───────────┘
         │
         ▼
┌────────────────────┐
│ Stage: Production  │  ◄── Deployed!
└────────┬───────────┘
         │
         ▼
┌────────────────────┐
│ Stage: Archived    │  ◄── Deprecated
└────────────────────┘

Version History:
v1 (Production) ← Current
v2 (Staging)    ← Testing
v3 (Archived)   ← Old
```

---

## Streamlit Dashboard Flow

```
User Opens Dashboard
        │
        ▼
┌─────────────────┐
│  Upload CSV     │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│ Preview Dataset │
│ • Rows: 1000    │
│ • Cols: 15      │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│ Select Target   │
│ (or auto-detect)│
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│ Configure       │
│ • Test size     │
│ • Random seed   │
│ • Register?     │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  Click "Train"  │
└────────┬────────┘
         │
         ├─► Progress Bar
         │   • Loading data...
         │   • Training models...
         │   • Evaluating...
         │   • Registering...
         │
         ▼
┌─────────────────┐
│ Display Results │
│                 │
│ 📊 Leaderboard  │
│ 📈 Charts       │
│ 🏆 Best Model   │
│ 📦 Version Info │
└─────────────────┘
```

---

## File System Layout

```
AutoForge ML/
│
├── 🐍 Python Modules
│   ├── src/
│   │   ├── data_loader.py    [350 lines]
│   │   ├── model_factory.py  [200 lines]
│   │   ├── trainer.py        [350 lines]
│   │   ├── evaluator.py      [250 lines]
│   │   └── registry.py       [300 lines]
│   │
│   ├── train.py              [200 lines]
│   ├── app.py                [450 lines]
│   └── examples.py           [350 lines]
│
├── 📊 Data & Models
│   ├── data/                 [DVC tracked]
│   │   └── *.csv
│   │
│   └── models/               [Artifacts]
│       └── *.pkl
│
├── 🔬 MLflow Artifacts
│   ├── mlruns/               [Experiments]
│   │   ├── 0/
│   │   ├── 1/
│   │   └── ...
│   │
│   └── mlartifacts/          [Models]
│       └── ...
│
├── ⚙️ Configuration
│   ├── config.yaml
│   ├── requirements.txt
│   ├── .gitignore
│   └── .dvcignore
│
└── 📚 Documentation
    ├── README.md
    ├── SETUP.md
    ├── QUICK_REFERENCE.md
    ├── DVC_GUIDE.md
    ├── PROJECT_SUMMARY.md
    ├── GET_STARTED.md
    ├── ROADMAP.md
    └── PROJECT_OVERVIEW.md
```

---

## Technology Integration Map

```
           ┌─────────────────────────────────┐
           │      USER INTERACTION           │
           │  CLI │ Streamlit │ MLflow UI    │
           └──────────────┬──────────────────┘
                          │
           ┌──────────────┴──────────────┐
           │                             │
           ▼                             ▼
    ┌──────────────┐            ┌──────────────┐
    │   Python     │            │  MLflow      │
    │   (Core)     │───────────▶│  (Tracking)  │
    └──────────────┘            └──────────────┘
           │                             │
           │                             │
           ▼                             ▼
    ┌──────────────┐            ┌──────────────┐
    │  scikit-     │            │   MLflow     │
    │  learn       │───────────▶│   Registry   │
    │  (Models)    │            │  (Versions)  │
    └──────────────┘            └──────────────┘
           │                             │
           │                             │
           ▼                             ▼
    ┌──────────────┐            ┌──────────────┐
    │    DVC       │            │     Git      │
    │ (Data Ver)   │◀──────────▶│ (Code Ver)   │
    └──────────────┘            └──────────────┘
           │                             │
           └─────────────┬───────────────┘
                         │
                         ▼
              ┌──────────────────┐
              │  REPRODUCIBILITY │
              └──────────────────┘
```

---

This visual guide helps understand the system architecture at a glance! 🎨

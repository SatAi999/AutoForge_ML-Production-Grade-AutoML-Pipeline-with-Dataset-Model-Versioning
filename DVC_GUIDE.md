# DVC Quick Reference

## What is DVC?

DVC (Data Version Control) is like Git for data. It allows you to:
- Version large datasets efficiently
- Track data changes over time
- Collaborate on data like you do with code
- Link datasets to specific code versions

## Why Use DVC with This Project?

Every MLflow experiment logs a **dataset hash** that uniquely identifies the data version used. By combining:
- **Git** (for code versioning)
- **DVC** (for data versioning)
- **MLflow** (for experiment tracking)

You achieve **complete reproducibility**: any experiment can be exactly reproduced.

---

## Basic DVC Workflow

### 1. Initialize DVC (once)
```bash
dvc init
git add .dvc .dvcignore
git commit -m "Initialize DVC"
```

### 2. Add Dataset to DVC
```bash
# Track dataset file
dvc add data/dataset.csv

# This creates:
# - data/dataset.csv.dvc (metadata file - small, goes to Git)
# - data/.gitignore (ignores the actual CSV)

# Commit the metadata
git add data/dataset.csv.dvc data/.gitignore
git commit -m "Add dataset v1"
```

### 3. Train Models
```bash
python train.py --data data/dataset.csv
```

**What happens:**
- Dataset hash is computed (SHA256)
- Hash is logged to MLflow along with metrics
- Now you can link this experiment to exact data version!

### 4. Update Dataset
```bash
# Modify your dataset
# ... make changes to data/dataset.csv ...

# Update DVC tracking
dvc add data/dataset.csv

# Commit new version
git add data/dataset.csv.dvc
git commit -m "Update dataset v2"

# Train with new data
python train.py --data data/dataset.csv
```

### 5. Reproduce Old Experiment
```bash
# Checkout old Git commit
git checkout <commit-hash>

# Fetch old dataset version
dvc checkout

# Re-run training (will use exact same data!)
python train.py --data data/dataset.csv
```

---

## DVC with Remote Storage (Optional)

### Setup Remote (e.g., AWS S3)
```bash
# Add remote storage
dvc remote add -d myremote s3://my-bucket/dvc-storage

# Configure credentials
dvc remote modify myremote access_key_id <YOUR_KEY>
dvc remote modify myremote secret_access_key <YOUR_SECRET>

# Commit configuration
git add .dvc/config
git commit -m "Configure DVC remote"
```

### Push Data to Remote
```bash
dvc push
```

### Pull Data from Remote
```bash
# Clone repository
git clone <repo-url>
cd <repo>

# Install DVC
pip install dvc[s3]

# Pull data
dvc pull
```

---

## DVC Integration with This Project

### How Dataset Hash Works

1. **Dataset is added:**
   ```bash
   dvc add data/dataset.csv
   ```

2. **During training:**
   ```python
   # In data_loader.py
   dataset_hash = compute_dataset_hash(filepath)
   # Returns: "a3f8d9e2b1c4..."
   ```

3. **Logged to MLflow:**
   ```python
   mlflow.log_param('dataset_hash', dataset_hash)
   ```

4. **View in MLflow UI:**
   - Go to experiment
   - See 'dataset_hash' parameter
   - This hash matches DVC's internal hash!

### Complete Reproducibility Recipe

To reproduce an experiment:

```bash
# 1. Get exact code version
git checkout <git-commit>

# 2. Get exact data version
dvc checkout

# 3. Get exact environment
pip install -r requirements.txt

# 4. Re-run experiment
python train.py --data data/dataset.csv

# Result: Identical metrics as original run!
```

---

## Common DVC Commands

```bash
# Track file
dvc add data/file.csv

# Check status
dvc status

# Push to remote
dvc push

# Pull from remote
dvc pull

# Checkout specific version
dvc checkout

# List remotes
dvc remote list

# Remove file from DVC
dvc remove data/file.csv.dvc
```

---

## Best Practices

### 1. Always Commit Together
```bash
# Add data to DVC
dvc add data/dataset.csv

# Commit both code and DVC metadata together
git add data/dataset.csv.dvc train.py
git commit -m "Update model and dataset"
```

### 2. Use Descriptive Commit Messages
```bash
git commit -m "Add cleaned customer data v2 (removed duplicates)"
```

### 3. Tag Important Versions
```bash
# Tag both Git and describe in commit
git tag -a dataset-v1.0 -m "Production dataset version 1.0"
git push --tags
```

### 4. Document Data Changes
Create a `DATA_CHANGELOG.md`:
```markdown
# Dataset Changelog

## v2.0 - 2024-01-15
- Added 5000 new samples
- Fixed missing values in 'income' column
- Re-balanced classes (60/40 split)

## v1.0 - 2024-01-01
- Initial dataset release
- 10,000 samples
```

---

## Troubleshooting

### DVC file is out of sync
```bash
dvc status
dvc checkout
```

### Cannot push to remote
```bash
# Check remote configuration
dvc remote list
dvc remote -v

# Re-configure if needed
dvc remote modify myremote url s3://new-bucket
```

### Large files not being ignored
```bash
# Check .gitignore
cat data/.gitignore

# Should contain: /dataset.csv
```

---

## Advanced: DVC Pipelines (Future Enhancement)

You can create DVC pipelines to automate:
- Data preprocessing
- Feature engineering
- Model training

Example `dvc.yaml`:
```yaml
stages:
  preprocess:
    cmd: python preprocess.py
    deps:
      - data/raw_data.csv
    outs:
      - data/processed_data.csv
  
  train:
    cmd: python train.py --data data/processed_data.csv
    deps:
      - data/processed_data.csv
      - train.py
    metrics:
      - metrics.json
```

Run pipeline:
```bash
dvc repro
```

---

## Resources

- **Official DVC Docs:** https://dvc.org/doc
- **DVC Tutorial:** https://dvc.org/doc/start
- **DVC with MLflow:** https://dvc.org/doc/use-cases/versioning-data-and-model-files/tutorial

---

**Remember:** DVC is optional but highly recommended for production ML projects!

# DS3000 Project — Group 1

**Predicting cardiovascular disease from routine health check-up data.**

| | |
|---|---|
| **Team** | Kristina, Romy, Rakan, Brandon |
| **Dataset** | #19 Cardiovascular Disease — OpenML ID 45547 (https://www.openml.org/d/45547) |
| **Task** | Binary classification (target: `cardio`, 1 = disease, 0 = no disease) |
| **Notebook** | `DS3000_Project_Group01.ipynb` (all project code is in this notebook) |

## Repository structure
```
DS3000_Project_Group01.ipynb   main project notebook
requirements.txt               Python libraries needed to run the notebook
test_model_on_pi.py            Raspberry Pi deployment script (exported by the notebook, Section 30.5)
models/
  final_model.joblib           locked final model (tuned XGBoost) + fitted scaler + feature order
  final_model_config.json      its settings, features, seed, locked decision threshold and validation scores
data/
  cardio.arff                  dataset (about 3 MB)
  README.md                    data source and description
docs/
  PLAN.md, TRACKER.md, ...     team planning documents
```

## How to run
**Option 1 — Google Colab (no installation)**
1. Open https://colab.research.google.com → **File → Open notebook → GitHub**.
2. Paste the repository link and open `DS3000_Project_Group01.ipynb`.
3. **Runtime → Run all.** The notebook loads the data directly from this repository.

**Option 2 — Local Jupyter**
1. Clone this repository.
2. Install the libraries: `pip install -r requirements.txt`
3. Open Jupyter **from the repository folder** (so the relative path `data/cardio.arff` works).
4. Open the notebook and choose **Kernel → Restart & Run All**.

**Run order:** run all cells from top to bottom (Sections 1–32). The test set is used only in Section 27, after the
final model and its decision threshold are locked in Section 26. **Expected runtime:** about 1–2 minutes.
The last cell prints `Final smoke test passed: all checks OK`.

**Optional hardware deployment (Section 30.5):** the locked final model was also run on a Raspberry Pi with
`python3 test_model_on_pi.py` (run from the repository folder). It loads the saved checkpoint and threshold, rebuilds
the same test split, and reproduces the notebook's test scores without retraining.
**Random seed:** `SEED = 42` is used for every random operation, so results are reproducible.

## Project stages
| Stage | Date | Commit |
|---|---|---|
| Stage 1 demo (EDA, split, baseline models) | Lab 5 | `af3ed49` |
| Stage 2 demo (trees, MLP, tuning, final model) | Lab 8 | `488ac9a` |
| Stage 3 final demo (PCA/clustering, cross-validation, threshold, final test, failure analysis) | Lab 11 | `d0662a5` |
| **Final submission** (notebook restarted and run top to bottom, report) | Dec 9 | `2bdae10` |

**Final commit:** `2bdae10` contains the final notebook, model and results. The only later commit adds this README line.

## Planning documents
- **[docs/PLAN.md](docs/PLAN.md)** — checklist and deadlines
- **[docs/NOTEBOOK_GUIDE.md](docs/NOTEBOOK_GUIDE.md)** — step-by-step guide to each notebook section
- **[docs/TRACKER.md](docs/TRACKER.md)** — who does what, and when
- **[docs/GLOSSARY.md](docs/GLOSSARY.md)** — key terms explained

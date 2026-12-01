# Diffusion-Based GA-PSO Optimized XGBoost Framework for Early Heart Disease Prediction

## Overview

This project implements a novel machine learning framework for early heart disease prediction that combines:
- **TabDDPM (Tabular Denoising Diffusion Probabilistic Model)** for synthetic data generation and class balancing
- **Genetic Algorithm (GA)** for global hyperparameter optimization
- **Particle Swarm Optimization (PSO)** for local hyperparameter refinement
- **XGBoost** as the final classification model

The system aims to improve prediction accuracy, AUC, recall, and generalization compared to traditional methods such as SMOTE-XGBoost, GAN-XGBoost, and standard XGBoost.

## Datasets

- **PKIOHD Dataset**: Primary dataset for training and evaluation
- **Framingham Dataset**: External validation dataset for generalization testing

## Project Structure

```
HeartDiseasePrediction/
│
├── data/
│   ├── pkiohd.csv
│   ├── framingham.csv
│
├── notebooks/
│   ├── EDA.ipynb
│
├── src/
│   ├── pipeline.py
│   │
│   ├── preprocessing/
│   │   ├── data_cleaning.py
│   │   ├── outlier_removal.py
│   │   ├── normalization.py
│   │
│   ├── diffusion/
│   │   ├── train_tabddpm.py
│   │   ├── generate_samples.py
│   │
│   ├── feature_selection/
│   │   ├── correlation_analysis.py
│   │   ├── feature_importance.py
│   │
│   ├── optimization/
│   │   ├── genetic_algorithm.py
│   │   ├── particle_swarm.py
│   │   ├── ga_pso_hybrid.py
│   │   ├── fitness.py
│   │
│   ├── models/
│   │   ├── xgboost_model.py
│   │
│   ├── evaluation/
│   │   ├── metrics.py
│   │   ├── visualization.py
│   │
│   ├── explainability/
│   │   ├── shap_analysis.py
│
├── results/
│
├── results_ablation/
│
├── app/
│   ├── streamlit_app.py
│
├── tests/
│   ├── test_no_leakage.py
│
├── main.py
├── run_ablation.py
├── extract_cv_std.py
├── plot_ga_convergence.py
├── plot_pso_convergence.py
├── requirements.txt
├── README.md
```

## Pipeline Workflow

Every fitted step uses training rows only. The same function (`prepare_split` in
`src/pipeline.py`) prepares each CV fold and the final train/test split.

1. **Deduplication**

2. **Stratified 80/20 train/test split**, before anything is fitted. The test set contains real
   patients only and is used once, for the final evaluation.

3. **Preprocessing and feature engineering** (fitted on training rows)
   - Median/mode imputation
   - Outlier removal from training rows (continuous columns only; skipped for Framingham)
   - Feature engineering in raw units: pulse pressure, BP category, risk score, age group
     (and BMI when height and weight are available)
   - Standard scaling

4. **Feature selection** (fitted on training rows): top 15 features by absolute Pearson
   correlation with the target (`--n_features`)

5. **TabDDPM augmentation** (`--use_diffusion`): fitted on the positive training rows to balance
   the training data 1:1. Skipped when positives are not the minority. Seeded for reproducibility.

6. **GA-PSO search** (`--use_optimization`): maximises mean ROC-AUC over 10 folds. Steps 3-5 are
   refitted inside every fold and validation folds contain real rows only.
   - GA defaults: population 100, generations 50
   - PSO defaults: 30 particles, 50 iterations, initialised around the best GA solution

7. **Final training and evaluation**: XGBoost is trained on the full augmented training set and
   evaluated on the held-out test set. A leak-free CV AUC is also reported, using different folds
   from the search. Outputs include `metrics.json`, ROC/PR/confusion plots and SHAP analysis.

8. **External Validation** (`--external_validation <csv>`)
   - Applies the same preprocessing to an external dataset and reports AUC
   - The external dataset must have the same columns as the training dataset. PKIOHD and
     Framingham use different variables and units, so PKIOHD → Framingham validation needs a
     column mapping first.

9. **Explainable AI**
   - SHAP analysis for model interpretability
   - SHAP Summary Plot, Force Plot, Feature Importance

10. **Streamlit Dashboard**
    - Interactive web application for predictions
    - Input fields are generated from the training dataset's columns (e.g. for PKIOHD: age,
      gender, height, weight, blood pressure, cholesterol, glucose, smoking, alcohol, physical activity)
    - Inputs go through the same feature engineering and scaling as in training, using
      `preprocessor.pkl`, which `main.py` saves next to the model
    - Output: Prediction, Probability, Risk Level, SHAP Explanation

## Installation

Requires Python 3.11 or newer.

1. Clone the repository:
```bash
git clone <repository-url>
cd Cardiovascular-Disease-Predictor
```

2. Create a virtual environment:
```bash
python -m venv .venv
```

3. Install dependencies:
```bash
# Windows (PowerShell)
.venv\Scripts\python.exe -m pip install -r requirements.txt

# macOS / Linux
.venv/bin/python -m pip install -r requirements.txt
```

## Usage

The project has two parts:

- **Backend (training pipeline):** `main.py` trains a model and saves it to an output folder.
- **Frontend (dashboard):** the Streamlit app loads a saved model and makes predictions.
  There is no separate API server.

The commands below are for Windows PowerShell, run from the project folder. On macOS/Linux,
replace `.venv\Scripts\python.exe` with `.venv/bin/python`, and the line-ending backtick with `\`.

### Quick start

```powershell
# 1. Train a model (under a minute)
.venv\Scripts\python.exe main.py --output_dir results_pkiohd

# 2. Start the dashboard
.venv\Scripts\python.exe -m streamlit run app/streamlit_app.py
```

3. Open http://localhost:8501, set **Model Path** in the sidebar to
   `results_pkiohd/xgboost_model.pkl` and press Enter.
4. Fill in the patient details and click **Predict Heart Disease Risk**.

Press `Ctrl+C` in the terminal to stop the dashboard.

> **Windows tip:** run tools as `python.exe -m <tool>` (for example `-m streamlit`, `-m pip`,
> `-m jupyter`) rather than `streamlit.exe` or `pip.exe`. This works without activating the venv,
> and it still works on machines where Smart App Control / Application Control blocks the
> launcher `.exe` files that pip creates.

### 1. Run the training pipeline (backend)

**PKIOHD** (default dataset)

```powershell
# XGBoost only
.venv\Scripts\python.exe main.py --output_dir results_pkiohd

# GA-PSO + XGBoost
.venv\Scripts\python.exe main.py --use_optimization --output_dir results_pkiohd_gapso
```

`--use_diffusion` has no effect on PKIOHD, because its positive class is not the minority.

**Framingham**

```powershell
# XGBoost only
.venv\Scripts\python.exe main.py --data_path data/framingham.csv --target_column TenYearCHD `
    --output_dir results_framingham

# Full pipeline: Diffusion + GA-PSO + XGBoost (several hours with the default search size)
.venv\Scripts\python.exe main.py --data_path data/framingham.csv --target_column TenYearCHD `
    --use_diffusion --use_optimization --output_dir results_framingham_full

# Full pipeline with a smaller search
.venv\Scripts\python.exe main.py --data_path data/framingham.csv --target_column TenYearCHD `
    --use_diffusion --use_optimization --output_dir results_framingham_small `
    --ga_population 20 --ga_generations 10 --pso_particles 10 --pso_iterations 10
```

Without `--output_dir`, results are written to `results/` and replace files already there.

Each output folder contains:

| File | Contents |
|---|---|
| `xgboost_model.pkl`, `preprocessor.pkl` | Model and preprocessing; the dashboard needs both |
| `metrics.json` | Test metrics, CV AUC, selected features and parameters |
| `test_predictions.npz` | Test labels and predicted probabilities |
| `confusion_matrix.png`, `roc_curve.png`, `pr_curve.png` | Evaluation plots |
| `shap_summary.png`, `shap_importance.png` | SHAP plots |
| `ga_history.csv`, `pso_history.csv` | Search history (with `--use_optimization`) |
| `distribution_comparison.png`, `correlation_comparison.png` | Real vs synthetic data (when diffusion runs) |

Main options:

| Option | Default | Description |
|---|---|---|
| `--data_path` | `data/pkiohd.csv` | Input CSV (`;` or `,` delimiter is detected) |
| `--target_column` | `CARDIO_DISEASE` | Target column name |
| `--use_diffusion` | off | Balance the training set with TabDDPM synthetic samples (needs PyTorch) |
| `--use_optimization` | off | Tune hyperparameters with GA-PSO |
| `--output_dir` | `results` | Where the model, preprocessor and plots are saved |
| `--test_size` | `0.2` | Fraction of real data held out for testing |
| `--n_features` | `15` | Number of top features to keep |
| `--cv_folds` | `10` | CV folds for the final model |
| `--opt_cv_folds` | `10` | CV folds inside each GA/PSO fitness evaluation |
| `--ga_population` / `--ga_generations` | `100` / `50` | GA search budget |
| `--pso_particles` / `--pso_iterations` | `30` / `50` | PSO search budget |
| `--diffusion_epochs` | `50` | TabDDPM training epochs |
| `--external_validation` | none | Path to an external CSV with the same columns |

### 2. Run the Streamlit dashboard (frontend)

```powershell
.venv\Scripts\python.exe -m streamlit run app/streamlit_app.py
```

The dashboard opens at http://localhost:8501. If that port is in use, add `--server.port 8502`.

Set **Model Path** in the sidebar to the model you trained, for example
`results_pkiohd/xgboost_model.pkl` or `results_framingham/xgboost_model.pkl`. The input fields
change to match the dataset. If the box is left unchanged, the app loads `results/xgboost_model.pkl`.

Use a model folder that contains `preprocessor.pkl`. Older models without it still load, but the app
shows a warning and their predictions should not be relied on, because some inputs (such as
Framingham cholesterol and glucose) are not in the units the model was trained on. Retrain instead.

The probability is a model score and has not been calibrated. Training weights the classes equally,
so on Framingham it will usually be higher than the actual 10-year risk.

### Troubleshooting

| Problem | Fix |
|---|---|
| `streamlit` is not recognized, or an Application Control policy blocks `streamlit.exe` | Use `python.exe -m streamlit run app/streamlit_app.py` with the venv's Python |
| `No preprocessor.pkl found` warning | Retrain with `main.py` and select the new model in **Model Path** |
| `WinError 4551` when loading torch | Application Control is blocking PyTorch. Run without `--use_diffusion`, or run on a machine where PyTorch is allowed. The dashboard does not need PyTorch |
| Activation fails with "running scripts is disabled" | Activation is optional; use the `.venv\Scripts\python.exe` commands above |

### Other scripts

```powershell
# Leakage checks (needs PyTorch)
.venv\Scripts\python.exe tests/test_no_leakage.py

# Ablation study on Framingham: baseline, +diffusion, +GA-PSO, full model
# (needs PyTorch; many hours at the full search size. Options are passed on to main.py,
# e.g. add: --ga_population 20 --ga_generations 10 --pso_particles 10 --pso_iterations 10)
.venv\Scripts\python.exe run_ablation.py

# Convergence plots from results/ga_history.csv and results/pso_history.csv
.venv\Scripts\python.exe plot_ga_convergence.py
.venv\Scripts\python.exe plot_pso_convergence.py

# EDA notebook
.venv\Scripts\python.exe -m jupyter notebook notebooks/EDA.ipynb
```

## Key Features

- **Advanced Data Balancing**: Uses TabDDPM diffusion model for high-quality synthetic data generation
- **Hybrid Optimization**: Combines GA (global search) and PSO (local refinement) for optimal hyperparameters
- **Comprehensive Evaluation**: Multiple metrics and visualizations for thorough model assessment
- **External Validation**: Tests generalization on independent Framingham dataset
- **Explainability**: SHAP analysis for transparent predictions
- **Interactive Dashboard**: User-friendly Streamlit interface for real-time predictions

## Hyperparameters Optimized

- max_depth
- learning_rate
- n_estimators
- subsample
- colsample_bytree
- gamma
- min_child_weight
- reg_alpha
- reg_lambda

## Performance Metrics

The framework is evaluated on:
- Accuracy
- Precision
- Recall
- F1-score
- Specificity
- ROC-AUC

## Comparison with Traditional Methods

This framework is designed to outperform:
- SMOTE-XGBoost
- GAN-XGBoost
- Standard XGBoost

## Requirements

- Python 3.11+
- XGBoost, scikit-learn
- pandas, numpy, scipy
- matplotlib, seaborn
- SHAP
- Streamlit
- PyTorch (only needed for `--use_diffusion`)

The TabDDPM diffusion model, Genetic Algorithm and Particle Swarm Optimization are implemented
in `src/`, so no extra libraries are needed for them. See `requirements.txt` for version ranges.

## License

[Specify your license here]

## Citation

If you use this code in your research, please cite:
```
[Add citation information]
```

## Contact

[Add contact information]

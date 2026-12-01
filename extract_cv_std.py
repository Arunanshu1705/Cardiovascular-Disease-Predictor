"""
Extract CV Standard Deviation from saved ablation models.
This script loads each model and re-runs 10-fold cross-validation to get CV std values.
"""

import pandas as pd
import numpy as np
import joblib
import sys
import os
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# Import only necessary modules to avoid torch/shap import issues
from src.preprocessing.data_cleaning import DataCleaner
from src.preprocessing.outlier_removal import OutlierRemover
from src.preprocessing.normalization import Normalizer
from src.preprocessing.feature_engineering import FeatureEngineer


def load_and_prepare_data(data_path, target_column, model_feature_names):
    """
    Load and prepare data for a specific ablation configuration.
    Uses the model's feature names to select features.
    """
    print(f"Loading data from {data_path}...")
    
    # Load data
    df = pd.read_csv(data_path)
    print(f"Dataset shape: {df.shape}")
    
    # Data preprocessing
    print("Preprocessing data...")
    cleaner = DataCleaner()
    df = cleaner.fit_transform(df, target_column, remove_dup=True)
    
    # Skip outlier removal for Framingham dataset
    if 'framingham' in data_path.lower():
        print("Skipping outlier removal for Framingham dataset")
        df_clean = df
    else:
        outlier_remover = OutlierRemover(method='both')
        df_clean, df_outliers = outlier_remover.fit_transform(df, target_column=target_column)
    
    # Feature engineering
    print("Feature engineering...")
    feature_engineer = FeatureEngineer()
    df_engineered = feature_engineer.transform(df_clean,
                                              add_bmi=True,
                                              add_pulse_pressure=True,
                                              add_age_groups=True,
                                              add_bp_category=True,
                                              add_risk_score=True)
    
    # Normalization
    print("Normalizing data...")
    normalizer = Normalizer(method='standard')
    df_normalized = normalizer.fit_transform(df_engineered, target_column=target_column)
    
    # Select features based on model's feature names
    print(f"Selecting features matching model...")
    available_features = [f for f in model_feature_names if f in df_normalized.columns]
    
    if len(available_features) != len(model_feature_names):
        missing = set(model_feature_names) - set(available_features)
        print(f"Warning: Missing features: {missing}")
    
    X = df_normalized[available_features]
    y = df_normalized[target_column]
    
    print(f"Selected {len(available_features)} features")
    print(f"Class distribution: {y.value_counts().to_dict()}")
    
    return X, y


def evaluate_model_cv(model_path, data_path, target_column, cv_folds=10):
    """
    Load a model, prepare data, and evaluate it with cross-validation.
    """
    print(f"\nLoading model from {model_path}...")
    
    # Load model first to get feature names
    model_data = joblib.load(model_path)
    model = model_data['model']
    feature_names = model_data['feature_names']
    
    print(f"Model feature names: {feature_names}")
    
    # Load and prepare data using model's feature names
    X, y = load_and_prepare_data(data_path, target_column, feature_names)
    
    # Ensure features match
    if set(X.columns) != set(feature_names):
        print("Warning: Feature mismatch detected")
        print(f"Missing features: {set(feature_names) - set(X.columns)}")
        print(f"Extra features: {set(X.columns) - set(feature_names)}")
        
        # Reorder and select features
        X = X[feature_names]
    
    # Run cross-validation
    print(f"Running {cv_folds}-fold cross-validation...")
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)
    cv_scores = cross_val_score(model, X, y, cv=cv, scoring='roc_auc', n_jobs=-1)
    
    results = {
        'cv_mean': cv_scores.mean(),
        'cv_std': cv_scores.std(),
        'cv_scores': cv_scores.tolist()
    }
    
    print(f"CV AUC: {results['cv_mean']:.4f} (+/- {results['cv_std']:.4f})")
    print(f"CV Scores: {cv_scores}")
    
    return results


def main():
    """Extract CV std values for all ablation models."""
    
    # Configuration
    data_path = "data/framingham.csv"
    target_column = "TenYearCHD"
    
    print("="*60)
    print("EXTRACTING CV STANDARD DEVIATION VALUES")
    print("="*60)
    
    # Define ablation models
    ablation_models = [
        {
            'name': 'Baseline XGBoost',
            'path': 'results_ablation/1_baseline/xgboost_model.pkl',
            'use_diffusion': False
        },
        {
            'name': 'Diffusion + XGBoost',
            'path': 'results_ablation/2_diffusion/xgboost_model.pkl',
            'use_diffusion': True
        },
        {
            'name': 'GA-PSO + XGBoost',
            'path': 'results_ablation/3_optimization/xgboost_model.pkl',
            'use_diffusion': False
        }
    ]
    
    results_summary = []
    
    for model_config in ablation_models:
        print(f"\n{'='*60}")
        print(f"Processing: {model_config['name']}")
        print(f"{'='*60}")
        
        # Check if model file exists
        if not os.path.exists(model_config['path']):
            print(f"Warning: Model file not found at {model_config['path']}")
            print("Skipping this model...")
            continue
        
        try:
            # Evaluate model with CV (function handles data loading internally)
            cv_results = evaluate_model_cv(
                model_config['path'], 
                data_path, 
                target_column, 
                cv_folds=10
            )
            
            results_summary.append({
                'model': model_config['name'],
                'cv_mean_auc': cv_results['cv_mean'],
                'cv_std_auc': cv_results['cv_std'],
                'cv_scores': cv_results['cv_scores']
            })
            
        except Exception as e:
            print(f"Error processing {model_config['name']}: {e}")
            import traceback
            traceback.print_exc()
    
    # Print summary
    print(f"\n{'='*60}")
    print("CV STANDARD DEVIATION SUMMARY")
    print(f"{'='*60}")
    
    if results_summary:
        summary_df = pd.DataFrame(results_summary)
        print(summary_df[['model', 'cv_mean_auc', 'cv_std_auc']].to_string(index=False))
        
        # Save to CSV
        output_file = 'cv_std_results.csv'
        summary_df.to_csv(output_file, index=False)
        print(f"\nResults saved to {output_file}")
    else:
        print("No results to display.")


if __name__ == "__main__":
    main()

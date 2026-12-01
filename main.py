import pandas as pd
import numpy as np
import os
import argparse
import json
import joblib
from sklearn.model_selection import train_test_split
import matplotlib
import warnings
matplotlib.use('Agg')  # Use non-interactive backend to avoid tkinter errors

# Suppress joblib resource tracker warnings
warnings.filterwarnings('ignore', message='resource_tracker:')

# Import modules
from src.pipeline import prepare_split, make_folds
from src.optimization import GAPSOHybridOptimizer
from src.optimization.fitness import fold_aucs
from src.models import XGBoostModel
from src.evaluation import MetricsCalculator, Visualizer
from src.explainability import SHAPAnalyzer


def main():
    parser = argparse.ArgumentParser(description='Heart Disease Prediction Pipeline')
    parser.add_argument('--data_path', type=str, default='data/pkiohd.csv', help='Path to dataset')
    parser.add_argument('--target_column', type=str, default='CARDIO_DISEASE', help='Target column name')
    parser.add_argument('--use_diffusion', action='store_true', help='Use diffusion for synthetic data')
    parser.add_argument('--use_optimization', action='store_true', help='Use GA-PSO optimization')
    parser.add_argument('--external_validation', type=str, default=None, help='Path to external validation dataset')
    parser.add_argument('--output_dir', type=str, default='results', help='Output directory')
    parser.add_argument('--delimiter', type=str, default=';', help='CSV delimiter')
    parser.add_argument('--test_size', type=float, default=0.2, help='Fraction of real data held out for testing')
    parser.add_argument('--cv_folds', type=int, default=10, help='CV folds for final model evaluation')
    parser.add_argument('--opt_cv_folds', type=int, default=10, help='CV folds inside GA/PSO fitness evaluation')
    parser.add_argument('--ga_population', type=int, default=100, help='GA population size')
    parser.add_argument('--ga_generations', type=int, default=50, help='GA generations')
    parser.add_argument('--pso_particles', type=int, default=30, help='PSO particles')
    parser.add_argument('--pso_iterations', type=int, default=50, help='PSO iterations')
    parser.add_argument('--diffusion_epochs', type=int, default=50, help='TabDDPM training epochs')
    parser.add_argument('--n_features', type=int, default=15, help='Number of top features to keep')
    
    args = parser.parse_args()
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    print("="*60)
    print("Heart Disease Prediction Pipeline")
    print("="*60)
    
    # Load data
    print("\n[1/8] Loading data...")
    
    # Try to detect delimiter if not specified or if default causes issues
    try:
        df = pd.read_csv(args.data_path, delimiter=args.delimiter)
        # Check if we got a single column (delimiter issue)
        if df.shape[1] == 1 and ',' in str(df.columns[0]):
            print("Detected potential delimiter issue, trying comma delimiter...")
            df = pd.read_csv(args.data_path, delimiter=',')
    except Exception as e:
        print(f"Error with delimiter '{args.delimiter}': {e}")
        print("Trying comma delimiter...")
        df = pd.read_csv(args.data_path, delimiter=',')
    
    print(f"Dataset shape: {df.shape}")
    print(f"Columns: {df.columns.tolist()}")
    
    # Validate target column
    if args.target_column not in df.columns:
        print(f"Error: Target column '{args.target_column}' not found in dataset.")
        print(f"Available columns: {df.columns.tolist()}")
        raise SystemExit(1)
    
    # Deduplication
    print("\n[2/8] Deduplication and train/test split...")
    target = args.target_column
    n_before = len(df)
    df = df.dropna(subset=[target]).drop_duplicates().reset_index(drop=True)
    print(f"Removed {n_before - len(df)} duplicate / unlabelled rows")

    class_counts = df[target].value_counts()
    print(f"Class distribution: {class_counts.to_dict()}")
    if len(class_counts) != 2:
        raise SystemExit("ERROR: the target must contain exactly two classes.")

    # Split BEFORE anything is fitted. The test rows are only used again in the
    # final evaluation.
    df_train, df_test = train_test_split(df, test_size=args.test_size, random_state=42,
                                         stratify=df[target])
    print(f"Train/test split (real data): {len(df_train)} / {len(df_test)}")

    # Imputation, feature engineering, scaling, correlation-based feature selection
    # and TabDDPM: fitted on training rows only (see src/pipeline.py)
    prep = dict(target=target, n_features=args.n_features,
                remove_outliers='framingham' not in args.data_path.lower(),
                use_diffusion=args.use_diffusion, diffusion_epochs=args.diffusion_epochs)

    print("\n[3/8] Preprocessing, feature selection and augmentation (fitted on training rows)...")
    final = prepare_split(df_train, df_test, seed=42, verbose=True, **prep)
    X, y, X_test, y_test = final['X_train'], final['y_train'], final['X_eval'], final['y_eval']
    selected_features = final['selected_features']
    synthetic = final['synthetic']
    if args.use_diffusion and synthetic is None:
        print("TabDDPM skipped: the positive class is not a minority (or has <10 rows).")
    elif args.use_diffusion:
        print(f"TabDDPM added {len(synthetic)} synthetic positives -> {len(X)} training rows")
        from src.diffusion import TabDDPMGenerator
        real_pos = final['train_real'][final['train_real'][target] == 1].drop(columns=[target])
        syn = synthetic.drop(columns=[target])
        TabDDPMGenerator.compare_distributions(
            real_pos, syn, save_path=os.path.join(args.output_dir, 'distribution_comparison.png'))
        TabDDPMGenerator.compare_correlations(
            real_pos, syn, save_path=os.path.join(args.output_dir, 'correlation_comparison.png'))

    # GA-PSO. Every fitted step, including TabDDPM, is refitted inside each fold;
    # validation folds contain real rows only.
    best_params = None
    if args.use_optimization:
        print(f"\n[4/8] GA-PSO optimization ({args.opt_cv_folds} folds, prepared independently)...")
        folds = make_folds(df_train, n_splits=args.opt_cv_folds, seed=42, **prep)
        optimizer = GAPSOHybridOptimizer(ga_generations=args.ga_generations,
                                         ga_population_size=args.ga_population,
                                         pso_n_particles=args.pso_particles,
                                         pso_iterations=args.pso_iterations)
        best_params = optimizer.optimize(None, None, verbose=True, folds=folds)
        history = optimizer.get_optimization_history()
        history['ga_history'].to_csv(os.path.join(args.output_dir, 'ga_history.csv'), index=False)
        history['pso_history'].to_csv(os.path.join(args.output_dir, 'pso_history.csv'), index=False)

    # Final model on the full (augmented) training set
    print("\n[5/8] Training XGBoost model...")
    model = XGBoostModel()
    results = model.train(X, y, params=best_params, cv=0, X_test=X_test, y_test=y_test)

    # CV estimate on training rows, with different folds from the GA-PSO search
    print("\n[6/8] Leak-free cross-validation...")
    cv_params = {k: v for k, v in results['params'].items()
                 if k not in ('random_state', 'eval_metric', 'n_jobs', 'scale_pos_weight')}
    cv_scores = np.array(fold_aucs(cv_params, make_folds(df_train, n_splits=args.cv_folds,
                                                         seed=1042, **prep)))
    print(f"CV AUC: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")

    # Save model and the preprocessing needed to score new raw inputs (used by the app)
    model.save_model(os.path.join(args.output_dir, 'xgboost_model.pkl'))
    df_clean = final['train_clean']
    joblib.dump({
        'cleaner': final['cleaner'],
        'feature_engineer': final['feature_engineer'],
        'normalizer': final['normalizer'],
        'selected_features': selected_features,
        'target_column': args.target_column,
        'raw_columns': [c for c in df.columns if c != args.target_column],
        'raw_feature_ranges': {c: (float(df_clean[c].min()), float(df_clean[c].max()), float(df_clean[c].median()))
                               for c in df_clean.columns if c != args.target_column
                               and pd.api.types.is_numeric_dtype(df_clean[c])},
    }, os.path.join(args.output_dir, 'preprocessor.pkl'))
    print(f"Preprocessor saved to {os.path.join(args.output_dir, 'preprocessor.pkl')}")

    # Evaluation on the held-out real test set
    print("\n[7/8] Model evaluation (held-out real test set)...")
    metrics_calc = MetricsCalculator()

    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]
    
    metrics = metrics_calc.calculate_all_metrics(y_test, y_pred, y_proba)
    print(metrics_calc.generate_metrics_report(metrics, "XGBoost"))
    
    with open(os.path.join(args.output_dir, 'metrics.json'), 'w') as f:
        json.dump({'test': {k: float(v) for k, v in metrics.items()},
                   'cv_auc_mean': float(cv_scores.mean()), 'cv_auc_std': float(cv_scores.std()),
                   'train_auc': float(results['train_auc']), 'n_train_real': len(df_train),
                   'n_train_rows_used': len(X), 'n_test': len(X_test),
                   'selected_features': selected_features, 'params': results['params'],
                   'args': vars(args)}, f, indent=2, default=str)
    np.savez(os.path.join(args.output_dir, 'test_predictions.npz'),
             y_true=y_test.to_numpy(), y_proba=y_proba)

    # Visualizations
    visualizer = Visualizer()
    visualizer.plot_confusion_matrix(y_test, y_pred, save_path=os.path.join(args.output_dir, 'confusion_matrix.png'))
    visualizer.plot_roc_curve(y_test, y_proba, save_path=os.path.join(args.output_dir, 'roc_curve.png'))
    visualizer.plot_precision_recall_curve(y_test, y_proba, save_path=os.path.join(args.output_dir, 'pr_curve.png'))
    
    # SHAP analysis
    print("\n[8/8] SHAP explainability analysis...")
    shap_analyzer = SHAPAnalyzer(model.model)
    shap_analyzer.fit(X_test)
    shap_analyzer.plot_summary(X_test, save_path=os.path.join(args.output_dir, 'shap_summary.png'))
    shap_analyzer.plot_feature_importance(X_test, save_path=os.path.join(args.output_dir, 'shap_importance.png'))
    
    # External validation
    external_failed = False
    if args.external_validation:
        print(f"\n[External] External validation on {args.external_validation}...")
        try:
            df_external = pd.read_csv(args.external_validation, sep=None, engine='python')
            
            # Preprocess external data with the training-set transforms
            df_external = final['cleaner'].transform(df_external, target)
            df_external = final['feature_engineer'].transform(df_external)
            df_external = final['normalizer'].transform(df_external, target)

            # Ensure same features
            if args.target_column in df_external.columns:
                X_external = df_external[selected_features]
                y_external = df_external[args.target_column]
                
                external_results = model.evaluate_on_external_data(X_external, y_external)
                print(f"External AUC: {external_results['auc']:.4f}")
            else:
                raise ValueError(f"target column '{target}' not found in external dataset")
        except Exception as e:
            external_failed = True
            print(f"ERROR: external validation failed: {e}")
    
    print("\n" + "="*60)
    print("Pipeline completed, but EXTERNAL VALIDATION FAILED (see above)." if external_failed
          else "Pipeline completed successfully!")
    print(f"Results saved to: {args.output_dir}")
    print("="*60)
    if external_failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

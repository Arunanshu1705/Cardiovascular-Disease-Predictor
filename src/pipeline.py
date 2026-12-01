"""
Leak-free data preparation.

`prepare_split` performs EVERY fitted step (imputation, outlier bounds, scaling,
feature selection, TabDDPM) on the training rows it is given and only applies the
result to the evaluation rows. It is used for each CV fold and for the final
train/test split, so no fold can see its own validation rows and the evaluation
rows are always real patients.
"""
import contextlib
import io
from typing import List, Optional

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from src.preprocessing import DataCleaner, OutlierRemover, Normalizer, FeatureEngineer
from src.feature_selection.correlation_analysis import CorrelationAnalyzer


def snap_discrete_columns(synthetic: pd.DataFrame, reference: pd.DataFrame,
                          max_unique: int = 10) -> pd.DataFrame:
    """
    The diffusion model outputs continuous values for every column. For binary /
    ordinal columns (few distinct values in the real data) snap each synthetic value
    to the nearest value observed in the real data, so e.g. SMOKE stays 0/1.
    """
    synthetic = synthetic.copy()
    for col in reference.columns:
        values = np.sort(reference[col].dropna().unique())
        if 0 < len(values) <= max_unique and col in synthetic.columns:
            idx = np.abs(synthetic[col].to_numpy()[:, None] - values[None, :]).argmin(axis=1)
            synthetic[col] = values[idx]
    return synthetic


def augment_minority(train: pd.DataFrame, target: str, epochs: int,
                     seed: int) -> Optional[pd.DataFrame]:
    """
    Fit TabDDPM on the positive training rows and return the synthetic positives
    needed for a 1:1 balance, or None when no augmentation is needed/possible.
    """
    minority = train[train[target] == 1]
    needed = int((train[target] == 0).sum() - len(minority))
    if needed <= 0 or len(minority) < 10:
        return None
    # Imported here so torch is only required when samples are really generated
    from src.diffusion import TabDDPMTrainer, TabDDPMGenerator
    features = [c for c in train.columns if c != target]
    trainer = TabDDPMTrainer(epochs=epochs, random_state=seed).fit(minority, target)
    synthetic = TabDDPMGenerator(trainer).sample(needed, features)
    synthetic = snap_discrete_columns(synthetic, minority[features])
    synthetic[target] = 1
    return synthetic


def prepare_split(train_raw: pd.DataFrame, eval_raw: pd.DataFrame, target: str,
                  n_features: int = 15, remove_outliers: bool = False,
                  use_diffusion: bool = False, diffusion_epochs: int = 50,
                  seed: int = 42, verbose: bool = False) -> dict:
    """Fit all preprocessing on train_raw and apply it to eval_raw."""
    quiet = contextlib.nullcontext() if verbose else contextlib.redirect_stdout(io.StringIO())
    with quiet:
        cleaner = DataCleaner().fit(train_raw, target)
        train_clean = cleaner.transform(train_raw, target)
        eval_clean = cleaner.transform(eval_raw, target)

        # Outliers are dropped from training rows only; evaluation rows stay untouched
        if remove_outliers:
            train_clean, removed = OutlierRemover(method='both').fit_transform(
                train_clean, target_column=target)
            print(f"Removed {len(removed)} outlier rows from the training data")

        # Feature engineering is row-wise (nothing is fitted). It runs before scaling
        # because the BP/age thresholds are defined in raw units.
        engineer = FeatureEngineer()
        train_eng = engineer.transform(train_clean)
        eval_eng = engineer.transform(eval_clean)

        normalizer = Normalizer(method='standard').fit(train_eng, target_column=target)
        train = normalizer.transform(train_eng, target)
        evaluation = normalizer.transform(eval_eng, target)

        selected = CorrelationAnalyzer(method='pearson').select_features_by_correlation(
            train, target, n_features)

        synthetic = augment_minority(train, target, diffusion_epochs, seed) if use_diffusion else None
        fit_data = train if synthetic is None else pd.concat([train, synthetic], ignore_index=True)

    return {
        'X_train': fit_data[selected], 'y_train': fit_data[target],
        'X_eval': evaluation[selected], 'y_eval': evaluation[target],
        'train_real': train, 'synthetic': synthetic, 'train_clean': train_clean,
        'cleaner': cleaner, 'feature_engineer': engineer, 'normalizer': normalizer,
        'selected_features': selected,
    }


def make_folds(train_raw: pd.DataFrame, target: str, n_splits: int, seed: int, **kwargs) -> List[dict]:
    """Prepare CV folds from raw training rows; everything is refitted inside each fold."""
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return [prepare_split(train_raw.iloc[tr], train_raw.iloc[va], target, seed=seed + i, **kwargs)
            for i, (tr, va) in enumerate(skf.split(train_raw, train_raw[target]))]

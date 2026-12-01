"""Leakage checks for src/pipeline.py. Run from the project root: python tests/test_no_leakage.py"""
import os
import sys

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src.pipeline import make_folds, prepare_split  # noqa: E402

TARGET = 'TenYearCHD'


def load_split():
    df = pd.read_csv(os.path.join(ROOT, 'data', 'framingham.csv')).drop_duplicates().reset_index(drop=True)
    return train_test_split(df, test_size=0.2, random_state=42, stratify=df[TARGET])


def corrupt(df):
    """Change every feature value and flip every label."""
    bad = df.copy()
    for col in bad.columns.drop(TARGET):
        bad[col] = bad[col].fillna(0) * 50 + 1000
    bad[TARGET] = 1 - bad[TARGET]
    return bad


def assert_same_training(a, b):
    assert a['selected_features'] == b['selected_features']
    pd.testing.assert_frame_equal(a['X_train'], b['X_train'])
    pd.testing.assert_series_equal(a['y_train'], b['y_train'])
    assert a['cleaner'].numerical_imputer == b['cleaner'].numerical_imputer
    np.testing.assert_array_equal(a['normalizer'].scaler.mean_, b['normalizer'].scaler.mean_)


def test_evaluation_rows_do_not_affect_training(use_diffusion):
    train, test = load_split()
    kw = dict(target=TARGET, use_diffusion=use_diffusion, diffusion_epochs=3)
    # identical => no leak, and (with diffusion) the seeded generator is reproducible
    assert_same_training(prepare_split(train, test, **kw), prepare_split(train, corrupt(test), **kw))


def test_validation_rows_do_not_affect_fold_training(use_diffusion):
    train, _ = load_split()
    kw = dict(target=TARGET, n_splits=3, seed=42, use_diffusion=use_diffusion, diffusion_epochs=3)
    folds = make_folds(train, **kw)
    for fold in folds:
        val_idx = fold['X_eval'].index
        assert not set(val_idx) & set(fold['train_real'].index)
        assert len(fold['y_eval']) < len(train) / 2
        pd.testing.assert_series_equal(fold['y_eval'], train.loc[val_idx, TARGET])  # real rows only
        synthetic = 0 if fold['synthetic'] is None else len(fold['synthetic'])
        assert len(fold['X_train']) == len(train) - len(val_idx) + synthetic
        assert (synthetic > 0) == use_diffusion
    assert sorted(i for f in folds for i in f['X_eval'].index) == sorted(train.index)


def test_imputer_uses_training_median():
    train, test = load_split()
    fitted = prepare_split(train, test, TARGET)['cleaner'].numerical_imputer
    assert fitted['glucose'] == train['glucose'].median()


if __name__ == '__main__':
    test_imputer_uses_training_median()
    for diffusion in (False, True):
        test_evaluation_rows_do_not_affect_training(diffusion)
        test_validation_rows_do_not_affect_fold_training(diffusion)
        print(f'leakage checks passed (diffusion={diffusion})')

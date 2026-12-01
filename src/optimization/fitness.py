"""Shared fitness function for GA and PSO: mean validation AUC over prepared folds."""
import os
from typing import Dict, List

import numpy as np
from joblib import Parallel, delayed
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from xgboost import XGBClassifier

INT_PARAMS = ('max_depth', 'n_estimators', 'min_child_weight')


def plain_folds(X, y, cv: int, random_state: int) -> List[dict]:
    """Folds over already-prepared data (used when no leak-free folds are supplied)."""
    skf = StratifiedKFold(n_splits=cv, shuffle=True, random_state=random_state)
    return [{'X_train': X.iloc[a], 'y_train': y.iloc[a], 'X_eval': X.iloc[b], 'y_eval': y.iloc[b]}
            for a, b in skf.split(X, y)]


def fold_aucs(params: Dict, folds: List[dict], random_state: int = 42) -> List[float]:
    """Validation AUC of one parameter set on each fold."""
    params = {k: int(v) if k in INT_PARAMS else float(v) for k, v in params.items()}
    scores = []
    for fold in folds:
        y = fold['y_train']
        model = XGBClassifier(**params, random_state=random_state, eval_metric='logloss', n_jobs=1,
                              scale_pos_weight=float((y == 0).sum() / max((y == 1).sum(), 1)))
        model.fit(fold['X_train'], y)
        scores.append(roc_auc_score(fold['y_eval'], model.predict_proba(fold['X_eval'])[:, 1]))
    return scores


def _mean_auc(params: Dict, folds: List[dict], random_state: int) -> float:
    return float(np.mean(fold_aucs(params, folds, random_state)))


def evaluate_population(candidates: List[Dict], folds: List[dict], random_state: int = 42) -> List[float]:
    """Mean AUC of every candidate, evaluated in parallel worker processes."""
    # Send workers only what scoring needs
    data = [{k: f[k] for k in ('X_train', 'y_train', 'X_eval', 'y_eval')} for f in folds]
    return Parallel(n_jobs=os.cpu_count(), prefer='processes')(
        delayed(_mean_auc)(c, data, random_state) for c in candidates)

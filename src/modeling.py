import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, PowerTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import KFold, cross_val_score
from sklearn.metrics import make_scorer, mean_absolute_error
from sklearn.inspection import permutation_importance

def build_pipeline(n_estimators=600, random_state=42):
    preprocess = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("power", PowerTransformer(method="yeo-johnson", standardize=False)),
        ("scale", StandardScaler()),
    ])
    selector = ColumnTransformer([("num", preprocess, slice(0, None))])
    model = RandomForestRegressor(
        n_estimators=n_estimators, n_jobs=-1, random_state=random_state
    )
    return Pipeline([("prep", selector), ("model", model)])

def cv_mae(pipe, X, y, random_state=42, n_splits=5):
    cv = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    scorer = make_scorer(mean_absolute_error, greater_is_better=False)
    scores = cross_val_score(pipe, X, y, scoring=scorer, cv=cv, n_jobs=-1)
    mae = -scores
    return mae.mean(), mae.std(), mae

def fit_full(pipe, X, y):
    return pipe.fit(X, y)

def predict(pipe, X_test):
    return pipe.predict(X_test)

def feature_importance(pipe, X, y, random_state=42, n_repeats=5):
    """Permutation importance for interpretability."""
    result = permutation_importance(
        pipe, X, y,
        scoring="neg_mean_absolute_error",
        n_repeats=n_repeats,
        random_state=random_state,
        n_jobs=-1
    )
    return pd.Series(result.importances_mean, index=X.columns).sort_values(ascending=False)

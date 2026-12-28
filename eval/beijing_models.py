"""Direct hourly forecasts. All model families use the same rows and covariates."""

from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def estimators():
    # Fit imputation on training data only. Use L1 boosting for heavy tails.
    return {
        "ridge": make_pipeline(
            SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=100)
        ),
        "extra_trees": make_pipeline(
            SimpleImputer(strategy="median"),
            ExtraTreesRegressor(
                n_estimators=20,
                max_depth=14,
                min_samples_leaf=15,
                max_features=0.8,
                n_jobs=2,
                random_state=42,
            ),
        ),
        "hist_gb": HistGradientBoostingRegressor(
            loss="absolute_error",
            max_iter=65,
            learning_rate=0.10,
            max_leaf_nodes=23,
            min_samples_leaf=45,
            early_stopping=False,
            random_state=42,
        ),
    }

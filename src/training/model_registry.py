from typing import Dict

from catboost import CatBoostRegressor
from sklearn.ensemble import (
    AdaBoostRegressor,
    GradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor


def get_candidate_models() -> Dict[str, object]:
    return {
        "Random Forest": RandomForestRegressor(),
        "Decision Tree": DecisionTreeRegressor(),
        "Gradient Boosting": GradientBoostingRegressor(),
        "Linear Regression": LinearRegression(),
        "XGBRegressor": XGBRegressor(),
        "CatBoosting Regressor": CatBoostRegressor(verbose=False),
        "AdaBoost Regressor": AdaBoostRegressor(),
    }


def get_param_grids() -> Dict[str, Dict]:
    return {
        "Decision Tree": {
            'criterion': ['squared_error', 'friedman_mse', 'absolute_error', 'poisson'],
        },
        "Random Forest": {
            'n_estimators': [8, 16, 32, 64, 128, 256]
        },
        "Gradient Boosting": {
            'learning_rate': [.1, .01, .05, .001],
            'subsample': [0.6, 0.7, 0.75, 0.8, 0.85, 0.9],
            'n_estimators': [8, 16, 32, 64, 128, 256]
        },
        "Linear Regression": {},
        "XGBRegressor": {
            'learning_rate': [.1, .01, .05, .001],
            'n_estimators': [8, 16, 32, 64, 128, 256]
        },
        "CatBoosting Regressor": {
            'depth': [6, 8, 10],
            'learning_rate': [0.01, 0.05, 0.1],
            'iterations': [30, 50, 100]
        },
        "AdaBoost Regressor": {
            'learning_rate': [.1, .01, 0.5, .001],
            'n_estimators': [8, 16, 32, 64, 128, 256]
        }
    }

from dataclasses import dataclass
from typing import Dict

from src.utils import evaluate_models
from src.training.model_registry import get_candidate_models, get_param_grids


@dataclass
class ModelEvaluationResult:
    best_model: object
    best_model_name: str
    best_score: float
    model_report: Dict[str, float]

    def is_acceptable(self, threshold: float = 0.6) -> bool:
        return self.best_score >= threshold


def evaluate_candidate_models(
    X_train, y_train, X_test, y_test
) -> ModelEvaluationResult:
    models = get_candidate_models()
    param_grids = get_param_grids()

    model_report = evaluate_models(
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        y_test=y_test,
        models=models,
        param=param_grids
    )

    best_score = max(sorted(model_report.values()))
    best_model_name = list(model_report.keys())[
        list(model_report.values()).index(best_score)
    ]
    best_model = models[best_model_name]

    return ModelEvaluationResult(
        best_model=best_model,
        best_model_name=best_model_name,
        best_score=best_score,
        model_report=model_report
    )

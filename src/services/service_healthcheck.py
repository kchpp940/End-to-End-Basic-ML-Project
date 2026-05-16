from dataclasses import dataclass, field
from typing import List, Tuple

from src.artifact_check import artifact_check


@dataclass
class HealthCheckResult:
    passed: bool
    checks: List[Tuple[str, bool, str]] = field(default_factory=list)

    def add(self, name: str, ok: bool, detail: str = "") -> None:
        self.checks.append((name, ok, detail))
        if not ok:
            self.passed = False


def run_healthcheck() -> HealthCheckResult:
    result = HealthCheckResult(passed=True)

    result.add("artifacts", artifact_check(), "artifact_check()")

    try:
        import pandas
        import numpy
        import sklearn
        import catboost
        import xgboost
        result.add("dependencies", True, "all imports ok")
    except ImportError as e:
        result.add("dependencies", False, str(e))

    try:
        from app import app as flask_app
        result.add("flask_app", True, "app imported successfully")
    except Exception as e:
        result.add("flask_app", False, str(e))

    try:
        from src.Pipelines.predict_pipeline import PredictPipeline
        PredictPipeline()
        result.add("predict_pipeline", True, "PredictPipeline initialized")
    except Exception as e:
        result.add("predict_pipeline", False, str(e))

    return result

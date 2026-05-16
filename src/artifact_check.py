import os
import sys

from src.exceptions import CustomException
from src.utils import load_object


REQUIRED_ARTIFACTS = [
    os.path.join("artifacts", "model.pkl"),
    os.path.join("artifacts", "preprocessor.pkl"),
]


def artifact_check() -> bool:
    try:
        all_valid = True
        for path in REQUIRED_ARTIFACTS:
            if not os.path.exists(path):
                all_valid = False
                continue
            load_object(path)
        return all_valid
    except Exception as e:
        raise CustomException(e, sys)

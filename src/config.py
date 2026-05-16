import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _get_bool(key: str, default: bool) -> bool:
    value = os.getenv(key)
    if value is None:
        return default
    return value.lower() in ("true", "1", "yes", "on")


def _get_int(key: str, default: int) -> int:
    value = os.getenv(key)
    if value is None:
        return default
    try:
        return int(value)
    except (ValueError, TypeError):
        return default


class Settings:
    DATA_DIR: Path = Path(os.getenv("DATA_DIR", PROJECT_ROOT / "data"))
    ARTIFACTS_DIR: Path = Path(os.getenv("ARTIFACTS_DIR", PROJECT_ROOT / "artifacts"))

    RAW_DATA_FILE: str = os.getenv("RAW_DATA_FILE", "stud.csv")
    TRAIN_DATA_FILE: str = os.getenv("TRAIN_DATA_FILE", "train.csv")
    TEST_DATA_FILE: str = os.getenv("TEST_DATA_FILE", "test.csv")
    DATA_FILE: str = os.getenv("DATA_FILE", "data.csv")
    PREPROCESSOR_FILE: str = os.getenv("PREPROCESSOR_FILE", "preprocessor.pkl")
    MODEL_FILE: str = os.getenv("MODEL_FILE", "model.pkl")

    FLASK_HOST: str = os.getenv("FLASK_HOST", "0.0.0.0")
    FLASK_PORT: int = _get_int("FLASK_PORT", 5000)
    FLASK_DEBUG: bool = _get_bool("FLASK_DEBUG", False)

    TEST_SIZE: float = float(os.getenv("TEST_SIZE", "0.2"))
    RANDOM_STATE: int = _get_int("RANDOM_STATE", 42)

    @property
    def raw_data_path(self) -> Path:
        return self.DATA_DIR / self.RAW_DATA_FILE

    @property
    def train_data_path(self) -> Path:
        return self.ARTIFACTS_DIR / self.TRAIN_DATA_FILE

    @property
    def test_data_path(self) -> Path:
        return self.ARTIFACTS_DIR / self.TEST_DATA_FILE

    @property
    def data_path(self) -> Path:
        return self.ARTIFACTS_DIR / self.DATA_FILE

    @property
    def preprocessor_path(self) -> Path:
        return self.ARTIFACTS_DIR / self.PREPROCESSOR_FILE

    @property
    def model_path(self) -> Path:
        return self.ARTIFACTS_DIR / self.MODEL_FILE

    def ensure_dirs(self) -> None:
        self.DATA_DIR.mkdir(parents=True, exist_ok=True)
        self.ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)


settings = Settings()

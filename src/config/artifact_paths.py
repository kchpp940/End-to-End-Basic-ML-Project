import os


ARTIFACTS_DIR = "artifacts"
DATA_DIR = "data"

RAW_DATA_SOURCE = os.path.join(DATA_DIR, "stud.csv")
RAW_DATA_COPY = os.path.join(ARTIFACTS_DIR, "data.csv")
TRAIN_DATA = os.path.join(ARTIFACTS_DIR, "train.csv")
TEST_DATA = os.path.join(ARTIFACTS_DIR, "test.csv")
PREPROCESSOR = os.path.join(ARTIFACTS_DIR, "preprocessor.pkl")
MODEL = os.path.join(ARTIFACTS_DIR, "model.pkl")
TRAINING_METADATA = os.path.join(ARTIFACTS_DIR, "training_metadata.json")


def ensure_artifacts_dir():
    os.makedirs(ARTIFACTS_DIR, exist_ok=True)


def ensure_parent(path: str):
    parent_dir = os.path.dirname(path)
    if parent_dir:
        os.makedirs(parent_dir, exist_ok=True)


def get_artifact_path(filename: str) -> str:
    ensure_artifacts_dir()
    return os.path.join(ARTIFACTS_DIR, filename)

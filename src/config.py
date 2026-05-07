from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "Dataset" / "diabetes_012_health_indicators_BRFSS2015.csv"
ARTIFACT_DIR = ROOT / "artifacts"
MODEL_DIR = ARTIFACT_DIR / "models"
REPORT_DIR = ARTIFACT_DIR / "reports"
RUNTIME_DIR = ROOT / "data_runtime"

TARGET_COLUMN = "Diabetes_012"
RANDOM_STATE = 42
TEST_SIZE = 0.2
VALIDATION_SIZE = 0.1
CV_SPLITS = 2

from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "Dataset" / "diabetes_012_health_indicators_BRFSS2015.csv"
ARTIFACT_DIR = ROOT / "artifacts"
MODEL_DIR = ARTIFACT_DIR / "models"
REPORT_DIR = ARTIFACT_DIR / "reports"
RUNTIME_DIR = ROOT / "data_runtime"
FEEDBACK_EXPORT_DIR = RUNTIME_DIR / "retraining_feedback"

TARGET_COLUMN = "Diabetes_012"
DROPPED_FEATURES = ("Fruits", "NoDocbcCost", "Sex", "AnyHealthcare")
RANDOM_STATE = 42
TEST_SIZE = 0.2
VALIDATION_SIZE = 0.1
CV_SPLITS = 5
GRID_N_JOBS = -1
TRAINING_SAMPLE_CAP = 120000
# If True, clip train numeric columns to train IQR bounds (val/test unchanged).
USE_IQR_CAP_OUTLIERS = False

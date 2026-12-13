from pathlib import Path

# Files Path
ROOT = Path(__file__).resolve().parents[1]
RAW_DATA = ROOT / "data" / "raw" / "cardio_train.csv"

SPLITS_DIR = ROOT / "data" / "splits"
TRAIN_FILE = SPLITS_DIR / "Train.csv"
VAL_FILE = SPLITS_DIR / "Val.csv"
TEST_FILE = SPLITS_DIR / "Test.csv"

PROCESSED_DIR = ROOT / "data" / "processed"
PROC_TRAIN_FILE = PROCESSED_DIR / "train.csv"
PROC_VAL_FILE = PROCESSED_DIR / "val.csv"
PROC_TEST_FILE = PROCESSED_DIR / "test.csv"

MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"
APP_DIR = ROOT / "app"
# Seed for reproducibility 
SEED = 42

# Data Split sizes
TRAIN_SIZE = 0.80
VAL_SIZE = 0.10
TEST_SIZE = 0.10

# Model training configurations
LR = 1e-4
BETA_1=0.9
BETA_2=0.999
EPOCHS = 100
BATCH_SIZE = 32 

# Target column
TARGET = 'cardio'
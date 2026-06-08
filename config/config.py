import os

DATA_DIR = "data"
MODEL_DIR = "models"

RAW_DATA_PATH = os.path.join(DATA_DIR, "raw_assets.csv")
PROCESSED_DATA_PATH = os.path.join(DATA_DIR, "processed_data.csv")
RF_MODEL_PATH = os.path.join(MODEL_DIR, "random_forest.pkl")
SCALER_PATH = os.path.join(MODEL_DIR, "scaler.pkl")


NUM_DEVICES = 1000
RANDOM_STATE = 42

os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)
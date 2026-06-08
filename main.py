import os
import sys
from src.data_generation import save_raw_data
from src.preprocessing import load_and_preprocess_data
from src.supervised_model import train_supervised_model
from src.unsupervised_model import detect_hardware_drift

def run_complete_pipeline():
    """
    Orchestrates the entire SmartStore-AI ML Pipeline end-to-end.
    """
    print("==================================================")
    print(" SMARTSTORE-AI: STARTING INTEGRATED ML PIPELINE")
    print("==================================================\n")

    save_raw_data()
    print("\n--------------------------------------------------\n")

    load_and_preprocess_data()
    print("\n--------------------------------------------------\n")
    
    train_supervised_model()
    print("\n--------------------------------------------------\n")
    
    df_final = detect_hardware_drift()
    
    print("\n==================================================")
    print("PIPELINE EXECUTION SUCCESSFUL! ALL MODELS SYNCED.")
    print("==================================================")
    
    df_final.to_csv("data/dashboard_input.csv", index=False)
    print(" Saved dynamic database file for Streamlit Dashboard at: data/dashboard_input.csv")

if __name__ == "__main__":
    run_complete_pipeline()
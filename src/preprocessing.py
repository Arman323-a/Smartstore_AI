import pandas as pd
import numpy as np
import pickle
import sys
import os
from sklearn.preprocessing import StandardScaler

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import config

def load_and_preprocess_data(raw_data_path=config.RAW_DATA_PATH):
    """
    Loads raw asset data and performs feature scaling using StandardScaler.
    Saves the scaler object using pickle for production inference.
    """
    if not os.path.exists(raw_data_path):
        raise FileNotFoundError(f" Raw data nahi mila at {raw_data_path}. Pehle Step 1 run karo!")
        
    # 1. Load Data
    df = pd.read_csv(raw_data_path)
    print(f" Data successfully loaded. Shape: {df.shape}")
    
   
    feature_cols = [
        'Device_Age_Months', 
        'Average_Operating_Temperature', 
        'Error_Log_Count', 
        'Uptime_Hours_Since_Last_Reboot', 
        'Workload_Pct'
    ]
    
    X = df[feature_cols]
    

    print(" Scaling features using StandardScaler...")
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    df_scaled = pd.DataFrame(X_scaled, columns=feature_cols)
    
   
    df_processed = df_scaled.copy()
    df_processed['Device_ID'] = df['Device_ID'].values
    df_processed['Failure_Label'] = df['Failure_Label'].values
    
    
    print(f" Saving scaler object to: {config.SCALER_PATH}")
    with open(config.SCALER_PATH, 'wb') as scaler_file:
        pickle.dump(scaler, scaler_file)
        
   
    df_processed.to_csv(config.PROCESSED_DATA_PATH, index=False)
    print(f" Processed data successfully saved to: {config.PROCESSED_DATA_PATH}")
    
    return df_processed

if __name__ == "__main__":
    load_and_preprocess_data()
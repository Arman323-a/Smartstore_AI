import pandas as pd
import numpy as np
import sys
import os
from sklearn.cluster import DBSCAN

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import config

def detect_hardware_drift(processed_data_path=config.PROCESSED_DATA_PATH):
    """
    Runs DBSCAN clustering on the preprocessed IT asset logs to capture 
    unlabelled hardware drifts and operational anomalies.
    Identifies outliers as label -1.
    """
    if not os.path.exists(processed_data_path):
        raise FileNotFoundError(f"❌ Processed data nahi mila at {processed_data_path}. Pehle Step 2 run karo!")

   
    df_processed = pd.read_csv(processed_data_path)
    

    feature_cols = [
        'Device_Age_Months', 
        'Average_Operating_Temperature', 
        'Error_Log_Count', 
        'Uptime_Hours_Since_Last_Reboot', 
        'Workload_Pct'
    ]
    X_scaled = df_processed[feature_cols]
    
    print(" Running DBSCAN for Hardware Health Drift Detection...")
    
  
    dbscan = DBSCAN(eps=1.5, min_samples=5)
    dbscan_labels = dbscan.fit_predict(X_scaled)
    
  
    df_raw = pd.read_csv(config.RAW_DATA_PATH)
    df_raw['DBSCAN_Cluster'] = dbscan_labels
    
    df_raw['Is_Anomaly'] = np.where(df_raw['DBSCAN_Cluster'] == -1, 1, 0)
    
    total_anomalies = df_raw['Is_Anomaly'].sum()
    print(f"\n --- DBSCAN DRIFT DETECTION REPORT ---")
    print(f" Total IT Assets Scanned: {len(df_raw)}")
    print(f" Anomalies (Drifts) Detected: {total_anomalies} ({ (total_anomalies/len(df_raw))*100 :.2f}%)")
    
    if total_anomalies > 0:
        print("\n Sample Anomalous Devices Detected by DBSCAN:")
        sample_anomalies = df_raw[df_raw['Is_Anomaly'] == 1].head(5)
        print(sample_anomalies[['Device_ID', 'Average_Operating_Temperature', 'Workload_Pct', 'Error_Log_Count']])
    else:
        print("\n Koi hardware drift nahi mila! Saare assets standard behavior clusters mein hain.")
        
    
    return df_raw

if __name__ == "__main__":
    detect_hardware_drift()
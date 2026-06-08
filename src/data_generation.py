import numpy as np
import pandas as pd
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import config

def generate_it_asset_data(num_devices=config.NUM_DEVICES, seed=config.RANDOM_STATE):
    """
    Generates realistic IT asset metrics with injected failures and anomalies.
    """
    np.random.seed(seed)
    
    
    device_ids = [f"SRV-2026-{i:04d}" for i in range(1, num_devices + 1)]
    device_age = np.random.randint(1, 60, size=num_devices)  # 1 to 60 months old
    uptime_hours = np.random.randint(10, 2000, size=num_devices)
    
   
    workload = np.random.uniform(10, 85, size=num_devices)
    # Temp baseline around 40C + fraction of workload
    avg_temp = 40 + (workload * 0.3) + np.random.normal(0, 2, size=num_devices)
    error_logs = np.random.poisson(lam=1.5, size=num_devices) # low errors normally
    
  
    failure_label = np.zeros(num_devices, dtype=int)
    
    
    for i in range(num_devices):
        if device_age[i] > 45 and error_logs[i] > 4:
            failure_label[i] = 1
            avg_temp[i] += 15  # Degraded hardware runs hotter
            error_logs[i] += np.random.randint(3, 8)
            
    
    num_anomalies = int(num_devices * 0.03) # 3% anomalies
    anomaly_indices = np.random.choice(num_devices, size=num_anomalies, replace=False)
    
    for idx in anomaly_indices:
        workload[idx] = np.random.uniform(5, 15)       
        avg_temp[idx] = np.random.uniform(85, 98)      
        error_logs[idx] = np.random.randint(15, 30)
     

    df = pd.DataFrame({
        'Device_ID': device_ids,
        'Device_Age_Months': device_age,
        'Average_Operating_Temperature': np.round(avg_temp, 2),
        'Error_Log_Count': error_logs,
        'Uptime_Hours_Since_Last_Reboot': uptime_hours,
        'Workload_Pct': np.round(workload, 2),
        'Failure_Label': failure_label
    })
    
    return df

def save_raw_data():
    """Triggers generation and saves data to config defined path"""
    print(" Generating synthetic IT asset dataset...")
    df = generate_it_asset_data()
    df.to_csv(config.RAW_DATA_PATH, index=False)
    print(f" Raw data successfully saved to: {config.RAW_DATA_PATH}")
    print(df.head())

if __name__ == "__main__":
    save_raw_data()
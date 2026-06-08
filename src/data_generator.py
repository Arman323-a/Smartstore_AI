import numpy as np
import pandas as pd
from config.config import TOTAL_RECORDS, RANDOM_STATE

class ITAssetDataGenerator:
    def _init_(self):
        np.random.seed(RANDOM_STATE)
        self.num_records = TOTAL_RECORDS

    def generate_raw_data(self) -> pd.DataFrame:
        device_types = ['Server', 'Laptop', 'Router', 'Firewall', 'UPS']
        
        data = {
            'Asset_ID': [f"ASSET_{i:04d}" for i in range(self.num_records)],
            'Device_Type': np.random.choice(device_types, self.num_records, p=[0.2, 0.4, 0.15, 0.15, 0.1]),
            'Device_Age_Months': np.random.randint(1, 60, self.num_records),
            'Average_Operating_Temperature': np.random.normal(45, 8, self.num_records),
            'Error_Log_Count': np.random.poisson(1.5, self.num_records),
            'Uptime_Hours_Since_Last_Reboot': np.random.exponential(300, self.num_records),
            'Workload_Percentage': np.random.uniform(10, 95, self.num_records)
        }
        
        df = pd.DataFrame(data)
        df['Average_Operating_Temperature'] = df['Average_Operating_Temperature'].clip(25, 95)
        df['Is_Failing'] = 0
        
        df = self._inject_supervised_failures(df)
        df = self._inject_unsupervised_anomalies(df)
        
        return df

    def _inject_supervised_failures(self, df: pd.DataFrame) -> pd.DataFrame:
        failure_condition = (
            (df['Device_Age_Months'] > 45) & (df['Error_Log_Count'] > 4) |
            (df['Average_Operating_Temperature'] > 82) & (df['Uptime_Hours_Since_Last_Reboot'] > 600)
        )
        df.loc[failure_condition, 'Is_Failing'] = 1
        return df

    def _inject_unsupervised_anomalies(self, df: pd.DataFrame) -> pd.DataFrame:
        anomaly_count = int(self.num_records * 0.02)
        anomaly_indices = np.random.choice(df.index, anomaly_count, replace=False)
        
        df.loc[anomaly_indices, 'Average_Operating_Temperature'] = np.random.uniform(90, 110, anomaly_count)
        df.loc[anomaly_indices, 'Workload_Percentage'] = np.random.uniform(5, 15, anomaly_count)
        df.loc[anomaly_indices, 'Error_Log_Count'] = np.random.randint(15, 30, anomaly_count)
        
        return df
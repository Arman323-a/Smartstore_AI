import pickle
import pandas as pd
from sklearn.preprocessing import StandardScaler
from config.config import SCALER_PATH

class ITAssetPreprocessor:
    def _init_(self):
        self.scaler = StandardScaler()
        self.numerical_features = [
            'Device_Age_Months', 
            'Average_Operating_Temperature', 
            'Error_Log_Count', 
            'Uptime_Hours_Since_Last_Reboot', 
            'Workload_Percentage',
            'Temp_Per_Uptime',
            'Risk_Index'
        ]

    def engineer_features(self, df: pd.DataFrame) -> pd.DataFrame:
        df_processed = df.copy()
        
        df_processed['Temp_Per_Uptime'] = (
            df_processed['Average_Operating_Temperature'] / 
            (df_processed['Uptime_Hours_Since_Last_Reboot'] + 1)
        )
        
        df_processed['Risk_Index'] = (
            df_processed['Device_Age_Months'] * df_processed['Error_Log_Count']
        )
        
        df_processed = pd.get_dummies(df_processed, columns=['Device_Type'], drop_first=True)
        
        return df_processed

    def fit_transform_scale(self, df: pd.DataFrame) -> pd.DataFrame:
        df_scaled = df.copy()
        scaled_array = self.scaler.fit_transform(df_scaled[self.numerical_features])
        
        df_scaled[self.numerical_features] = scaled_array
        with open(SCALER_PATH, 'wb') as f:
            pickle.dump(self.scaler, f)
        
        return df_scaled

    def transform_scale(self, df: pd.DataFrame) -> pd.DataFrame:
        df_scaled = df.copy()
        with open(SCALER_PATH, 'rb') as f:
            loaded_scaler = pickle.load(f)
        df_scaled[self.numerical_features] = loaded_scaler.transform(df_scaled[self.numerical_features])
        return df_scaled
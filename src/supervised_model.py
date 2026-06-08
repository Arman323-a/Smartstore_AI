import pandas as pd
import numpy as np
import pickle
import sys
import os
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import config

def train_supervised_model(processed_data_path=config.PROCESSED_DATA_PATH):
    """
    Trains a Random Forest Classifier to predict asset failure.
    Uses class_weight='balanced' to handle any inherent dataset imbalance.
    Saves the trained model using pickle.
    """
    if not os.path.exists(processed_data_path):
        raise FileNotFoundError(f"❌ Processed data nahi mila at {processed_data_path}. Pehle Step 2 run karo!")


    df = pd.read_csv(processed_data_path)
    
    feature_cols = [
        'Device_Age_Months', 
        'Average_Operating_Temperature', 
        'Error_Log_Count', 
        'Uptime_Hours_Since_Last_Reboot', 
        'Workload_Pct'
    ]
    
    X = df[feature_cols]
    y = df['Failure_Label']
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=config.RANDOM_STATE, stratify=y
    )
    print(f" Data split completed. Training shape: {X_train.shape}, Testing shape: {X_test.shape}")
    
   
    print(" Training Random Forest Classifier (with balanced class weights)...")
    
    rf_model = RandomForestClassifier(
        n_estimators=100, 
        random_state=config.RANDOM_STATE, 
        class_weight='balanced'
    )
    rf_model.fit(X_train, y_train)
  
    y_pred = rf_model.predict(X_test)
    
    print("\n --- MODEL EVALUATION REPORT ---")
    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))
    
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))
    
    print("\n Feature Importances:")
    for col, importance in zip(feature_cols, rf_model.feature_importances_):
        print(f" - {col}: {importance:.4f}")
        
    
    print(f"\n Saving Random Forest model to: {config.RF_MODEL_PATH}")
    with open(config.RF_MODEL_PATH, 'wb') as model_file:
        pickle.dump(rf_model, model_file)
        
    print(" Supervised model training and serialization completed successfully!")
    return rf_model

if __name__ == "__main__":
    train_supervised_model()
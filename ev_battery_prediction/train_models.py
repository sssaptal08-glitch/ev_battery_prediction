import pandas as pd
import numpy as np
import sys
import os

# Add utils and models to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'utils'))
sys.path.append(os.path.join(os.path.dirname(__file__), 'models'))

from data_preprocessing import BatteryDataPreprocessor
from battery_models import BatteryHealthModels
import matplotlib.pyplot as plt
import seaborn as sns

def main():
    """
    Main function to train all battery health prediction models
    """
    print("=== EV Battery Health Prediction - Model Training ===")
    
    # Load data
    print("Loading synthetic battery data...")
    data_path = "data/synthetic_battery_data.csv"
    if not os.path.exists(data_path):
        print(f"Data file not found: {data_path}")
        return
    
    df = pd.read_csv(data_path)
    print(f"Loaded {len(df)} data points from {df['battery_id'].nunique()} batteries")
    
    # Initialize preprocessor
    preprocessor = BatteryDataPreprocessor()
    
    # Prepare data for ML training
    print("Preprocessing data...")
    prepared_data = preprocessor.prepare_ml_data(df, test_size=0.2, sequence_length=10, random_state=42)
    
    # Initialize models
    models = BatteryHealthModels()
    
    # Train Random Forest models
    print("\n=== Training Random Forest Models ===")
    ml_data = prepared_data['ml']
    rf_pred_soh, rf_pred_rul = models.train_random_forest_models(
        X_train=ml_data['X_train'],
        y_train_soh=ml_data['y_train_soh'],
        y_train_rul=ml_data['y_train_rul'],
        X_test=ml_data['X_test'],
        y_test_soh=ml_data['y_test_soh'],
        y_test_rul=ml_data['y_test_rul'],
        feature_names=ml_data['feature_names']
    )
    
    # Train LSTM models
    print("\n=== Training LSTM Models ===")
    lstm_data = prepared_data['lstm']
    if len(lstm_data['X_train']) > 0:
        lstm_pred_soh, lstm_pred_rul = models.train_lstm_model(
            X_train_seq=lstm_data['X_train'],
            y_train_soh=lstm_data['y_train_soh'],
            y_train_rul=lstm_data['y_train_rul'],
            X_test_seq=lstm_data['X_test'],
            y_test_soh=lstm_data['y_test_soh'],
            y_test_rul=lstm_data['y_test_rul'],
            epochs=30,  # Reduced for faster training
            batch_size=32
        )
    else:
        print("Not enough sequence data for LSTM training")
    
    # Model comparison
    print("\n=== Model Performance Comparison ===")
    comparison = models.get_model_comparison()
    print(comparison)
    
    # Feature importance analysis
    print("\n=== Feature Importance Analysis ===")
    if 'rf_soh' in models.model_metrics and 'feature_importance' in models.model_metrics['rf_soh']:
        soh_importance = models.model_metrics['rf_soh']['feature_importance']
        print("\nTop 10 features for SOH prediction:")
        print(soh_importance.head(10))
        
        rul_importance = models.model_metrics['rf_rul']['feature_importance']
        print("\nTop 10 features for RUL prediction:")
        print(rul_importance.head(10))
    
    # Save models and preprocessor
    print("\n=== Saving Models ===")
    models.save_models("models")
    preprocessor.save_scalers("models/scalers")
    print("Models and scalers saved successfully")
    
    # Create visualizations
    create_model_visualizations(models, prepared_data, preprocessor)
    
    print("\n=== Training Complete ===")
    print("Models are ready for use in the Streamlit application!")

def create_model_visualizations(models, prepared_data, preprocessor):
    """
    Create and save visualization plots for model performance
    """
    print("Creating visualizations...")
    
    # Create plots directory
    os.makedirs("plots", exist_ok=True)
    
    # Model comparison plot
    if models.model_metrics:
        comparison = models.get_model_comparison()
        
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        
        # RMSE comparison
        axes[0].bar(comparison['Model'], comparison['RMSE'])
        axes[0].set_title('RMSE Comparison')
        axes[0].set_ylabel('RMSE')
        axes[0].tick_params(axis='x', rotation=45)
        
        # MAE comparison
        axes[1].bar(comparison['Model'], comparison['MAE'])
        axes[1].set_title('MAE Comparison')
        axes[1].set_ylabel('MAE')
        axes[1].tick_params(axis='x', rotation=45)
        
        # R² comparison
        axes[2].bar(comparison['Model'], comparison['R²'])
        axes[2].set_title('R² Comparison')
        axes[2].set_ylabel('R² Score')
        axes[2].tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        plt.savefig('plots/model_comparison.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    # Feature importance plot
    if 'rf_soh' in models.model_metrics and 'feature_importance' in models.model_metrics['rf_soh']:
        soh_importance = models.model_metrics['rf_soh']['feature_importance'].head(10)
        
        fig, axes = plt.subplots(1, 2, figsize=(15, 6))
        
        # SOH feature importance
        axes[0].barh(soh_importance['feature'], soh_importance['importance'])
        axes[0].set_title('Top 10 Features for SOH Prediction')
        axes[0].set_xlabel('Importance')
        
        # RUL feature importance
        if 'rf_rul' in models.model_metrics and 'feature_importance' in models.model_metrics['rf_rul']:
            rul_importance = models.model_metrics['rf_rul']['feature_importance'].head(10)
            axes[1].barh(rul_importance['feature'], rul_importance['importance'])
            axes[1].set_title('Top 10 Features for RUL Prediction')
            axes[1].set_xlabel('Importance')
        
        plt.tight_layout()
        plt.savefig('plots/feature_importance.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    # LSTM training history
    if 'lstm_history' in models.model_metrics:
        history = models.model_metrics['lstm_history']
        
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        
        # Loss plot
        axes[0].plot(history['loss'], label='Training Loss')
        if 'val_loss' in history:
            axes[0].plot(history['val_loss'], label='Validation Loss')
        axes[0].set_title('LSTM Model Loss')
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('Loss')
        axes[0].legend()
        
        # MAE plot
        axes[1].plot(history['mae'], label='Training MAE')
        if 'val_mae' in history:
            axes[1].plot(history['val_mae'], label='Validation MAE')
        axes[1].set_title('LSTM Model MAE')
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel('MAE')
        axes[1].legend()
        
        plt.tight_layout()
        plt.savefig('plots/lstm_training_history.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    print("Visualizations saved in 'plots' directory")

if __name__ == "__main__":
    main()
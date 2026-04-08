import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

class BatteryHealthModels:
    """
    Collection of machine learning models for predicting battery health metrics
    """
    
    def __init__(self):
        self.rf_soh_model = None
        self.rf_rul_model = None
        self.lstm_model = None
        self.model_metrics = {}
        
    def train_random_forest_models(self, X_train, y_train_soh, y_train_rul, 
                                 X_test, y_test_soh, y_test_rul, feature_names=None):
        """
        Train Random Forest models for SOH and RUL prediction
        
        Args:
            X_train, X_test: Feature matrices
            y_train_soh, y_test_soh: State of Health targets
            y_train_rul, y_test_rul: Remaining Useful Life targets
            feature_names: List of feature names
        """
        print("Training Random Forest models...")
        
        # Random Forest for State of Health prediction
        self.rf_soh_model = RandomForestRegressor(
            n_estimators=100,
            max_depth=15,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1
        )
        
        # Random Forest for Remaining Useful Life prediction
        self.rf_rul_model = RandomForestRegressor(
            n_estimators=100,
            max_depth=15,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1
        )
        
        # Train models
        self.rf_soh_model.fit(X_train, y_train_soh)
        self.rf_rul_model.fit(X_train, y_train_rul)
        
        # Make predictions
        y_pred_soh = self.rf_soh_model.predict(X_test)
        y_pred_rul = self.rf_rul_model.predict(X_test)
        
        # Calculate metrics
        self.model_metrics['rf_soh'] = {
            'rmse': np.sqrt(mean_squared_error(y_test_soh, y_pred_soh)),
            'mae': mean_absolute_error(y_test_soh, y_pred_soh),
            'r2': r2_score(y_test_soh, y_pred_soh)
        }
        
        self.model_metrics['rf_rul'] = {
            'rmse': np.sqrt(mean_squared_error(y_test_rul, y_pred_rul)),
            'mae': mean_absolute_error(y_test_rul, y_pred_rul),
            'r2': r2_score(y_test_rul, y_pred_rul)
        }
        
        # Feature importance
        if feature_names:
            soh_importance = pd.DataFrame({
                'feature': feature_names,
                'importance': self.rf_soh_model.feature_importances_
            }).sort_values('importance', ascending=False)
            
            rul_importance = pd.DataFrame({
                'feature': feature_names,
                'importance': self.rf_rul_model.feature_importances_
            }).sort_values('importance', ascending=False)
            
            self.model_metrics['rf_soh']['feature_importance'] = soh_importance
            self.model_metrics['rf_rul']['feature_importance'] = rul_importance
        
        print(f"Random Forest SOH - RMSE: {self.model_metrics['rf_soh']['rmse']:.4f}, "
              f"MAE: {self.model_metrics['rf_soh']['mae']:.4f}, "
              f"R²: {self.model_metrics['rf_soh']['r2']:.4f}")
        print(f"Random Forest RUL - RMSE: {self.model_metrics['rf_rul']['rmse']:.4f}, "
              f"MAE: {self.model_metrics['rf_rul']['mae']:.4f}, "
              f"R²: {self.model_metrics['rf_rul']['r2']:.4f}")
        
        return y_pred_soh, y_pred_rul
    
    def build_lstm_model(self, sequence_length, n_features, output_units=2):
        """
        Build LSTM model for time series prediction
        
        Args:
            sequence_length: Length of input sequences
            n_features: Number of features per time step
            output_units: Number of outputs (2 for SOH and RUL)
        """
        model = keras.Sequential([
            layers.LSTM(64, return_sequences=True, input_shape=(sequence_length, n_features)),
            layers.Dropout(0.2),
            layers.LSTM(32, return_sequences=False),
            layers.Dropout(0.2),
            layers.Dense(16, activation='relu'),
            layers.Dense(output_units, activation='linear')  # Linear for regression
        ])
        
        model.compile(
            optimizer='adam',
            loss='mse',
            metrics=['mae']
        )
        
        return model
    
    def train_lstm_model(self, X_train_seq, y_train_soh, y_train_rul,
                        X_test_seq, y_test_soh, y_test_rul,
                        epochs=50, batch_size=32, validation_split=0.2):
        """
        Train LSTM model for battery health prediction
        
        Args:
            X_train_seq, X_test_seq: Sequence data for training and testing
            y_train_soh, y_test_soh: SOH targets
            y_train_rul, y_test_rul: RUL targets
            epochs: Number of training epochs
            batch_size: Training batch size
            validation_split: Fraction of training data for validation
        """
        print("Training LSTM model...")
        
        if len(X_train_seq) == 0:
            print("No sequence data available for LSTM training")
            return None, None
        
        # Combine SOH and RUL targets
        y_train_combined = np.column_stack([y_train_soh, y_train_rul]).astype(np.float32)
        y_test_combined = np.column_stack([y_test_soh, y_test_rul]).astype(np.float32)
        
        # Ensure X data is float32
        X_train_seq = X_train_seq.astype(np.float32)
        X_test_seq = X_test_seq.astype(np.float32)
        
        # Build model
        sequence_length = X_train_seq.shape[1]
        n_features = X_train_seq.shape[2]
        
        self.lstm_model = self.build_lstm_model(sequence_length, n_features)
        
        # Callbacks
        early_stopping = keras.callbacks.EarlyStopping(
            monitor='val_loss',
            patience=10,
            restore_best_weights=True
        )
        
        reduce_lr = keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.2,
            patience=5,
            min_lr=0.001
        )
        
        # Train model
        history = self.lstm_model.fit(
            X_train_seq, y_train_combined,
            epochs=epochs,
            batch_size=batch_size,
            validation_split=validation_split,
            callbacks=[early_stopping, reduce_lr],
            verbose=1
        )
        
        # Make predictions
        y_pred_combined = self.lstm_model.predict(X_test_seq)
        y_pred_soh_lstm = y_pred_combined[:, 0]
        y_pred_rul_lstm = y_pred_combined[:, 1]
        
        # Calculate metrics
        self.model_metrics['lstm_soh'] = {
            'rmse': np.sqrt(mean_squared_error(y_test_soh, y_pred_soh_lstm)),
            'mae': mean_absolute_error(y_test_soh, y_pred_soh_lstm),
            'r2': r2_score(y_test_soh, y_pred_soh_lstm)
        }
        
        self.model_metrics['lstm_rul'] = {
            'rmse': np.sqrt(mean_squared_error(y_test_rul, y_pred_rul_lstm)),
            'mae': mean_absolute_error(y_test_rul, y_pred_rul_lstm),
            'r2': r2_score(y_test_rul, y_pred_rul_lstm)
        }
        
        # Store training history
        self.model_metrics['lstm_history'] = history.history
        
        print(f"LSTM SOH - RMSE: {self.model_metrics['lstm_soh']['rmse']:.4f}, "
              f"MAE: {self.model_metrics['lstm_soh']['mae']:.4f}, "
              f"R²: {self.model_metrics['lstm_soh']['r2']:.4f}")
        print(f"LSTM RUL - RMSE: {self.model_metrics['lstm_rul']['rmse']:.4f}, "
              f"MAE: {self.model_metrics['lstm_rul']['mae']:.4f}, "
              f"R²: {self.model_metrics['lstm_rul']['r2']:.4f}")
        
        return y_pred_soh_lstm, y_pred_rul_lstm
    
    def predict_battery_health(self, X_features=None, X_sequences=None, preprocessor=None):
        """
        Make predictions using trained models
        
        Args:
            X_features: Feature matrix for Random Forest models
            X_sequences: Sequence data for LSTM model
            preprocessor: Data preprocessor for inverse scaling
            
        Returns:
            Dictionary with predictions from different models
        """
        predictions = {}
        
        # Random Forest predictions
        if self.rf_soh_model and X_features is not None:
            rf_soh_pred = self.rf_soh_model.predict(X_features)
            rf_rul_pred = self.rf_rul_model.predict(X_features)
            
            if preprocessor:
                # Inverse transform predictions
                rf_inverse = preprocessor.inverse_transform_targets(
                    y_soh_scaled=rf_soh_pred, 
                    y_rul_scaled=rf_rul_pred
                )
                predictions['random_forest'] = {
                    'soh': rf_inverse['soh'],
                    'rul': rf_inverse['rul']
                }
            else:
                predictions['random_forest'] = {
                    'soh': rf_soh_pred,
                    'rul': rf_rul_pred
                }
        
        # LSTM predictions
        if self.lstm_model and X_sequences is not None and len(X_sequences) > 0:
            lstm_pred = self.lstm_model.predict(X_sequences)
            lstm_soh_pred = lstm_pred[:, 0]
            lstm_rul_pred = lstm_pred[:, 1]
            
            if preprocessor:
                # Inverse transform predictions
                lstm_inverse = preprocessor.inverse_transform_targets(
                    y_soh_scaled=lstm_soh_pred,
                    y_rul_scaled=lstm_rul_pred
                )
                predictions['lstm'] = {
                    'soh': lstm_inverse['soh'],
                    'rul': lstm_inverse['rul']
                }
            else:
                predictions['lstm'] = {
                    'soh': lstm_soh_pred,
                    'rul': lstm_rul_pred
                }
        
        return predictions
    
    def get_model_comparison(self):
        """
        Compare performance of different models
        
        Returns:
            DataFrame with model comparison metrics
        """
        comparison_data = []
        
        for model_name, metrics in self.model_metrics.items():
            if isinstance(metrics, dict) and 'rmse' in metrics:
                comparison_data.append({
                    'Model': model_name.replace('_', ' ').title(),
                    'RMSE': metrics['rmse'],
                    'MAE': metrics['mae'],
                    'R²': metrics['r2']
                })
        
        return pd.DataFrame(comparison_data)
    
    def save_models(self, models_dir):
        """Save trained models to disk"""
        import os
        os.makedirs(models_dir, exist_ok=True)
        
        if self.rf_soh_model:
            joblib.dump(self.rf_soh_model, f"{models_dir}/rf_soh_model.joblib")
        if self.rf_rul_model:
            joblib.dump(self.rf_rul_model, f"{models_dir}/rf_rul_model.joblib")
        if self.lstm_model:
            self.lstm_model.save(f"{models_dir}/lstm_model.h5")
        
        # Save metrics
        joblib.dump(self.model_metrics, f"{models_dir}/model_metrics.joblib")
    
    def load_models(self, models_dir):
        """Load trained models from disk"""
        try:
            self.rf_soh_model = joblib.load(f"{models_dir}/rf_soh_model.joblib")
            self.rf_rul_model = joblib.load(f"{models_dir}/rf_rul_model.joblib")
        except FileNotFoundError:
            print("Random Forest models not found")
        
        try:
            self.lstm_model = keras.models.load_model(f"{models_dir}/lstm_model.h5")
        except (FileNotFoundError, OSError):
            print("LSTM model not found")
        
        try:
            self.model_metrics = joblib.load(f"{models_dir}/model_metrics.joblib")
        except FileNotFoundError:
            print("Model metrics not found")
            self.model_metrics = {}
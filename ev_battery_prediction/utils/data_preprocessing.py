import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.model_selection import train_test_split
import joblib

class BatteryDataPreprocessor:
    """
    Handles preprocessing of battery data for machine learning models
    """
    
    def __init__(self):
        self.feature_scaler = StandardScaler()
        self.target_scaler_soh = MinMaxScaler()
        self.target_scaler_rul = MinMaxScaler()
        self.is_fitted = False
        
    def prepare_features(self, df):
        """
        Create engineered features from raw battery data
        
        Args:
            df: DataFrame with battery data
            
        Returns:
            DataFrame with engineered features
        """
        df_features = df.copy()
        
        # Create derived features
        df_features['voltage_per_cell'] = df_features['voltage'] / 96  # Assuming 96 cells
        df_features['current_ratio'] = df_features['discharge_current'] / df_features['charge_current']
        df_features['energy_efficiency'] = df_features['energy_discharged'] / df_features['energy_charged']
        df_features['resistance_normalized'] = df_features['internal_resistance'] / df_features['voltage']
        
        # Temporal features
        df_features['cycles_normalized'] = df_features['cycle'] / df_features.groupby('battery_id')['cycle'].transform('max')
        df_features['days_per_cycle'] = df_features['days_in_use'] / df_features['cycle']
        
        # Temperature-related features
        df_features['temp_deviation'] = abs(df_features['ambient_temperature'] - 25)  # Deviation from optimal temp
        df_features['temp_extreme'] = (df_features['ambient_temperature'] < 0) | (df_features['ambient_temperature'] > 40)
        
        # Usage patterns
        df_features['high_intensity_usage'] = (df_features['usage_intensity'] > 0.8).astype(int)
        df_features['low_charge_current'] = (df_features['charge_current'] < 20).astype(int)
        
        # Rolling averages for trend analysis (per battery)
        for window in [5, 10, 20]:
            df_features[f'voltage_ma_{window}'] = df_features.groupby('battery_id')['voltage'].rolling(window=window, min_periods=1).mean().values
            df_features[f'resistance_ma_{window}'] = df_features.groupby('battery_id')['internal_resistance'].rolling(window=window, min_periods=1).mean().values
            df_features[f'temp_ma_{window}'] = df_features.groupby('battery_id')['ambient_temperature'].rolling(window=window, min_periods=1).mean().values
            
        return df_features
    
    def create_sequences(self, df, sequence_length=10):
        """
        Create sequences for LSTM model training
        
        Args:
            df: DataFrame with battery data
            sequence_length: Length of input sequences
            
        Returns:
            X_sequences: 3D array for LSTM input
            y_soh: State of Health targets
            y_rul: Remaining Useful Life targets
        """
        sequences = []
        targets_soh = []
        targets_rul = []
        
        # Feature columns (excluding targets and identifiers)
        feature_cols = [col for col in df.columns if col not in ['battery_id', 'soh', 'rul', 'capacity']]
        
        for battery_id in df['battery_id'].unique():
            battery_data = df[df['battery_id'] == battery_id].sort_values('cycle')
            
            if len(battery_data) < sequence_length:
                continue
                
            for i in range(sequence_length, len(battery_data)):
                # Create sequence of features
                sequence = battery_data[feature_cols].iloc[i-sequence_length:i].values
                sequences.append(sequence)
                
                # Current targets
                targets_soh.append(battery_data['soh'].iloc[i])
                targets_rul.append(battery_data['rul'].iloc[i])
                
        return np.array(sequences), np.array(targets_soh), np.array(targets_rul)
    
    def fit_scalers(self, X_features, y_soh, y_rul):
        """
        Fit scalers on training data
        
        Args:
            X_features: Feature matrix
            y_soh: State of Health targets
            y_rul: Remaining Useful Life targets
        """
        self.feature_scaler.fit(X_features)
        self.target_scaler_soh.fit(y_soh.reshape(-1, 1))
        self.target_scaler_rul.fit(y_rul.reshape(-1, 1))
        self.is_fitted = True
        
    def transform_features(self, X_features):
        """Transform features using fitted scaler"""
        if not self.is_fitted:
            raise ValueError("Scalers must be fitted before transforming data")
        return self.feature_scaler.transform(X_features)
    
    def transform_targets(self, y_soh=None, y_rul=None):
        """Transform targets using fitted scalers"""
        if not self.is_fitted:
            raise ValueError("Scalers must be fitted before transforming data")
            
        results = {}
        if y_soh is not None:
            results['soh'] = self.target_scaler_soh.transform(y_soh.reshape(-1, 1)).ravel()
        if y_rul is not None:
            results['rul'] = self.target_scaler_rul.transform(y_rul.reshape(-1, 1)).ravel()
            
        return results
    
    def inverse_transform_targets(self, y_soh_scaled=None, y_rul_scaled=None):
        """Inverse transform scaled targets back to original scale"""
        if not self.is_fitted:
            raise ValueError("Scalers must be fitted before inverse transforming data")
            
        results = {}
        if y_soh_scaled is not None:
            results['soh'] = self.target_scaler_soh.inverse_transform(y_soh_scaled.reshape(-1, 1)).ravel()
        if y_rul_scaled is not None:
            results['rul'] = self.target_scaler_rul.inverse_transform(y_rul_scaled.reshape(-1, 1)).ravel()
            
        return results
    
    def prepare_ml_data(self, df, test_size=0.2, sequence_length=10, random_state=42):
        """
        Complete data preparation pipeline for ML models
        
        Args:
            df: Raw battery DataFrame
            test_size: Fraction of data for testing
            sequence_length: Length of sequences for LSTM
            random_state: Random seed
            
        Returns:
            Dictionary with prepared data for different model types
        """
        print("Preparing features...")
        df_features = self.prepare_features(df)
        
        # Remove rows with NaN values
        df_features = df_features.dropna()
        
        print("Creating train/test splits...")
        # Split by battery ID to avoid data leakage
        battery_ids = df_features['battery_id'].unique()
        train_batteries, test_batteries = train_test_split(
            battery_ids, test_size=test_size, random_state=random_state
        )
        
        train_data = df_features[df_features['battery_id'].isin(train_batteries)]
        test_data = df_features[df_features['battery_id'].isin(test_batteries)]
        
        # Prepare data for traditional ML models (Random Forest, etc.)
        feature_cols = [col for col in df_features.columns 
                       if col not in ['battery_id', 'soh', 'rul', 'capacity']]
        
        X_train_ml = train_data[feature_cols]
        X_test_ml = test_data[feature_cols]
        y_train_soh = train_data['soh'].values
        y_test_soh = test_data['soh'].values
        y_train_rul = train_data['rul'].values
        y_test_rul = test_data['rul'].values
        
        # Fit scalers on training data
        self.fit_scalers(X_train_ml.values, y_train_soh, y_train_rul)
        
        # Scale features
        X_train_ml_scaled = self.transform_features(X_train_ml.values)
        X_test_ml_scaled = self.transform_features(X_test_ml.values)
        
        # Scale targets
        train_targets = self.transform_targets(y_train_soh, y_train_rul)
        test_targets = self.transform_targets(y_test_soh, y_test_rul)
        
        print("Creating sequences for LSTM...")
        # Prepare sequences for LSTM
        X_train_seq, y_train_seq_soh, y_train_seq_rul = self.create_sequences(
            train_data, sequence_length
        )
        X_test_seq, y_test_seq_soh, y_test_seq_rul = self.create_sequences(
            test_data, sequence_length
        )
        
        # Scale sequence features
        if len(X_train_seq) > 0:
            # Reshape for scaling
            X_train_seq_scaled = X_train_seq.copy()
            X_test_seq_scaled = X_test_seq.copy()
            
            for i in range(X_train_seq.shape[0]):
                X_train_seq_scaled[i] = self.feature_scaler.transform(X_train_seq[i])
            
            for i in range(X_test_seq.shape[0]):
                X_test_seq_scaled[i] = self.feature_scaler.transform(X_test_seq[i])
                
            # Scale sequence targets
            train_seq_targets = self.transform_targets(y_train_seq_soh, y_train_seq_rul)
            test_seq_targets = self.transform_targets(y_test_seq_soh, y_test_seq_rul)
        else:
            X_train_seq_scaled = X_train_seq
            X_test_seq_scaled = X_test_seq
            train_seq_targets = {'soh': y_train_seq_soh, 'rul': y_train_seq_rul}
            test_seq_targets = {'soh': y_test_seq_soh, 'rul': y_test_seq_rul}
        
        print(f"ML data shapes - Train: {X_train_ml_scaled.shape}, Test: {X_test_ml_scaled.shape}")
        print(f"LSTM data shapes - Train: {X_train_seq_scaled.shape}, Test: {X_test_seq_scaled.shape}")
        
        return {
            'ml': {
                'X_train': X_train_ml_scaled,
                'X_test': X_test_ml_scaled,
                'y_train_soh': train_targets['soh'],
                'y_test_soh': test_targets['soh'],
                'y_train_rul': train_targets['rul'],
                'y_test_rul': test_targets['rul'],
                'feature_names': feature_cols
            },
            'lstm': {
                'X_train': X_train_seq_scaled,
                'X_test': X_test_seq_scaled,
                'y_train_soh': train_seq_targets['soh'],
                'y_test_soh': test_seq_targets['soh'],
                'y_train_rul': train_seq_targets['rul'],
                'y_test_rul': test_seq_targets['rul']
            },
            'raw_targets': {
                'y_train_soh': y_train_soh,
                'y_test_soh': y_test_soh,
                'y_train_rul': y_train_rul,
                'y_test_rul': y_test_rul,
                'y_train_seq_soh': y_train_seq_soh,
                'y_test_seq_soh': y_test_seq_soh,
                'y_train_seq_rul': y_train_seq_rul,
                'y_test_seq_rul': y_test_seq_rul
            }
        }
    
    def save_scalers(self, filepath_prefix):
        """Save fitted scalers to disk"""
        if not self.is_fitted:
            raise ValueError("Scalers must be fitted before saving")
            
        joblib.dump(self.feature_scaler, f"{filepath_prefix}_feature_scaler.joblib")
        joblib.dump(self.target_scaler_soh, f"{filepath_prefix}_target_scaler_soh.joblib")
        joblib.dump(self.target_scaler_rul, f"{filepath_prefix}_target_scaler_rul.joblib")
        
    def load_scalers(self, filepath_prefix):
        """Load fitted scalers from disk"""
        self.feature_scaler = joblib.load(f"{filepath_prefix}_feature_scaler.joblib")
        self.target_scaler_soh = joblib.load(f"{filepath_prefix}_target_scaler_soh.joblib")
        self.target_scaler_rul = joblib.load(f"{filepath_prefix}_target_scaler_rul.joblib")
        self.is_fitted = True

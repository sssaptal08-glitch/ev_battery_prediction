import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import random

class BatteryDataGenerator:
    """
    Generates synthetic EV battery data that simulates realistic degradation patterns
    """
    
    def __init__(self, seed=42):
        np.random.seed(seed)
        random.seed(seed)
        
    def generate_battery_data(self, n_batteries=50, cycles_per_battery=1000):
        """
        Generate synthetic battery data for multiple batteries
        
        Args:
            n_batteries: Number of different batteries to simulate
            cycles_per_battery: Number of charge-discharge cycles per battery
            
        Returns:
            pandas.DataFrame: Battery data with features and health metrics
        """
        all_data = []
        
        for battery_id in range(1, n_batteries + 1):
            battery_data = self._generate_single_battery_data(battery_id, cycles_per_battery)
            all_data.append(battery_data)
            
        return pd.concat(all_data, ignore_index=True)
    
    def _generate_single_battery_data(self, battery_id, cycles):
        """Generate data for a single battery over its lifetime"""
        data = []
        
        # Initial battery parameters
        initial_capacity = 100.0  # 100Ah initial capacity
        initial_voltage = 3.7    # Nominal voltage per cell
        cells_in_series = 96     # Typical EV battery configuration
        
        # Degradation parameters (vary per battery)
        degradation_rate = np.random.uniform(0.02, 0.05)  # 2-5% per 100 cycles
        capacity_fade_nonlinear = np.random.uniform(0.8, 1.2)  # Non-linear aging factor
        
        for cycle in range(1, cycles + 1):
            # Calculate current State of Health (capacity degradation)
            linear_degradation = 1 - (degradation_rate * cycle / 100)
            nonlinear_factor = np.exp(-capacity_fade_nonlinear * cycle / 1000)
            current_capacity_ratio = linear_degradation * nonlinear_factor
            current_capacity = initial_capacity * max(0.5, current_capacity_ratio)  # Min 50% capacity
            
            # State of Health percentage
            soh = (current_capacity / initial_capacity) * 100
            
            # Remaining Useful Life (cycles until 80% capacity)
            target_capacity = 80.0
            if soh > target_capacity:
                # Estimate remaining cycles using current degradation trend
                cycles_to_target = max(0, (soh - target_capacity) / (degradation_rate / 100))
                rul = min(cycles_to_target, cycles - cycle)
            else:
                rul = 0
                
            # Operating conditions
            ambient_temp = np.random.normal(25, 10)  # Temperature in Celsius
            usage_intensity = np.random.uniform(0.3, 1.0)  # Usage factor
            
            # Voltage measurements (affected by temperature and degradation)
            temp_factor = 1 - (ambient_temp - 25) * 0.002  # Temperature coefficient
            voltage = initial_voltage * cells_in_series * temp_factor * current_capacity_ratio
            voltage += np.random.normal(0, voltage * 0.01)  # Add noise
            
            # Current measurements during charge/discharge
            charge_current = np.random.uniform(10, 50)  # Amperes during charging
            discharge_current = np.random.uniform(20, 100) * usage_intensity
            
            # Internal resistance (increases with degradation)
            base_resistance = 0.1  # Initial resistance in Ohms
            resistance_increase = (1 - current_capacity_ratio) * 0.5
            internal_resistance = base_resistance * (1 + resistance_increase)
            
            # Energy metrics
            energy_charged = current_capacity * voltage / 1000  # kWh
            energy_discharged = energy_charged * np.random.uniform(0.85, 0.95)  # Efficiency loss
            
            # Time-based features
            days_in_use = cycle * np.random.uniform(1, 3)  # Irregular usage
            
            data.append({
                'battery_id': battery_id,
                'cycle': cycle,
                'days_in_use': days_in_use,
                'voltage': voltage,
                'charge_current': charge_current,
                'discharge_current': discharge_current,
                'ambient_temperature': ambient_temp,
                'internal_resistance': internal_resistance,
                'energy_charged': energy_charged,
                'energy_discharged': energy_discharged,
                'usage_intensity': usage_intensity,
                'capacity': current_capacity,
                'soh': soh,  # State of Health (target variable)
                'rul': rul   # Remaining Useful Life (target variable)
            })
            
        return pd.DataFrame(data)
    
    def add_noise_and_anomalies(self, df, noise_level=0.02, anomaly_rate=0.01):
        """
        Add realistic noise and occasional anomalies to the data
        """
        df_noisy = df.copy()
        
        # Add noise to sensor readings
        sensor_columns = ['voltage', 'charge_current', 'discharge_current', 
                         'ambient_temperature', 'internal_resistance']
        
        for col in sensor_columns:
            if col in df_noisy.columns:
                noise = np.random.normal(0, df_noisy[col].std() * noise_level, len(df_noisy))
                df_noisy[col] += noise
                
        # Add occasional anomalies (sensor failures, extreme conditions)
        n_anomalies = int(len(df_noisy) * anomaly_rate)
        anomaly_indices = np.random.choice(df_noisy.index, n_anomalies, replace=False)
        
        for idx in anomaly_indices:
            # Random sensor shows extreme value
            sensor = np.random.choice(sensor_columns)
            if sensor == 'ambient_temperature':
                df_noisy.loc[idx, sensor] = np.random.choice([-10, 50])  # Extreme temperatures
            elif sensor in ['charge_current', 'discharge_current']:
                df_noisy.loc[idx, sensor] *= np.random.uniform(0.1, 0.3)  # Very low current
            else:
                df_noisy.loc[idx, sensor] *= np.random.uniform(2, 5)  # High values
                
        return df_noisy

if __name__ == "__main__":
    # Generate sample data
    generator = BatteryDataGenerator()
    
    print("Generating synthetic EV battery data...")
    battery_data = generator.generate_battery_data(n_batteries=30, cycles_per_battery=800)
    
    # Add realistic noise and anomalies
    battery_data = generator.add_noise_and_anomalies(battery_data)
    
    # Save to CSV
    output_path = "../data/synthetic_battery_data.csv"
    battery_data.to_csv(output_path, index=False)
    
    print(f"Generated {len(battery_data)} data points for {battery_data['battery_id'].nunique()} batteries")
    print(f"Data saved to: {output_path}")
    print(f"Data shape: {battery_data.shape}")
    print("\nData overview:")
    print(battery_data.describe())
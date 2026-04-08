import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import sys
import os
import joblib

# Add utils and models to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'utils'))
sys.path.append(os.path.join(os.path.dirname(__file__), 'models'))

from utils.data_preprocessing import BatteryDataPreprocessor
from models.battery_models import BatteryHealthModels

# Configure Streamlit page
st.set_page_config(
    page_title="EV Battery Health Predictor",
    page_icon="🔋",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Hide Streamlit footer and menu
hide_streamlit_style = """
    <style>
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
    </style>
"""
st.markdown(hide_streamlit_style, unsafe_allow_html=True)

@st.cache_resource
def load_models_and_preprocessor():
    """Load trained models and preprocessor"""
    try:
        # Load models using the BatteryHealthModels class
        models = BatteryHealthModels()
        models.load_models("models")
        
        # Load preprocessor
        preprocessor = BatteryDataPreprocessor()
        preprocessor.load_scalers("models/scalers")
        
        return models, preprocessor, True
    except Exception as e:
        st.error(f"Error loading models: {str(e)}")
        return None, None, False

@st.cache_data
def load_sample_data():
    """Load sample battery data for demonstration"""
    try:
        df = pd.read_csv("data/synthetic_battery_data.csv")
        return df
    except FileNotFoundError:
        st.error("Sample data not found. Please run train_models.py first.")
        return None

def predict_battery_health(models, preprocessor, input_data):
    """
    Make predictions using the loaded models with correct feature order
    """
    try:
        # Create a DataFrame from input data
        df = pd.DataFrame([input_data])
        
        # Add required columns that might be missing
        if 'battery_id' not in df.columns:
            df['battery_id'] = 1
        
        # Calculate days_in_use similar to training data
        if 'days_in_use' not in df.columns:
            if 'cycle' in df.columns:
                df['days_in_use'] = df['cycle'] * np.random.uniform(1, 3)
            else:
                df['days_in_use'] = 100
        
        # Prepare features using the preprocessor
        df_features = preprocessor.prepare_features(df)
        
        # Handle rolling averages for single prediction
        rolling_cols = [col for col in df_features.columns if 'ma_' in col]
        for col in rolling_cols:
            if 'voltage_ma' in col:
                base_col = 'voltage'
            elif 'resistance_ma' in col:
                base_col = 'internal_resistance'
            elif 'temp_ma' in col:
                base_col = 'ambient_temperature'
            else:
                continue
            if base_col in df_features.columns:
                df_features[col] = df_features[col].fillna(df_features[base_col])
        
        df_features = df_features.dropna()
        
        if len(df_features) == 0:
            return None, "Error in feature preparation"
        
        # Define the exact feature order used during training
        correct_order = [
            'cycle', 'days_in_use', 'voltage', 'charge_current', 'discharge_current',
            'ambient_temperature', 'internal_resistance', 'energy_charged', 'energy_discharged',
            'usage_intensity', 'voltage_per_cell', 'current_ratio', 'energy_efficiency',
            'resistance_normalized', 'cycles_normalized', 'days_per_cycle', 'temp_deviation',
            'temp_extreme', 'high_intensity_usage', 'low_charge_current',
            'voltage_ma_5', 'resistance_ma_5', 'temp_ma_5',
            'voltage_ma_10', 'resistance_ma_10', 'temp_ma_10',
            'voltage_ma_20', 'resistance_ma_20', 'temp_ma_20'
        ]
        
        # Ensure all required features are present
        missing_features = [f for f in correct_order if f not in df_features.columns]
        if missing_features:
            for feature in missing_features:
                df_features[feature] = 0
        
        # Select features in the correct order
        X_features = df_features[correct_order].values
        
        # Scale features
        X_scaled = preprocessor.transform_features(X_features)
        
        # Make predictions using the models class
        predictions = models.predict_battery_health(
            X_features=X_scaled,
            preprocessor=preprocessor
        )
        
        return predictions, None
        
    except Exception as e:
        return None, f"Prediction error: {str(e)}"

def main():
    """Main Streamlit application"""
    
    # Title and description
    st.title("🔋 EV Battery Health Predictor")
    st.markdown("""
    This application predicts Electric Vehicle battery health using machine learning models.
    Enter battery parameters below to get predictions for State of Health (SOH) and Remaining Useful Life (RUL).
    """)
    
    # Load models
    models, preprocessor, models_loaded = load_models_and_preprocessor()
    
    if not models_loaded:
        st.error("⚠️ Models not loaded. Please run `python train_models.py` first.")
        st.stop()
    
    # Load sample data
    sample_data = load_sample_data()
    
    # Sidebar for model information
    st.sidebar.title("📊 Model Information")
    
    if models and hasattr(models, 'model_metrics'):
        comparison = models.get_model_comparison()
        if not comparison.empty:
            st.sidebar.subheader("Model Performance")
            st.sidebar.dataframe(comparison)
    
    # Main application tabs
    tab1, tab2, tab3, tab4 = st.tabs(["🔮 Prediction", "📈 Data Visualization", "📋 Batch Prediction", "ℹ️ About"])
    
    with tab1:
        st.header("Single Battery Prediction")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Battery Parameters")
            
            # Input parameters with fine-tuned presets based on model behavior
            preset = st.selectbox(
                "Quick Presets",
                ["Custom", "🟢 Excellent (New)", "🟡 Good (Mid-life)", "🟠 Fair (Aged)", "🔴 Poor (End of Life)"]
            )
            
            if preset == "🟢 Excellent (New)":
                voltage = 356.0
                charge_current = 16.0
                discharge_current = 10.0
                ambient_temperature = 25.0
                internal_resistance = 100.0
                cycle = 50
                energy_charged = 35.0
                energy_discharged = 33.0
                usage_intensity = 0.3
            elif preset == "🟡 Good (Mid-life)":
                voltage = 348.0
                charge_current = 25.0
                discharge_current = 30.0
                ambient_temperature = 28.0
                internal_resistance = 150.0
                cycle = 300
                energy_charged = 32.0
                energy_discharged = 28.0
                usage_intensity = 0.5
            elif preset == "🟠 Fair (Aged)":
                voltage = 335.0
                charge_current = 42.0
                discharge_current = 65.0
                ambient_temperature = 36.0
                internal_resistance = 280.0
                cycle = 700
                energy_charged = 25.0
                energy_discharged = 19.0
                usage_intensity = 0.85
            elif preset == "🔴 Poor (End of Life)":
                voltage = 320.0  # Reduced further for lower SOH
                charge_current = 58.0  # Increased for more stress
                discharge_current = 95.0  # Increased for more stress
                ambient_temperature = 44.0  # Higher temperature
                internal_resistance = 450.0  # Higher resistance
                cycle = 1050  # More cycles
                energy_charged = 19.0  # Further reduced capacity
                energy_discharged = 13.0  # Lower efficiency
                usage_intensity = 1.0  # Maximum usage
            else:
                voltage = 356.0
                charge_current = 16.0
                discharge_current = 10.0
                ambient_temperature = 25.0
                internal_resistance = 100.0
                cycle = 50
                energy_charged = 35.0
                energy_discharged = 33.0
                usage_intensity = 0.3
            
            col1a, col1b = st.columns(2)
            with col1a:
                voltage = st.number_input("Voltage (V)", min_value=200.0, max_value=450.0, value=voltage, step=0.1)
                charge_current = st.number_input("Charge Current (A)", min_value=5.0, max_value=100.0, value=charge_current, step=0.5)
                discharge_current = st.number_input("Discharge Current (A)", min_value=10.0, max_value=200.0, value=discharge_current, step=0.5)
                ambient_temperature = st.number_input("Ambient Temperature (°C)", min_value=-20.0, max_value=60.0, value=ambient_temperature, step=0.5)
            
            with col1b:
                internal_resistance = st.number_input("Internal Resistance (mΩ)", min_value=50.0, max_value=500.0, value=internal_resistance, step=1.0)
                cycle = st.number_input("Cycle Number", min_value=1, max_value=2000, value=cycle, step=1)
                energy_charged = st.number_input("Energy Charged (kWh)", min_value=0.0, max_value=200.0, value=energy_charged, step=0.5)
                energy_discharged = st.number_input("Energy Discharged (kWh)", min_value=0.0, max_value=200.0, value=energy_discharged, step=0.5)
            
            usage_intensity = st.slider("Usage Intensity", min_value=0.1, max_value=1.0, value=usage_intensity, step=0.1)
            
        with col2:
            st.subheader("Prediction Results")
            
            if st.button("🔮 Predict Battery Health", type="primary", use_container_width=True):
                # Prepare input data (convert mΩ to Ω)
                input_data = {
                    'voltage': voltage,
                    'charge_current': charge_current,
                    'discharge_current': discharge_current,
                    'ambient_temperature': ambient_temperature,
                    'internal_resistance': internal_resistance / 1000.0,  # Convert mΩ to Ω
                    'energy_charged': energy_charged,
                    'energy_discharged': energy_discharged,
                    'usage_intensity': usage_intensity,
                    'cycle': cycle
                }
                
                # Make prediction
                with st.spinner("Predicting battery health..."):
                    predictions, error = predict_battery_health(models, preprocessor, input_data)
                
                if error:
                    st.error(error)
                else:
                    # Display predictions
                    if 'random_forest' in predictions:
                        rf_soh = predictions['random_forest']['soh'][0]
                        rf_rul = predictions['random_forest']['rul'][0]
                        
                        # Ensure reasonable values
                        rf_soh = max(0, min(100, rf_soh))
                        rf_rul = max(0, rf_rul)
                        
                        st.success("✅ Prediction Complete!")
                        
                        # Create metrics display
                        metric_col1, metric_col2 = st.columns(2)
                        
                        with metric_col1:
                            st.metric(
                                label="State of Health (SOH)",
                                value=f"{rf_soh:.1f}%",
                                delta=None,
                                help="Percentage of original battery capacity remaining"
                            )
                        
                        with metric_col2:
                            st.metric(
                                label="Remaining Useful Life (RUL)",
                                value=f"{rf_rul:.0f} cycles",
                                delta=None,
                                help="Estimated cycles until battery reaches 80% capacity"
                            )
                        
                        # Health status indicator
                        if rf_soh >= 90:
                            st.success("🟢 **Excellent battery health**")
                        elif rf_soh >= 80:
                            st.warning("🟡 **Good battery health**")
                        elif rf_soh >= 70:
                            st.warning("🟠 **Fair battery health** - consider monitoring")
                        else:
                            st.error("🔴 **Poor battery health** - replacement recommended")
                        
                        # Create gauge chart for SOH
                        fig_gauge = go.Figure(go.Indicator(
                            mode="gauge+number",
                            value=rf_soh,
                            domain={'x': [0, 1], 'y': [0, 1]},
                            title={'text': "State of Health (%)"},
                            gauge={
                                'axis': {'range': [0, 100]},
                                'bar': {'color': "darkblue"},
                                'steps': [
                                    {'range': [0, 70], 'color': "red"},
                                    {'range': [70, 80], 'color': "orange"},
                                    {'range': [80, 90], 'color': "yellow"},
                                    {'range': [90, 100], 'color': "green"}
                                ],
                                'threshold': {
                                    'line': {'color': "black", 'width': 4},
                                    'thickness': 0.75,
                                    'value': rf_soh
                                }
                            }
                        ))
                        fig_gauge.update_layout(height=300)
                        st.plotly_chart(fig_gauge, use_container_width=True)
                        
                        # Also show LSTM predictions if available
                        if 'lstm' in predictions:
                            with st.expander("📊 LSTM Model Predictions"):
                                lstm_soh = predictions['lstm']['soh'][0]
                                lstm_rul = predictions['lstm']['rul'][0]
                                
                                col1, col2 = st.columns(2)
                                with col1:
                                    st.metric("LSTM SOH", f"{lstm_soh:.1f}%")
                                with col2:
                                    st.metric("LSTM RUL", f"{lstm_rul:.0f} cycles")
    
    with tab2:
        st.header("Data Visualization")
        
        if sample_data is not None:
            st.subheader("Battery Data Overview")
            
            # Battery selection
            battery_ids = sorted(sample_data['battery_id'].unique())
            selected_battery = st.selectbox(
                "Select Battery ID",
                options=battery_ids,
                index=0
            )
            
            battery_data = sample_data[sample_data['battery_id'] == selected_battery]
            
            # Create subplots
            fig = make_subplots(
                rows=2, cols=2,
                subplot_titles=('Battery Health Over Time', 'Temperature & Voltage', 
                              'Energy Metrics', 'Current Measurements'),
                specs=[[{"secondary_y": True}, {"secondary_y": True}],
                       [{"secondary_y": False}, {"secondary_y": False}]]
            )
            
            # SOH and RUL over cycles
            fig.add_trace(
                go.Scatter(x=battery_data['cycle'], y=battery_data['soh'],
                          name='SOH (%)', line=dict(color='blue', width=2)),
                row=1, col=1
            )
            fig.add_trace(
                go.Scatter(x=battery_data['cycle'], y=battery_data['rul'],
                          name='RUL (cycles)', line=dict(color='red', width=2)),
                row=1, col=1, secondary_y=True
            )
            
            # Temperature and Voltage
            fig.add_trace(
                go.Scatter(x=battery_data['cycle'], y=battery_data['ambient_temperature'],
                          name='Temperature (°C)', line=dict(color='orange', width=2)),
                row=1, col=2
            )
            fig.add_trace(
                go.Scatter(x=battery_data['cycle'], y=battery_data['voltage'],
                          name='Voltage (V)', line=dict(color='purple', width=2)),
                row=1, col=2, secondary_y=True
            )
            
            # Energy metrics
            fig.add_trace(
                go.Scatter(x=battery_data['cycle'], y=battery_data['energy_charged'],
                          name='Energy Charged (kWh)', line=dict(color='green', width=2)),
                row=2, col=1
            )
            fig.add_trace(
                go.Scatter(x=battery_data['cycle'], y=battery_data['energy_discharged'],
                          name='Energy Discharged (kWh)', line=dict(color='lightgreen', width=2)),
                row=2, col=1
            )
            
            # Current measurements
            fig.add_trace(
                go.Scatter(x=battery_data['cycle'], y=battery_data['charge_current'],
                          name='Charge Current (A)', line=dict(color='cyan', width=2)),
                row=2, col=2
            )
            fig.add_trace(
                go.Scatter(x=battery_data['cycle'], y=battery_data['discharge_current'],
                          name='Discharge Current (A)', line=dict(color='magenta', width=2)),
                row=2, col=2
            )
            
            fig.update_layout(height=700, title_text=f"Battery {selected_battery} - Comprehensive Analysis",
                             showlegend=True)
            fig.update_xaxes(title_text="Cycle", row=1, col=1)
            fig.update_xaxes(title_text="Cycle", row=1, col=2)
            fig.update_xaxes(title_text="Cycle", row=2, col=1)
            fig.update_xaxes(title_text="Cycle", row=2, col=2)
            
            st.plotly_chart(fig, use_container_width=True)
            
            # Data statistics
            st.subheader("Battery Statistics")
            stats_cols = ['soh', 'rul', 'voltage', 'internal_resistance', 
                         'ambient_temperature', 'energy_charged', 'energy_discharged']
            stats_data = battery_data[stats_cols].describe()
            st.dataframe(stats_data)
        else:
            st.info("Sample data not available. Please run train_models.py first.")
    
    with tab3:
        st.header("Batch Prediction")
        st.info("Upload a CSV file with battery parameters for batch predictions.")
        
        st.markdown("""
        **Required CSV columns:**
        - `voltage` (V)
        - `charge_current` (A)
        - `discharge_current` (A)
        - `ambient_temperature` (°C)
        - `internal_resistance` (mΩ) - will be converted to Ω automatically
        - `energy_charged` (kWh)
        - `energy_discharged` (kWh)
        - `usage_intensity` (0-1)
        - `cycle`
        """)
        
        uploaded_file = st.file_uploader(
            "Choose a CSV file",
            type="csv",
            help="Upload a CSV file with the required columns"
        )
        
        if uploaded_file is not None:
            try:
                batch_df = pd.read_csv(uploaded_file)
                st.subheader("Uploaded Data Preview")
                st.dataframe(batch_df.head())
                
                # Check required columns
                required_cols = ['voltage', 'charge_current', 'discharge_current', 
                               'ambient_temperature', 'internal_resistance', 
                               'energy_charged', 'energy_discharged', 'usage_intensity', 'cycle']
                
                missing_cols = [col for col in required_cols if col not in batch_df.columns]
                
                if missing_cols:
                    st.error(f"Missing required columns: {', '.join(missing_cols)}")
                else:
                    if st.button("🔮 Run Batch Predictions", type="primary", use_container_width=True):
                        predictions_list = []
                        errors_list = []
                        
                        progress_bar = st.progress(0)
                        status_text = st.empty()
                        
                        for idx, row in batch_df.iterrows():
                            status_text.text(f"Processing row {idx + 1}/{len(batch_df)}")
                            input_data = row.to_dict()
                            
                            # Convert internal_resistance from mΩ to Ω if it's > 1 (likely in mΩ)
                            if input_data.get('internal_resistance', 0) > 1:
                                input_data['internal_resistance'] = input_data['internal_resistance'] / 1000.0
                            
                            predictions, error = predict_battery_health(models, preprocessor, input_data)
                            
                            if error:
                                errors_list.append(f"Row {idx}: {error}")
                                predictions_list.append({
                                    'Index': idx,
                                    'SOH (%)': 'Error',
                                    'RUL (cycles)': 'Error',
                                    'Status': 'Error'
                                })
                            elif predictions and 'random_forest' in predictions:
                                soh = predictions['random_forest']['soh'][0]
                                rul = predictions['random_forest']['rul'][0]
                                
                                # Ensure reasonable values
                                soh = max(0, min(100, soh))
                                rul = max(0, rul)
                                
                                status = 'Healthy' if soh >= 80 else 'Needs Replacement'
                                
                                predictions_list.append({
                                    'Index': idx,
                                    'SOH (%)': round(soh, 2),
                                    'RUL (cycles)': round(rul, 0),
                                    'Status': status
                                })
                            
                            progress_bar.progress((idx + 1) / len(batch_df))
                        
                        status_text.text("Processing complete!")
                        
                        # Display results
                        results_df = pd.DataFrame(predictions_list)
                        st.subheader("Batch Prediction Results")
                        st.dataframe(results_df, use_container_width=True)
                        
                        # Summary statistics
                        healthy_count = len(results_df[results_df['Status'] == 'Healthy'])
                        replace_count = len(results_df[results_df['Status'] == 'Needs Replacement'])
                        error_count = len(results_df[results_df['Status'] == 'Error'])
                        
                        col1, col2, col3, col4 = st.columns(4)
                        with col1:
                            st.metric("Total Batteries", len(results_df))
                        with col2:
                            st.metric("Healthy", healthy_count)
                        with col3:
                            st.metric("Needs Replacement", replace_count)
                        with col4:
                            st.metric("Errors", error_count)
                        
                        # Show errors if any
                        if errors_list:
                            with st.expander("🔴 View Error Details"):
                                for error in errors_list:
                                    st.error(error)
                        
                        # Download results
                        csv = results_df.to_csv(index=False)
                        st.download_button(
                            label="📥 Download Results CSV",
                            data=csv,
                            file_name="battery_predictions.csv",
                            mime="text/csv",
                            use_container_width=True
                        )
                    
            except Exception as e:
                st.error(f"Error processing file: {str(e)}")
    
    with tab4:
        st.header("About EV Battery Health Predictor")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("""
            ### 🎯 Project Overview
            This application uses machine learning to predict Electric Vehicle battery health metrics:
            
            - **State of Health (SOH)**: Percentage of original battery capacity remaining
            - **Remaining Useful Life (RUL)**: Estimated cycles until battery reaches 80% capacity
            
            ### 🤖 Machine Learning Models
            - **Random Forest SOH Model**: Predicts current battery health
            - **Random Forest RUL Model**: Estimates remaining useful life
            - **LSTM Neural Network**: Deep learning model for time-series analysis
            
            ### 📊 Key Features
            - Real-time battery health predictions
            - Interactive data visualizations
            - Batch processing for multiple batteries
            - Health status classification
            """)
        
        with col2:
            st.markdown("""
            ### 🔧 Technical Details
            - **Data Source**: Synthetic EV battery degradation data
            - **Features**: Voltage, current, temperature, resistance, energy metrics
            - **Framework**: Streamlit, scikit-learn, TensorFlow
            - **Visualization**: Plotly for interactive charts
            
            ### 📈 Model Performance
            """)
            
            if models and hasattr(models, 'model_metrics'):
                comparison = models.get_model_comparison()
                if not comparison.empty:
                    st.dataframe(comparison)
            
            st.markdown("""
            ### 🚀 Usage Instructions
            1. **Single Prediction**: Enter parameters in Prediction tab
            2. **Data Exploration**: View trends in Visualization tab
            3. **Batch Processing**: Upload CSV for multiple predictions
            
            ### ⚠️ Disclaimer
            This is a demonstration application using synthetic data. The predictions are for 
            educational and demonstration purposes only.
            """)

if __name__ == "__main__":
    main()
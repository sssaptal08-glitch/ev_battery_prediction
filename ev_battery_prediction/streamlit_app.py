import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import sys
import os

# Add utils and models to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'utils'))
sys.path.append(os.path.join(os.path.dirname(__file__), 'models'))

from data_preprocessing import BatteryDataPreprocessor
from battery_models import BatteryHealthModels

# Configure Streamlit page
st.set_page_config(
    page_title="EV Battery Health Predictor",
    page_icon="🔋",
    layout="wide",
    initial_sidebar_state="expanded"
)

@st.cache_resource
def load_models_and_preprocessor():
    """Load trained models and preprocessor"""
    try:
        # Load models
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
    """Make predictions using the loaded models"""
    try:
        # Create a DataFrame from input data
        df = pd.DataFrame([input_data])
        
        # Add required columns that might be missing
        required_cols = ['battery_id', 'cycle', 'days_in_use']
        for col in required_cols:
            if col not in df.columns:
                if col == 'battery_id':
                    df[col] = 1
                elif col == 'cycle':
                    df[col] = input_data.get('cycle', 100)
                elif col == 'days_in_use':
                    df[col] = input_data.get('cycle', 100) * 2
        
        # Prepare features
        df_features = preprocessor.prepare_features(df)
        df_features = df_features.dropna()
        
        if len(df_features) == 0:
            return None, "Error in feature preparation"
        
        # Select feature columns (same as used in training)
        feature_cols = [col for col in df_features.columns 
                       if col not in ['battery_id', 'soh', 'rul', 'capacity']]
        
        X_features = df_features[feature_cols].values
        
        # Scale features
        X_scaled = preprocessor.transform_features(X_features)
        
        # Make predictions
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
            
            # Input parameters
            voltage = st.number_input("Voltage (V)", min_value=200.0, max_value=400.0, value=355.2, step=0.1)
            charge_current = st.number_input("Charge Current (A)", min_value=5.0, max_value=60.0, value=30.0, step=0.5)
            discharge_current = st.number_input("Discharge Current (A)", min_value=10.0, max_value=120.0, value=60.0, step=0.5)
            ambient_temperature = st.number_input("Ambient Temperature (°C)", min_value=-20.0, max_value=60.0, value=25.0, step=0.5)
            internal_resistance = st.number_input("Internal Resistance (Ω)", min_value=0.05, max_value=0.5, value=0.12, step=0.01)
            cycle = st.number_input("Cycle Number", min_value=1, max_value=1000, value=100, step=1)
            
            st.subheader("Energy Metrics")
            energy_charged = st.number_input("Energy Charged (kWh)", min_value=10.0, max_value=100.0, value=35.5, step=0.5)
            energy_discharged = st.number_input("Energy Discharged (kWh)", min_value=10.0, max_value=100.0, value=32.0, step=0.5)
            usage_intensity = st.slider("Usage Intensity", min_value=0.1, max_value=1.0, value=0.6, step=0.1)
            
        with col2:
            st.subheader("Prediction Results")
            
            if st.button("🔮 Predict Battery Health", type="primary"):
                # Prepare input data
                input_data = {
                    'voltage': voltage,
                    'charge_current': charge_current,
                    'discharge_current': discharge_current,
                    'ambient_temperature': ambient_temperature,
                    'internal_resistance': internal_resistance,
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
                        
                        st.success("✅ Prediction Complete!")
                        
                        # Create metrics display
                        metric_col1, metric_col2 = st.columns(2)
                        
                        with metric_col1:
                            st.metric(
                                label="State of Health (SOH)",
                                value=f"{rf_soh:.1f}%",
                                help="Percentage of original battery capacity remaining"
                            )
                        
                        with metric_col2:
                            st.metric(
                                label="Remaining Useful Life (RUL)",
                                value=f"{rf_rul:.0f} cycles",
                                help="Estimated cycles until battery reaches 80% capacity"
                            )
                        
                        # Health status indicator
                        if rf_soh >= 90:
                            st.success("🟢 Excellent battery health")
                        elif rf_soh >= 80:
                            st.warning("🟡 Good battery health")
                        elif rf_soh >= 70:
                            st.warning("🟠 Fair battery health - consider monitoring")
                        else:
                            st.error("🔴 Poor battery health - replacement recommended")
                        
                        # Create gauge chart for SOH
                        fig_gauge = go.Figure(go.Indicator(
                            mode="gauge+number+delta",
                            value=rf_soh,
                            domain={'x': [0, 1], 'y': [0, 1]},
                            title={'text': "State of Health (%)"},
                            gauge={
                                'axis': {'range': [None, 100]},
                                'bar': {'color': "darkblue"},
                                'steps': [
                                    {'range': [0, 50], 'color': "lightgray"},
                                    {'range': [50, 80], 'color': "yellow"},
                                    {'range': [80, 100], 'color': "lightgreen"}
                                ],
                                'threshold': {
                                    'line': {'color': "red", 'width': 4},
                                    'thickness': 0.75,
                                    'value': 90
                                }
                            }
                        ))
                        fig_gauge.update_layout(height=300)
                        st.plotly_chart(fig_gauge, use_container_width=True)
    
    with tab2:
        st.header("Data Visualization")
        
        if sample_data is not None:
            st.subheader("Battery Data Overview")
            
            # Battery selection
            selected_battery = st.selectbox(
                "Select Battery ID",
                options=sorted(sample_data['battery_id'].unique()),
                index=0
            )
            
            battery_data = sample_data[sample_data['battery_id'] == selected_battery]
            
            # Create subplots
            fig = make_subplots(
                rows=2, cols=2,
                subplot_titles=('Battery Health Over Time', 'Temperature & Voltage', 
                              'Energy Metrics', 'Current Measurements'),
                specs=[
                    [{"secondary_y": True}, {"secondary_y": True}],
                    [{"secondary_y": False}, {"secondary_y": False}]
                ]
            )
            
            # SOH and RUL over cycles
            fig.add_trace(
                go.Scatter(x=battery_data['cycle'], y=battery_data['soh'],
                          name='SOH (%)', line=dict(color='blue')),
                row=1, col=1
            )
            fig.add_trace(
                go.Scatter(x=battery_data['cycle'], y=battery_data['rul'],
                          name='RUL (cycles)', line=dict(color='red')),
                row=1, col=1, secondary_y=True
            )
            
            # Temperature and Voltage
            fig.add_trace(
                go.Scatter(x=battery_data['cycle'], y=battery_data['ambient_temperature'],
                          name='Temperature (°C)', line=dict(color='orange')),
                row=1, col=2
            )
            fig.add_trace(
                go.Scatter(x=battery_data['cycle'], y=battery_data['voltage'],
                          name='Voltage (V)', line=dict(color='purple')),
                row=1, col=2, secondary_y=True
            )
            
            # Energy metrics
            fig.add_trace(
                go.Scatter(x=battery_data['cycle'], y=battery_data['energy_charged'],
                          name='Energy Charged (kWh)', line=dict(color='green')),
                row=2, col=1
            )
            fig.add_trace(
                go.Scatter(x=battery_data['cycle'], y=battery_data['energy_discharged'],
                          name='Energy Discharged (kWh)', line=dict(color='lightgreen')),
                row=2, col=1
            )
            
            # Current measurements
            fig.add_trace(
                go.Scatter(x=battery_data['cycle'], y=battery_data['charge_current'],
                          name='Charge Current (A)', line=dict(color='cyan')),
                row=2, col=2
            )
            fig.add_trace(
                go.Scatter(x=battery_data['cycle'], y=battery_data['discharge_current'],
                          name='Discharge Current (A)', line=dict(color='magenta')),
                row=2, col=2
            )
            
            fig.update_layout(height=700, title_text=f"Battery {selected_battery} - Comprehensive Analysis")
            st.plotly_chart(fig, use_container_width=True)
            
            # Data statistics
            st.subheader("Battery Statistics")
            stats_data = battery_data[['soh', 'rul', 'voltage', 'internal_resistance', 
                                     'ambient_temperature', 'energy_charged']].describe()
            st.dataframe(stats_data)
        else:
            st.info("Sample data not available. Please run train_models.py first.")
    
    with tab3:
        st.header("Batch Prediction")
        st.info("Upload a CSV file with battery parameters for batch predictions.")
        
        uploaded_file = st.file_uploader(
            "Choose a CSV file",
            type="csv",
            help="CSV should contain columns: voltage, charge_current, discharge_current, ambient_temperature, internal_resistance, energy_charged, energy_discharged, usage_intensity, cycle"
        )
        
        if uploaded_file is not None:
            try:
                batch_df = pd.read_csv(uploaded_file)
                st.subheader("Uploaded Data Preview")
                st.dataframe(batch_df.head())
                
                if st.button("🔮 Run Batch Predictions"):
                    predictions_list = []
                    
                    progress_bar = st.progress(0)
                    
                    for idx, row in batch_df.iterrows():
                        input_data = row.to_dict()
                        predictions, error = predict_battery_health(models, preprocessor, input_data)
                        
                        if predictions and 'random_forest' in predictions:
                            predictions_list.append({
                                'Index': idx,
                                'SOH (%)': predictions['random_forest']['soh'][0],
                                'RUL (cycles)': predictions['random_forest']['rul'][0]
                            })
                        else:
                            predictions_list.append({
                                'Index': idx,
                                'SOH (%)': 'Error',
                                'RUL (cycles)': 'Error'
                            })
                        
                        progress_bar.progress((idx + 1) / len(batch_df))
                    
                    # Display results
                    results_df = pd.DataFrame(predictions_list)
                    st.subheader("Batch Prediction Results")
                    st.dataframe(results_df)
                    
                    # Download results
                    csv = results_df.to_csv(index=False)
                    st.download_button(
                        label="📥 Download Results",
                        data=csv,
                        file_name="battery_predictions.csv",
                        mime="text/csv"
                    )
                    
            except Exception as e:
                st.error(f"Error processing file: {str(e)}")
    
    with tab4:
        st.header("About EV Battery Health Predictor")
        
        st.markdown("""
        ### 🎯 Project Overview
        This application uses machine learning to predict Electric Vehicle battery health metrics:
        - **State of Health (SOH)**: Percentage of original battery capacity remaining
        - **Remaining Useful Life (RUL)**: Estimated cycles until battery reaches 80% capacity
        
        ### 🤖 Machine Learning Models
        - **Random Forest**: Tree-based ensemble method for robust predictions
        - **LSTM Neural Network**: Deep learning model for time-series analysis
        
        ### 📊 Key Features
        - Real-time battery health predictions
        - Interactive data visualizations
        - Batch processing capabilities
        - Model performance metrics
        
        ### 🔧 Technical Details
        - **Data**: Synthetic EV battery degradation data
        - **Features**: Voltage, current, temperature, resistance, energy metrics
        - **Framework**: Streamlit, TensorFlow, scikit-learn
        
        ### 📈 Model Performance
        """)
        
        if models and hasattr(models, 'model_metrics'):
            comparison = models.get_model_comparison()
            if not comparison.empty:
                st.dataframe(comparison)
        
        st.markdown("""
        ### 🚀 Usage Instructions
        1. **Single Prediction**: Enter battery parameters in the Prediction tab
        2. **Data Exploration**: View battery trends in the Visualization tab
        3. **Batch Processing**: Upload CSV files for multiple predictions
        
        ### ⚠️ Disclaimer
        This is a demonstration application using synthetic data. For production use, 
        models should be trained on real battery data and validated extensively.
        """)

if __name__ == "__main__":
    main()
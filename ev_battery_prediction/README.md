# EV Battery Health Prediction using Machine Learning

A comprehensive machine learning application that predicts Electric Vehicle (EV) battery health metrics including State of Health (SOH) and Remaining Useful Life (RUL) using advanced ML models and an interactive web interface.

## 🔋 Overview

This project implements multiple machine learning models to predict battery degradation patterns and health metrics:

- **State of Health (SOH)**: Percentage of original battery capacity remaining
- **Remaining Useful Life (RUL)**: Estimated cycles until battery reaches 80% capacity

## 🚀 Features

- **Multiple ML Models**: Random Forest and LSTM neural networks for robust predictions
- **Interactive Web Interface**: User-friendly Streamlit dashboard
- **Real-time Predictions**: Instant battery health assessment
- **Data Visualization**: Comprehensive battery performance charts
- **Batch Processing**: Upload CSV files for multiple predictions
- **Model Performance Metrics**: Detailed accuracy statistics

## 🛠️ Technology Stack

- **Python 3.11+**
- **Machine Learning**: scikit-learn, TensorFlow/Keras
- **Web Interface**: Streamlit
- **Data Processing**: pandas, NumPy
- **Visualization**: Plotly, Matplotlib, Seaborn
- **Model Persistence**: joblib

## 📋 Installation

1. **Clone or download the project files**
   ```bash
   # Navigate to the project directory
   cd ev_battery_prediction
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

## 🎯 Usage

### 1. Train the Models

First, generate synthetic data and train the ML models:

```bash
python train_models.py
```

This will:
- Generate 24,000 synthetic battery data points from 30 batteries
- Train Random Forest and LSTM models
- Save trained models and scalers
- Create performance visualizations

**Expected Output:**
```
=== EV Battery Health Prediction - Model Training ===
Loading synthetic battery data...
Loaded 24000 data points from 30 batteries

=== Training Random Forest Models ===
Random Forest SOH - RMSE: 0.0054, MAE: 0.0017, R²: 0.9997
Random Forest RUL - RMSE: 0.0190, MAE: 0.0013, R²: 0.9973

=== Training LSTM Models ===
LSTM SOH - RMSE: 0.0248, MAE: 0.0145, R²: 0.9935
LSTM RUL - RMSE: 0.0727, MAE: 0.0199, R²: 0.9580

=== Training Complete ===
```

### 2. Launch the Web Application

```bash
streamlit run streamlit_app.py
```

The application will open in your browser at `http://localhost:8501`

### 3. Using the Web Interface

#### **🔮 Prediction Tab**
- Enter battery parameters (voltage, current, temperature, etc.)
- Click "Predict Battery Health" for instant results
- View SOH percentage and RUL cycles
- Interactive gauge chart for battery health status

#### **📈 Data Visualization Tab**
- Select different battery IDs
- View comprehensive charts showing:
  - Battery health degradation over time
  - Temperature and voltage trends
  - Energy charging/discharging patterns
  - Current measurements
- Statistical summaries of battery data

#### **📋 Batch Prediction Tab**
- Upload CSV files with multiple battery records
- Get predictions for all batteries at once
- Download results as CSV file

#### **ℹ️ About Tab**
- Project information and technical details
- Model performance metrics
- Usage instructions

## 📊 Model Performance

| Model | Metric | SOH | RUL |
|-------|--------|-----|-----|
| **Random Forest** | RMSE | 0.0054 | 0.0190 |
|  | MAE | 0.0017 | 0.0013 |
|  | R² | 0.9997 | 0.9973 |
| **LSTM** | RMSE | 0.0248 | 0.0727 |
|  | MAE | 0.0145 | 0.0199 |
|  | R² | 0.9935 | 0.9580 |

## 📁 Project Structure

```
ev_battery_prediction/
├── data/
│   └── synthetic_battery_data.csv      # Generated training data
├── models/
│   ├── rf_soh_model.joblib            # Random Forest SOH model
│   ├── rf_rul_model.joblib            # Random Forest RUL model
│   ├── lstm_model.h5                  # LSTM neural network model
│   ├── model_metrics.joblib           # Model performance metrics
│   └── scalers/                       # Feature and target scalers
├── plots/
│   ├── model_comparison.png           # Model performance comparison
│   ├── feature_importance.png         # Feature importance analysis
│   └── lstm_training_history.png      # LSTM training curves
├── utils/
│   ├── data_generator.py              # Synthetic data generation
│   └── data_preprocessing.py          # Data preprocessing pipeline
├── models/
│   └── battery_models.py              # ML model implementations
├── train_models.py                    # Model training script
├── streamlit_app.py                   # Web application
├── requirements.txt                   # Python dependencies
└── README.md                          # This file
```

## 🔬 Key Features Explained

### **Synthetic Data Generation**
- Realistic battery degradation patterns
- Multiple operating conditions (temperature, usage patterns)
- Capacity fade modeling with non-linear aging factors
- Noise and anomaly injection for robustness

### **Feature Engineering**
- Derived features: voltage per cell, current ratios, energy efficiency
- Temporal features: cycles normalized, days per cycle
- Rolling averages for trend analysis
- Temperature and usage pattern indicators

### **Model Architecture**

#### Random Forest
- 100 trees with max depth 15
- Feature importance analysis
- Robust to outliers and missing values

#### LSTM Neural Network
- 2-layer LSTM with dropout (64 → 32 units)
- Dense output layer for regression
- Early stopping and learning rate reduction
- Sequence length: 10 time steps

## 📈 Input Parameters

| Parameter | Description | Range | Unit |
|-----------|-------------|--------|------|
| **Voltage** | Pack voltage | 200-400 | V |
| **Charge Current** | Charging current | 5-60 | A |
| **Discharge Current** | Discharging current | 10-120 | A |
| **Temperature** | Ambient temperature | -20 to 60 | °C |
| **Internal Resistance** | Battery impedance | 0.05-0.5 | Ω |
| **Cycle Number** | Charge-discharge cycles | 1-1000 | cycles |
| **Energy Charged** | Energy input | 10-100 | kWh |
| **Energy Discharged** | Energy output | 10-100 | kWh |
| **Usage Intensity** | Usage factor | 0.1-1.0 | - |

## 🎯 Output Metrics

### State of Health (SOH)
- **Range**: 50-100%
- **Interpretation**: 
  - 90-100%: Excellent health 🟢
  - 80-89%: Good health 🟡
  - 70-79%: Fair health 🟠
  - <70%: Poor health 🔴

### Remaining Useful Life (RUL)
- **Range**: 0-800 cycles
- **Definition**: Cycles until battery reaches 80% capacity
- **Zero value**: Battery already below 80% capacity

## ⚠️ Important Notes

1. **Synthetic Data**: This project uses generated data for demonstration. Real-world applications require actual battery data.

2. **Model Validation**: Models should be extensively validated on real battery data before production use.

3. **Safety Considerations**: Battery health predictions should not be the sole basis for safety-critical decisions.

4. **Update Frequency**: Models should be retrained periodically with new data to maintain accuracy.

## 🔧 Customization

### Adding New Features
1. Modify `data_preprocessing.py` to include new features
2. Retrain models with updated feature set
3. Update the Streamlit interface input forms

### Using Real Data
1. Replace synthetic data generation with real data loading
2. Adjust preprocessing pipeline for actual data format
3. Validate model performance on real data

### Model Tuning
1. Modify hyperparameters in `battery_models.py`
2. Experiment with different architectures
3. Use cross-validation for robust evaluation

## 📞 Support

For questions or issues:
1. Check the console output for error messages
2. Verify all dependencies are installed correctly
3. Ensure models are trained before running the web app

## 🏆 Achievements

- ✅ High-accuracy predictions (R² > 0.99 for Random Forest)
- ✅ User-friendly web interface
- ✅ Comprehensive visualization capabilities
- ✅ Batch processing functionality
- ✅ Robust feature engineering pipeline
- ✅ Multiple model comparison

---

**Built with ❤️ using Python, scikit-learn, TensorFlow, and Streamlit**
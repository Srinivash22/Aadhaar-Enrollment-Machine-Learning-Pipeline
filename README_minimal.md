# Aadhaar ML Pipeline

Complete machine learning pipeline for Aadhaar enrollment analysis.

## Quick Start

1. **Install dependencies:**
```bash
pip install -r requirements.txt
```

2. **Run pipeline:**
```bash
python run.py
```

## What it does

- **EDA**: Statistical analysis and visualizations
- **Feature Engineering**: Percentages, diversity index, encoding
- **Anomaly Detection**: Isolation Forest, Z-score, IQR methods
- **Clustering**: K-Means with 5 clusters, PCA visualization
- **Predictive Models**: Linear, Decision Tree, Random Forest, Gradient Boosting
- **Time Series**: Trend analysis and 7-day forecast
- **Insights**: Strategic recommendations with priorities

## Output Files

- `eda_dashboard.png` - EDA visualizations
- `anomaly_detection.png` - Anomaly analysis
- `clustering_analysis.png` - Clustering results  
- `model_performance.png` - Model comparison
- `time_series_forecast.png` - Forecast analysis
- `executive_summary.txt` - Strategic insights
- `processed_data.csv` - Processed dataset

## Target Metrics

- **R² > 0.85** for best model
- **5 clusters** identified
- **3 anomaly methods** applied
- **7-day forecast** generated

## Data Structure

Pipeline expects three datasets in `data/` folder:
- `api_data_aadhar_biometric/` - Biometric data
- `api_data_aadhar_demographic/` - Demographic data  
- `api_data_aadhar_enrolment/` - Enrollment data
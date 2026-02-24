# Aadhaar ML Pipeline with Interactive Dashboard

Complete machine learning pipeline for Aadhaar enrollment analysis with a comprehensive web-based dashboard.

## 🚀 Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Launch Interactive Dashboard
```bash
python launch_dashboard.py
```
**OR**
```bash
streamlit run dashboard.py
```

### 3. Alternative: Run Pipeline Only
```bash
python run.py
```

## 📊 Dashboard Features

### **Interactive Web Interface**
- **Real-time Pipeline Execution** - Run analysis directly from browser
- **Live Progress Tracking** - Monitor pipeline execution status
- **Interactive Visualizations** - Plotly charts with zoom, filter, hover
- **File Downloads** - Download all generated reports and data

### **10 Dashboard Sections**

1. **🏠 Overview** - Data summary and key statistics
2. **🚀 Pipeline Status** - Execute and monitor pipeline
3. **📊 Key Metrics** - Performance indicators at a glance
4. **🤖 Model Performance** - ML model comparison with interactive charts
5. **🎯 Clustering** - 5-cluster analysis with heatmaps
6. **🔍 Anomaly Detection** - Multi-method anomaly analysis
7. **📈 Time Series** - Trend analysis and 7-day forecasting
8. **🗺️ Geographic Analysis** - State and district enrollment patterns
9. **💡 Insights** - Strategic recommendations with priorities
10. **📁 Downloads** - Access all generated files

### **Key Visualizations**
- **Model Performance Charts** - R², MAE, RMSE comparisons
- **Clustering Heatmaps** - Segment characteristics visualization
- **Anomaly Detection Gauges** - Data quality indicators
- **Time Series Forecasts** - 7-day prediction charts
- **Geographic Maps** - State/district enrollment patterns
- **Interactive Filters** - Drill down into specific data

## 🎯 Pipeline Capabilities

### **Data Processing**
- **1.25M+ Records** - Handles large-scale datasets
- **3 Dataset Merge** - Biometric + Demographic + Enrollment
- **Advanced Features** - Percentages, diversity index, lag features

### **Machine Learning**
- **4 Models Compared** - Linear, Decision Tree, Random Forest, Gradient Boosting
- **Target: R² > 0.85** - High accuracy predictions
- **Cross-validation** - Robust model evaluation

### **Analysis Methods**
- **EDA** - 9-panel comprehensive analysis
- **Anomaly Detection** - Isolation Forest, Z-score, IQR methods
- **Clustering** - K-Means with PCA visualization (5 clusters)
- **Time Series** - Trend analysis with 7-day forecasting

### **Strategic Insights**
- **Priority-based Recommendations** - HIGH/MEDIUM/LOW priorities
- **Actionable Insights** - Specific steps for improvement
- **Performance Tracking** - Monitor against targets

## 📁 Generated Files

### **Visualizations**
- `eda_dashboard.png` - Comprehensive EDA charts
- `anomaly_detection.png` - Anomaly analysis results
- `clustering_analysis.png` - Clustering visualization
- `model_performance.png` - Model comparison charts
- `time_series_forecast.png` - Forecast analysis

### **Reports & Data**
- `executive_summary.txt` - Strategic insights summary
- `processed_data.csv` - Complete processed dataset
- **Dashboard Interface** - Interactive web visualization

## 🌐 Dashboard Access

Once launched, access the dashboard at:
- **URL**: http://localhost:8501
- **Auto-opens** in your default browser
- **Mobile-friendly** responsive design
- **Real-time updates** as you navigate

## 🔧 Advanced Features

### **Interactive Elements**
- **Run Pipeline** - Execute analysis from dashboard
- **Real-time Progress** - Live status updates
- **Dynamic Charts** - Zoom, pan, filter visualizations
- **Download Center** - Access all generated files

### **Navigation**
- **Sidebar Menu** - Easy section switching
- **Progress Indicators** - Track completion status
- **Responsive Design** - Works on desktop and mobile
- **Error Handling** - Clear error messages and recovery

### **Data Exploration**
- **Sample Data Viewer** - Browse raw data
- **Interactive Filters** - Drill down by state, district, date
- **Export Options** - Download filtered data
- **Statistical Summaries** - Key metrics display

## 📋 System Requirements

- **Python 3.8+**
- **8GB+ RAM** (for large datasets)
- **Modern Browser** (Chrome, Firefox, Safari, Edge)
- **Internet Connection** (for initial package installation)

## 🚨 Troubleshooting

### **Common Issues**
1. **Port 8501 busy**: Dashboard will auto-select next available port
2. **Memory errors**: Reduce dataset size or increase system RAM
3. **Missing packages**: Run `pip install -r requirements.txt`
4. **Browser not opening**: Manually navigate to displayed URL

### **Performance Tips**
- **Close other applications** to free memory
- **Use Chrome/Firefox** for best performance
- **Stable internet** for package downloads
- **SSD storage** for faster data processing

## 📞 Usage Instructions

1. **First Time**: Run `python launch_dashboard.py`
2. **Dashboard Opens**: Navigate using sidebar menu
3. **Run Pipeline**: Click "Run Complete ML Pipeline" button
4. **View Results**: Explore all 10 dashboard sections
5. **Download Files**: Use the Downloads section for reports

The dashboard provides a complete, user-friendly interface for the entire Aadhaar ML pipeline with professional visualizations and actionable insights.

---

**Dashboard URL**: http://localhost:8501  
**Pipeline Execution**: Browser-based with progress tracking  
**File Downloads**: All reports and visualizations available  
**Mobile Support**: Responsive design for all devices
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import os
from datetime import datetime
import json
from aadhaar_pipeline import AadhaarMLPipeline

# Page configuration
st.set_page_config(
    page_title="Aadhaar ML Pipeline Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #1f77b4;
    }
    .success-box {
        background-color: #d4edda;
        border: 1px solid #c3e6cb;
        border-radius: 0.25rem;
        padding: 0.75rem;
        margin: 1rem 0;
    }
    .warning-box {
        background-color: #fff3cd;
        border: 1px solid #ffeaa7;
        border-radius: 0.25rem;
        padding: 0.75rem;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)

class AadhaarDashboard:
    def __init__(self):
        self.pipeline = None
        self.results = {}
        
    def load_results(self):
        """Load existing results if available"""
        try:
            if os.path.exists('processed_data.csv'):
                self.data = pd.read_csv('processed_data.csv')
                if os.path.exists('executive_summary.txt'):
                    with open('executive_summary.txt', 'r') as f:
                        self.summary = f.read()
                return True
        except:
            pass
        return False
    
    def run_pipeline(self):
        """Execute the ML pipeline"""
        with st.spinner('Running ML Pipeline... This may take a few minutes.'):
            try:
                self.pipeline = AadhaarMLPipeline()
                self.pipeline.run_pipeline()
                self.results = self.pipeline.results
                self.data = self.pipeline.data
                return True
            except Exception as e:
                st.error(f"Pipeline failed: {e}")
                return False
    
    def show_header(self):
        """Display main header"""
        st.markdown('<h1 class="main-header">🏛️ Aadhaar Enrollment ML Pipeline Dashboard</h1>', unsafe_allow_html=True)
        st.markdown("---")
        
        col1, col2, col3 = st.columns(3)
        with col1:
            st.info("📊 **Comprehensive Analysis**\nEDA, Clustering, Anomaly Detection")
        with col2:
            st.info("🤖 **Machine Learning**\n4 Models Compared, R² > 85% Target")
        with col3:
            st.info("🔮 **Forecasting**\n7-Day Enrollment Predictions")
    
    def show_pipeline_status(self):
        """Show pipeline execution status"""
        st.header("🚀 Pipeline Execution")
        
        if not self.load_results():
            st.warning("⚠️ No existing results found. Run the pipeline to generate analysis.")
            
            if st.button("🔄 Run Complete ML Pipeline", type="primary"):
                if self.run_pipeline():
                    st.success("✅ Pipeline completed successfully!")
                    st.rerun()
        else:
            st.success("✅ Results loaded from previous run")
            
            col1, col2 = st.columns(2)
            with col1:
                if st.button("🔄 Re-run Pipeline"):
                    if self.run_pipeline():
                        st.success("✅ Pipeline re-executed successfully!")
                        st.rerun()
            with col2:
                if st.button("📊 Refresh Dashboard"):
                    st.rerun()
    
    def show_data_overview(self):
        """Display data overview"""
        if not hasattr(self, 'data'):
            return
            
        st.header("📋 Data Overview")
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Total Records", f"{len(self.data):,}")
        with col2:
            st.metric("States", self.data['state'].nunique())
        with col3:
            st.metric("Districts", self.data['district'].nunique())
        with col4:
            st.metric("Total Enrollments", f"{self.data['total_enrollment'].sum():,}")
        
        # Data sample
        with st.expander("📄 View Data Sample"):
            st.dataframe(self.data.head(100))
    
    def show_key_metrics(self):
        """Display key performance metrics"""
        if not hasattr(self, 'results') or not self.results:
            return
            
        st.header("🎯 Key Performance Metrics")
        
        col1, col2, col3, col4 = st.columns(4)
        
        if 'best_model' in self.results:
            best_model = self.results['best_model']
            r2_score = self.results['models'][best_model]['R²']
            
            with col1:
                st.metric(
                    "Best Model", 
                    best_model,
                    delta=f"R² = {r2_score:.3f}"
                )
        
        if 'clustering' in self.results:
            with col2:
                st.metric(
                    "Clusters Identified", 
                    self.results['clustering']['n_clusters']
                )
        
        if 'anomalies' in self.results:
            with col3:
                st.metric(
                    "Anomalies Detected", 
                    f"{self.results['anomalies']['consensus']:,}"
                )
        
        if 'insights' in self.results:
            with col4:
                st.metric(
                    "Strategic Insights", 
                    len(self.results['insights'])
                )
    
    def show_model_performance(self):
        """Display model performance comparison"""
        if not hasattr(self, 'results') or 'models' not in self.results:
            return
            
        st.header("🤖 Model Performance Comparison")
        
        models_df = pd.DataFrame(self.results['models']).T
        
        col1, col2 = st.columns(2)
        
        with col1:
            # R² Score comparison
            fig = px.bar(
                x=models_df.index, 
                y=models_df['R²'],
                title="R² Score Comparison (Higher is Better)",
                color=models_df['R²'],
                color_continuous_scale="viridis"
            )
            fig.add_hline(y=0.85, line_dash="dash", line_color="red", 
                         annotation_text="Target R² = 0.85")
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            # MAE comparison
            fig = px.bar(
                x=models_df.index, 
                y=models_df['MAE'],
                title="Mean Absolute Error (Lower is Better)",
                color=models_df['MAE'],
                color_continuous_scale="reds_r"
            )
            st.plotly_chart(fig, use_container_width=True)
        
        # Model metrics table
        st.subheader("📊 Detailed Model Metrics")
        st.dataframe(models_df.round(3))
    
    def show_clustering_analysis(self):
        """Display clustering results"""
        if not hasattr(self, 'data') or 'cluster' not in self.data.columns:
            return
            
        st.header("🎯 Clustering Analysis")
        
        col1, col2 = st.columns(2)
        
        with col1:
            # Cluster sizes
            cluster_counts = self.data['cluster'].value_counts().sort_index()
            fig = px.pie(
                values=cluster_counts.values,
                names=[f"Cluster {i}" for i in cluster_counts.index],
                title="Cluster Distribution"
            )
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            # Cluster characteristics
            cluster_stats = self.data.groupby('cluster')[
                ['total_enrollment', 'diversity_index', 'pct_age_0_5', 'pct_age_5_17', 'pct_age_18_plus']
            ].mean()
            
            fig = px.imshow(
                cluster_stats.T,
                title="Cluster Characteristics Heatmap",
                color_continuous_scale="viridis",
                aspect="auto"
            )
            st.plotly_chart(fig, use_container_width=True)
        
        # Cluster details
        st.subheader("📋 Cluster Characteristics")
        st.dataframe(cluster_stats.round(2))
    
    def show_anomaly_detection(self):
        """Display anomaly detection results"""
        if not hasattr(self, 'results') or 'anomalies' not in self.results:
            return
            
        st.header("🔍 Anomaly Detection Results")
        
        anomaly_data = self.results['anomalies']
        
        col1, col2 = st.columns(2)
        
        with col1:
            # Anomaly counts by method
            methods = ['isolation_forest', 'zscore', 'iqr', 'consensus']
            counts = [anomaly_data[method] for method in methods]
            
            fig = px.bar(
                x=['Isolation Forest', 'Z-Score', 'IQR', 'Consensus'],
                y=counts,
                title="Anomalies Detected by Method",
                color=counts,
                color_continuous_scale="reds"
            )
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            # Anomaly rate
            total_records = len(self.data) if hasattr(self, 'data') else 1
            anomaly_rate = (anomaly_data['consensus'] / total_records) * 100
            
            fig = go.Figure(go.Indicator(
                mode = "gauge+number+delta",
                value = anomaly_rate,
                domain = {'x': [0, 1], 'y': [0, 1]},
                title = {'text': "Consensus Anomaly Rate (%)"},
                delta = {'reference': 5},
                gauge = {
                    'axis': {'range': [None, 10]},
                    'bar': {'color': "darkblue"},
                    'steps': [
                        {'range': [0, 5], 'color': "lightgray"},
                        {'range': [5, 10], 'color': "gray"}
                    ],
                    'threshold': {
                        'line': {'color': "red", 'width': 4},
                        'thickness': 0.75,
                        'value': 5
                    }
                }
            ))
            st.plotly_chart(fig, use_container_width=True)
    
    def show_time_series_forecast(self):
        """Display time series analysis and forecast"""
        if not hasattr(self, 'data'):
            return
            
        st.header("📈 Time Series Analysis & 7-Day Forecast")
        
        # Aggregate daily data
        daily_data = self.data.groupby('date').agg({
            'total_enrollment': 'sum',
            'age_0_5': 'sum',
            'age_5_17': 'sum',
            'age_18_greater': 'sum'
        }).reset_index()
        
        daily_data['date'] = pd.to_datetime(daily_data['date'])
        daily_data = daily_data.sort_values('date')
        
        col1, col2 = st.columns(2)
        
        with col1:
            # Overall trend
            fig = px.line(
                daily_data, 
                x='date', 
                y='total_enrollment',
                title="Daily Enrollment Trends"
            )
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            # Age group trends
            fig = px.line(
                daily_data, 
                x='date', 
                y=['age_0_5', 'age_5_17', 'age_18_greater'],
                title="Age Group Trends"
            )
            st.plotly_chart(fig, use_container_width=True)
        
        # 7-day forecast
        if hasattr(self, 'results') and 'time_series' in self.results:
            st.subheader("🔮 7-Day Enrollment Forecast")
            
            forecast_data = self.results['time_series']['forecast']
            if forecast_data:
                forecast_df = pd.DataFrame(forecast_data, columns=['Date', 'Predicted_Enrollment'])
                
                fig = px.bar(
                    forecast_df,
                    x=range(len(forecast_df)),
                    y='Predicted_Enrollment',
                    title="7-Day Enrollment Predictions",
                    labels={'x': 'Days Ahead', 'y': 'Predicted Enrollments'}
                )
                fig.update_xaxis(ticktext=[f'Day {i+1}' for i in range(len(forecast_df))],
                               tickvals=list(range(len(forecast_df))))
                st.plotly_chart(fig, use_container_width=True)
                
                # Forecast table
                st.dataframe(forecast_df)
    
    def show_geographic_analysis(self):
        """Display geographic enrollment patterns"""
        if not hasattr(self, 'data'):
            return
            
        st.header("🗺️ Geographic Analysis")
        
        col1, col2 = st.columns(2)
        
        with col1:
            # Top states
            state_data = self.data.groupby('state')['total_enrollment'].sum().nlargest(15)
            fig = px.bar(
                x=state_data.values,
                y=state_data.index,
                orientation='h',
                title="Top 15 States by Enrollment"
            )
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            # Top districts
            district_data = self.data.groupby('district')['total_enrollment'].sum().nlargest(15)
            fig = px.bar(
                x=district_data.values,
                y=district_data.index,
                orientation='h',
                title="Top 15 Districts by Enrollment"
            )
            st.plotly_chart(fig, use_container_width=True)
    
    def show_insights(self):
        """Display strategic insights"""
        if not hasattr(self, 'results') or 'insights' not in self.results:
            return
            
        st.header("💡 Strategic Insights & Recommendations")
        
        insights = self.results['insights']
        
        for i, insight in enumerate(insights, 1):
            priority_color = {
                'HIGH': '🔴',
                'MEDIUM': '🟡', 
                'LOW': '🟢'
            }
            
            with st.expander(f"{priority_color.get(insight['priority'], '⚪')} {i}. {insight['category']} [{insight['priority']} PRIORITY]"):
                st.write(f"**Insight:** {insight['insight']}")
                st.write(f"**Recommended Action:** {insight['action']}")
    
    def show_file_downloads(self):
        """Show generated files for download"""
        st.header("📁 Generated Files")
        
        files = {
            'executive_summary.txt': 'Executive Summary Report',
            'processed_data.csv': 'Processed Dataset',
            'eda_dashboard.png': 'EDA Dashboard',
            'anomaly_detection.png': 'Anomaly Detection Results',
            'clustering_analysis.png': 'Clustering Analysis',
            'model_performance.png': 'Model Performance Comparison',
            'time_series_forecast.png': 'Time Series Forecast'
        }
        
        col1, col2 = st.columns(2)
        
        for i, (filename, description) in enumerate(files.items()):
            if os.path.exists(filename):
                with col1 if i % 2 == 0 else col2:
                    with open(filename, 'rb') as f:
                        st.download_button(
                            label=f"📄 {description}",
                            data=f.read(),
                            file_name=filename,
                            mime='application/octet-stream'
                        )
    
    def show_sidebar(self):
        """Display sidebar navigation"""
        st.sidebar.title("🧭 Navigation")
        
        sections = [
            "🏠 Overview",
            "🚀 Pipeline Status", 
            "📊 Key Metrics",
            "🤖 Model Performance",
            "🎯 Clustering",
            "🔍 Anomaly Detection",
            "📈 Time Series",
            "🗺️ Geographic Analysis",
            "💡 Insights",
            "📁 Downloads"
        ]
        
        selected = st.sidebar.radio("Go to:", sections)
        
        st.sidebar.markdown("---")
        st.sidebar.info(
            "**About this Dashboard**\n\n"
            "Interactive visualization of the Aadhaar ML Pipeline results. "
            "Run the pipeline to generate comprehensive analysis of enrollment data."
        )
        
        return selected
    
    def run_dashboard(self):
        """Main dashboard execution"""
        selected_section = self.show_sidebar()
        
        if selected_section == "🏠 Overview":
            self.show_header()
            self.show_data_overview()
        elif selected_section == "🚀 Pipeline Status":
            self.show_pipeline_status()
        elif selected_section == "📊 Key Metrics":
            self.show_key_metrics()
        elif selected_section == "🤖 Model Performance":
            self.show_model_performance()
        elif selected_section == "🎯 Clustering":
            self.show_clustering_analysis()
        elif selected_section == "🔍 Anomaly Detection":
            self.show_anomaly_detection()
        elif selected_section == "📈 Time Series":
            self.show_time_series_forecast()
        elif selected_section == "🗺️ Geographic Analysis":
            self.show_geographic_analysis()
        elif selected_section == "💡 Insights":
            self.show_insights()
        elif selected_section == "📁 Downloads":
            self.show_file_downloads()

# Main execution
if __name__ == "__main__":
    dashboard = AadhaarDashboard()
    dashboard.run_dashboard()
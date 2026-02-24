#!/usr/bin/env python3
"""
Minimal Aadhaar ML Pipeline - All-in-One Solution
Handles biometric, demographic, and enrollment data analysis
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import IsolationForest, RandomForestRegressor, GradientBoostingRegressor
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from scipy import stats
import warnings
import glob
from datetime import datetime, timedelta

warnings.filterwarnings('ignore')
try:
    plt.style.use('seaborn-v0_8')
except:
    plt.style.use('default')

class AadhaarMLPipeline:
    def __init__(self):
        self.data = None
        self.results = {}
        
    def load_and_merge_data(self):
        """Load and merge all three datasets"""
        print("Loading datasets...")
        
        # Load all datasets
        bio_files = glob.glob("data/api_data_aadhar_biometric/*.csv")
        demo_files = glob.glob("data/api_data_aadhar_demographic/*.csv")
        enroll_files = glob.glob("data/api_data_aadhar_enrolment/*.csv")
        
        bio_data = pd.concat([pd.read_csv(f) for f in bio_files], ignore_index=True)
        demo_data = pd.concat([pd.read_csv(f) for f in demo_files], ignore_index=True)
        enroll_data = pd.concat([pd.read_csv(f) for f in enroll_files], ignore_index=True)
        
        # Convert dates and merge
        for df in [bio_data, demo_data, enroll_data]:
            df['date'] = pd.to_datetime(df['date'], format='%d-%m-%Y')
        
        self.data = enroll_data.merge(bio_data, on=['date', 'state', 'district', 'pincode'], how='left')\
                               .merge(demo_data, on=['date', 'state', 'district', 'pincode'], how='left')\
                               .fillna(0)
        
        # Create features
        self.data['total_enrollment'] = self.data['age_0_5'] + self.data['age_5_17'] + self.data['age_18_greater']
        self.data['pct_age_0_5'] = self.data['age_0_5'] / (self.data['total_enrollment'] + 1) * 100
        self.data['pct_age_5_17'] = self.data['age_5_17'] / (self.data['total_enrollment'] + 1) * 100
        self.data['pct_age_18_plus'] = self.data['age_18_greater'] / (self.data['total_enrollment'] + 1) * 100
        
        # Shannon diversity index
        def shannon_diversity(row):
            ages = [row['age_0_5'], row['age_5_17'], row['age_18_greater']]
            total = sum(ages)
            if total == 0: return 0
            proportions = [age/total for age in ages if age > 0]
            return -sum(p * np.log(p) for p in proportions)
        
        self.data['diversity_index'] = self.data.apply(shannon_diversity, axis=1)
        
        # Encoding
        le_state, le_district = LabelEncoder(), LabelEncoder()
        self.data['state_encoded'] = le_state.fit_transform(self.data['state'])
        self.data['district_encoded'] = le_district.fit_transform(self.data['district'])
        self.data['day_of_week'] = self.data['date'].dt.dayofweek
        self.data['month'] = self.data['date'].dt.month
        
        print(f"Data loaded: {len(self.data)} records")
        
    def eda_analysis(self):
        """Comprehensive EDA with visualizations"""
        print("Performing EDA...")
        
        fig, axes = plt.subplots(3, 3, figsize=(18, 12))
        fig.suptitle('Aadhaar Enrollment Analysis Dashboard', fontsize=16)
        
        # Daily trends
        daily = self.data.groupby('date')['total_enrollment'].sum()
        axes[0,0].plot(daily.index, daily.values, 'b-', linewidth=2)
        axes[0,0].set_title('Daily Enrollment Trends')
        axes[0,0].tick_params(axis='x', rotation=45)
        
        # Top states
        states = self.data.groupby('state')['total_enrollment'].sum().nlargest(10)
        axes[0,1].barh(range(len(states)), states.values)
        axes[0,1].set_yticks(range(len(states)))
        axes[0,1].set_yticklabels(states.index)
        axes[0,1].set_title('Top 10 States')
        
        # Age distribution
        age_totals = [self.data['age_0_5'].sum(), self.data['age_5_17'].sum(), self.data['age_18_greater'].sum()]
        axes[0,2].pie(age_totals, labels=['0-5', '5-17', '18+'], autopct='%1.1f%%')
        axes[0,2].set_title('Age Distribution')
        
        # Biometric vs Demographic
        axes[1,0].scatter(self.data['bio_age_5_17'], self.data['demo_age_5_17'], alpha=0.5)
        axes[1,0].set_xlabel('Biometric 5-17')
        axes[1,0].set_ylabel('Demographic 5-17')
        axes[1,0].set_title('Bio vs Demo Correlation')
        
        # Weekly patterns
        weekly = self.data.groupby(self.data['date'].dt.day_name())['total_enrollment'].mean()
        axes[1,1].bar(weekly.index, weekly.values)
        axes[1,1].set_title('Weekly Patterns')
        axes[1,1].tick_params(axis='x', rotation=45)
        
        # Enrollment distribution
        axes[1,2].hist(self.data['total_enrollment'], bins=50, alpha=0.7)
        axes[1,2].set_title('Enrollment Distribution')
        
        # Correlation matrix
        corr_cols = ['age_0_5', 'age_5_17', 'age_18_greater', 'bio_age_5_17', 'demo_age_5_17']
        corr = self.data[corr_cols].corr()
        sns.heatmap(corr, annot=True, cmap='coolwarm', ax=axes[2,0])
        axes[2,0].set_title('Correlation Matrix')
        
        # Monthly trends
        monthly = self.data.groupby('month')['total_enrollment'].sum()
        axes[2,1].plot(monthly.index, monthly.values, 'ro-')
        axes[2,1].set_title('Monthly Trends')
        
        # District distribution
        districts = self.data.groupby('district')['total_enrollment'].sum().nlargest(15)
        axes[2,2].barh(range(len(districts)), districts.values)
        axes[2,2].set_yticks(range(len(districts)))
        axes[2,2].set_yticklabels(districts.index, fontsize=8)
        axes[2,2].set_title('Top 15 Districts')
        
        plt.tight_layout()
        plt.savefig('eda_dashboard.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        self.results['eda'] = {
            'total_records': len(self.data),
            'total_enrollment': self.data['total_enrollment'].sum(),
            'states': self.data['state'].nunique(),
            'districts': self.data['district'].nunique(),
            'date_range': f"{self.data['date'].min()} to {self.data['date'].max()}"
        }
        
    def anomaly_detection(self):
        """Multi-method anomaly detection"""
        print("Detecting anomalies...")
        
        features = ['total_enrollment', 'diversity_index', 'pct_age_0_5', 'pct_age_5_17', 'pct_age_18_plus']
        X = self.data[features].fillna(0)
        
        # Isolation Forest
        iso = IsolationForest(contamination=0.1, random_state=42)
        self.data['anomaly_iso'] = iso.fit_predict(X)
        
        # Z-score
        z_scores = np.abs(stats.zscore(X))
        self.data['anomaly_zscore'] = ((z_scores > 3).any(axis=1)).astype(int)
        self.data['anomaly_zscore'] = self.data['anomaly_zscore'].map({1: -1, 0: 1})
        
        # IQR
        def iqr_outliers(data):
            Q1, Q3 = data.quantile(0.25), data.quantile(0.75)
            IQR = Q3 - Q1
            return (data < Q1 - 1.5*IQR) | (data > Q3 + 1.5*IQR)
        
        outliers = X.apply(iqr_outliers).any(axis=1)
        self.data['anomaly_iqr'] = outliers.map({True: -1, False: 1})
        
        # Consensus
        consensus = ((self.data['anomaly_iso'] == -1) & 
                    (self.data['anomaly_zscore'] == -1) & 
                    (self.data['anomaly_iqr'] == -1))
        self.data['anomaly_consensus'] = consensus.map({True: -1, False: 1})
        
        # Visualization
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        fig.suptitle('Anomaly Detection Results', fontsize=14)
        
        methods = ['anomaly_iso', 'anomaly_zscore', 'anomaly_iqr', 'anomaly_consensus']
        titles = ['Isolation Forest', 'Z-Score', 'IQR', 'Consensus']
        
        for i, (method, title) in enumerate(zip(methods, titles)):
            ax = axes[i//2, i%2]
            normal = self.data[self.data[method] == 1]
            anomaly = self.data[self.data[method] == -1]
            
            ax.scatter(normal['total_enrollment'], normal['diversity_index'], 
                      c='blue', alpha=0.6, s=10, label='Normal')
            ax.scatter(anomaly['total_enrollment'], anomaly['diversity_index'], 
                      c='red', alpha=0.8, s=20, label='Anomaly')
            ax.set_title(f'{title} ({len(anomaly)} anomalies)')
            ax.legend()
        
        plt.tight_layout()
        plt.savefig('anomaly_detection.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        self.results['anomalies'] = {
            'isolation_forest': len(self.data[self.data['anomaly_iso'] == -1]),
            'zscore': len(self.data[self.data['anomaly_zscore'] == -1]),
            'iqr': len(self.data[self.data['anomaly_iqr'] == -1]),
            'consensus': len(self.data[self.data['anomaly_consensus'] == -1])
        }
        
    def clustering_analysis(self):
        """K-Means clustering with PCA"""
        print("Performing clustering...")
        
        features = ['total_enrollment', 'diversity_index', 'pct_age_0_5', 'pct_age_5_17', 
                   'pct_age_18_plus', 'state_encoded', 'day_of_week', 'month']
        X = self.data[features].fillna(0)
        
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        
        # K-means with 5 clusters
        kmeans = KMeans(n_clusters=5, random_state=42, n_init=10)
        self.data['cluster'] = kmeans.fit_predict(X_scaled)
        
        # PCA for visualization
        pca = PCA(n_components=2)
        X_pca = pca.fit_transform(X_scaled)
        
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        fig.suptitle('Clustering Analysis', fontsize=14)
        
        # Elbow method
        inertias = []
        for k in range(2, 11):
            km = KMeans(n_clusters=k, random_state=42, n_init=10)
            km.fit(X_scaled)
            inertias.append(km.inertia_)
        
        axes[0,0].plot(range(2, 11), inertias, 'bo-')
        axes[0,0].axvline(x=5, color='red', linestyle='--', label='Selected K=5')
        axes[0,0].set_title('Elbow Method')
        axes[0,0].legend()
        
        # PCA visualization
        colors = ['red', 'blue', 'green', 'orange', 'purple']
        for i in range(5):
            cluster_data = self.data[self.data['cluster'] == i]
            cluster_pca = X_pca[self.data['cluster'] == i]
            axes[0,1].scatter(cluster_pca[:, 0], cluster_pca[:, 1], 
                            c=colors[i], label=f'Cluster {i}', alpha=0.6, s=10)
        axes[0,1].set_title('PCA Clusters')
        axes[0,1].legend()
        
        # Cluster characteristics
        cluster_stats = self.data.groupby('cluster')[['total_enrollment', 'diversity_index', 
                                                     'pct_age_0_5', 'pct_age_5_17', 'pct_age_18_plus']].mean()
        sns.heatmap(cluster_stats.T, annot=True, cmap='viridis', ax=axes[1,0])
        axes[1,0].set_title('Cluster Characteristics')
        
        # Cluster sizes
        cluster_sizes = self.data['cluster'].value_counts().sort_index()
        axes[1,1].bar(cluster_sizes.index, cluster_sizes.values, color=colors)
        axes[1,1].set_title('Cluster Sizes')
        
        plt.tight_layout()
        plt.savefig('clustering_analysis.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        self.results['clustering'] = {
            'n_clusters': 5,
            'cluster_sizes': cluster_sizes.to_dict(),
            'pca_variance': pca.explained_variance_ratio_.sum()
        }
        
    def predictive_modeling(self):
        """Compare 4 ML models"""
        print("Building models...")
        
        feature_cols = ['age_0_5', 'age_5_17', 'bio_age_5_17', 'bio_age_17_', 
                       'demo_age_5_17', 'demo_age_17_', 'diversity_index',
                       'state_encoded', 'district_encoded', 'day_of_week', 'month']
        
        X = self.data[feature_cols].fillna(0)
        y = self.data['age_18_greater']
        
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        models = {
            'Linear Regression': LinearRegression(),
            'Decision Tree': DecisionTreeRegressor(random_state=42, max_depth=10),
            'Random Forest': RandomForestRegressor(n_estimators=100, random_state=42, max_depth=10),
            'Gradient Boosting': GradientBoostingRegressor(n_estimators=100, random_state=42, max_depth=6)
        }
        
        results = {}
        predictions = {}
        
        for name, model in models.items():
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            predictions[name] = y_pred
            
            results[name] = {
                'MAE': mean_absolute_error(y_test, y_pred),
                'RMSE': np.sqrt(mean_squared_error(y_test, y_pred)),
                'R²': r2_score(y_test, y_pred)
            }
        
        # Visualization
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        fig.suptitle('Model Performance Comparison', fontsize=14)
        
        metrics_df = pd.DataFrame(results).T
        
        axes[0,0].bar(metrics_df.index, metrics_df['MAE'], color='skyblue')
        axes[0,0].set_title('Mean Absolute Error')
        axes[0,0].tick_params(axis='x', rotation=45)
        
        axes[0,1].bar(metrics_df.index, metrics_df['RMSE'], color='lightcoral')
        axes[0,1].set_title('Root Mean Square Error')
        axes[0,1].tick_params(axis='x', rotation=45)
        
        axes[1,0].bar(metrics_df.index, metrics_df['R²'], color='lightgreen')
        axes[1,0].axhline(y=0.85, color='red', linestyle='--', label='Target R² = 0.85')
        axes[1,0].set_title('R² Score')
        axes[1,0].tick_params(axis='x', rotation=45)
        axes[1,0].legend()
        
        best_model = max(results.keys(), key=lambda k: results[k]['R²'])
        axes[1,1].scatter(y_test, predictions[best_model], alpha=0.6)
        axes[1,1].plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--')
        axes[1,1].set_xlabel('Actual')
        axes[1,1].set_ylabel('Predicted')
        axes[1,1].set_title(f'Best Model: {best_model}')
        
        plt.tight_layout()
        plt.savefig('model_performance.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        self.results['models'] = results
        self.results['best_model'] = best_model
        
    def time_series_forecast(self):
        """7-day enrollment forecast"""
        print("Time series analysis...")
        
        daily_data = self.data.groupby('date').agg({
            'total_enrollment': 'sum',
            'age_0_5': 'sum',
            'age_5_17': 'sum',
            'age_18_greater': 'sum'
        }).reset_index().sort_values('date')
        
        daily_data['days'] = (daily_data['date'] - daily_data['date'].min()).dt.days
        
        # Trend model
        trend_model = LinearRegression()
        X_trend = daily_data['days'].values.reshape(-1, 1)
        y_trend = daily_data['total_enrollment'].values
        trend_model.fit(X_trend, y_trend)
        
        # 7-day forecast
        last_day = daily_data['days'].max()
        forecast_days = np.arange(last_day + 1, last_day + 8).reshape(-1, 1)
        forecast_values = trend_model.predict(forecast_days)
        forecast_dates = [daily_data['date'].max() + timedelta(days=i) for i in range(1, 8)]
        
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        fig.suptitle('Time Series Analysis & Forecast', fontsize=14)
        
        # Trend and forecast
        axes[0,0].plot(daily_data['date'], daily_data['total_enrollment'], 'b-', label='Actual')
        axes[0,0].plot(daily_data['date'], trend_model.predict(X_trend), 'r--', label='Trend')
        axes[0,0].plot(forecast_dates, forecast_values, 'g-', marker='o', label='Forecast')
        axes[0,0].set_title('Enrollment Trend & 7-Day Forecast')
        axes[0,0].legend()
        axes[0,0].tick_params(axis='x', rotation=45)
        
        # Age group trends
        for col, color in zip(['age_0_5', 'age_5_17', 'age_18_greater'], ['blue', 'orange', 'green']):
            axes[0,1].plot(daily_data['date'], daily_data[col], color=color, label=col)
        axes[0,1].set_title('Age Group Trends')
        axes[0,1].legend()
        axes[0,1].tick_params(axis='x', rotation=45)
        
        # Moving averages
        daily_data['ma_7'] = daily_data['total_enrollment'].rolling(7).mean()
        daily_data['ma_30'] = daily_data['total_enrollment'].rolling(30).mean()
        
        axes[1,0].plot(daily_data['date'], daily_data['total_enrollment'], alpha=0.3, label='Daily')
        axes[1,0].plot(daily_data['date'], daily_data['ma_7'], 'b-', label='7-day MA')
        axes[1,0].plot(daily_data['date'], daily_data['ma_30'], 'r-', label='30-day MA')
        axes[1,0].set_title('Moving Averages')
        axes[1,0].legend()
        axes[1,0].tick_params(axis='x', rotation=45)
        
        # Forecast details
        axes[1,1].bar(range(7), forecast_values, color='green', alpha=0.7)
        axes[1,1].set_title('7-Day Forecast')
        axes[1,1].set_xlabel('Days Ahead')
        axes[1,1].set_xticks(range(7))
        axes[1,1].set_xticklabels([f'Day {i+1}' for i in range(7)])
        
        plt.tight_layout()
        plt.savefig('time_series_forecast.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        self.results['time_series'] = {
            'trend_slope': trend_model.coef_[0],
            'forecast': [(str(date), float(value)) for date, value in zip(forecast_dates, forecast_values)],
            'avg_daily': daily_data['total_enrollment'].mean()
        }
        
    def generate_insights(self):
        """Strategic insights with priorities"""
        print("Generating insights...")
        
        insights = []
        
        # Model performance
        best_model = self.results['best_model']
        best_r2 = self.results['models'][best_model]['R²']
        
        if best_r2 > 0.85:
            insights.append({
                'category': 'Model Performance',
                'insight': f'{best_model} achieved R² of {best_r2:.3f}, exceeding target',
                'priority': 'HIGH',
                'action': 'Deploy model for production predictions'
            })
        else:
            insights.append({
                'category': 'Model Performance', 
                'insight': f'Best model R² of {best_r2:.3f} below 0.85 target',
                'priority': 'HIGH',
                'action': 'Enhance features or try advanced algorithms'
            })
        
        # Anomalies
        anomaly_rate = self.results['anomalies']['consensus'] / self.results['eda']['total_records'] * 100
        insights.append({
            'category': 'Data Quality',
            'insight': f'{self.results["anomalies"]["consensus"]} consensus anomalies ({anomaly_rate:.2f}%)',
            'priority': 'MEDIUM' if anomaly_rate < 5 else 'HIGH',
            'action': 'Investigate anomalous patterns for data quality'
        })
        
        # Clustering
        cluster_sizes = self.results['clustering']['cluster_sizes']
        insights.append({
            'category': 'Segmentation',
            'insight': f'5 clusters identified, sizes: {min(cluster_sizes.values())}-{max(cluster_sizes.values())}',
            'priority': 'MEDIUM',
            'action': 'Develop targeted strategies per cluster'
        })
        
        # Trend
        trend_slope = self.results['time_series']['trend_slope']
        if trend_slope > 0:
            insights.append({
                'category': 'Growth Trend',
                'insight': f'Positive trend: {trend_slope:.1f} enrollments/day increase',
                'priority': 'LOW',
                'action': 'Maintain current strategies and scale resources'
            })
        else:
            insights.append({
                'category': 'Growth Trend',
                'insight': f'Declining trend: {abs(trend_slope):.1f} enrollments/day decrease',
                'priority': 'HIGH',
                'action': 'Implement enrollment boost campaigns'
            })
        
        self.results['insights'] = insights
        
    def save_results(self):
        """Save executive summary"""
        print("Saving results...")
        
        summary = f"""AADHAAR ENROLLMENT ANALYSIS - EXECUTIVE SUMMARY
{'='*60}

DATASET OVERVIEW:
• Records: {self.results['eda']['total_records']:,}
• Enrollments: {self.results['eda']['total_enrollment']:,}
• States: {self.results['eda']['states']}
• Districts: {self.results['eda']['districts']}
• Period: {self.results['eda']['date_range']}

MODEL PERFORMANCE:
• Best Model: {self.results['best_model']}
• R² Score: {self.results['models'][self.results['best_model']]['R²']:.3f}
• Target: {'ACHIEVED' if self.results['models'][self.results['best_model']]['R²'] > 0.85 else 'NOT ACHIEVED'}

CLUSTERING: 5 clusters identified
ANOMALIES: {self.results['anomalies']['consensus']} consensus anomalies
FORECAST: 7-day predictions generated

STRATEGIC INSIGHTS:
{'='*60}
"""
        
        for i, insight in enumerate(self.results['insights'], 1):
            summary += f"""
{i}. {insight['category']} [{insight['priority']} PRIORITY]
   {insight['insight']}
   Action: {insight['action']}
"""
        
        summary += f"""
{'='*60}
FILES GENERATED:
• eda_dashboard.png - EDA visualizations
• anomaly_detection.png - Anomaly analysis
• clustering_analysis.png - Clustering results
• model_performance.png - Model comparison
• time_series_forecast.png - Forecast analysis
• executive_summary.txt - This summary

Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
"""
        
        with open('executive_summary.txt', 'w') as f:
            f.write(summary)
        
        self.data.to_csv('processed_data.csv', index=False)
        print("Results saved successfully!")
        
    def run_pipeline(self):
        """Execute complete pipeline"""
        print("Starting Aadhaar ML Pipeline")
        print("="*50)
        
        try:
            self.load_and_merge_data()
            self.eda_analysis()
            self.anomaly_detection()
            self.clustering_analysis()
            self.predictive_modeling()
            self.time_series_forecast()
            self.generate_insights()
            self.save_results()
            
            print("\nPipeline completed successfully!")
            print(f"Best Model: {self.results['best_model']} (R² = {self.results['models'][self.results['best_model']]['R²']:.3f})")
            print(f"Clusters: {self.results['clustering']['n_clusters']}")
            print(f"Anomalies: {self.results['anomalies']['consensus']}")
            print(f"Insights: {len(self.results['insights'])}")
            
        except Exception as e:
            print(f"Pipeline failed: {e}")
            import traceback
            traceback.print_exc()
            raise

if __name__ == "__main__":
    pipeline = AadhaarMLPipeline()
    pipeline.run_pipeline()
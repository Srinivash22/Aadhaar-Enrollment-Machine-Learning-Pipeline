#!/usr/bin/env python3
"""
Run Aadhaar ML Pipeline
"""

from aadhaar_pipeline import AadhaarMLPipeline

def main():
    print("Starting Aadhaar Enrollment ML Pipeline")
    print("="*50)
    
    try:
        pipeline = AadhaarMLPipeline()
        pipeline.run_pipeline()
        
        print("\nPipeline completed successfully!")
        print("\nGenerated files:")
        print("• eda_dashboard.png")
        print("• anomaly_detection.png") 
        print("• clustering_analysis.png")
        print("• model_performance.png")
        print("• time_series_forecast.png")
        print("• executive_summary.txt")
        print("• processed_data.csv")
        
    except Exception as e:
        print(f"Error: {e}")
        return 1
    
    return 0

if __name__ == "__main__":
    exit(main())
#!/usr/bin/env python3
"""
Launch Aadhaar ML Pipeline Dashboard
"""

import subprocess
import sys
import os

def main():
    print("🚀 Starting Aadhaar ML Pipeline Dashboard")
    print("="*50)
    
    try:
        # Check if streamlit is installed
        subprocess.run([sys.executable, "-c", "import streamlit"], check=True, capture_output=True)
        
        print("📊 Launching dashboard at http://localhost:8501")
        print("🔄 Dashboard will open in your browser automatically")
        print("⏹️  Press Ctrl+C to stop the dashboard")
        print("="*50)
        
        # Launch streamlit dashboard
        subprocess.run([
            sys.executable, "-m", "streamlit", "run", "dashboard.py",
            "--server.port", "8501",
            "--server.address", "localhost"
        ])
        
    except subprocess.CalledProcessError:
        print("❌ Streamlit not found. Installing...")
        subprocess.run([sys.executable, "-m", "pip", "install", "streamlit", "plotly"])
        print("✅ Installation complete. Rerun this script.")
    except KeyboardInterrupt:
        print("\n👋 Dashboard stopped by user")
    except Exception as e:
        print(f"❌ Error: {e}")

if __name__ == "__main__":
    main()
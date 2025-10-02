#!/usr/bin/env python3
"""
Launch the Financial NLP Data Explorer Dashboard

Run this to start the interactive UI for exploring your financial data.
"""

import subprocess
import sys
import os

def main():
    print("Launching Financial NLP Data Explorer Dashboard...")
    print("="*60)
    
    # Check if we're in the right directory
    parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if not os.path.exists(os.path.join(parent_dir, 'intermediate_datasets')):
        print("Error: intermediate_datasets folder not found!")
        print("   Please run this script from the dashboard directory.")
        return
    
    print("Found intermediate datasets")
    print("Starting Streamlit dashboard...")
    print("Dashboard will open in your browser at: http://localhost:8501")
    print("Press Ctrl+C to stop the dashboard")
    print("="*60)
    
    try:
        # Launch Streamlit
        current_dir = os.path.dirname(os.path.abspath(__file__))
        dashboard_path = os.path.join(current_dir, "financial_data_dashboard.py")
        
        subprocess.run([
            sys.executable, "-m", "streamlit", "run", 
            dashboard_path,
            "--server.port=8501",
            "--server.headless=false",
            "--browser.gatherUsageStats=false"
        ])
    except KeyboardInterrupt:
        print("\nDashboard stopped by user")
    except Exception as e:
        print(f"Error launching dashboard: {e}")

if __name__ == "__main__":
    main()
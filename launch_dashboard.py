#!/usr/bin/env python3
"""
Launch the Financial NLP Data Explorer Dashboard

Run this to start the interactive UI for exploring your financial data.
"""

import subprocess
import sys
import os

def main():
    print("🚀 Launching Financial NLP Data Explorer Dashboard...")
    print("="*60)
    
    # Check if we're in the right directory
    if not os.path.exists('intermediate_datasets'):
        print("❌ Error: intermediate_datasets folder not found!")
        print("   Please run this script from the project root directory.")
        return
    
    print("✅ Found intermediate datasets")
    print("📊 Starting Streamlit dashboard...")
    print("🌐 Dashboard will open in your browser at: http://localhost:8501")
    print("⚠️  Press Ctrl+C to stop the dashboard")
    print("="*60)
    
    try:
        # Launch Streamlit
        subprocess.run([
            sys.executable, "-m", "streamlit", "run", 
            "financial_data_dashboard.py",
            "--server.port=8501",
            "--server.headless=false",
            "--browser.gatherUsageStats=false"
        ])
    except KeyboardInterrupt:
        print("\n🛑 Dashboard stopped by user")
    except Exception as e:
        print(f"❌ Error launching dashboard: {e}")

if __name__ == "__main__":
    main()
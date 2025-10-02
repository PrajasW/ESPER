#!/usr/bin/env python3
"""
Generate tables from financial NLP datasets for results section
"""

import pandas as pd
import numpy as np
import os
from tabulate import tabulate
from datetime import datetime

# Set display options
pd.set_option('display.max_columns', None)
pd.set_option('display.width', 1000)
pd.set_option('display.float_format', '{:.3f}'.format)

print("Generating tables from financial NLP datasets...")
print("="*80)

# Define paths
data_dir = "intermediate_datasets"
output_dir = "results_tables"

# Create output directory if it doesn't exist
os.makedirs(output_dir, exist_ok=True)

def save_table(df, filename, title=None, format="markdown"):
    """Save dataframe as a table in specified format"""
    if title:
        print(f"\n{title}")
    
    table_str = tabulate(df, headers='keys', tablefmt=format, showindex=False)
    print(table_str)
    
    filepath = os.path.join(output_dir, filename)
    with open(filepath, 'w') as f:
        if title:
            f.write(f"# {title}\n\n")
        f.write(table_str)
    
    print(f"\nTable saved to {filepath}")

# Load datasets
try:
    # Model results
    model_results = pd.read_csv(os.path.join(data_dir, "08_model_training_results.csv"))
    
    # Integrated news-stock data
    integrated_data = pd.read_csv(os.path.join(data_dir, "06_integrated_news_stock_data.csv"))
    
    # News with sentiment
    sentiment_data = pd.read_csv(os.path.join(data_dir, "03_news_with_finbert_sentiment.csv"))
    
    # Stock data summary
    stock_summary = pd.read_csv(os.path.join(data_dir, "05_stock_data_summary.csv"))
    
    # Stock mentions
    stock_mentions = pd.read_csv(os.path.join(data_dir, "02_stock_mentions.csv"))
    
    print("Datasets loaded successfully")
except Exception as e:
    print(f"Error loading datasets: {e}")
    exit(1)

# Table 1: Model Performance Comparison
print("\n1. Generating model performance comparison table...")
model_perf = model_results.copy()
model_perf['Accuracy'] = model_perf['Accuracy'].apply(lambda x: f"{x*100:.2f}%")
model_perf['AUC'] = model_perf['AUC'].apply(lambda x: f"{x:.3f}")
# Note: F1, Precision, Recall not in the dataset
model_perf['CV_Mean'] = model_perf['CV_Mean'].apply(lambda x: f"{x*100:.2f}%")
model_perf['CV_Std'] = model_perf['CV_Std'].apply(lambda x: f"±{x*100:.2f}%")
model_perf['Training_Samples'] = model_perf['Training_Samples'].apply(lambda x: f"{x:,}")
model_perf['Test_Samples'] = model_perf['Test_Samples'].apply(lambda x: f"{x:,}")

# Sort by accuracy descending
model_perf = model_perf.sort_values('Accuracy', ascending=False)

# Select relevant columns
model_table = model_perf[['Model', 'Accuracy', 'AUC', 'CV_Mean', 'CV_Std', 'Training_Samples', 'Test_Samples']]
save_table(model_table, "table1_model_performance.md", "Model Performance Comparison")

# Table 2: Sentiment Distribution by Stock
print("\n2. Generating sentiment distribution by stock table...")
if 'Primary_Stock' in integrated_data.columns and 'finbert_compound' in integrated_data.columns:
    # Create sentiment categories
    integrated_data['Sentiment'] = pd.cut(
        integrated_data['finbert_compound'], 
        bins=[-1, -0.1, 0.1, 1], 
        labels=['Negative', 'Neutral', 'Positive']
    )
    
    # Get top 10 stocks by article count
    top_stocks = integrated_data['Primary_Stock'].value_counts().head(10).index
    
    # Filter for top stocks
    stock_sentiment = integrated_data[integrated_data['Primary_Stock'].isin(top_stocks)]
    
    # Create pivot table of sentiment distribution
    sentiment_table = pd.pivot_table(
        stock_sentiment,
        values='finbert_compound',
        index='Primary_Stock',
        columns='Sentiment',
        aggfunc='count',
        fill_value=0
    )
    
    # Add total column and calculate percentages
    sentiment_table['Total'] = sentiment_table.sum(axis=1)
    
    for col in ['Negative', 'Neutral', 'Positive']:
        sentiment_table[f'{col} %'] = (sentiment_table[col] / sentiment_table['Total'] * 100).round(1).astype(str) + '%'
    
    # Reorder columns and rename index
    sentiment_table = sentiment_table[['Negative', 'Negative %', 'Neutral', 'Neutral %', 'Positive', 'Positive %', 'Total']]
    sentiment_table.index = sentiment_table.index.str.replace('.NS', '')
    
    save_table(sentiment_table.reset_index(), "table2_sentiment_by_stock.md", "Sentiment Distribution by Top 10 Stocks")

# Table 3: Stock Performance Statistics
print("\n3. Generating stock performance statistics table...")
if 'Symbol' in stock_summary.columns:
    # Get relevant performance metrics
    perf_metrics = stock_summary.copy()
    
    # Clean up the symbols
    perf_metrics['Symbol'] = perf_metrics['Symbol'].str.replace('.NS', '')
    
    # Extract min and max price from Price_Range
    if 'Price_Range' in perf_metrics.columns:
        perf_metrics[['Min_Price', 'Max_Price']] = perf_metrics['Price_Range'].str.split(' - ', expand=True)
        perf_metrics['Min_Price'] = perf_metrics['Min_Price'].astype(float)
        perf_metrics['Max_Price'] = perf_metrics['Max_Price'].astype(float)
    
    # Select and rename columns for clarity
    stock_table = perf_metrics[['Symbol', 'Trading_Days', 'Avg_Volume', 'Min_Price', 'Max_Price']].copy()
    
    # Format the numbers
    stock_table['Avg_Volume'] = (stock_table['Avg_Volume']/1000).round(0).astype(int)
    stock_table['Price_Range_Pct'] = ((stock_table['Max_Price'] - stock_table['Min_Price']) / stock_table['Min_Price'] * 100).round(2)
    stock_table['Min_Price'] = stock_table['Min_Price'].round(2)
    stock_table['Max_Price'] = stock_table['Max_Price'].round(2)
    
    # Rename columns
    stock_table.columns = ['Stock', 'Trading Days', 'Avg Volume (K)', 'Min Price (INR)', 'Max Price (INR)', 'Range (%)']
    
    save_table(stock_table.head(10), "table3_stock_performance.md", "Top 10 Stock Performance Statistics")

# Table 4: News to Stock Prediction Correlation
print("\n4. Generating news-stock correlation table...")
if 'finbert_compound' in integrated_data.columns and 'stock_Next_Day_Up' in integrated_data.columns:
    # Create sentiment bins
    sentiment_bins = pd.cut(
        integrated_data['finbert_compound'],
        bins=[-1, -0.5, -0.1, 0.1, 0.5, 1],
        labels=['Strong Negative', 'Negative', 'Neutral', 'Positive', 'Strong Positive']
    )
    
    # Group by sentiment bins and calculate next day performance
    sentiment_prediction = pd.DataFrame({
        'Sentiment Range': sentiment_bins,
        'Next Day Up': integrated_data['stock_Next_Day_Up']
    })
    
    correlation_table = sentiment_prediction.groupby('Sentiment Range').agg(
        Total_News=('Next Day Up', 'count'),
        Up_Next_Day=('Next Day Up', 'sum'),
        Up_Probability=('Next Day Up', lambda x: np.mean(x) * 100)
    ).reset_index()
    
    correlation_table['Up_Probability'] = correlation_table['Up_Probability'].round(2).astype(str) + '%'
    correlation_table['Down_Probability'] = (100 - correlation_table['Up_Probability'].str.rstrip('%').astype(float)).round(2).astype(str) + '%'
    
    save_table(correlation_table, "table4_sentiment_prediction.md", "News Sentiment to Next-Day Stock Direction Correlation")

# Table 5: Most Mentioned Stocks
print("\n5. Generating most mentioned stocks table...")
if 'primary_stock' in stock_mentions.columns:
    # Count occurrences of each stock as primary stock
    stock_counts = stock_mentions['primary_stock'].value_counts().reset_index()
    stock_counts.columns = ['Stock', 'Count']
    
    # Clean up stock symbols
    stock_counts['Stock'] = stock_counts['Stock'].str.replace('.NS', '')
    
    # Get top 15
    top_mentions = stock_counts.head(15)
    
    # Keep relevant columns
    mention_table = top_mentions[['Stock', 'Count']]
    mention_table.columns = ['Stock Symbol', 'Mention Count']
    
    save_table(mention_table, "table5_most_mentioned.md", "Most Mentioned Stocks in News Articles")

print("\n" + "="*80)
print(f"All tables generated successfully in the '{output_dir}' directory")
print("="*80)
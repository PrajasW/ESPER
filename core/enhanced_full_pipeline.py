import pandas as pd
import numpy as np
import yfinance as yf
from datetime import datetime, timedelta
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
import os
warnings.filterwarnings('ignore')

# Advanced libraries (with fallback)
try:
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    from transformers import RobertaTokenizer, RobertaModel
    import torch
    TRANSFORMERS_AVAILABLE = True
    print("Advanced transformers available")
except ImportError:
    TRANSFORMERS_AVAILABLE = False
    print("Warning: Advanced transformers not available - using standard methods")

# Standard ML libraries
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score, confusion_matrix
import re
from collections import Counter

class EnhancedFinancialNLPPipeline:
    """
    full dataset processing
    """
    
    def __init__(self):
        self.news_data = None
        self.stock_data_dict = {}  # Multiple stocks data
        self.integrated_data = None
        self.model = None
        self.scaler = StandardScaler()
        
        # Create output directory for intermediate datasets
        self.output_dir = "intermediate_datasets"
        os.makedirs(self.output_dir, exist_ok=True)
        
        # Comprehensive stock symbol mapping
        self.stock_symbols = {
            # Reliance Industries
            'reliance': 'RELIANCE.NS',
            'reliance industries': 'RELIANCE.NS',
            'ril': 'RELIANCE.NS',
            
            # TCS
            'tcs': 'TCS.NS',
            'tata consultancy': 'TCS.NS',
            'tata consultancy services': 'TCS.NS',
            
            # HDFC Bank
            'hdfc': 'HDFCBANK.NS',
            'hdfc bank': 'HDFCBANK.NS',
            'housing development finance': 'HDFCBANK.NS',
            
            # Infosys
            'infosys': 'INFY.NS',
            'infy': 'INFY.NS',
            
            # ICICI Bank
            'icici': 'ICICIBANK.NS',
            'icici bank': 'ICICIBANK.NS',
            
            # Bharti Airtel
            'bharti airtel': 'BHARTIARTL.NS',
            'airtel': 'BHARTIARTL.NS',
            'bharti': 'BHARTIARTL.NS',
            
            # ITC
            'itc': 'ITC.NS',
            'indian tobacco': 'ITC.NS',
            
            # State Bank of India
            'sbi': 'SBIN.NS',
            'state bank': 'SBIN.NS',
            'state bank of india': 'SBIN.NS',
            
            # Hindustan Unilever
            'hul': 'HINDUNILVR.NS',
            'hindustan unilever': 'HINDUNILVR.NS',
            'unilever': 'HINDUNILVR.NS',
            
            # Larsen & Toubro
            'lt': 'LT.NS',
            'l&t': 'LT.NS',
            'larsen': 'LT.NS',
            'larsen toubro': 'LT.NS',
            
            # Bajaj Finance
            'bajaj finance': 'BAJFINANCE.NS',
            'bajaj': 'BAJFINANCE.NS',
            
            # Maruti Suzuki
            'maruti': 'MARUTI.NS',
            'maruti suzuki': 'MARUTI.NS',
            'suzuki': 'MARUTI.NS',
            
            # Asian Paints
            'asian paints': 'ASIANPAINT.NS',
            
            # Wipro
            'wipro': 'WIPRO.NS',
            
            # Tech Mahindra
            'tech mahindra': 'TECHM.NS',
            'mahindra': 'TECHM.NS',
            
            # Adani Enterprises
            'adani enterprises': 'ADANIENT.NS',
            'adani': 'ADANIENT.NS',
            
            # Adani Ports
            'adani ports': 'ADANIPORTS.NS',
            'adani port': 'ADANIPORTS.NS',
            'adani ports and special economic zone': 'ADANIPORTS.NS',
            
            # Apollo Hospitals
            'apollo hospitals': 'APOLLOHOSP.NS',
            'apollo': 'APOLLOHOSP.NS',
            
            # Axis Bank
            'axis bank': 'AXISBANK.NS',
            'axis': 'AXISBANK.NS',
            
            # Bajaj Auto
            'bajaj auto': 'BAJAJ-AUTO.NS',
            
            # Bajaj Finserv
            'bajaj finserv': 'BAJAJFINSV.NS',
            
            # BPCL (Bharat Petroleum)
            'bpcl': 'BPCL.NS',
            'bharat petroleum': 'BPCL.NS',
            
            # Britannia Industries
            'britannia': 'BRITANNIA.NS',
            'britannia industries': 'BRITANNIA.NS',
            
            # Cipla
            'cipla': 'CIPLA.NS',
            
            # Coal India
            'coal india': 'COALINDIA.NS',
            
            # Divis Laboratories
            'divis': 'DIVISLAB.NS',
            'divis laboratories': 'DIVISLAB.NS',
            'divis labs': 'DIVISLAB.NS',
            
            # Dr Reddy's Laboratories
            'dr reddy': 'DRREDDY.NS',
            'dr reddys': 'DRREDDY.NS',
            'dr reddys laboratories': 'DRREDDY.NS',
            
            # Eicher Motors
            'eicher': 'EICHERMOT.NS',
            'eicher motors': 'EICHERMOT.NS',
            'royal enfield': 'EICHERMOT.NS',
            
            # Grasim Industries
            'grasim': 'GRASIM.NS',
            'grasim industries': 'GRASIM.NS',
            
            # HCL Technologies
            'hcl': 'HCLTECH.NS',
            'hcl tech': 'HCLTECH.NS',
            'hcl technologies': 'HCLTECH.NS',
            
            # HDFC Life
            'hdfc life': 'HDFCLIFE.NS',
            
            # Hero MotoCorp
            'hero': 'HEROMOTOCO.NS',
            'hero motocorp': 'HEROMOTOCO.NS',
            
            # Hindalco
            'hindalco': 'HINDALCO.NS',
            'hindalco industries': 'HINDALCO.NS',
            
            # IndusInd Bank
            'indusind': 'INDUSINDBK.NS',
            'indusind bank': 'INDUSINDBK.NS',
            
            # JSW Steel
            'jsw': 'JSWSTEEL.NS',
            'jsw steel': 'JSWSTEEL.NS',
            
            # Kotak Mahindra Bank
            'kotak': 'KOTAKBANK.NS',
            'kotak bank': 'KOTAKBANK.NS',
            'kotak mahindra': 'KOTAKBANK.NS',
            'kotak mahindra bank': 'KOTAKBANK.NS',
            
            # Mahindra & Mahindra
            'm&m': 'M&M.NS',
            'mahindra and mahindra': 'M&M.NS',
            
            # Nestle India
            'nestle': 'NESTLEIND.NS',
            'nestle india': 'NESTLEIND.NS',
            
            # NTPC
            'ntpc': 'NTPC.NS',
            'national thermal power corporation': 'NTPC.NS',
            
            # Oil and Natural Gas Corporation
            'ongc': 'ONGC.NS',
            'oil and natural gas': 'ONGC.NS',
            'oil and natural gas corporation': 'ONGC.NS',
            
            # Power Grid Corporation
            'powergrid': 'POWERGRID.NS',
            'power grid': 'POWERGRID.NS',
            'power grid corporation': 'POWERGRID.NS',
            
            # SBI Life Insurance
            'sbi life': 'SBILIFE.NS',
            
            # Sun Pharmaceutical
            'sun pharma': 'SUNPHARMA.NS',
            'sun pharmaceutical': 'SUNPHARMA.NS',
            
            # Tata Consumer Products
            'tata consumer': 'TATACONSUM.NS',
            'tata consumer products': 'TATACONSUM.NS',
            
            # Tata Motors
            'tata motors': 'TATAMOTORS.NS',
            
            # Tata Steel
            'tata steel': 'TATASTEEL.NS',
            
            # Titan Company
            'titan': 'TITAN.NS',
            'titan company': 'TITAN.NS',
            
            # UltraTech Cement
            'ultratech': 'ULTRACEMCO.NS',
            'ultratech cement': 'ULTRACEMCO.NS',
            
            # UPL Limited
            'upl': 'UPL.NS',
            
            # Nifty 50 Index
            'nifty': '^NSEI',
            'nifty 50': '^NSEI',
            'nifty50': '^NSEI'
        }
        
        # Financial sentiment lexicon (expanded)
        self.financial_sentiment = {
            'bullish': 1.0, 'bearish': -1.0, 'buy': 0.8, 'sell': -0.8,
            'positive': 0.6, 'negative': -0.6, 'growth': 0.7, 'decline': -0.7,
            'surge': 0.9, 'crash': -1.0, 'rally': 0.8, 'fall': -0.6,
            'gain': 0.5, 'loss': -0.5, 'up': 0.4, 'down': -0.4,
            'strong': 0.6, 'weak': -0.6, 'beat': 0.7, 'miss': -0.7,
            'outperform': 0.8, 'underperform': -0.8, 'upgrade': 0.7, 'downgrade': -0.7,
            'profit': 0.6, 'revenue': 0.4, 'earnings': 0.5, 'dividend': 0.6,
            'expansion': 0.7, 'merger': 0.5, 'acquisition': 0.6, 'ipo': 0.5,
            'bankruptcy': -1.0, 'debt': -0.4, 'lawsuit': -0.6, 'fine': -0.5
        }
        
        # Load transformer models if available
        if TRANSFORMERS_AVAILABLE:
            self.load_transformer_models()
    
    def load_transformer_models(self):
        """Load FinBERT and RoBERTa models"""
        try:
            print("🔧 Loading FinBERT for financial sentiment...")
            self.finbert_tokenizer = AutoTokenizer.from_pretrained("ProsusAI/finbert")
            self.finbert_model = AutoModelForSequenceClassification.from_pretrained("ProsusAI/finbert")
            
            print("🔧 Loading RoBERTa for semantic understanding...")
            self.roberta_tokenizer = RobertaTokenizer.from_pretrained("roberta-base")
            self.roberta_model = RobertaModel.from_pretrained("roberta-base")
            
            print("Transformer models loaded successfully")
        except Exception as e:
            print(f"Error loading transformers: {e}")
            global TRANSFORMERS_AVAILABLE
            TRANSFORMERS_AVAILABLE = False
    
    def load_news_data(self, filepath):
        """Load and preprocess financial news data - FULL DATASET"""
        print("Loading financial news data (FULL DATASET)...")
        
        try:
            self.news_data = pd.read_csv(filepath)
            print(f"Loaded {len(self.news_data)} news articles (NO SAMPLING)")
            
            # Data preprocessing
            self.news_data['Date'] = pd.to_datetime(self.news_data['Date'])
            self.news_data['Content'] = self.news_data['Content'].fillna('')
            self.news_data['Title'] = self.news_data['Title'].fillna('')
            self.news_data['Combined_Text'] = self.news_data['Title'] + ' ' + self.news_data['Content']
            
            print(f"Date range: {self.news_data['Date'].min()} to {self.news_data['Date'].max()}")
            
            # Save intermediate dataset
            print(" Saving preprocessed news data...")
            self.news_data.to_csv(f"{self.output_dir}/01_preprocessed_news.csv", index=False)
            print(f"   Saved to: {self.output_dir}/01_preprocessed_news.csv")
            
            return True
            
        except Exception as e:
            print(f"Error loading news data: {e}")
            return False
    
    def extract_stock_mentions(self):
        """Extract and map stock mentions from news articles"""
        print("Extracting stock mentions from news articles...")
        
        stock_mentions = []
        
        for idx, row in self.news_data.iterrows():
            text = row['Combined_Text'].lower()
            mentioned_stocks = []
            
            # Search for stock mentions
            for company_name, symbol in self.stock_symbols.items():
                if company_name in text:
                    mentioned_stocks.append(symbol)
            
            # Remove duplicates and keep unique symbols
            unique_stocks = list(set(mentioned_stocks))
            
            # If no specific stock mentioned, assign to major index stock (RELIANCE)
            if not unique_stocks:
                unique_stocks = ['RELIANCE.NS']  # Default major stock
            
            stock_mentions.append({
                'news_index': idx,
                'date': row['Date'],
                'mentioned_stocks': unique_stocks,
                'primary_stock': unique_stocks[0],  # First mentioned or default
                'stock_count': len(unique_stocks)
            })
        
        self.news_data['Primary_Stock'] = [mention['primary_stock'] for mention in stock_mentions]
        self.news_data['All_Mentioned_Stocks'] = [mention['mentioned_stocks'] for mention in stock_mentions]
        self.news_data['Stock_Count'] = [mention['stock_count'] for mention in stock_mentions]
        
        # Analysis of stock mentions
        stock_distribution = pd.Series([mention['primary_stock'] for mention in stock_mentions]).value_counts()
        print(f"Stock mention distribution:")
        for stock, count in stock_distribution.head(10).items():
            print(f"   • {stock}: {count} articles ({count/len(self.news_data)*100:.1f}%)")
        
        # Save stock mentions dataset
        stock_mentions_df = pd.DataFrame(stock_mentions)
        stock_mentions_df.to_csv(f"{self.output_dir}/02_stock_mentions.csv", index=False)
        print(f" Saved stock mentions to: {self.output_dir}/02_stock_mentions.csv")
        
        return stock_distribution.index.tolist()  # Return list of mentioned stocks
    
    def analyze_news_sentiment(self):
        """Analyze sentiment using available methods - FULL DATASET"""
        print("Analyzing news sentiment for FULL dataset...")
        
        if TRANSFORMERS_AVAILABLE and hasattr(self, 'finbert_model'):
            return self._analyze_with_finbert()
        else:
            return self._analyze_with_lexicon()
    
    def _analyze_with_finbert(self):
        """Analyze sentiment using FinBERT - FULL DATASET"""
        print("🤖 Using FinBERT for financial sentiment analysis (FULL DATASET)...")
        
        sentiments = []
        total_articles = len(self.news_data)
        
        for i, text in enumerate(self.news_data['Combined_Text']):
            if i % 500 == 0:
                print(f"   Processing {i+1}/{total_articles} ({i/total_articles*100:.1f}%)...")
            
            try:
                inputs = self.finbert_tokenizer(
                    text[:512], 
                    return_tensors="pt", 
                    truncation=True, 
                    padding=True
                )
                
                with torch.no_grad():
                    outputs = self.finbert_model(**inputs)
                    predictions = torch.nn.functional.softmax(outputs.logits, dim=-1)
                
                scores = predictions[0].tolist()
                sentiments.append({
                    'positive': scores[0],
                    'negative': scores[1], 
                    'neutral': scores[2],
                    'compound': scores[0] - scores[1]
                })
                
            except Exception as e:
                print(f"   Error processing text {i}: {e}")
                sentiments.append({'positive': 0.33, 'negative': 0.33, 'neutral': 0.34, 'compound': 0})
        
        # Add sentiment features
        self.news_data['finbert_positive'] = [s['positive'] for s in sentiments]
        self.news_data['finbert_negative'] = [s['negative'] for s in sentiments]
        self.news_data['finbert_neutral'] = [s['neutral'] for s in sentiments]
        self.news_data['finbert_compound'] = [s['compound'] for s in sentiments]
        
        # Save sentiment analysis dataset
        print(" Saving FinBERT sentiment analysis...")
        self.news_data.to_csv(f"{self.output_dir}/03_news_with_finbert_sentiment.csv", index=False)
        print(f"   Saved to: {self.output_dir}/03_news_with_finbert_sentiment.csv")
        
        print("FinBERT sentiment analysis completed for FULL dataset")
        return True
    
    def _analyze_with_lexicon(self):
        """Analyze sentiment using financial lexicon - FULL DATASET"""
        print("Using financial lexicon for sentiment analysis (FULL DATASET)...")
        
        sentiments = []
        for i, text in enumerate(self.news_data['Combined_Text']):
            if i % 1000 == 0:
                print(f"   Processing {i+1}/{len(self.news_data)}...")
            
            words = re.findall(r'\b\w+\b', text.lower())
            
            # Calculate sentiment score
            sentiment_score = 0
            sentiment_count = 0
            
            for word in words:
                if word in self.financial_sentiment:
                    sentiment_score += self.financial_sentiment[word]
                    sentiment_count += 1
            
            if sentiment_count > 0:
                avg_sentiment = sentiment_score / sentiment_count
                # Convert to positive/negative/neutral
                if avg_sentiment > 0.1:
                    pos, neg, neu = 0.7, 0.1, 0.2
                elif avg_sentiment < -0.1:
                    pos, neg, neu = 0.1, 0.7, 0.2
                else:
                    pos, neg, neu = 0.2, 0.2, 0.6
                
                sentiments.append({
                    'positive': pos,
                    'negative': neg,
                    'neutral': neu,
                    'compound': avg_sentiment
                })
            else:
                sentiments.append({'positive': 0.33, 'negative': 0.33, 'neutral': 0.34, 'compound': 0})
        
        # Add sentiment features
        self.news_data['lexicon_positive'] = [s['positive'] for s in sentiments]
        self.news_data['lexicon_negative'] = [s['negative'] for s in sentiments]
        self.news_data['lexicon_neutral'] = [s['neutral'] for s in sentiments]
        self.news_data['lexicon_compound'] = [s['compound'] for s in sentiments]
        
        # Save sentiment analysis dataset
        print(" Saving lexicon sentiment analysis...")
        self.news_data.to_csv(f"{self.output_dir}/03_news_with_lexicon_sentiment.csv", index=False)
        print(f"   Saved to: {self.output_dir}/03_news_with_lexicon_sentiment.csv")
        print("Lexicon sentiment analysis completed for FULL dataset")
        return True
    
    def extract_semantic_features(self):
        """Extract semantic features using available methods - FULL DATASET"""
        print("🧠 Extracting semantic features for FULL dataset...")
        if TRANSFORMERS_AVAILABLE and hasattr(self, 'roberta_model'):
            return self._extract_with_roberta()
        else:
            return self._extract_with_tfidf()
    
    def _extract_with_roberta(self):
        """Extract semantic features using RoBERTa - FULL DATASET"""
        print("🤖 Using RoBERTa for semantic feature extraction (FULL DATASET)...")
        
        embeddings = []
        total_articles = len(self.news_data)
        
        for i, text in enumerate(self.news_data['Combined_Text']):
            if i % 200 == 0:
                print(f"   Processing {i+1}/{total_articles} ({i/total_articles*100:.1f}%)...")
            
            try:
                inputs = self.roberta_tokenizer(
                    text[:256],
                    return_tensors="pt",
                    truncation=True,
                    padding=True
                )
                
                with torch.no_grad():
                    outputs = self.roberta_model(**inputs)
                    embedding = outputs.last_hidden_state.mean(dim=1).squeeze().numpy()
                    embeddings.append(embedding)
                    
            except Exception as e:
                print(f"   Error processing text {i}: {e}")
                embeddings.append(np.zeros(768))
        
        # Reduce dimensionality
        embeddings_array = np.array(embeddings)
        
        # Add statistical features
        self.news_data['roberta_mean'] = embeddings_array.mean(axis=1)
        self.news_data['roberta_std'] = embeddings_array.std(axis=1)
        self.news_data['roberta_max'] = embeddings_array.max(axis=1)
        self.news_data['roberta_min'] = embeddings_array.min(axis=1)
        
        # Add principal components
        from sklearn.decomposition import PCA
        pca = PCA(n_components=10)
        pca_features = pca.fit_transform(embeddings_array)
        
        for i in range(10):
            self.news_data[f'roberta_pca_{i}'] = pca_features[:, i]
        
        # Save semantic features dataset
        print(" Saving RoBERTa semantic features...")
        self.news_data.to_csv(f"{self.output_dir}/04_news_with_roberta_features.csv", index=False)
        print(f"   Saved to: {self.output_dir}/04_news_with_roberta_features.csv")
        
        print("RoBERTa semantic extraction completed for FULL dataset")
        return True
    
    def _extract_with_tfidf(self):
        """Extract semantic features using TF-IDF - FULL DATASET"""
        print("Using TF-IDF for semantic feature extraction (FULL DATASET)...")
        
        # TF-IDF vectorization
        tfidf = TfidfVectorizer(
            max_features=100,
            ngram_range=(1, 2),
            stop_words='english'
        )
        
        tfidf_matrix = tfidf.fit_transform(self.news_data['Combined_Text'])
        
        # Dimensionality reduction
        svd = TruncatedSVD(n_components=10)
        semantic_features = svd.fit_transform(tfidf_matrix)
        
        for i in range(10):
            self.news_data[f'tfidf_semantic_{i}'] = semantic_features[:, i]
        
        # Save semantic features dataset
        print(" Saving TF-IDF semantic features...")
        self.news_data.to_csv(f"{self.output_dir}/04_news_with_tfidf_features.csv", index=False)
        print(f"   Saved to: {self.output_dir}/04_news_with_tfidf_features.csv")
        
        print("TF-IDF semantic extraction completed for FULL dataset")
        return True
    
    def fetch_multi_stock_data(self, stock_symbols=None, start_date='2025-01-01', end_date='2025-09-29'):
        """Fetch OHLCV data for MULTIPLE stocks"""
        print(f"Fetching OHLCV data for MULTIPLE stocks...")
        
        if stock_symbols is None:
            # Get unique stocks mentioned in news
            stock_symbols = self.news_data['Primary_Stock'].unique().tolist()
        
        print(f"Target stocks: {len(stock_symbols)} symbols")
        for symbol in stock_symbols[:10]:  # Show first 10
            print(f"   • {symbol}")
        if len(stock_symbols) > 10:
            print(f"   ... and {len(stock_symbols) - 10} more")
        
        successful_downloads = 0
        failed_downloads = []
        
        for symbol in stock_symbols:
            try:
                print(f"   Downloading {symbol}...")
                stock_data = yf.download(symbol, start=start_date, end=end_date, progress=False)
                
                if len(stock_data) == 0:
                    print(f"      Warning: No data for {symbol}")
                    failed_downloads.append(symbol)
                    continue
                
                # Handle multi-level columns
                if isinstance(stock_data.columns, pd.MultiIndex):
                    stock_data.columns = ['Close', 'High', 'Low', 'Open', 'Volume']
                
                stock_data = stock_data.reset_index()
                stock_data['Symbol'] = symbol
                
                # Calculate technical indicators
                self._calculate_technical_indicators(stock_data)
                
                # Create prediction targets
                self._create_prediction_targets(stock_data)
                
                self.stock_data_dict[symbol] = stock_data
                successful_downloads += 1
                print(f"      {len(stock_data)} trading days")
                
            except Exception as e:
                print(f"      Error downloading {symbol}: {e}")
                failed_downloads.append(symbol)
        
        print(f"\nMulti-stock download summary:")
        print(f"   Successful: {successful_downloads} stocks")
        print(f"   Failed: {len(failed_downloads)} stocks")
        
        if failed_downloads:
            print(f"   Failed stocks: {failed_downloads[:5]}{'...' if len(failed_downloads) > 5 else ''}")
        
        # Combine all stock data
        if self.stock_data_dict:
            combined_stock_data = pd.concat(self.stock_data_dict.values(), ignore_index=True)
            
            # Save multi-stock dataset
            print(" Saving multi-stock OHLCV data...")
            combined_stock_data.to_csv(f"{self.output_dir}/05_multi_stock_ohlcv_data.csv", index=False)
            print(f"   Saved to: {self.output_dir}/05_multi_stock_ohlcv_data.csv")
            
            # Save individual stock summaries
            stock_summary = []
            for symbol, data in self.stock_data_dict.items():
                stock_summary.append({
                    'Symbol': symbol,
                    'Trading_Days': len(data),
                    'Date_Range_Start': data['Date'].min(),
                    'Date_Range_End': data['Date'].max(),
                    'Avg_Volume': data['Volume'].mean(),
                    'Price_Range': f"{data['Close'].min():.2f} - {data['Close'].max():.2f}"
                })
            
            stock_summary_df = pd.DataFrame(stock_summary)
            stock_summary_df.to_csv(f"{self.output_dir}/05_stock_data_summary.csv", index=False)
            print(f"   Stock summary saved to: {self.output_dir}/05_stock_data_summary.csv")
            
            print("Multi-stock data processing completed")
            return successful_downloads > 0
        else:
            print("No stock data successfully downloaded")
            return False
    
    def _calculate_technical_indicators(self, df):
        """Calculate comprehensive technical indicators"""
        # Price features
        df['Price_Range'] = df['High'] - df['Low']
        df['Price_Change'] = df['Close'] - df['Open']
        df['Price_Change_Pct'] = (df['Close'] - df['Open']) / df['Open'] * 100
        
        # Returns
        df['Daily_Return'] = df['Close'].pct_change()
        df['Log_Return'] = np.log(df['Close'] / df['Close'].shift(1))
        
        # Moving averages
        df['MA_5'] = df['Close'].rolling(5).mean()
        df['MA_10'] = df['Close'].rolling(10).mean()
        df['MA_20'] = df['Close'].rolling(20).mean()
        df['MA_50'] = df['Close'].rolling(50).mean()
        
        # RSI
        df['RSI'] = self._calculate_rsi(df['Close'])
        
        # Bollinger Bands
        bb_ma = df['Close'].rolling(20).mean()
        bb_std = df['Close'].rolling(20).std()
        df['BB_Upper'] = bb_ma + (2 * bb_std)
        df['BB_Lower'] = bb_ma - (2 * bb_std)
        df['BB_Width'] = df['BB_Upper'] - df['BB_Lower']
        df['BB_Position'] = (df['Close'] - df['BB_Lower']) / df['BB_Width']
        
        # Volume indicators
        df['Volume_MA'] = df['Volume'].rolling(20).mean()
        df['Volume_Ratio'] = df['Volume'] / (df['Volume_MA'] + 1e-6)
        
        # Volatility
        df['Volatility'] = df['Daily_Return'].rolling(10).std()
        
        # Trading signals
        df['Above_MA5'] = (df['Close'] > df['MA_5']).astype(int)
        df['Above_MA20'] = (df['Close'] > df['MA_20']).astype(int)
        df['RSI_Overbought'] = (df['RSI'] > 70).astype(int)
        df['RSI_Oversold'] = (df['RSI'] < 30).astype(int)
        df['BB_Breakout'] = (df['Close'] > df['BB_Upper']).astype(int)
        df['Volume_Spike'] = (df['Volume_Ratio'] > 1.5).astype(int)
    
    def _calculate_rsi(self, prices, period=14):
        """Calculate RSI"""
        delta = prices.diff()
        gain = (delta.where(delta > 0, 0)).rolling(period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(period).mean()
        rs = gain / (loss + 1e-6)
        return 100 - (100 / (1 + rs))
    
    def _create_prediction_targets(self, df):
        """Create prediction targets"""
        # Next day targets
        df['Next_Day_Return'] = df['Daily_Return'].shift(-1)
        df['Next_Day_Up'] = (df['Next_Day_Return'] > 0).astype(int)
        df['Next_Day_Strong_Up'] = (df['Next_Day_Return'] > 0.02).astype(int)
        df['Next_Day_Strong_Down'] = (df['Next_Day_Return'] < -0.02).astype(int)
        
        # Multi-day targets
        df['Next_Week_Up'] = (df['Close'].shift(-5) > df['Close']).astype(int)
        df['Next_Month_Up'] = (df['Close'].shift(-20) > df['Close']).astype(int)
    
    def integrate_news_and_stocks(self):
        """Integrate news with corresponding stock data"""
        print("Integrating news with multi-stock data...")
        
        if self.news_data is None or not self.stock_data_dict:
            print("Missing news or stock data")
            return False
        
        integrated_records = []
        successful_matches = 0
        failed_matches = 0
        
        for _, news_row in self.news_data.iterrows():
            primary_stock = news_row['Primary_Stock']
            news_date = news_row['Date'].date()
            
            if primary_stock in self.stock_data_dict:
                stock_data = self.stock_data_dict[primary_stock]
                stock_dates = pd.to_datetime(stock_data['Date']).dt.date
                
                # Find closest trading day (within 3 days)
                date_diffs = abs(stock_dates - news_date)
                closest_idx = date_diffs.idxmin()
                
                if date_diffs.iloc[closest_idx].days <= 3:
                    # Combine news and stock data
                    combined_row = news_row.copy()
                    stock_row = stock_data.iloc[closest_idx]
                    
                    # Add stock features with prefix to avoid column conflicts
                    for col in stock_data.columns:
                        if col not in ['Date', 'Symbol']:
                            combined_row[f'stock_{col}'] = stock_row[col]
                    
                    # Add metadata
                    combined_row['matched_stock_date'] = stock_row['Date']
                    combined_row['date_diff_days'] = date_diffs.iloc[closest_idx].days
                    
                    integrated_records.append(combined_row)
                    successful_matches += 1
                else:
                    failed_matches += 1
            else:
                failed_matches += 1
        
        if integrated_records:
            self.integrated_data = pd.DataFrame(integrated_records)
            
            print(f"Integration results:")
            print(f"   • Successful matches: {successful_matches}")
            print(f"   • Failed matches: {failed_matches}")
            print(f"   • Success rate: {successful_matches/(successful_matches+failed_matches)*100:.1f}%")
            print(f"   • Final integrated records: {len(self.integrated_data)}")
            
            # Stock distribution in integrated data
            stock_dist = self.integrated_data['Primary_Stock'].value_counts()
            print(f"   • Stock distribution (top 10):")
            for stock, count in stock_dist.head(10).items():
                print(f"     - {stock}: {count} articles")
            
            # Save integrated dataset
            print(" Saving integrated dataset...")
            self.integrated_data.to_csv(f"{self.output_dir}/06_integrated_news_stock_data.csv", index=False)
            print(f"   Saved to: {self.output_dir}/06_integrated_news_stock_data.csv")
            
            return True
        else:
            print("No successful integrations")
            return False
    
    def prepare_features(self):
        """Prepare features for modeling"""
        print("🔧 Preparing features for modeling...")
        
        if self.integrated_data is None:
            print("No integrated data available")
            return None, None
        
        # Identify feature columns
        exclude_cols = [
            'Date', 'Title', 'Content', 'Description', 'Author', 'Keywords', 'URL',
            'Combined_Text', 'Primary_Stock', 'All_Mentioned_Stocks', 'matched_stock_date',
            'stock_Next_Day_Return', 'stock_Next_Day_Up', 'stock_Next_Day_Strong_Up',
            'stock_Next_Day_Strong_Down', 'stock_Next_Week_Up', 'stock_Next_Month_Up'
        ]
        
        feature_cols = [col for col in self.integrated_data.columns if col not in exclude_cols]
        
        # Prepare features and target
        X = self.integrated_data[feature_cols].fillna(0)
        y = self.integrated_data['stock_Next_Day_Up'].fillna(0)
        
        # Remove any remaining non-numeric columns
        numeric_cols = X.select_dtypes(include=[np.number]).columns
        X = X[numeric_cols]
        
        print(f"Prepared {X.shape[1]} features from {len(X)} samples")
        print(f"Feature categories:")
        
        # Categorize features
        sentiment_features = [col for col in X.columns if any(x in col for x in ['sentiment', 'positive', 'negative', 'compound'])]
        semantic_features = [col for col in X.columns if any(x in col for x in ['roberta', 'tfidf', 'semantic', 'pca'])]
        price_features = [col for col in X.columns if any(x in col for x in ['stock_Open', 'stock_High', 'stock_Low', 'stock_Close', 'stock_Volume', 'Price'])]
        technical_features = [col for col in X.columns if any(x in col for x in ['MA_', 'RSI', 'BB_', 'Volatility'])]
        signal_features = [col for col in X.columns if any(x in col for x in ['Above_', 'Overbought', 'Oversold', 'Breakout', 'Spike'])]
        
        print(f"   • Sentiment features: {len(sentiment_features)}")
        print(f"   • Semantic features: {len(semantic_features)}")
        print(f"   • Price features: {len(price_features)}")
        print(f"   • Technical indicators: {len(technical_features)}")
        print(f"   • Trading signals: {len(signal_features)}")
        
        # Save feature matrix
        print(" Saving feature matrix...")
        feature_df = pd.concat([X, y], axis=1)
        feature_df.to_csv(f"{self.output_dir}/07_final_feature_matrix.csv", index=False)
        print(f"   Saved to: {self.output_dir}/07_final_feature_matrix.csv")
        
        return X, y
    
    def train_ensemble_model(self, X, y):
        """Train ensemble model with multiple algorithms"""
        print("Training ensemble model on FULL dataset...")
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.3, random_state=42, stratify=y
        )
        
        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        # Define models
        models = {
            'Random Forest': RandomForestClassifier(
                n_estimators=200,
                max_depth=10,
                random_state=42,
                class_weight='balanced'
            ),
            'Gradient Boosting': GradientBoostingClassifier(
                n_estimators=200,
                max_depth=6,
                learning_rate=0.1,
                random_state=42
            ),
            'Neural Network': MLPClassifier(
                hidden_layer_sizes=(128, 64, 32),
                activation='relu',
                solver='adam',
                alpha=0.01,
                max_iter=500,
                random_state=42
            )
        }
        
        # Train and evaluate models
        results = {}
        
        for name, model in models.items():
            print(f"   Training {name} on {len(X_train)} samples...")
            
            if name == 'Neural Network':
                # Use scaled data for neural network
                model.fit(X_train_scaled, y_train)
                y_pred = model.predict(X_test_scaled)
                y_proba = model.predict_proba(X_test_scaled)[:, 1]
                cv_scores = cross_val_score(model, X_train_scaled, y_train, cv=5)
            else:
                # Use original data for tree-based models
                model.fit(X_train, y_train)
                y_pred = model.predict(X_test)
                y_proba = model.predict_proba(X_test)[:, 1]
                cv_scores = cross_val_score(model, X_train, y_train, cv=5)
            
            # Calculate metrics
            accuracy = accuracy_score(y_test, y_pred)
            auc = roc_auc_score(y_test, y_proba)
            
            results[name] = {
                'model': model,
                'accuracy': accuracy,
                'auc': auc,
                'cv_mean': cv_scores.mean(),
                'cv_std': cv_scores.std(),
                'predictions': y_pred,
                'probabilities': y_proba
            }
            
            print(f"      Accuracy: {accuracy:.4f}")
            print(f"      AUC: {auc:.4f}")
            print(f"      CV Score: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")
        
        # Create voting ensemble
        estimators = [(name, result['model']) for name, result in results.items() 
                     if result['accuracy'] > 0.45]
        
        if len(estimators) >= 2:
            ensemble = VotingClassifier(estimators=estimators, voting='soft')
            ensemble.fit(X_train, y_train)
            
            ensemble_pred = ensemble.predict(X_test)
            ensemble_accuracy = accuracy_score(y_test, ensemble_pred)
            
            results['Ensemble'] = {
                'model': ensemble,
                'accuracy': ensemble_accuracy,
                'predictions': ensemble_pred
            }
            
            print(f"   Ensemble Accuracy: {ensemble_accuracy:.4f}")
        
        # Save model results
        print(" Saving model training results...")
        model_results = []
        for name, result in results.items():
            if 'accuracy' in result:
                model_results.append({
                    'Model': name,
                    'Accuracy': result['accuracy'],
                    'AUC': result.get('auc', 0),
                    'CV_Mean': result.get('cv_mean', 0),
                    'CV_Std': result.get('cv_std', 0),
                    'Training_Samples': len(X_train),
                    'Test_Samples': len(X_test)
                })
        
        model_results_df = pd.DataFrame(model_results)
        model_results_df.to_csv(f"{self.output_dir}/08_model_training_results.csv", index=False)
        print(f"   Saved to: {self.output_dir}/08_model_training_results.csv")
        
        self.model = results
        return results, X_test, y_test
    
    def generate_comprehensive_report(self, results):
        """Generate comprehensive analysis report"""
        print("\n" + "="*80)
        print("🏆 ENHANCED FINANCIAL NLP PIPELINE RESULTS (FULL DATASET)")
        print("="*80)
        
        # Best model performance
        model_names = [name for name in results.keys() if 'accuracy' in results[name]]
        best_model = max(model_names, key=lambda x: results[x]['accuracy'])
        best_accuracy = results[best_model]['accuracy']
        
        print(f"\nBEST PERFORMING MODEL: {best_model}")
        print(f"   Accuracy: {best_accuracy:.4f}")
        print(f"   Improvement: {(best_accuracy/0.5152 - 1)*100:+.1f}% over baseline")
        
        # Data processing summary
        print(f"\nFULL DATASET PROCESSING SUMMARY:")
        if self.news_data is not None:
            print(f"   • Total news articles: {len(self.news_data):,} (NO SAMPLING)")
            print(f"   • Unique stocks mentioned: {len(self.news_data['Primary_Stock'].unique())}")
            print(f"   • Date range: {self.news_data['Date'].min().date()} to {self.news_data['Date'].max().date()}")
        
        if self.stock_data_dict:
            total_trading_days = sum(len(data) for data in self.stock_data_dict.values())
            print(f"   • Stocks downloaded: {len(self.stock_data_dict)}")
            print(f"   • Total trading days: {total_trading_days:,}")
            print(f"   • Average days per stock: {total_trading_days/len(self.stock_data_dict):.0f}")
        
        if self.integrated_data is not None:
            print(f"   • Successfully integrated records: {len(self.integrated_data):,}")
            print(f"   • Integration success rate: {len(self.integrated_data)/len(self.news_data)*100:.1f}%")
        
        # Multi-stock analysis
        print(f"\nMULTI-STOCK ANALYSIS:")
        if self.integrated_data is not None:
            stock_performance = {}
            for stock in self.integrated_data['Primary_Stock'].unique():
                stock_data = self.integrated_data[self.integrated_data['Primary_Stock'] == stock]
                avg_accuracy = stock_data['stock_Next_Day_Up'].mean()
                stock_performance[stock] = {
                    'articles': len(stock_data),
                    'avg_next_day_up': avg_accuracy,
                    'sentiment_avg': stock_data[['finbert_positive', 'finbert_negative', 'finbert_compound']].mean().to_dict() if 'finbert_positive' in stock_data.columns else {}
                }
            
            # Top performing stocks
            top_stocks = sorted(stock_performance.items(), 
                              key=lambda x: x[1]['articles'], reverse=True)[:5]
            
            print(f"   Top 5 stocks by news coverage:")
            for stock, data in top_stocks:
                print(f" {stock}: {data['articles']} articles, {data['avg_next_day_up']:.1%} up days")
        
        # Intermediate datasets created
        print(f"\n INTERMEDIATE DATASETS SAVED:")
        dataset_files = [
            "01_preprocessed_news.csv",
            "02_stock_mentions.csv", 
            "03_news_with_sentiment.csv",
            "04_news_with_semantic_features.csv",
            "05_multi_stock_ohlcv_data.csv",
            "05_stock_data_summary.csv",
            "06_integrated_news_stock_data.csv",
            "07_final_feature_matrix.csv",
            "08_model_training_results.csv"
        ]
        
        for filename in dataset_files:
            filepath = f"{self.output_dir}/{filename}"
            if os.path.exists(filepath):
                size_mb = os.path.getsize(filepath) / (1024*1024)
                print(f"   {filename} ({size_mb:.1f} MB)")
        
        print(f"\nVERIFICATION INSTRUCTIONS:")
        print(f"   📁 Check folder: '{self.output_dir}/'")
        print(f"   Load any CSV file to inspect intermediate results")
        print(f"   Verify stock-news matching in '06_integrated_news_stock_data.csv'")
        print(f"   Check multi-stock data in '05_multi_stock_ohlcv_data.csv'")
        print(f"   Validate feature engineering in '07_final_feature_matrix.csv'")
        
        print("="*80)
    
    def run_enhanced_pipeline(self, news_filepath):
        """Run the enhanced pipeline with full dataset and multi-stock support"""
        print("STARTING ENHANCED FINANCIAL NLP PIPELINE")
        print("="*60)
        print("KEY ENHANCEMENTS:")
        print("   • FULL dataset processing (no sampling)")
        print("   • Multi-stock OHLCV integration")  
        print("   • Intelligent stock-news matching")
        print("   • All intermediate datasets saved")
        print("="*60)
        
        # Step 1: Load news data (FULL dataset)
        if not self.load_news_data(news_filepath):
            return False
        
        # Step 2: Extract stock mentions from news
        mentioned_stocks = self.extract_stock_mentions()
        
        # Step 3: Analyze sentiment (FULL dataset)
        if not self.analyze_news_sentiment():
            return False
        
        # Step 4: Extract semantic features (FULL dataset)  
        if not self.extract_semantic_features():
            return False
        
        # Step 5: Fetch multi-stock OHLCV data
        if not self.fetch_multi_stock_data(mentioned_stocks):
            return False
        
        # Step 6: Integrate news with corresponding stocks
        if not self.integrate_news_and_stocks():
            return False
        
        # Step 7: Prepare features and train model
        X, y = self.prepare_features()
        if X is None:
            print("Feature preparation failed")
            return False
        
        # Step 8: Train ensemble model
        results, X_test, y_test = self.train_ensemble_model(X, y)
        
        # Step 9: Generate comprehensive report
        self.generate_comprehensive_report(results)
        
        print(f"\n🎉 ENHANCED PIPELINE COMPLETED SUCCESSFULLY!")
        print(f"Check '{self.output_dir}/' folder for all intermediate datasets")
        return True

def main():
    """Main function to run the enhanced pipeline"""
    
    # Initialize enhanced pipeline
    pipeline = EnhancedFinancialNLPPipeline()
    
    # Run enhanced pipeline with full dataset
    news_file = "/home/shreyashchitkula/Advanced Natural Language Processing/retry/data/IN-FINews Dataset.csv"
    
    success = pipeline.run_enhanced_pipeline(news_file)
    
    if success:
        print(f"\nSUCCESS! Enhanced pipeline executed with FULL dataset!")
        print(f"📁 All intermediate datasets saved in: intermediate_datasets/")
        print(f"You can now cross-check all processing steps!")
    else:
        print(f"\nEnhanced pipeline execution failed. Check error messages above.")

if __name__ == "__main__":
    main()
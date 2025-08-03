import sqlite3
import pandas as pd
from dataclasses import dataclass, field
"""
Data Loader Module for RL Trading System
----------------------------------------

This module connects to the local SQLite database and loads all necessary dataframes
for OHLCV prices, news, sentiment, and ticker metadata. It also computes useful forward-looking
price ratios such as next-close and next-open price differences.
"""


DB_PATH = './rl_trading.db'
STOCK_MARKET_DATA_MANAGER_DESCRIPTION = """

# USAGE ---------------------------
# ---------------------------------

data         = StockMarketDataManager.get_datasets()
df           = data.ohlcv
news_df      = data.news
ticker_df    = data.ticker
sentiment_df = data.sentiment

"""

# ──────────────────────────────────────────────────────────────
# 1. Simple dataset loader to retrieve and cache
#    stock market data
#    
# ──────────────────────────────────────────────────────────────

@dataclass
class StockMarketDatasets:
    ohlcv:pd.DataFrame
    news:pd.DataFrame
    sentiment:pd.DataFrame
    ticker:pd.DataFrame

class StockMarketDataManager:
    """
    StockMarketDataManager handles stock market dataset retrieval
    and cache
    """

    # Database connection --------
    _conn           = None

    # Dataframes -----------------
    _news_df        = None
    _ohlcv_df       = None
    _ticker_df      = None
    _sentiment_df   = None
    _datasets       = None

    @staticmethod
    def get_conn(db_path=DB_PATH):
        # Connect to SQLite database (shared for now)
        if not StockMarketDataManager._conn:
            print('[Stock Market Data Manager] New database connection')
            StockMarketDataManager._conn = sqlite3.connect(db_path) 
        return StockMarketDataManager._conn


    @staticmethod
    def get_datasets():
        if not StockMarketDataManager._datasets:
            conn = StockMarketDataManager.get_conn()
            try:
                # Load data from database -------
                df = pd.read_sql_query("SELECT * FROM ohlcv", conn)
                news_df = pd.read_sql_query("SELECT * FROM news", conn)
                sentiment_df = pd.read_sql_query("SELECT * FROM newssentiment", conn)
                ticker_df = pd.read_sql_query("SELECT * FROM tickers", conn)

                # Parse and sort dates -------
                df['date'] = pd.to_datetime(df['date'], errors='coerce')
                df = df.sort_values(['symbol', 'date'])

                # Compute forward price features -------
                df['next_close'] = df.groupby('symbol')['close'].shift(-1)
                df['next_open'] = df.groupby('symbol')['open'].shift(-1)
                df['next_close_diff'] = df['next_close'] / df['close']
                df['next_open_diff'] = df['next_open'] / df['open']

                StockMarketDataManager._ohlcv_df = df 
                StockMarketDataManager._news_df = news_df 
                StockMarketDataManager._ticker_df = ticker_df
                StockMarketDataManager._sentiment_df = sentiment_df  
                StockMarketDataManager._datasets = StockMarketDatasets(
                    ohlcv=StockMarketDataManager._ohlcv_df,
                    news=StockMarketDataManager._news_df,
                    ticker=StockMarketDataManager._ticker_df,
                    sentiment=StockMarketDataManager._sentiment_df
                )

            except Exception as e:
                raise RuntimeError(f"[DataLoader] Failed to load dataframes: {e}")

        return StockMarketDataManager._datasets

 
    @staticmethod
    def describe():
        print(STOCK_MARKET_DATA_MANAGER_DESCRIPTION)

    
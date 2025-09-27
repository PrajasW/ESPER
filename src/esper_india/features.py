from __future__ import annotations
import pandas as pd


def make_daily_market_features(prices: pd.DataFrame) -> pd.DataFrame:
    df = prices.copy().sort_values(['symbol', 'date'])
    df['close_shift_1'] = df.groupby('symbol')['close'].shift(1)
    df['ret_1d'] = df['close'] / df['close_shift_1'] - 1
    df['ret_5d'] = df.groupby('symbol')['close'].pct_change(5)
    df['mom_10d'] = df.groupby('symbol')['close'].pct_change(10)
    df['vol_5d'] = df.groupby('symbol')['ret_1d'].rolling(window=5, min_periods=3).std().reset_index(level=0, drop=True)
    for c in ['ret_1d', 'ret_5d', 'mom_10d', 'vol_5d']:
        df[c] = df[c].fillna(0.0)
    return df.drop(columns=['close_shift_1'])

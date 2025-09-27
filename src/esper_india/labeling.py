from __future__ import annotations
import pandas as pd
from datetime import time
import pytz


def bucketize_date(ts, tz_name: str, session_end: str) -> str:
    tz = pytz.timezone(tz_name)
    se_h, se_m = map(int, session_end.split(':'))
    se = time(se_h, se_m)
    if ts.tzinfo is None:
        ts = tz.localize(ts)
    local_ts = ts.astimezone(tz)
    label_date = local_ts.date()
    if local_ts.time() > se:
        label_date = (local_ts + pd.Timedelta(days=1)).date()
    return label_date.isoformat()


def aggregate_news_by_symbol_date(news: pd.DataFrame, links: pd.DataFrame, cfg) -> pd.DataFrame:
    if links.empty:
        return pd.DataFrame(columns=['symbol','date','news_count','head_len_avg','link_score_sum'])
    merged = links.merge(news[['doc_id', 'headline', 'ts']], on='doc_id', how='left')
    merged['date'] = merged['ts'].apply(lambda x: bucketize_date(x, cfg.timezone, cfg.session_end))
    merged['head_len'] = merged['headline'].astype(str).str.len()
    g = merged.groupby(['symbol', 'date']).agg(
        news_count=('doc_id', 'nunique'),
        head_len_avg=('head_len', 'mean'),
        link_score_sum=('link_score', 'sum')
    ).reset_index()
    return g


def assign_daily_labels(prices: pd.DataFrame, cfg) -> pd.DataFrame:
    df = prices.copy().sort_values(['symbol','date'])
    df['close_t'] = df['close']
    df['close_tp1'] = df.groupby('symbol')['close'].shift(-1)
    df['open_tp1'] = df.groupby('symbol')['open'].shift(-1)
    if cfg.labeling == 'daily_next_open_to_close':
        df['y_reg'] = df['close_tp1'] / df['open_tp1'] - 1
    else:  # daily_next_close
        df['y_reg'] = df['close_tp1'] / df['close_t'] - 1
    df['y_bin'] = (df['y_reg'] > 0).astype(int)
    df = df.drop(columns=['close_t'])
    return df

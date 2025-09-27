from __future__ import annotations
import pandas as pd
from pathlib import Path
from typing import List

REQUIRED_COLS = ["symbol", "date", "open", "high", "low", "close", "volume"]


def _standardize(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    # unify column names
    lower_map = {c.lower(): c for c in df.columns}
    rename = {}
    for target in ["symbol", "date", "open", "high", "low", "close", "volume"]:
        if target in lower_map and lower_map[target] != target:
            rename[lower_map[target]] = target
    df.rename(columns=rename, inplace=True)
    # some Kaggle price files may use uppercase
    for c in ["Open", "High", "Low", "Close", "Volume", "Symbol", "Date"]:
        if c in df.columns and c.lower() not in df.columns:
            df.rename(columns={c: c.lower()}, inplace=True)
    # Map alternative volume column names
    if 'volume' not in df.columns:
        # Kaggle NIFTY-50 uses 'Total Trade Quantity'
        for alt in ['total trade quantity', 'total_traded_quantity', 'traded_qty', 'qty']:
            if alt in lower_map:
                df.rename(columns={lower_map[alt]: 'volume'}, inplace=True)
                break
    if 'volume' not in df.columns:
        # create placeholder if still missing
        df['volume'] = pd.NA
    if 'symbol' not in df.columns:
        # expect a single symbol -> infer from context earlier; this case handled outside
        pass
    df['date'] = pd.to_datetime(df['date']).dt.strftime('%Y-%m-%d')
    for col in ["open", "high", "low", "close", "volume"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')
    return df[[c for c in REQUIRED_COLS if c in df.columns]]


def load_prices(cfg) -> pd.DataFrame:
    if cfg.prices_file:
        path = Path(cfg.prices_file)
        df = pd.read_csv(path)
        df = _standardize(df)
        missing = [c for c in REQUIRED_COLS if c not in df.columns]
        if missing:
            raise ValueError(f"prices_file missing columns: {missing}")
        return df.sort_values(['symbol', 'date']).reset_index(drop=True)
    # else multiple per-symbol files
    prices_dir = Path(cfg.prices_dir)
    frames: List[pd.DataFrame] = []
    for p in prices_dir.glob('*.csv'):
        symbol = p.stem.upper()
        df = pd.read_csv(p)
        df = _standardize(df)
        if 'symbol' not in df.columns:
            df['symbol'] = symbol
        frames.append(df)
    if not frames:
        raise FileNotFoundError(f"No price CSVs found in {prices_dir}")
    out = pd.concat(frames, ignore_index=True)
    out = out[REQUIRED_COLS].dropna(subset=['close'])
    out = out.sort_values(['symbol', 'date']).reset_index(drop=True)
    return out

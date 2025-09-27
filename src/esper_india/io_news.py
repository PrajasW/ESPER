from __future__ import annotations
import pandas as pd
import pytz
from datetime import datetime
from typing import List
from pathlib import Path


def load_india_headlines(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    lower = {c.lower(): c for c in df.columns}
    # If already normalized (ts_raw + headline present) just subset required columns
    if 'ts_raw' in lower and 'headline' in lower:
        cols = [lower['ts_raw']]
        if 'publisher' in lower:
            cols.append(lower['publisher'])
        if 'headline' in lower:
            cols.append(lower['headline'])
        out = df[cols].rename(columns={lower.get('ts_raw'): 'ts_raw', lower.get('publisher','publisher'): 'publisher', lower.get('headline'): 'headline'})
        return out
    mapping = {
        'publish_date': 'ts_raw',
        'source': 'publisher',
        'headline_text': 'headline'
    }
    rename = {lower[src]: dst for src, dst in mapping.items() if src in lower}
    if not rename:
        raise ValueError(f"India headlines file missing expected columns: {path}")
    df = df.rename(columns=rename)[list(rename.values())]
    return df


def load_indian_express(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    lower = {c.lower(): c for c in df.columns}
    # Already normalized case
    if 'ts_raw' in lower and 'headline' in lower:
        keep = [lower['ts_raw'], lower['headline']]
        if 'body' in lower:
            keep.append(lower['body'])
        if 'url' in lower:
            keep.append(lower['url'])
        out = df[keep].rename(columns={lower.get('ts_raw'): 'ts_raw', lower.get('headline'): 'headline', lower.get('body','body'): 'body', lower.get('url','url'): 'url'})
        return out
    mapping = {
        'date': 'ts_raw',
        'title': 'headline',
        'article': 'body',
        'url': 'url'
    }
    rename = {lower[src]: dst for src, dst in mapping.items() if src in lower}
    if not rename:
        raise ValueError(f"Indian Express file missing expected columns: {path}")
    keep_cols = list(rename.values())
    df = df.rename(columns=rename)[keep_cols]
    return df


def _parse_ts(s: str, tz) -> datetime:
    if pd.isna(s):
        return None
    s = str(s).strip()
    if not s:
        return None
    # Try common formats
    fmts = [
        '%Y-%m-%d %H:%M:%S', '%Y-%m-%d %H:%M', '%d-%m-%Y %H:%M', '%Y-%m-%d', '%d-%m-%Y'
    ]
    for f in fmts:
        try:
            dt = datetime.strptime(s, f)
            if 'H' not in f:  # date only
                dt = dt.replace(hour=6, minute=0, second=0)
            return tz.localize(dt)
        except Exception:
            continue
    # last resort: pandas parser
    try:
        dt = pd.to_datetime(s)
        if dt.tzinfo is None:
            dt = tz.localize(dt.to_pydatetime())
        return dt
    except Exception:
        return None


def normalize_news(df: pd.DataFrame, tz_name: str) -> pd.DataFrame:
    tz = pytz.timezone(tz_name)
    df = df.copy()
    df['ts'] = df['ts_raw'].apply(lambda x: _parse_ts(x, tz))
    df = df.dropna(subset=['ts'])
    df = df.drop_duplicates(subset=['ts', 'headline'])
    return df


def load_all_news(cfg) -> pd.DataFrame:
    frames: List[pd.DataFrame] = []
    if cfg.india_headlines_file and Path(cfg.india_headlines_file).exists():
        frames.append(load_india_headlines(cfg.india_headlines_file))
    if cfg.indian_express_file and Path(cfg.indian_express_file).exists():
        frames.append(load_indian_express(cfg.indian_express_file))
    for extra in getattr(cfg, 'extra_news_files', []) or []:
        p = Path(extra)
        if p.exists():
            try:
                df = pd.read_csv(p)
                if 'ts_raw' in df.columns and 'headline' in df.columns:
                    frames.append(df)
            except Exception:
                pass
    if not frames:
        raise FileNotFoundError("No news sources found.")
    all_news = pd.concat(frames, ignore_index=True)
    all_news = normalize_news(all_news, cfg.timezone)
    return all_news

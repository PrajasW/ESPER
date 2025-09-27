from __future__ import annotations
import pandas as pd
import re
from typing import List, Tuple

ALIAS_CLEAN_RE = re.compile(r"[^0-9a-zA-Z]+")


def build_dim_symbol(prices_df: pd.DataFrame) -> pd.DataFrame:
    symbols = sorted(prices_df['symbol'].unique())
    rows = []
    for s in symbols:
        rows.append({
            'symbol': s,
            'alias': s,
        })
        rows.append({
            'symbol': s,
            'alias': s.title(),
        })
    dim = pd.DataFrame(rows).drop_duplicates()
    return dim


def build_aliases(dim_symbol: pd.DataFrame, alias_file: str | None = None) -> pd.DataFrame:
    df = dim_symbol.copy()
    extra = []
    if alias_file:
        try:
            user_df = pd.read_csv(alias_file)
            lower = {c.lower(): c for c in user_df.columns}
            if 'symbol' in lower and 'alias' in lower:
                user_df = user_df[[lower['symbol'], lower['alias']]].rename(columns={
                    lower['symbol']: 'symbol', lower['alias']: 'alias'
                })
                extra.append(user_df)
        except Exception:
            pass
    if extra:
        df = pd.concat([df] + extra, ignore_index=True).drop_duplicates()
    def clean(a: str) -> str:
        return ALIAS_CLEAN_RE.sub(' ', str(a).lower()).strip()
    df['alias_clean'] = df['alias'].map(clean)
    df = df[df['alias_clean'] != '']
    df = df.drop_duplicates(subset=['symbol', 'alias_clean'])
    return df


def _text_clean(s: str) -> str:
    return ALIAS_CLEAN_RE.sub(' ', str(s).lower()).strip()


def link_news_to_symbols(news: pd.DataFrame, aliases: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    news = news.copy().reset_index(drop=True)
    news['doc_id'] = news.index
    alias_map = aliases.groupby('symbol')['alias_clean'].apply(list).to_dict()
    # Pre-build pattern for each symbol
    patterns = {sym: [re.compile(rf"\b{re.escape(a)}\b") for a in alist if a] for sym, alist in alias_map.items()}
    cleaned_cache = {}
    link_rows = []
    for idx, row in news.iterrows():
        text = ' '.join([str(row.get('headline','')), str(row.get('body',''))])
        cleaned = cleaned_cache.get(idx)
        if cleaned is None:
            cleaned = _text_clean(text)
            cleaned_cache[idx] = cleaned
        for sym, pats in patterns.items():
            score = 0
            for pat in pats:
                # approximate: count occurrences of alias tokens sequence
                score += len(pat.findall(cleaned))
            if score > 0:
                link_rows.append({'doc_id': row['doc_id'], 'symbol': sym, 'link_score': score})
    links = pd.DataFrame(link_rows)
    if not links.empty:
        # keep top 3 per doc
        links['rank'] = links.groupby('doc_id')['link_score'].rank(method='first', ascending=False)
        links = links[links['rank'] <= 3].drop(columns=['rank'])
    return news, links

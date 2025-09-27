from __future__ import annotations
import pandas as pd
from .features import make_daily_market_features
from .labeling import assign_daily_labels, aggregate_news_by_symbol_date
from .link_entities import build_dim_symbol, build_aliases, link_news_to_symbols


def build_training_table(prices, news, cfg):
    # symbol dimension & aliases
    dim_symbol = build_dim_symbol(prices)
    aliases = build_aliases(dim_symbol, getattr(cfg, 'symbol_alias_file', '') or None)

    # link
    news_with_id, links = link_news_to_symbols(news, aliases)
    news_agg = aggregate_news_by_symbol_date(news_with_id, links, cfg)

    # features
    feat = make_daily_market_features(prices)
    labeled = assign_daily_labels(feat, cfg)

    # merge news aggregates (left join so we keep price rows)
    merged = labeled.merge(news_agg, on=['symbol','date'], how='left')
    for col in ['news_count','head_len_avg','link_score_sum']:
        if col in merged.columns:
            merged[col] = merged[col].fillna(0)
    return merged, dim_symbol, aliases, links

from __future__ import annotations
import argparse
from pathlib import Path
import pandas as pd

from .config import AppConfig
from .io_prices import load_prices
from .io_news import load_all_news
from .fuse import build_training_table


def parse_args():
    ap = argparse.ArgumentParser(description='Esper India data fusion CLI')
    ap.add_argument('--config', required=True, help='Path to config.yml')
    ap.add_argument('command', choices=['build'], help='Action')
    return ap.parse_args()


def cmd_build(cfg: AppConfig):
    prices = load_prices(cfg)
    news = load_all_news(cfg)
    train, dim_symbol, aliases, links = build_training_table(prices, news, cfg)

    Path(cfg.train_out).parent.mkdir(parents=True, exist_ok=True)
    train.to_csv(cfg.train_out, index=False)

    Path(cfg.symbol_dim_out).parent.mkdir(parents=True, exist_ok=True)
    dim_symbol.to_csv(cfg.symbol_dim_out, index=False)

    # optional debug artifacts
    Path('artifacts').mkdir(exist_ok=True)
    aliases.to_csv('artifacts/aliases.csv', index=False)
    links.to_csv('artifacts/news_links.csv', index=False)
    print(f"Wrote training table: {cfg.train_out} rows={len(train)}")


def main():
    args = parse_args()
    cfg = AppConfig.from_yaml(args.config)
    if args.command == 'build':
        cmd_build(cfg)

if __name__ == '__main__':
    main()

from __future__ import annotations
import yaml
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Any, Dict


@dataclass
class AppConfig:
    prices_dir: str
    prices_file: str
    india_headlines_file: str
    indian_express_file: str
    extra_news_files: List[str] = field(default_factory=list)
    symbol_alias_file: str = ""
    timezone: str = "Asia/Kolkata"
    session_start: str = "09:15"
    session_end: str = "15:30"
    labeling: str = "daily_next_close"
    train_out: str = "./output/train_daily.csv"
    symbol_dim_out: str = "./artifacts/dim_symbol.csv"

    @staticmethod
    def from_yaml(path: str | Path) -> 'AppConfig':
        with open(path, 'r', encoding='utf-8') as f:
            data = yaml.safe_load(f) or {}
        return AppConfig(**data)

    def as_dict(self) -> Dict[str, Any]:
        return self.__dict__.copy()

# Esper India: Stocks + News Daily Fusion

End-to-end, idempotent pipeline to fuse Indian NIFTY-50 daily OHLCV data with India news (headlines + full articles) and produce a single supervised learning table with forward daily return labels (no lookahead).

## Features
- Automatic Kaggle download (if `KAGGLE_USERNAME` & `KAGGLE_KEY` set)
- Deterministic merge of:
  - NIFTY-50 per-symbol OHLCV
  - India Headlines News Dataset
  - Indian Express news articles
- Timezone aware (IST / Asia/Kolkata)
- Session bucket rule: news after 15:30 IST assigned to next calendar day (simplified)
- Labels:
  - `y_reg` = next-day close-to-close return (default) OR next-open-to-next-close
  - `y_bin` = 1 if `y_reg > 0` else 0
- Rolling market features: `ret_1d`, `ret_5d`, `mom_10d`, `vol_5d`
- Naive symbol alias generation + fuzzy linking by token sequence match counts

## Repo Layout
```
├─ config/config.yml        # main configuration
├─ scripts/fetch_kaggle.py  # optional downloader
├─ src/esper_india/         # library modules
├─ data/                    # expected raw inputs
├─ output/train_daily.csv   # fused training set (after build)
```

## Quick Start
```bash
# 1. Install (Python 3.11+)
python -m venv .venv
source .venv/bin/activate  # (Windows PowerShell: .venv\Scripts\Activate.ps1)
pip install -r requirements.txt

# 2. (Optional) Download Kaggle datasets
export KAGGLE_USERNAME=...  # Windows: setx KAGGLE_USERNAME "..."
export KAGGLE_KEY=...
python scripts/fetch_kaggle.py

# 3. Build training table
python -m esper_india.cli --config config/config.yml build
```

If Kaggle credentials are absent, place files manually:
```
./data/prices/*.csv                # One file per symbol (RELIANCE.csv, TCS.csv, etc.)
./data/news/india_headlines.csv    # Columns: ts_raw,publisher,headline
./data/news/indian_express.csv     # Columns: ts_raw,headline,body,url
```

## Config Options (`config/config.yml`)
| Key | Description |
|-----|-------------|
| prices_dir | Directory of per-symbol OHLCV CSVs |
| prices_file | Optional consolidated prices CSV (overrides prices_dir) |
| india_headlines_file | Path to normalized headlines CSV |
| indian_express_file | Path to normalized Indian Express CSV |
| extra_news_files | List of extra pre-normalized news CSVs (ts_raw, headline, ...) |
| symbol_alias_file | Optional symbol alias additions (symbol,alias) |
| timezone | Timezone (default Asia/Kolkata) |
| session_start / session_end | Trading session times (HH:MM) |
| labeling | `daily_next_close` or `daily_next_open_to_close` |
| train_out | Output fused training CSV |
| symbol_dim_out | Output dimension table of symbols |

## Entity Linking Simplification
- Generates aliases from symbol uppercase and Title Case.
- Optional custom alias CSV can extend coverage.
- Counts whole-word matches of cleaned aliases within concatenated headline+body.
- Keeps top 3 symbols per document by link score.

## No Lookahead Guarantee
- News after the trading session end (15:30) is bucketed to the next date before labels are computed.
- Labels use only next-day returns; features/aggregates per date only include news up to that date's session boundary.

## Extending
Add new features in `features.py`, adjust labeling strategies in `labeling.py`, or implement more robust NLP linking.

## License
MIT

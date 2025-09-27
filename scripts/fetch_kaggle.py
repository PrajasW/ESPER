import os
import zipfile
import shutil
from pathlib import Path
import csv
import sys
import json
import pandas as pd
from typing import Optional
import time
import traceback

try:
    from kaggle.api.kaggle_api_extended import KaggleApi  # type: ignore
except Exception:  # pragma: no cover
    KaggleApi = None  # fallback if not installed

DATASETS = {
    "prices": "rohanrao/nifty50-stock-market-data",
    "india_headlines": "therohk/india-headlines-news-dataset",
    "indian_express": "pulkitkomal/news-article-data-set-from-indian-express",
}

ROOT = Path(__file__).resolve().parent.parent
DATA_TMP = ROOT / "data" / "tmp"
PRICES_DIR = ROOT / "data" / "prices"
NEWS_DIR = ROOT / "data" / "news"


def have_kaggle_creds():
    return bool(os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY"))


def try_load_local_creds():
    if have_kaggle_creds():
        return True
    # Try kaggle-info.json in repo root
    info_path = ROOT / 'kaggle-info.json'
    if info_path.exists():
        try:
            data = json.loads(info_path.read_text())
            if 'username' in data and 'key' in data:
                os.environ['KAGGLE_USERNAME'] = str(data['username'])
                os.environ['KAGGLE_KEY'] = str(data['key'])
                print("Loaded Kaggle creds from kaggle-info.json")
                return True
        except Exception:
            pass
    # Try standard ~/.kaggle/kaggle.json
    home_cfg = Path.home() / '.kaggle' / 'kaggle.json'
    if home_cfg.exists():
        try:
            data = json.loads(home_cfg.read_text())
            if 'username' in data and 'key' in data:
                os.environ['KAGGLE_USERNAME'] = str(data['username'])
                os.environ['KAGGLE_KEY'] = str(data['key'])
                print("Loaded Kaggle creds from ~/.kaggle/kaggle.json")
                return True
        except Exception:
            pass
    return False


def run(cmd: str) -> int:
    """Attempt to run shell command, return exit code (do not exit process)."""
    print(f"[run] {cmd}")
    rc = os.system(cmd)
    if rc != 0:
        print(f"Warning: command failed (code={rc}): {cmd}")
    return rc


def _download_with_api(slug: str, dest: Path):
    dest.mkdir(parents=True, exist_ok=True)
    if KaggleApi is None:
        raise RuntimeError("kaggle package not available")
    api = KaggleApi()
    api.authenticate()
    print(f"[api] downloading {slug} -> {dest}")
    api.dataset_download_files(slug, path=str(dest), unzip=True, quiet=False)


def _download_with_api_retries(slug: str, dest: Path, retries: int = 4, base_delay: float = 2.0):
    for attempt in range(1, retries + 1):
        try:
            _download_with_api(slug, dest)
            return True
        except Exception as e:
            print(f"[retry {attempt}/{retries}] API download failed for {slug}: {e}")
            if attempt == retries:
                print("Max retries reached.")
                return False
            sleep_for = base_delay * (2 ** (attempt - 1))
            print(f"Sleeping {sleep_for:.1f}s before retry...")
            time.sleep(sleep_for)
    return False


def download_all():
    DATA_TMP.mkdir(parents=True, exist_ok=True)
    cli_available = shutil.which('kaggle') is not None
    for key, slug in DATASETS.items():
        print(f"Downloading {key}: {slug}")
        ds_dir = DATA_TMP / key
        ds_dir.mkdir(parents=True, exist_ok=True)
        if cli_available:
            rc = run(f"kaggle datasets download -d {slug} -p {ds_dir} --unzip")
            if rc == 0 and any(ds_dir.rglob('*.csv')):
                continue
            else:
                print("Falling back to Kaggle API for", slug)
        ok = _download_with_api_retries(slug, ds_dir)
        if not ok:
            print(f"Failed to retrieve dataset {slug}. Will proceed; pipeline may miss data.")
            continue


def expand_archives():
    """Unzip any .zip files that remain within DATA_TMP recursively."""
    zips = list(DATA_TMP.rglob('*.zip'))
    if not zips:
        print("No additional zip archives found to expand.")
        return
    for z in zips:
        try:
            target_dir = z.parent
            print(f"Expanding archive: {z} -> {target_dir}")
            with zipfile.ZipFile(z, 'r') as zipf:
                zipf.extractall(target_dir)
        except Exception as e:
            print(f"Warning: failed to extract {z}: {e}")


def transform_prices():
    PRICES_DIR.mkdir(parents=True, exist_ok=True)
    moved = 0
    split_from_consolidated = 0
    # First look for consolidated file(s)
    consolidated_candidates = []
    for p in DATA_TMP.rglob('*.csv'):
        lname = p.name.lower()
        if 'nifty' in lname and ('all' in lname or 'full' in lname or 'merged' in lname):
            consolidated_candidates.append(p)
    # Process consolidated if found
    for cons in consolidated_candidates[:1]:  # take first plausible
        try:
            df = pd.read_csv(cons)
            lower = {c.lower(): c for c in df.columns}
            required_cols = {'symbol','date','open','close'}
            if required_cols.issubset(lower.keys()):
                # normalize column names
                rename = {lower[c]: c for c in required_cols if lower[c] != c}
                df.rename(columns=rename, inplace=True)
                # group by symbol and write individual files
                for sym, g in df.groupby('symbol'):
                    out_path = PRICES_DIR / f"{str(sym).upper()}.csv"
                    if not out_path.exists():
                        g.to_csv(out_path, index=False)
                        split_from_consolidated += 1
                print(f"Split {split_from_consolidated} symbols from consolidated file {cons.name}")
        except Exception as e:
            print(f"Warning: failed to parse consolidated candidate {cons}: {e}")

    # Now pick up individual per-symbol files
    for csv_path in DATA_TMP.rglob('*.csv'):
        name = csv_path.stem
        lname = name.lower()
        if any(k in lname for k in ['headline','express','article','news','india']):
            continue
        if csv_path in consolidated_candidates:
            continue
        try:
            sample = pd.read_csv(csv_path, nrows=1)
        except Exception:
            continue
        cols = {c.lower() for c in sample.columns}
        if {'open','close','date'}.issubset(cols) and name.upper() == name and len(name) <= 25:
            target = PRICES_DIR / f"{name}.csv"
            if not target.exists():
                shutil.copy2(csv_path, target)
                moved += 1
    total = moved + split_from_consolidated
    print(f"Price files prepared (unique symbols new this run): {total} (direct:{moved} from consolidated:{split_from_consolidated})")


def transform_indian_express():
    out_file = NEWS_DIR / 'indian_express.csv'
    frames = []
    for p in DATA_TMP.rglob('*.csv'):
        lname = p.name.lower()
        if 'express' in lname:
            try:
                df = pd.read_csv(p)
            except Exception:
                continue
            lower_cols = {c.lower(): c for c in df.columns}
            required = ['date','title','article','url']
            if not all(rc in lower_cols for rc in required):
                continue
            df2 = df[[lower_cols[c] for c in required]].rename(columns={
                lower_cols['date']: 'ts_raw',
                lower_cols['title']: 'headline',
                lower_cols['article']: 'body',
                lower_cols['url']: 'url'
            })
            frames.append(df2)
    if frames:
        out = pd.concat(frames, ignore_index=True).drop_duplicates()
        NEWS_DIR.mkdir(parents=True, exist_ok=True)
        out.to_csv(out_file, index=False)
        print(f"Wrote {out_file} ({len(out)})")
    else:
        print('Warning: No Indian Express data transformed.')


def transform_india_headlines():
    out_file = NEWS_DIR / 'india_headlines.csv'
    frames = []
    for p in DATA_TMP.rglob('*.csv'):
        lname = p.name.lower()
        if 'headline' in lname and 'express' not in lname:
            try:
                df = pd.read_csv(p)
            except Exception:
                continue
            lower_cols = {c.lower(): c for c in df.columns}
            required = ['publish_date','source','headline_text']
            if not all(rc in lower_cols for rc in required):
                continue
            df2 = df[[lower_cols[c] for c in required]].rename(columns={
                lower_cols['publish_date']: 'ts_raw',
                lower_cols['source']: 'publisher',
                lower_cols['headline_text']: 'headline'
            })
            frames.append(df2)
    if frames:
        out = pd.concat(frames, ignore_index=True).drop_duplicates()
        NEWS_DIR.mkdir(parents=True, exist_ok=True)
        out.to_csv(out_file, index=False)
        print(f"Wrote {out_file} ({len(out)})")
    else:
        print('Warning: No India Headlines data transformed.')


def main():
    import argparse
    ap = argparse.ArgumentParser(description='Fetch Kaggle datasets for Esper India')
    ap.add_argument('--clean', action='store_true', help='Remove existing price/news files before transforming')
    args = ap.parse_args()

    if args.clean:
        def safe_rmtree(p: Path):
            if not p.exists():
                return
            def onerror(func, path, exc_info):
                print(f"Warning: could not remove {path}: {exc_info[1]}")
            shutil.rmtree(p, onerror=onerror)
        safe_rmtree(PRICES_DIR)
        safe_rmtree(NEWS_DIR)
        safe_rmtree(DATA_TMP)
        print('Cleaned existing data directories (best effort).')

    if not try_load_local_creds():
        print('Kaggle credentials not found. Skipping download. Place files manually as per README.')
        return
    print(f"Using Kaggle user: {os.environ.get('KAGGLE_USERNAME')}")
    download_all()
    expand_archives()
    transform_prices()
    transform_indian_express()
    transform_india_headlines()
    print('All transformations complete.')


if __name__ == "__main__":
    main()

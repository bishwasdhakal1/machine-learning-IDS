from pathlib import Path
import pandas as pd
import numpy as np
from .config import DATA_DIR, CHUNK_SIZE, MAX_ROWS_PER_FILE, MAX_TOTAL_ROWS, RANDOM_SEED

LABEL_CANDIDATES = {"label", " Label", " Label "}

def _clean_column_names(columns):
    return [str(c).replace("\ufeff", "").strip() for c in columns]

def discover_csv_files(data_dir=DATA_DIR):
    paths = sorted(Path(data_dir).rglob("*.csv"))
    if not paths:
        raise FileNotFoundError(
            f"No CSV files found under {data_dir}. Download CICIDS2017 CSV files "
            "and place them in dataset/CICIDS2017/."
        )
    return paths

def load_cicids(data_dir=DATA_DIR, max_rows_per_file=MAX_ROWS_PER_FILE,
                max_total_rows=MAX_TOTAL_ROWS, chunk_size=CHUNK_SIZE, seed=RANDOM_SEED):
    """Read CSVs in chunks and retain a reproducible sample from each file."""
    rng = np.random.default_rng(seed)
    pieces, file_stats = [], []

    paths = discover_csv_files(data_dir)

    for path in paths:
        kept = []
        seen = 0

        try:
            reader = pd.read_csv(path, chunksize=chunk_size, low_memory=False,
                                 encoding_errors="replace")
            for chunk in reader:
                chunk.columns = _clean_column_names(chunk.columns)
                label_col = next((c for c in chunk.columns if c.lower() == "label"), None)
                if label_col is None:
                    continue
                seen += len(chunk)
                # Take a small random sample from every chunk so later capture periods
                # are represented instead of accidentally keeping only the file's start
                per_chunk_cap = min(max_rows_per_file, 5_000)
                if len(chunk) > per_chunk_cap:
                    chunk = chunk.sample(n=per_chunk_cap,
                                         random_state=int(rng.integers(0, 2**31-1)))
                kept.append(chunk)
            if not kept:
                print(f"[WARN] Skipping {path.name}: no Label column found.")
                continue
            frame = pd.concat(kept, ignore_index=True)


            if len(frame) > max_rows_per_file:
                frame = frame.sample(n=max_rows_per_file,
                                     random_state=int(rng.integers(0, 2**31-1)))
            frame["__source_file"] = path.name
            pieces.append(frame)
            file_stats.append({"file": path.name, "rows_seen": seen, "rows_kept": len(frame)})

            print(f"[DATA] {path.name}: retained {len(frame):,} rows (read {seen:,})")

        except Exception as exc:
            print(f"[WARN] Could not read {path}: {exc}")

    if not pieces:
        raise ValueError("No usable CICIDS2017 CSV data found. Check that CSVs contain a Label column.")

    data = pd.concat(pieces, ignore_index=True)
    if len(data) > max_total_rows:
        data = data.sample(n=max_total_rows, random_state=seed).reset_index(drop=True)
    else:
        data = data.sample(frac=1, random_state=seed).reset_index(drop=True)



    label_col = next(c for c in data.columns if c.lower() == "label")
    data = data.rename(columns={label_col: "Label"})
    
    return data, file_stats

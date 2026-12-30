"""Load a real restaurant transactions dataset or a user-supplied CSV."""
import io
import re
from pathlib import Path

import numpy as np
import pandas as pd

SAMPLE = Path(__file__).resolve().parents[1] / "data" / "restaurant_tips.csv"
MAX_BYTES = 2_000_000
MAX_ROWS = 50_000
MAX_COLUMNS = 80


def load_csv(raw: str) -> pd.DataFrame:
    if len(raw.encode("utf-8")) > MAX_BYTES:
        raise ValueError("CSV must be smaller than 2 MB.")
    try:
        frame = pd.read_csv(io.StringIO(raw), nrows=MAX_ROWS + 1)
    except (pd.errors.ParserError, pd.errors.EmptyDataError) as exc:
        raise ValueError("Provide a valid CSV with headers and data.") from exc
    if not 1 <= len(frame) <= MAX_ROWS or not 1 <= len(frame.columns) <= MAX_COLUMNS:
        raise ValueError("CSV must have 1–50,000 rows and 1–80 columns.")
    columns = [re.sub(r"[^a-z0-9]+", "_", str(c).lower()).strip("_") for c in frame]
    if not all(columns) or len(set(columns)) != len(columns):
        raise ValueError("Use distinct, non-empty column names.")
    frame.columns = columns
    return frame.replace([np.inf, -np.inf], np.nan)


def restaurant_tips() -> pd.DataFrame:
    return load_csv(SAMPLE.read_text(encoding="utf-8"))


def schema(frame: pd.DataFrame) -> list[dict]:
    return [
        {"name": c, "type": "number" if pd.api.types.is_numeric_dtype(frame[c])
         and not pd.api.types.is_bool_dtype(frame[c]) else "category"}
        for c in frame
    ]

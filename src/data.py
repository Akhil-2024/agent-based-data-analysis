"""Dataset loading, bounded input and canonical schema."""
import io
import re
import pandas as pd
import numpy as np
from sklearn.datasets import load_wine

MAX_ROWS = 50_000
MAX_COLUMNS = 80
MAX_BYTES = 2_000_000

def normalize(name):
    return re.sub(r'[^a-z0-9]+', '_', str(name).strip().lower()).strip('_') or 'column'

def prepare(frame):
    if not 0 < len(frame) <= MAX_ROWS or not 0 < len(frame.columns) <= MAX_COLUMNS:
        raise ValueError("Dataset must have 1–50,000 rows and 1–80 columns.")
    frame = frame.copy()
    cols = [normalize(c) for c in frame.columns]
    if len(set(cols)) != len(cols):
        raise ValueError("Columns must have unique names after normalization.")
    frame.columns = cols
    return frame.replace([np.inf, -np.inf], np.nan)

def wine():
    dataset = load_wine(as_frame=True)
    frame = dataset.data.copy()
    # Class is categorical; do not silently average integer class codes.
    frame['cultivar'] = dataset.target.map({i: f'class_{i}' for i in range(3)})
    return prepare(frame)

def load_csv(raw):
    if len(raw.encode('utf-8')) > MAX_BYTES:
        raise ValueError("CSV exceeds the 2 MB limit.")
    return prepare(pd.read_csv(io.StringIO(raw), nrows=MAX_ROWS+1))

def schema(frame):
    return [{'name': c, 'type': 'number' if pd.api.types.is_numeric_dtype(frame[c]) and not pd.api.types.is_bool_dtype(frame[c]) else 'category',
             'missing': int(frame[c].isna().sum())} for c in frame.columns]

import pandas as pd
import numpy as np
import json
import logging
from typing import Optional, Union, Dict, Any, Tuple

import datetime as dt
import pytz
import io

logger = logging.getLogger(__name__)


class DFCleaner:
    """
    Agentic data cleaning engine.

    Accepts raw strings (CSV, TSV, JSON) or DataFrames.
    Returns structured results suitable for API delivery.
    """

    TIME_COLS = [
        'date', 'dt', 'hour', 'time', 'day', 'month', 'year', 'week',
        'timestamp', 'block_timestamp', 'ds', 'period', 'date_time',
        'trunc_date', 'quarter', 'block_time', 'block_date', 'date(utc)',
    ]

    def __init__(self, timezone: Optional[str] = None):
        if timezone is not None:
            pytz.timezone(timezone)
        self.timezone = timezone

    # ── Core Pipeline ─────────────────────────────────────────────────────

    def clean(
        self,
        source: Union[str, pd.DataFrame],
        delimiter: str = ",",
        time_col: Optional[str] = None,
        dayfirst: bool = False,
        drop_incomplete_period: bool = True,
        clean_values: bool = True,
    ) -> Dict[str, Any]:
        """
        Run the full cleaning pipeline on a source.

        Args:
            source: CSV/TSV/JSON string or an existing DataFrame.
            delimiter: Column separator for CSV strings.
            time_col: Force a specific column as the datetime index.
            dayfirst: Parse dates as DD/MM/YYYY.
            drop_incomplete_period: Remove the current incomplete time period.
            clean_values: Sanitize numeric columns.

        Returns:
            Dict with keys: data (list of dicts), columns, nrows, 
                            inferred_freq, time_col, warnings.
        """
        warnings = []

        # 1. Ingestion
        if isinstance(source, pd.DataFrame):
            df = source.copy()
        else:
            df, w = self._ingest(source or "", delimiter)
            df = df or pd.DataFrame()
            warnings.extend(w)
            if df.empty:
                return self._empty_result(warnings + ["Input produced an empty DataFrame"])

        # 2. BOM / invisible char cleanup on columns
        df.columns = df.columns.str.replace('\ufeff', '', regex=False).str.strip()

        # 3. Remove empty / BOM-only rows
        mask = ~df.apply(lambda row: row.astype(str).str.contains('\ufeff|^\\s*$', regex=True)).any(axis=1)
        before_count = len(df)
        df = df[mask]
        if len(df) < before_count:
            warnings.append(f"Removed {before_count - len(df)} empty/BOM rows")

        # 4. Datetime detection & index
        col = time_col or self.detect_time_col(df)
        df.set_index(col, inplace=True)
        df = self.apply_timezone(df)

        inferred_freq = 'D'
        if col and len(df.index) >= 3:
            try:
                inferred = pd.infer_freq(df.index)
                inferred_freq = inferred if inferred else 'D'
            except Exception:
                pass

        # 5. Drop incomplete current period
        if drop_incomplete_period and col:
            df = self.clean_dates(df, inferred_freq)

        # 6. Value sanitization
        if clean_values:
            df = self.clean_values(df)

        return {
            "data": df.reset_index().to_dict(orient="records"),
            "columns": list(df.columns),
            "nrows": len(df),
            "inferred_freq": inferred_freq,
            "time_col": col,
            "warnings": warnings,
        }

    def clean_csv(self, csv_str: str, **kwargs) -> Dict[str, Any]:
        """Convenience: clean a CSV/TSV string. Pass delimiter= for TSV."""
        return self.clean(csv_str, **kwargs)

    def clean_df(self, df: pd.DataFrame, **kwargs) -> Dict[str, Any]:
        """Convenience: clean an existing DataFrame."""
        return self.clean(df, **kwargs)

    # ── Internal Helpers ──────────────────────────────────────────────────

    def _ingest(
        self,
        source: str,
        delimiter: str,
    ) -> Tuple[Optional[pd.DataFrame], list]:
        """Try to parse source as CSV or JSON. Return (df, warnings)."""
        warnings = []
        source = source.strip()
        if not source:
            return None, warnings

        # Try CSV
        for delim in [delimiter, ',', '\t', ';']:
            try:
                df = pd.read_csv(
                    io.StringIO(source),
                    delimiter=delim,
                    encoding='utf-8-sig',
                    on_bad_lines='skip',
                )
                if df is not None and len(df.columns) > 1:
                    return df, warnings
            except Exception:
                continue

        # Try JSON
        try:
            data = json.loads(source)
            if isinstance(data, list) and len(data) > 0:
                return pd.DataFrame(data), warnings
            elif isinstance(data, dict):
                return pd.DataFrame([data]), warnings
        except Exception:
            warnings.append("Could not parse input as CSV or JSON")

        return None, warnings

    def apply_timezone(self, df: pd.DataFrame) -> pd.DataFrame:
        if not pd.api.types.is_datetime64_any_dtype(df.index):
            return df
        
        if self.timezone:
            if df.index.tz is None:
                df.index = df.index.tz_localize(self.timezone)
            else:
                df.index = df.index.tz_convert(self.timezone)
        elif df.index.tz is not None:
            df.index = df.index.tz_localize(None)
        return df

    def detect_time_col(self, df: pd.DataFrame, custom_col: Optional[str] = None) -> Optional[str]:
        cols = list(self.TIME_COLS)
        if custom_col:
            cols.append(custom_col.lower())
        for col in df.columns:
            if col.lower() in cols:
                return col
        return None

    def clean_dates(self, df: pd.DataFrame, time_freq: str) -> pd.DataFrame:
        df = df.copy()
        df.index = pd.to_datetime(df.index).normalize()
        now = pd.Timestamp.now(tz=df.index.tz).normalize() if df.index.tz else pd.Timestamp.now().normalize()
        try:
            offset = pd.tseries.frequencies.to_offset(time_freq)
        except Exception:
            offset = pd.tseries.frequencies.to_offset("D")
        current_period_start = offset.rollback(now).normalize()
        return df[df.index < current_period_start].sort_index()

    def clean_values(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        for col in df.select_dtypes(include=['object', 'string']).columns:
            df[col] = (
                df[col]
                .str.replace('#DIV/0!', '', regex=False)
                .str.replace('.', '', regex=False)
                .str.replace('%', '', regex=False)
                .str.replace(',', '', regex=False)
                .str.replace('$', '', regex=False)
                .str.replace('€', '', regex=False)
                .str.replace('£', '', regex=False)
                .str.strip()
            )
            df[col] = pd.to_numeric(df[col], errors='coerce')
        return df

    def _empty_result(self, warnings: list) -> Dict[str, Any]:
        return {
            "data": [], "columns": [], "nrows": 0,
            "inferred_freq": None, "time_col": None,
            "warnings": warnings,
        }

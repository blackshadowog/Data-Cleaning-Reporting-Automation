"""
src/cleaner.py
--------------
Core data cleaning engine.

Handles:
  - Duplicate removal
  - Missing value imputation (per-column strategies)
  - Outlier detection & capping (IQR / Z-score)
  - Data type standardisation
  - String normalisation (case, whitespace, patterns)
  - Column renaming
  - Full audit log of every transformation
"""

import re
import numpy as np
import pandas as pd
from scipy import stats
from src.utils import get_logger

logger = get_logger("cleaner")


class DataCleaner:
    """
    Cleans a DataFrame according to rules defined in a config dict.

    Usage:
        cleaner = DataCleaner(config)
        df_clean, audit = cleaner.clean(df_raw)
    """

    def __init__(self, config: dict):
        self.cfg   = config
        self.audit = []          # list of audit-log dicts

    # ── Public entry point ────────────────────────────────────────────────────
    def clean(self, df: pd.DataFrame) -> tuple[pd.DataFrame, list[dict]]:
        """Run the full cleaning pipeline. Returns (cleaned_df, audit_log)."""
        self.audit = []
        original_shape = df.shape
        logger.info(f"Starting cleaning  →  {original_shape[0]} rows × {original_shape[1]} cols")

        df = df.copy()

        df = self._rename_columns(df)
        df = self._drop_high_missing_cols(df)
        df = self._normalize_strings(df)
        df = self._remove_duplicates(df)
        df = self._handle_missing(df)
        df = self._standardize_dtypes(df)
        df = self._handle_outliers(df)
        df = self._drop_high_missing_rows(df)

        final_shape = df.shape
        self._log(
            step="summary",
            detail=(
                f"Rows: {original_shape[0]} → {final_shape[0]} "
                f"({original_shape[0]-final_shape[0]} removed)  |  "
                f"Cols: {original_shape[1]} → {final_shape[1]}"
            )
        )
        logger.info(f"Cleaning complete  →  {final_shape[0]} rows × {final_shape[1]} cols")
        return df, self.audit

    # ── Step 1 · Column renaming ──────────────────────────────────────────────
    def _rename_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        rename_map = self.cfg.get("rename_columns", {}) or {}
        if rename_map:
            df = df.rename(columns=rename_map)
            self._log("rename_columns", f"Renamed: {rename_map}")
        return df

    # ── Step 2 · Drop columns with too many missing values ────────────────────
    def _drop_high_missing_cols(self, df: pd.DataFrame) -> pd.DataFrame:
        threshold = self.cfg.get("missing_values", {}).get("drop_col_threshold", 0.9)
        before    = df.shape[1]
        miss_rate = df.isna().mean()
        drop_cols = miss_rate[miss_rate > threshold].index.tolist()
        if drop_cols:
            df = df.drop(columns=drop_cols)
            self._log("drop_cols", f"Dropped {len(drop_cols)} cols (>{threshold*100:.0f}% missing): {drop_cols}")
            logger.warning(f"Dropped columns (too many NaN): {drop_cols}")
        else:
            self._log("drop_cols", "No columns dropped (all under threshold)")
        return df

    # ── Step 3 · String normalisation ────────────────────────────────────────
    def _normalize_strings(self, df: pd.DataFrame) -> pd.DataFrame:
        sn_cfg   = self.cfg.get("string_normalization", {}) or {}
        strip    = sn_cfg.get("strip_whitespace", True)
        title_c  = sn_cfg.get("title_case_columns", []) or []
        lower_c  = sn_cfg.get("lowercase_columns",  []) or []
        upper_c  = sn_cfg.get("uppercase_columns",  []) or []

        str_cols = df.select_dtypes(include="object").columns.tolist()
        changed  = 0

        for col in str_cols:
            before = df[col].copy()
            if strip:
                df[col] = df[col].str.strip()
            if col in title_c:
                df[col] = df[col].str.title()
            elif col in lower_c:
                df[col] = df[col].str.lower()
            elif col in upper_c:
                df[col] = df[col].str.upper()
            changed += int((df[col] != before).sum())

        self._log("string_normalize", f"Normalised strings in {len(str_cols)} cols; {changed} cells changed")
        logger.info(f"String normalisation: {changed} cells updated")
        return df

    # ── Step 4 · Duplicate removal ────────────────────────────────────────────
    def _remove_duplicates(self, df: pd.DataFrame) -> pd.DataFrame:
        dup_cfg = self.cfg.get("duplicates", {}) or {}
        if not dup_cfg.get("enabled", True):
            return df

        subset = dup_cfg.get("subset") or None
        keep   = dup_cfg.get("keep", "first")
        before = len(df)

        df = df.drop_duplicates(subset=subset, keep=keep)
        removed = before - len(df)

        self._log("duplicates", f"Removed {removed} duplicate rows (keep='{keep}')")
        logger.info(f"Duplicates removed: {removed}")
        return df

    # ── Step 5 · Missing value imputation ────────────────────────────────────
    def _handle_missing(self, df: pd.DataFrame) -> pd.DataFrame:
        mv_cfg           = self.cfg.get("missing_values", {}) or {}
        default_num      = mv_cfg.get("default_strategy",        "median")
        default_str      = mv_cfg.get("default_string_strategy", "mode")
        col_strategies   = mv_cfg.get("column_strategies",       {}) or {}

        total_filled = 0

        for col in df.columns:
            n_missing = df[col].isna().sum()
            if n_missing == 0:
                continue

            strategy = col_strategies.get(col)
            if not strategy:
                strategy = default_str if df[col].dtype == object else default_num

            filled = self._impute(df, col, strategy, n_missing)
            total_filled += filled

        self._log("missing_values", f"Imputed {total_filled} missing cells across all columns")
        logger.info(f"Missing values imputed: {total_filled}")
        return df

    def _impute(self, df: pd.DataFrame, col: str, strategy: str, n_missing: int) -> int:
        """Apply one imputation strategy to a column. Returns count filled."""
        s = df[col]

        if strategy == "mean":
            val = pd.to_numeric(s, errors="coerce").mean()
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(val)

        elif strategy == "median":
            val = pd.to_numeric(s, errors="coerce").median()
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(val)

        elif strategy == "mode":
            mode_val = s.mode(dropna=True)
            val = mode_val.iloc[0] if not mode_val.empty else "Unknown"
            df[col] = s.fillna(val)

        elif strategy == "ffill":
            df[col] = s.ffill()

        elif strategy == "bfill":
            df[col] = s.bfill()

        elif strategy == "drop":
            before = len(df)
            df.drop(df[df[col].isna()].index, inplace=True)
            self._log("missing_drop_rows", f"Dropped {before - len(df)} rows due to missing '{col}'")
            return before - len(df)

        elif strategy.startswith("fill:"):
            val = strategy[5:]
            df[col] = s.fillna(val)

        else:
            logger.warning(f"Unknown strategy '{strategy}' for col '{col}'; skipping")
            return 0

        filled = n_missing - df[col].isna().sum()
        self._log("impute", f"'{col}': {filled} values filled using '{strategy}'")
        return int(filled)

    # ── Step 6 · Data type standardisation ───────────────────────────────────
    def _standardize_dtypes(self, df: pd.DataFrame) -> pd.DataFrame:
        dtype_map = self.cfg.get("dtypes", {}) or {}
        conversions = 0

        for col, dtype in dtype_map.items():
            if col not in df.columns:
                continue
            try:
                if dtype == "int":
                    df[col] = pd.to_numeric(df[col], errors="coerce").round(0).astype("Int64")
                elif dtype == "float":
                    df[col] = pd.to_numeric(df[col], errors="coerce")
                elif dtype == "datetime":
                    df[col] = pd.to_datetime(df[col], dayfirst=False, errors="coerce")
                elif dtype == "bool":
                    df[col] = df[col].apply(_parse_bool)
                elif dtype == "str":
                    df[col] = df[col].astype(str)
                conversions += 1
                self._log("dtype", f"'{col}' → {dtype}")
            except Exception as e:
                logger.warning(f"Type conversion failed for '{col}': {e}")

        logger.info(f"Type conversions applied: {conversions}")
        return df

    # ── Step 7 · Outlier detection & capping ─────────────────────────────────
    def _handle_outliers(self, df: pd.DataFrame) -> pd.DataFrame:
        out_cfg = self.cfg.get("outliers", {}) or {}
        if not out_cfg.get("enabled", True):
            return df

        method    = out_cfg.get("method",          "iqr")
        action    = out_cfg.get("action",           "cap")
        iqr_mult  = out_cfg.get("iqr_multiplier",  1.5)
        z_thresh  = out_cfg.get("zscore_threshold", 3.0)
        columns   = out_cfg.get("columns",          []) or []

        total_outliers = 0

        for col in columns:
            if col not in df.columns:
                continue
            series = pd.to_numeric(df[col], errors="coerce").dropna()
            if series.empty:
                continue

            # Work on a float copy so capping never fails on Int64/nullable types
            numeric_series = pd.to_numeric(df[col], errors="coerce").astype(float)

            if method == "iqr":
                Q1, Q3 = numeric_series.quantile(0.25), numeric_series.quantile(0.75)
                IQR    = Q3 - Q1
                lo, hi = Q1 - iqr_mult * IQR, Q3 + iqr_mult * IQR
            else:  # zscore
                valid  = numeric_series.dropna()
                z      = np.abs(stats.zscore(valid))
                lo     = valid[z <= z_thresh].min()
                hi     = valid[z <= z_thresh].max()

            mask   = (numeric_series < lo) | (numeric_series > hi)
            count  = int(mask.sum())

            if count == 0:
                continue

            if action == "cap":
                numeric_series = numeric_series.clip(lower=lo, upper=hi)
                # Write back — preserve original dtype where possible
                try:
                    df[col] = numeric_series.astype(df[col].dtype)
                except (TypeError, ValueError):
                    df[col] = numeric_series
            elif action == "drop":
                df = df[~mask]
            elif action == "flag":
                df[f"{col}_outlier"] = mask

            total_outliers += count
            self._log("outlier", f"'{col}': {count} outliers detected; action='{action}' bounds=[{lo:.2f}, {hi:.2f}]")

        logger.info(f"Outliers handled: {total_outliers} total across {len(columns)} columns")
        return df

    # ── Step 8 · Drop rows with too many missing values ───────────────────────
    def _drop_high_missing_rows(self, df: pd.DataFrame) -> pd.DataFrame:
        threshold = self.cfg.get("missing_values", {}).get("drop_row_threshold", 0.6)
        before    = len(df)
        n_cols    = df.shape[1]
        miss_rate = df.isna().mean(axis=1)
        df        = df[miss_rate <= threshold]
        removed   = before - len(df)
        self._log("drop_rows", f"Dropped {removed} rows (>{threshold*100:.0f}% missing)")
        if removed:
            logger.warning(f"Rows dropped (too many NaN): {removed}")
        return df

    # ── Internal helpers ──────────────────────────────────────────────────────
    def _log(self, step: str, detail: str) -> None:
        self.audit.append({"step": step, "detail": detail})


# ── Standalone helper ─────────────────────────────────────────────────────────
def _parse_bool(val) -> bool | None:
    """Convert various truthy/falsy representations to Python bool."""
    if pd.isna(val):
        return None
    if isinstance(val, bool):
        return val
    s = str(val).strip().lower()
    if s in ("1", "true", "yes", "y", "t"):
        return True
    if s in ("0", "false", "no", "n", "f"):
        return False
    return None

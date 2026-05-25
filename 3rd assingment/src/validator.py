"""
src/validator.py
----------------
Pre- and post-cleaning data quality checks.

Produces a structured quality report dict with scores for:
  - Completeness   (% non-null cells)
  - Uniqueness     (% non-duplicate rows)
  - Consistency    (% columns with correct dtype)
  - Validity       (% numeric columns within expected range)
  - Overall Score  (weighted average)
"""

import numpy as np
import pandas as pd
from src.utils import get_logger

logger = get_logger("validator")


class DataValidator:
    """
    Run quality checks on a DataFrame and return a structured report dict.

    Usage:
        validator = DataValidator(config)
        report    = validator.validate(df, label="raw")
    """

    def __init__(self, config: dict):
        self.cfg = config

    # ── Public entry point ─────────────────────────────────────────────────────
    def validate(self, df: pd.DataFrame, label: str = "dataset") -> dict:
        """
        Run all quality checks and return a quality-report dictionary.

        Keys returned:
            label, shape, completeness, uniqueness, consistency,
            validity, overall_score, column_stats, issues
        """
        logger.info(f"Validating [{label}]  →  {df.shape[0]} rows × {df.shape[1]} cols")

        completeness = self._completeness(df)
        uniqueness   = self._uniqueness(df)
        consistency  = self._consistency(df)
        validity     = self._validity(df)

        overall = round(
            0.35 * completeness["score"] +
            0.25 * uniqueness["score"]   +
            0.20 * consistency["score"]  +
            0.20 * validity["score"],
            1
        )

        report = {
            "label":         label,
            "shape":         {"rows": df.shape[0], "cols": df.shape[1]},
            "completeness":  completeness,
            "uniqueness":    uniqueness,
            "consistency":   consistency,
            "validity":      validity,
            "overall_score": overall,
            "column_stats":  self._column_stats(df),
            "issues":        self._collect_issues(completeness, uniqueness, consistency, validity),
        }

        logger.info(f"Quality score [{label}]: {overall}/100")
        return report

    # ── Completeness ──────────────────────────────────────────────────────────
    def _completeness(self, df: pd.DataFrame) -> dict:
        total_cells   = df.size
        missing_cells = int(df.isna().sum().sum())
        filled_cells  = total_cells - missing_cells
        score         = round(100 * filled_cells / total_cells, 1) if total_cells else 0.0

        per_col = {
            col: {
                "missing":     int(df[col].isna().sum()),
                "pct_missing": round(100 * df[col].isna().mean(), 1),
            }
            for col in df.columns
        }

        return {
            "score":         score,
            "total_cells":   total_cells,
            "missing_cells": missing_cells,
            "per_column":    per_col,
        }

    # ── Uniqueness ────────────────────────────────────────────────────────────
    def _uniqueness(self, df: pd.DataFrame) -> dict:
        n_rows     = len(df)
        n_dups     = int(df.duplicated().sum())
        n_unique   = n_rows - n_dups
        score      = round(100 * n_unique / n_rows, 1) if n_rows else 0.0

        per_col = {
            col: {
                "unique_values": int(df[col].nunique(dropna=True)),
                "pct_unique":    round(100 * df[col].nunique(dropna=True) / n_rows, 1) if n_rows else 0,
            }
            for col in df.columns
        }

        return {
            "score":        score,
            "total_rows":   n_rows,
            "duplicate_rows": n_dups,
            "per_column":   per_col,
        }

    # ── Consistency (dtype match) ─────────────────────────────────────────────
    def _consistency(self, df: pd.DataFrame) -> dict:
        dtype_map    = self.cfg.get("dtypes", {}) or {}
        checked      = 0
        correct      = 0
        mismatches   = {}

        for col, expected_type in dtype_map.items():
            if col not in df.columns:
                continue
            checked += 1
            actual_dtype = str(df[col].dtype)

            matches = _dtype_matches(actual_dtype, expected_type)
            if matches:
                correct += 1
            else:
                mismatches[col] = {"expected": expected_type, "actual": actual_dtype}

        score = round(100 * correct / checked, 1) if checked else 100.0

        return {
            "score":      score,
            "checked":    checked,
            "correct":    correct,
            "mismatches": mismatches,
        }

    # ── Validity (numeric range checks) ──────────────────────────────────────
    def _validity(self, df: pd.DataFrame) -> dict:
        num_cols    = df.select_dtypes(include=[np.number]).columns.tolist()
        total_cells = 0
        valid_cells = 0
        violations  = {}

        for col in num_cols:
            s = df[col].dropna()
            if s.empty:
                continue
            total_cells += len(s)

            # Generic sanity: values must be finite
            finite_mask  = np.isfinite(s.astype(float))
            n_valid      = int(finite_mask.sum())
            valid_cells += n_valid

            n_invalid = len(s) - n_valid
            if n_invalid:
                violations[col] = {"invalid_count": n_invalid, "reason": "non-finite values"}

        score = round(100 * valid_cells / total_cells, 1) if total_cells else 100.0

        return {
            "score":      score,
            "checked":    total_cells,
            "valid":      valid_cells,
            "violations": violations,
        }

    # ── Per-column descriptive stats ──────────────────────────────────────────
    def _column_stats(self, df: pd.DataFrame) -> dict:
        stats = {}
        for col in df.columns:
            s    = df[col]
            info = {
                "dtype":       str(s.dtype),
                "non_null":    int(s.notna().sum()),
                "null_count":  int(s.isna().sum()),
                "null_pct":    round(100 * s.isna().mean(), 1),
                "unique":      int(s.nunique(dropna=True)),
            }
            if pd.api.types.is_numeric_dtype(s):
                info.update({
                    "min":    round(float(s.min(skipna=True)), 3) if s.notna().any() else None,
                    "max":    round(float(s.max(skipna=True)), 3) if s.notna().any() else None,
                    "mean":   round(float(s.mean(skipna=True)), 3) if s.notna().any() else None,
                    "median": round(float(s.median(skipna=True)), 3) if s.notna().any() else None,
                    "std":    round(float(s.std(skipna=True)), 3) if s.notna().any() else None,
                })
            else:
                top = s.value_counts(dropna=True)
                info["top_value"] = str(top.index[0]) if not top.empty else None
                info["top_freq"]  = int(top.iloc[0])  if not top.empty else 0
            stats[col] = info
        return stats

    # ── Issue collector ───────────────────────────────────────────────────────
    def _collect_issues(self, completeness, uniqueness, consistency, validity) -> list:
        issues = []
        if completeness["score"] < 90:
            issues.append(f"Low completeness: {completeness['score']}% (missing cells: {completeness['missing_cells']})")
        if uniqueness["duplicate_rows"] > 0:
            issues.append(f"Duplicate rows found: {uniqueness['duplicate_rows']}")
        for col, info in completeness["per_column"].items():
            if info["pct_missing"] > 20:
                issues.append(f"Column '{col}' has {info['pct_missing']}% missing values")
        for col, info in consistency["mismatches"].items():
            issues.append(f"Type mismatch in '{col}': expected {info['expected']}, got {info['actual']}")
        for col, info in validity["violations"].items():
            issues.append(f"Validity violation in '{col}': {info['invalid_count']} {info['reason']}")
        return issues


# ── Helper ─────────────────────────────────────────────────────────────────────
def _dtype_matches(actual: str, expected: str) -> bool:
    mapping = {
        "int":      ["int", "Int"],
        "float":    ["float"],
        "datetime": ["datetime"],
        "bool":     ["bool", "object"],
        "str":      ["object"],
    }
    allowed = mapping.get(expected, [expected])
    return any(actual.startswith(a) for a in allowed)

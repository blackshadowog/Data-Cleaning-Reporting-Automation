"""
run_pipeline.py
---------------
Main entry point for the Data Cleaning & Reporting Automation pipeline.

Usage:
    python run_pipeline.py
    python run_pipeline.py --input data/raw/employees_raw.csv
    python run_pipeline.py --input data/raw/employees_raw.csv --config config.yaml
    python run_pipeline.py --input data/raw/employees_raw.csv --report-format html
    python run_pipeline.py --input data/raw/employees_raw.csv --report-format excel
    python run_pipeline.py --input data/raw/employees_raw.csv --report-format both
"""

import os
import sys
import argparse
import pandas as pd

from src.utils     import get_logger, load_config, ensure_dirs, discover_input_files
from src.cleaner   import DataCleaner
from src.validator import DataValidator
from src.reporter  import ReportGenerator


logger = get_logger("pipeline")

BANNER = """
==============================================================
   Data Cleaning & Reporting Automation Pipeline  v1.0
=============================================================="""


# ── CLI argument parser ───────────────────────────────────────────────────────
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Automated data cleaning and report generation pipeline.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--input", "-i",
        default=None,
        help="Path to a CSV or Excel file, or a directory of files. "
             "Defaults to 'data/raw/' if not specified.",
    )
    parser.add_argument(
        "--config", "-c",
        default="config.yaml",
        help="Path to YAML configuration file (default: config.yaml).",
    )
    parser.add_argument(
        "--output-dir", "-o",
        default="reports",
        help="Directory to write reports into (default: reports/).",
    )
    parser.add_argument(
        "--cleaned-dir",
        default="data/cleaned",
        help="Directory to save cleaned CSV files (default: data/cleaned/).",
    )
    parser.add_argument(
        "--report-format", "-f",
        choices=["html", "excel", "both"],
        default="both",
        help="Report format to generate: html | excel | both (default: both).",
    )
    return parser.parse_args()


# ── File loader ───────────────────────────────────────────────────────────────
def load_dataframe(path: str) -> pd.DataFrame:
    """Load a CSV or Excel file into a DataFrame."""
    ext = os.path.splitext(path)[1].lower()
    if ext == ".csv":
        return pd.read_csv(path, low_memory=False)
    elif ext in (".xlsx", ".xls"):
        return pd.read_excel(path)
    else:
        raise ValueError(f"Unsupported file type: {ext}")


# ── Per-file pipeline ─────────────────────────────────────────────────────────
def run_for_file(
    input_path: str,
    config:     dict,
    out_dir:    str,
    cleaned_dir:str,
    fmt:        str,
) -> None:
    filename = os.path.basename(input_path)
    logger.info(f"━━━ Processing: {filename} ━━━")

    # 1 · Load
    logger.info(f"Loading data from: {input_path}")
    df_raw = load_dataframe(input_path)
    logger.info(f"Loaded  →  {df_raw.shape[0]:,} rows × {df_raw.shape[1]} columns")

    # Patch report format into config
    if fmt == "both":
        config.setdefault("report", {})["formats"] = ["html", "excel"]
    else:
        config.setdefault("report", {})["formats"] = [fmt]

    # 2 · Validate RAW
    logger.info("Running pre-cleaning quality validation …")
    validator  = DataValidator(config)
    raw_report = validator.validate(df_raw, label="raw")
    _print_quality_summary("RAW", raw_report)

    # 3 · Clean
    logger.info("Running data cleaning engine …")
    cleaner          = DataCleaner(config)
    df_clean, audit  = cleaner.clean(df_raw)

    # 4 · Save cleaned CSV
    ensure_dirs(cleaned_dir)
    stem         = os.path.splitext(filename)[0]
    cleaned_path = os.path.join(cleaned_dir, f"{stem}_cleaned.csv")
    df_clean.to_csv(cleaned_path, index=False)
    logger.info(f"Cleaned data saved → {cleaned_path}")

    # 5 · Validate CLEAN
    logger.info("Running post-cleaning quality validation …")
    clean_report = validator.validate(df_clean, label="cleaned")
    _print_quality_summary("CLEANED", clean_report)

    # 6 · Generate reports
    logger.info("Generating reports …")
    reporter = ReportGenerator(config)
    created  = reporter.generate(df_raw, df_clean, raw_report, clean_report, audit, out_dir)

    # 7 · Summary
    print()
    print("=" * 62)
    print(f"  [DONE]  Pipeline complete for: {filename}")
    print(f"  [FILE]  Cleaned data  ->  {cleaned_path}")
    for p in created:
        ext = os.path.splitext(p)[1].upper().lstrip(".")
        print(f"  [{ext}]   Report       ->  {p}")
    print("=" * 62)
    print()


# ── Pretty console summary ────────────────────────────────────────────────────
def _print_quality_summary(label: str, report: dict) -> None:
    score = report["overall_score"]
    tag   = "[OK]" if score >= 80 else "[WARN]" if score >= 60 else "[FAIL]"
    print(f"\n  {tag}  [{label}] Overall Quality Score: {score}/100")
    print(f"      Completeness : {report['completeness']['score']}%")
    print(f"      Uniqueness   : {report['uniqueness']['score']}%")
    print(f"      Consistency  : {report['consistency']['score']}%")
    print(f"      Validity     : {report['validity']['score']}%")
    if report["issues"]:
        print(f"      Issues found : {len(report['issues'])}")
        for issue in report["issues"][:5]:
            print(f"        - {issue}")
        if len(report["issues"]) > 5:
            print(f"        ... and {len(report['issues'])-5} more")


# ── Main ──────────────────────────────────────────────────────────────────────
def main() -> None:
    print(BANNER)
    args = parse_args()

    # Load config
    logger.info(f"Loading configuration from: {args.config}")
    config = load_config(args.config)

    # Resolve input files
    input_arg = args.input or "data/raw"
    if os.path.isfile(input_arg):
        files = [input_arg]
    elif os.path.isdir(input_arg):
        files = discover_input_files(input_arg)
        if not files:
            logger.error(f"No supported files found in: {input_arg}")
            sys.exit(1)
        logger.info(f"Discovered {len(files)} file(s) in {input_arg}")
    else:
        logger.error(f"Input path not found: {input_arg}")
        sys.exit(1)

    ensure_dirs(args.output_dir, args.cleaned_dir, "logs")

    # Process each file
    errors = []
    for path in files:
        try:
            run_for_file(path, config, args.output_dir, args.cleaned_dir, args.report_format)
        except Exception as exc:
            logger.error(f"Failed to process {path}: {exc}", exc_info=True)
            errors.append((path, str(exc)))

    if errors:
        print(f"\n[WARN]  {len(errors)} file(s) failed:")
        for p, e in errors:
            print(f"   - {p}: {e}")
        sys.exit(1)

    logger.info("All files processed successfully.")


if __name__ == "__main__":
    main()

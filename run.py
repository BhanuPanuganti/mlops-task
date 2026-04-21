"""
MLOps Batch Job - rolling-mean signal pipeline.
Usage:
    python run.py --input data.csv --config config.yaml \
                  --output metrics.json --log-file run.log
"""

import argparse
import json
import logging
import os
import sys
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import yaml

# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(description="MLOps rolling-mean signal pipeline")
    parser.add_argument("--input",    required=True, help="Path to input CSV (OHLCV)")
    parser.add_argument("--config",   required=True, help="Path to YAML config file")
    parser.add_argument("--output",   required=True, help="Path for output metrics JSON")
    parser.add_argument("--log-file", required=True, dest="log_file",
                        help="Path for output log file")
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Logging setup
# ---------------------------------------------------------------------------

def setup_logging(log_file: str) -> logging.Logger:
    logger = logging.getLogger("mlops_job")
    logger.setLevel(logging.DEBUG)

    fmt = logging.Formatter(
        "%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S"
    )

    # File handler - full DEBUG detail
    fh = logging.FileHandler(log_file, mode="w")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(fmt)

    # Console handler - INFO and above
    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(logging.INFO)
    ch.setFormatter(fmt)

    if not logger.handlers:
        logger.addHandler(fh)
        logger.addHandler(ch)
    return logger


# ---------------------------------------------------------------------------
# Config loading + validation
# ---------------------------------------------------------------------------

REQUIRED_CONFIG_KEYS = {"seed", "window", "version"}

def load_config(config_path: str, logger: logging.Logger) -> dict:
    if not os.path.isfile(config_path):
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(config_path, "r") as f:
        cfg = yaml.safe_load(f)

    if not isinstance(cfg, dict):
        raise ValueError("Config file is empty or not a valid YAML mapping.")

    missing = REQUIRED_CONFIG_KEYS - set(cfg.keys())
    if missing:
        raise ValueError(f"Config missing required keys: {sorted(missing)}")

    # Type checks
    if not isinstance(cfg["seed"], int):
        raise ValueError(f"Config 'seed' must be an integer, got: {type(cfg['seed']).__name__}")
    if not isinstance(cfg["window"], int) or cfg["window"] < 1:
        raise ValueError(f"Config 'window' must be a positive integer, got: {cfg['window']}")
    if not isinstance(cfg["version"], str) or not cfg["version"].strip():
        raise ValueError(f"Config 'version' must be a non-empty string, got: {cfg['version']!r}")

    logger.info(
        "Config loaded - seed=%s | window=%s | version=%s",
        cfg["seed"], cfg["window"], cfg["version"]
    )
    return cfg


# ---------------------------------------------------------------------------
# Dataset loading + validation
# ---------------------------------------------------------------------------

def load_dataset(input_path: str, logger: logging.Logger) -> pd.DataFrame:
    if not os.path.isfile(input_path):
        raise FileNotFoundError(f"Input file not found: {input_path}")

    if os.path.getsize(input_path) == 0:
        raise ValueError("Input file is empty.")

    try:
        # First attempt: standard CSV read
        df = pd.read_csv(input_path)

        # Detect the "single-column quote-wrapped" artefact:
        # happens when the exporter wraps every full row in double-quotes,
        # so pandas sees one column whose name is the entire header string.
        if len(df.columns) == 1 and "," in df.columns[0]:
            import io
            with open(input_path, "r") as raw:
                lines = raw.readlines()
            # Strip surrounding quotes and re-parse
            stripped = "\n".join(line.strip().strip('"') for line in lines if line.strip())
            df = pd.read_csv(io.StringIO(stripped))

    except Exception as exc:
        raise ValueError(f"Cannot parse input CSV: {exc}") from exc

    if df.empty:
        raise ValueError("Input CSV parsed but contains no rows.")

    if "close" not in df.columns:
        raise ValueError(
            f"Required column 'close' not found. Columns present: {list(df.columns)}"
        )

    # Coerce close to numeric; flag rows that cannot be converted
    df["close"] = pd.to_numeric(df["close"], errors="coerce")
    null_count = df["close"].isna().sum()
    if null_count > 0:
        logger.warning("%d rows have non-numeric 'close' values and will be excluded.", null_count)
        df = df.dropna(subset=["close"]).reset_index(drop=True)

    if df.empty:
        raise ValueError("No valid numeric 'close' values found after cleaning.")

    logger.info("Dataset loaded - %d rows, columns: %s", len(df), list(df.columns))
    return df


# ---------------------------------------------------------------------------
# Processing: rolling mean + signal
# ---------------------------------------------------------------------------

def compute_rolling_mean(df: pd.DataFrame, window: int, logger: logging.Logger) -> pd.DataFrame:
    """
    Compute rolling mean on 'close' with the given window.
    The first (window-1) rows will have NaN rolling_mean and are excluded
    from signal computation (signal is set to NaN for those rows).
    """
    logger.debug("Computing rolling mean with window=%d", window)
    df = df.copy()
    df["rolling_mean"] = df["close"].rolling(window=window, min_periods=window).mean()
    logger.info(
        "Rolling mean computed - %d rows have NaN (warm-up period, excluded from signal).",
        df["rolling_mean"].isna().sum()
    )
    return df


def compute_signal(df: pd.DataFrame, logger: logging.Logger) -> pd.DataFrame:
    """
    signal = 1 if close > rolling_mean else 0.
    Rows where rolling_mean is NaN are excluded (signal stays NaN).
    """
    logger.debug("Generating binary signal from close vs rolling_mean")
    df = df.copy()
    valid_mask = df["rolling_mean"].notna()
    df.loc[valid_mask, "signal"] = (
        df.loc[valid_mask, "close"] > df.loc[valid_mask, "rolling_mean"]
    ).astype(int)
    # Leave NaN for warm-up rows - they are excluded from signal_rate
    logger.info(
        "Signal generated - %d valid rows | signal=1: %d | signal=0: %d",
        valid_mask.sum(),
        int(df.loc[valid_mask, "signal"].sum()),
        int((df.loc[valid_mask, "signal"] == 0).sum()),
    )
    return df


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def compute_metrics(df: pd.DataFrame, version: str, seed: int,
                    latency_ms: float) -> dict:
    valid = df["signal"].dropna()
    signal_rate = round(float(valid.mean()), 4)
    return {
        "version": version,
        "rows_processed": len(valid),
        "metric": "signal_rate",
        "value": signal_rate,
        "latency_ms": round(latency_ms, 2),
        "seed": seed,
        "status": "success",
    }


def write_metrics(output_path: str, payload: dict):
    with open(output_path, "w") as f:
        json.dump(payload, f, indent=2)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args = parse_args()
    logger = setup_logging(args.log_file)

    start_time = time.perf_counter()
    start_ts = datetime.now(timezone.utc).isoformat()
    logger.info("=== Job started at %s ===", start_ts)
    logger.info(
        "Parameters - input=%s | config=%s | output=%s | log=%s",
        args.input, args.config, args.output, args.log_file
    )

    # Determine version for error output (fallback before config loads)
    version_for_error = "unknown"

    try:
        # 1. Config
        cfg = load_config(args.config, logger)
        version_for_error = cfg["version"]

        # 2. Seed
        np.random.seed(cfg["seed"])
        logger.debug("NumPy random seed set to %d", cfg["seed"])

        # 3. Dataset
        df = load_dataset(args.input, logger)

        # 4. Rolling mean
        logger.info("Step: computing rolling mean (window=%d)", cfg["window"])
        df = compute_rolling_mean(df, cfg["window"], logger)

        # 5. Signal
        logger.info("Step: generating binary signal")
        df = compute_signal(df, logger)

        # 6. Metrics
        elapsed_ms = (time.perf_counter() - start_time) * 1000
        metrics = compute_metrics(df, cfg["version"], cfg["seed"], elapsed_ms)

        logger.info(
            "Metrics - rows_processed=%d | signal_rate=%.4f | latency_ms=%.2f",
            metrics["rows_processed"], metrics["value"], metrics["latency_ms"]
        )

        # 7. Write output
        write_metrics(args.output, metrics)
        logger.info("Metrics written to %s", args.output)

        end_ts = datetime.now(timezone.utc).isoformat()
        logger.info("=== Job finished successfully at %s ===", end_ts)

        # Print final JSON to stdout (required by Docker spec)
        print(json.dumps(metrics, indent=2))
        sys.exit(0)

    except Exception as exc:
        elapsed_ms = (time.perf_counter() - start_time) * 1000
        logger.exception("Job failed: %s", exc)

        error_payload = {
            "version": version_for_error,
            "status": "error",
            "error_message": str(exc),
        }
        try:
            write_metrics(args.output, error_payload)
            logger.info("Error metrics written to %s", args.output)
        except Exception as write_exc:
            logger.error("Could not write error metrics: %s", write_exc)

        logger.info("=== Job finished with ERROR - latency_ms=%.2f ===", elapsed_ms)
        print(json.dumps(error_payload, indent=2))
        sys.exit(1)


if __name__ == "__main__":
    main()

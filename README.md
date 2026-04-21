# MLOps Batch Job — Rolling-Mean Signal Pipeline

A minimal, reproducible MLOps-style batch job that computes a binary trading signal
from OHLCV data using a configurable rolling mean on `close` price.

---

## Repository layout

```
mlops-task/
├── run.py           # Main pipeline script
├── config.yaml      # Hyper-parameters (seed, window, version)
├── data.csv         # Input OHLCV dataset (10 000 rows)
├── requirements.txt # Python dependencies
├── Dockerfile       # Container definition
├── metrics.json     # Sample output from a successful local run
├── run.log          # Sample log from a successful local run
└── README.md
```

---

## Local run

### Prerequisites
- Python 3.9+
- pip

### Install dependencies

```bash
pip install -r requirements.txt
```

### Run

```bash
python run.py \
  --input    data.csv \
  --config   config.yaml \
  --output   metrics.json \
  --log-file run.log
```

No hard-coded paths — all file locations come from CLI arguments.

---

## Docker build & run

```bash
# Build
docker build -t mlops-task .

# Run (outputs metrics.json and run.log inside the container,
#      and prints the final JSON to stdout)
docker run --rm mlops-task
```

Exit code is `0` on success and `1` on any error.

---

## Configuration (`config.yaml`)

| Key       | Type    | Description                              |
|-----------|---------|------------------------------------------|
| `seed`    | int     | NumPy random seed for reproducibility    |
| `window`  | int     | Rolling-mean window size (rows)          |
| `version` | string  | Pipeline version tag written to output   |

---

## Signal logic

1. **Rolling mean** — computed on `close` with `window` from config.  
   The first `window - 1` rows have NaN rolling mean and are **excluded** from
   signal computation (they are not counted in `rows_processed` or `signal_rate`).

2. **Signal** — for each valid row:
   - `signal = 1` if `close > rolling_mean`
   - `signal = 0` otherwise

---

## Output

### `metrics.json` — success

```json
{
  "version": "v1",
  "rows_processed": 9996,
  "metric": "signal_rate",
  "value": 0.4991,
  "latency_ms": 31.79,
  "seed": 42,
  "status": "success"
}
```

> `rows_processed` is 9996 (= 10 000 − 4 warm-up rows for window=5).

### `metrics.json` — error

```json
{
  "version": "v1",
  "status": "error",
  "error_message": "Description of what went wrong"
}
```

The metrics file is **always written**, even on failure.

---

## `run.log` structure

Each run writes timestamped entries covering:
- Job start
- Config loaded (seed / window / version)
- Rows loaded from CSV
- Rolling mean computed (NaN warm-up count)
- Signal generated (valid rows, signal=1 / signal=0 counts)
- Metrics summary
- Job end + status
- Full traceback on any exception

---

## Reproducibility

Setting `seed` in `config.yaml` and using `numpy.random.seed(seed)` guarantees
identical outputs for identical inputs across runs and environments.

---

## Design choices

### Warm-up rows (`window - 1`)
- Rolling mean uses `min_periods=window`, so the first `window - 1` rows have no
  valid rolling mean.
- These warm-up rows are intentionally excluded from signal computation.
- As a result, `rows_processed` counts only rows with non-null rolling mean.
  For default `window: 5` on 10,000 input rows, `rows_processed = 9,996`.
  

This behavior is consistent and deterministic, and it is explicitly allowed by the
assessment brief (exclude warm-up rows or fill, as long as the method is consistent).

### Determinism
- Config values are loaded from YAML (`seed`, `window`, `version`) at runtime.
- `numpy.random.seed(seed)` is set on each run.
- Given the same input data and same config, outputs are reproducible.
- `latency_ms` may vary slightly across runs due to system-level factors
  (CPU scheduling, caching, background processes), but core metrics remain deterministic.
- Logs are written in overwrite mode (`mode="w"`), so each run produces
  a clean, self-contained log file for that execution.

---

## Quick validation

Run this exact command from the project directory:

```bash
python run.py --input data.csv --config config.yaml --output metrics.json --log-file run.log
```

Expected success indicators:
- Exit code is `0`
- `metrics.json` is written with `"status": "success"`
- `run.log` contains start, processing steps, metrics summary, and end status

```md
Example success output (`metrics.json`):

- Exit code: 0  
- `status`: success  
- `rows_processed`: 9996  
- `signal_rate`: ~0.499  

See the **Output** section or `metrics.json` file for the full structure.

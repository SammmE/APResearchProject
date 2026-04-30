# AP Research Project

This repository contains the code and data artifacts used for an AP Research project analyzing memory strategies in simulated Catan games.

## Repository Contents

- `gather/` - experiment code for agents, memory conditions, and data collection
- `data.py` - database setup and data helpers
- `judge.py` - batch generation and scoring workflow
- `analyze.py` - statistical analysis and figure generation
- `to_csv.py` - exports the SQLite data into CSV files
- `data.db` - SQLite database used for the final analysis
- `csv_export/` - CSV datasets used in the paper
- `batches_complete/` and `judge_batch*.jsonl` - raw/batch judging artifacts

## Data Storage

The larger research data files are tracked with Git LFS:

- `data.db`
- `csv_export/*.csv`
- `judge_batch*.jsonl`
- `batches_complete/*.jsonl`

After cloning, install Git LFS and pull the data files:

```powershell
git lfs install
git lfs pull
```

The `.env` file is intentionally not committed. Use `.env.example` as a template for local API keys.

## Setup

```powershell
uv sync
```

Or with pip:

```powershell
pip install -r requirements.txt
```

## Reproducing Outputs

Export CSV files from the database:

```powershell
python to_csv.py
```

Run the analysis:

```powershell
python analyze.py
```

Analysis figures and summaries are generated under `results/`, which is ignored because it can be regenerated from the committed data and scripts.

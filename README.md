# Pakistan Used Car Price Intelligence

Buyers and sellers of used cars in Pakistan often do not know if an asking price is
fair. This project estimates a car's market price from its details, using PakWheels ads.

Work in progress. The dataset has been inspected, and the model and app come next.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## Inspect the data

```bash
python eda.py
```

This prints the data checks and saves three charts in `reports/figures/`.
The findings are in [data/README.md](data/README.md).

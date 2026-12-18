"""Load just the insurance columns used by the analysis."""

from pathlib import Path

import numpy as np
import pandas as pd

REQUIRED_COLUMNS = (
    "PolicyID",
    "TransactionMonth",
    "Province",
    "TotalPremium",
    "TotalClaims",
)
VEHICLE_FEATURES = (
    "RegistrationYear",
    "Cylinders",
    "cubiccapacity",
    "kilowatts",
    "NumberOfDoors",
    "CustomValueEstimate",
    "NumberOfVehiclesInFleet",
    "SumInsured",
)


def load_insurance_data(path: Path | str) -> pd.DataFrame:
    """Validate the file schema and normalize invalid amounts to missing."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"No dataset at {path}. Supply the pipe-delimited insurance data with --data.")

    header = pd.read_csv(path, sep="|", nrows=0, encoding="utf-8-sig")
    missing = set(REQUIRED_COLUMNS).difference(header.columns)
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(sorted(missing))}. Expected a pipe-delimited file.")

    columns = [*REQUIRED_COLUMNS, *(name for name in VEHICLE_FEATURES if name in header.columns)]
    frame = pd.read_csv(
        path,
        sep="|",
        usecols=columns,
        dtype={"PolicyID": "string", "Province": "string"},
        keep_default_na=False,
        na_values=[""],
        low_memory=False,
        encoding="utf-8-sig",
    )
    if frame.empty:
        raise ValueError("The dataset has column headers but contains no records.")

    for name in ("PolicyID", "Province"):
        series = frame[name].str.strip()
        frame[name] = series.mask(series.eq(""))
    for name in ("TotalPremium", "TotalClaims"):
        frame[name] = pd.to_numeric(frame[name], errors="coerce").replace([np.inf, -np.inf], np.nan)
    return frame

"""Convert a user-supplied Base.csv with the benchmark's numeric precision."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from fraudlab.features import CATS, DATA


def prepare(path):
    d = pd.read_csv(path, float_precision="round_trip")
    if (
        d.shape != (1000000, 32)
        or d.isna().any().any()
        or set(d.month) != set(range(8))
        or set(d.fraud_bool) != {0, 1}
    ):
        raise ValueError("Expected complete BAF Base.csv with months 0 through 7")
    for col in d:
        if col not in CATS:
            if not np.isfinite(d[col]).all():
                raise ValueError(col)
            d[col] = d[col].astype("float32" if d[col].dtype.kind == "f" else "int32")
    DATA.parent.mkdir(exist_ok=True)
    d.to_parquet(DATA, index=False, compression="zstd")
    print(d.groupby("month").fraud_bool.agg(["size", "sum", "mean"]))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("csv", type=Path)
    prepare(cli.parse_args().csv)

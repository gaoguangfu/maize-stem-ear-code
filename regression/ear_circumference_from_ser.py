"""Calibrate SER and estimate ear circumference. Input workbooks have no header. Columns 1, 3, 4, 5 and 6 are measured ear circumference, raw SER, measured SER, stem circumference and sample ID."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score


def evaluate(measured, predicted):
    rmse = np.sqrt(mean_squared_error(measured, predicted))
    mean = np.mean(measured)
    return {"R2": r2_score(measured, predicted), "RMSE": rmse,
            "nRMSE": rmse / mean if mean else np.nan, "n": len(measured)}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True, help="Prepared training workbook")
    parser.add_argument("--test", type=Path, required=True, help="Prepared testing workbook")
    parser.add_argument("--output", type=Path, required=True, help="Output .xlsx workbook")
    args = parser.parse_args()

    train = pd.read_excel(args.train, header=None)
    test = pd.read_excel(args.test, header=None)
    model = LinearRegression().fit(train.iloc[:, [2]].to_numpy(dtype=float),
                                   train.iloc[:, 3].to_numpy(dtype=float))
    metrics = []
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(args.output, engine="openpyxl") as writer:
        for name, data in (("Train", train), ("Test", test)):
            raw_ser = data.iloc[:, 2].to_numpy(dtype=float)
            measured_ser = data.iloc[:, 3].to_numpy(dtype=float)
            stem = data.iloc[:, 4].to_numpy(dtype=float)
            measured_ec = data.iloc[:, 0].to_numpy(dtype=float)
            ser = model.predict(raw_ser.reshape(-1, 1))
            if np.any(~np.isfinite(ser)) or np.any(ser <= 0):
                raise ValueError(f"{name} contains invalid calibrated SER values.")
            ec = stem / ser
            ids = data.iloc[:, 5]
            pd.DataFrame({"ID": ids, "Stem": stem, "Raw_SER": raw_ser,
                          "Predicted_SER": ser, "Measured": measured_ec,
                          "Predicted": ec}).to_excel(writer, sheet_name=f"EC_{name}", index=False)
            pd.DataFrame({"ID": ids, "Raw_SER": raw_ser, "Measured": measured_ser,
                          "Predicted": ser}).to_excel(writer, sheet_name=f"SER_{name}", index=False)
            for trait, measured, predicted in (
                ("EC", measured_ec, ec), ("SER", measured_ser, ser), ("Raw_SER", measured_ser, raw_ser)
            ):
                metrics.append({"Set": name, "Trait": trait, **evaluate(measured, predicted)})
        pd.DataFrame(metrics).to_excel(writer, sheet_name="Metrics", index=False)
        pd.DataFrame([{"SER_coefficient": model.coef_[0], "SER_intercept": model.intercept_}]).to_excel(
            writer, sheet_name="Model", index=False
        )
    print(pd.DataFrame(metrics).to_string(index=False))


if __name__ == "__main__":
    main()

"""Fit stem circumference from pre and hang. Input workbooks need the headers id, pre, hang and act."""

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

    train = pd.read_excel(args.train)
    test = pd.read_excel(args.test)
    features = ["pre", "hang"]
    model = LinearRegression().fit(train[features], train["act"])
    metrics = []
    predictions = []
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(args.output, engine="openpyxl") as writer:
        for name, data in (("Train", train), ("Test", test)):
            predicted = model.predict(data[features])
            result = data[["id", *features]].copy()
            result["split"] = name.lower()
            result["measured"] = data["act"]
            result["predicted"] = predicted
            result["residual"] = result["measured"] - predicted
            result["abs_error"] = result["residual"].abs()
            predictions.append(result)
            result.to_excel(writer, sheet_name=name, index=False)
            metrics.append({"Set": name, **evaluate(data["act"], predicted)})
        pd.concat(predictions, ignore_index=True).to_excel(writer, sheet_name="All", index=False)
        pd.DataFrame(metrics).to_excel(writer, sheet_name="Metrics", index=False)
        pd.DataFrame([{"pre_coefficient": model.coef_[0], "hang_coefficient": model.coef_[1],
                       "intercept": model.intercept_}]).to_excel(writer, sheet_name="Model", index=False)
    print(pd.DataFrame(metrics).to_string(index=False))


if __name__ == "__main__":
    main()

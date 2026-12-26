from common.execution_registry import execution_handler
from common.dataset import load_dataset, safe_float
from scipy import stats as scipy_stats
import pandas as pd
import numpy as np


@execution_handler("correlation")
def correlation(payload) -> dict:
    """Scatter plot + correlation between two numeric fields."""
    try:
        dataset_id, df, schema = load_dataset(payload)
        params = payload.get("params", {})

        field1 = params.get("field1")
        field2 = params.get("field2")

        f1_def = next((f for f in schema if f["key"] == field1), None)
        f2_def = next((f for f in schema if f["key"] == field2), None)
        if not f1_def or not f2_def:
            raise ValueError("Both fields must exist")

        if field1 not in df.columns or field2 not in df.columns:
            raise ValueError("Fields not found in data")

        valid = df[[field1, field2]].dropna()
        x = pd.to_numeric(valid[field1], errors="coerce")
        y = pd.to_numeric(valid[field2], errors="coerce")
        mask = x.notna() & y.notna()
        x, y = x[mask], y[mask]

        if len(x) < 3:
            raise ValueError("Not enough data points (minimum 3)")

        varying = x.nunique() > 1 and y.nunique() > 1
        if varying:
            r, p_value = scipy_stats.pearsonr(x, y)
            slope, intercept = np.polyfit(x, y, 1)
        else:
            r = p_value = slope = intercept = None

        result = {
            "chartType": "scatter",
            "field1": field1,
            "field1Name": f1_def["name"],
            "field2": field2,
            "field2Name": f2_def["name"],
            "chartData": {
                "points": [{"x": safe_float(xi), "y": safe_float(yi)} for xi, yi in zip(x, y)],
                "regression": {
                    "slope": safe_float(slope),
                    "intercept": safe_float(intercept),
                    "xRange": [safe_float(x.min()), safe_float(x.max())],
                } if varying else None,
            },
            "stats": {
                "correlation": safe_float(r),
                "pValue": safe_float(p_value),
                "rSquared": safe_float(r ** 2) if varying else None,
                "n": len(x),
                "slope": safe_float(slope),
                "intercept": safe_float(intercept),
            },
            "tableData": {
                "labels": [f1_def["name"], f2_def["name"]],
                "rows": [[safe_float(xi), safe_float(yi)] for xi, yi in zip(x, y)],
            },
            "operation": "correlation",
            "datasetId": dataset_id,
        }

        return result

    except Exception as error:
        raise RuntimeError("Dataset correlation failed") from error

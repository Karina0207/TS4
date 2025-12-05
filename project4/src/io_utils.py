import os
import pandas as pd


def ensure_dir(p: str) -> None:
    os.makedirs(p, exist_ok=True)


def load_dataset(path_xlsx: str) -> pd.DataFrame:
    xls = pd.ExcelFile(path_xlsx)
    sheet = "qrySales" if "qrySales" in xls.sheet_names else xls.sheet_names[0]
    df = pd.read_excel(path_xlsx, sheet_name=sheet)

    if "OrderDate" not in df.columns:
        raise ValueError("Missing required column: OrderDate")
    if "CustomerCountry" not in df.columns:
        raise ValueError("Missing required column: CustomerCountry")
    if "Revenue" not in df.columns:
        raise ValueError("Missing required column: Revenue")

    df["OrderDate"] = pd.to_datetime(df["OrderDate"], errors="coerce")
    df = df.dropna(subset=["OrderDate"])
    return df


def to_monthly_series(
    df: pd.DataFrame,
    group_col: str = "CustomerCountry",
    value_col: str = "Revenue",
    top_n: int = 6,
):
    df = df.copy()
    df["Month"] = df["OrderDate"].dt.to_period("M").dt.to_timestamp()

    total = df.groupby("Month")[value_col].sum().asfreq("MS").fillna(0.0)

    monthly = df.groupby(["Month", group_col])[value_col].sum().reset_index()
    top_groups = (
        monthly.groupby(group_col)[value_col]
        .sum()
        .sort_values(ascending=False)
        .head(top_n)
        .index
        .tolist()
    )

    pivot = (
        monthly[monthly[group_col].isin(top_groups)]
        .pivot(index="Month", columns=group_col, values=value_col)
        .asfreq("MS")
        .fillna(0.0)
    )

    return total, pivot, top_groups

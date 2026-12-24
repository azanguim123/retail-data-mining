"""Dataset loaders returning one common schema, so every analysis runs on both datasets.

Common columns: Order ID, Order Date, Customer ID, Item, Sales, Region (+ Segment, Sub-Category,
Product Name when the source has them).
"""
from __future__ import annotations

import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

DATA = Path(__file__).resolve().parent.parent / "data"
RAW = DATA / "raw"
ONLINE_RETAIL_URL = "https://archive.ics.uci.edu/static/public/502/online+retail+ii.zip"

# Stock codes that are not products: postage, fees, manual adjustments, samples, gift vouchers...
NON_PRODUCT_CODES = {"POST", "DOT", "M", "BANK CHARGES", "AMAZONFEE", "C2", "CRUK", "D", "PADS",
                     "S", "B", "ADJUST", "ADJUST2", "TEST001", "TEST002", "SP1002"}


def load_superstore(path: Path = DATA / "superstore.csv") -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["Order Date", "Ship Date"], dayfirst=True)
    return df.assign(Item=df["Sub-Category"])


def _raw_online_retail() -> pd.DataFrame:
    """Download (once) the UCI file, read both Excel sheets and cache them as a compressed CSV."""
    cache = RAW / "online_retail_ii.csv.gz"
    if not cache.exists():
        RAW.mkdir(parents=True, exist_ok=True)
        archive = RAW / "online_retail_ii.zip"
        if not archive.exists():
            urllib.request.urlretrieve(ONLINE_RETAIL_URL, archive)
        with zipfile.ZipFile(archive) as z, z.open("online_retail_II.xlsx") as f:
            sheets = pd.read_excel(f, sheet_name=None, dtype={"Invoice": str, "StockCode": str})
        pd.concat(sheets.values(), ignore_index=True).to_csv(cache, index=False)
    return pd.read_csv(cache, dtype={"Invoice": str, "StockCode": str}, parse_dates=["InvoiceDate"])


def clean_online_retail(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Return clean order lines and a log of how many rows each rule removed."""
    log = {"raw rows": len(raw)}
    steps = [
        ("duplicate rows (the two Excel sheets overlap in Dec 2010)", lambda d: d.drop_duplicates()),
        ("cancellations (invoice starting with C)", lambda d: d[~d["Invoice"].str.startswith("C")]),
        ("quantity <= 0 or price <= 0", lambda d: d[(d["Quantity"] > 0) & (d["Price"] > 0)]),
        ("non-product stock codes (postage, fees, adjustments)",
         lambda d: d[~d["StockCode"].str.upper().isin(NON_PRODUCT_CODES)
                     & ~d["StockCode"].str.upper().str.startswith("GIFT")]),
    ]
    df = raw
    for name, rule in steps:
        before = len(df)
        df = rule(df)
        log[name] = before - len(df)
    log["clean rows"] = len(df)
    log["rows without customer id (kept for baskets only)"] = int(df["Customer ID"].isna().sum())
    out = pd.DataFrame({
        "Order ID": df["Invoice"],
        "Order Date": df["InvoiceDate"],
        "Customer ID": df["Customer ID"].astype("Int64").astype(str).replace("<NA>", pd.NA),
        "Item": df["StockCode"].str.upper(),
        "Product Name": df["Description"].fillna("").str.strip(),
        "Quantity": df["Quantity"],
        "Sales": df["Quantity"] * df["Price"],
        "Region": df["Country"],
    }).reset_index(drop=True)
    return out, log


def load_online_retail() -> pd.DataFrame:
    return clean_online_retail(_raw_online_retail())[0]


def item_names(df: pd.DataFrame) -> pd.Series:
    """Most frequent description per stock code (descriptions vary slightly between lines)."""
    return df.groupby("Item")["Product Name"].agg(lambda s: s.mode().iloc[0] if len(s.mode()) else "")

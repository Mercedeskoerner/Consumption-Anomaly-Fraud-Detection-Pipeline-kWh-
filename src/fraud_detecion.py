from datetime import datetime
from pathlib import Path
import logging
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)


# =====================================================================
# 1. CONFIGURATION (Editable per run)
# =====================================================================
BASE_DATA_DIR = Path("./data")
OUTPUT_DIR = Path("./output")

OUTPUT_BASE_NAME = "consumption_break_report"
RUN_DATE = datetime.now().strftime("%Y-%m-%d")
OUTPUT_FILE = OUTPUT_DIR / f"{OUTPUT_BASE_NAME}_{RUN_DATE}.xlsx"

HISTORICAL_FILES = [
    BASE_DATA_DIR / "2024_kwh.xlsx",
    BASE_DATA_DIR / "2025_kwh.xlsx",
]
CURRENT_FILE = BASE_DATA_DIR / "2026_kwh.xlsx"

COLUMN_MAPPING = {
    "nroper": "periodo",
    "unidades normales": "kwh",
    "idsuministro": "cuenta",
    "nº de ruta": "ruta",
    "codigo categoria": "cod_cat",
    "cod_cat": "cod_cat",
    "idcategoria": "nombre_cat",
    "nombre_cat": "nombre_cat",
    "srv importe": "importe",
}

ROUTE_WEIGHTS = {
    90: 1.35,
    201: 1.25,
    255: 1.25,
    41: 1.00,
}
DEFAULT_ROUTE_WEIGHT = 1.00
TOP_N_PER_ROUTE = 10


# =====================================================================
# 2. DATA INGESTION AND NORMALIZATION
# =====================================================================
def clean_period(series: pd.Series) -> pd.Series:
    # Normalize string format and remove trailing ".0" from numeric-like periods
    cleaned = series.astype(str).str.strip().str.removesuffix(".0")
    is_yyyymm = (cleaned.str.len() == 6) & (cleaned.str.isdigit())
    formatted_mm_yyyy = cleaned.str[4:6] + "/" + cleaned.str[:4]
    return pd.Series(np.where(is_yyyymm, formatted_mm_yyyy, cleaned), index=series.index)


def load_and_normalize(file_path: Path, mapping: dict) -> pd.DataFrame:
    if not file_path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    logger.info("Loading %s...", file_path.name)
    if file_path.suffix.lower() == ".csv":
        df = pd.read_csv(file_path)
    elif file_path.suffix.lower() in {".xlsx", ".xls"}:
        df = pd.read_excel(file_path)
    else:
        raise ValueError(f"Unsupported file format: {file_path.suffix}")

    df.columns = df.columns.astype(str).str.strip().str.lower()
    df = df.rename(columns=mapping)

    # Consolidate duplicate columns when multiple source aliases map to the same field
    for col in set(df.columns):
        duplicates = df.loc[:, df.columns == col]
        if duplicates.shape[1] > 1:
            merged = duplicates.bfill(axis=1).iloc[:, 0]
            df = df.drop(columns=[col])
            df[col] = merged

    required_cols = {"cuenta", "periodo", "kwh", "ruta"}
    missing_cols = required_cols - set(df.columns)
    if missing_cols:
        raise ValueError(f"Missing required columns in {file_path.name}: {sorted(missing_cols)}")

    df = df.dropna(subset=["periodo", "cuenta"]).copy()
    df["cuenta"] = df["cuenta"].astype(str).str.strip()
    df["kwh"] = pd.to_numeric(df["kwh"], errors="coerce").fillna(0.0)
    df["ruta"] = pd.to_numeric(df["ruta"], errors="coerce").fillna(0).astype(int)

    if "cod_cat" not in df.columns:
        df["cod_cat"] = ""
    if "nombre_cat" not in df.columns:
        df["nombre_cat"] = ""

    df["clean_period"] = clean_period(df["periodo"])
    df["date"] = pd.to_datetime(df["clean_period"], format="%m/%Y", errors="coerce")
    df = df.dropna(subset=["date"])

    df["anio"] = df["date"].dt.year
    df["mes"] = df["date"].dt.month

    aggregations = {
        "kwh": "sum",
        "ruta": "last",
        "cod_cat": "last",
        "nombre_cat": "last",
    }
    if "importe" in df.columns:
        df["importe"] = pd.to_numeric(df["importe"], errors="coerce").fillna(0.0)
        aggregations["importe"] = "sum"
    if "nombre" in df.columns:
        aggregations["nombre"] = "last"

    return df.groupby(["cuenta", "anio", "mes"], as_index=False).agg(aggregations)


# =====================================================================
# 3. STATISTICAL AND MACHINE LEARNING ENGINE
# =====================================================================
def build_baseline(df_hist: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    # Historical account-month baseline for seasonal comparison
    baseline = (
        df_hist.groupby(["cuenta", "mes"], as_index=False)["kwh"]
        .agg(
            media="mean",
            std="std",
            min_hist="min",
            max_hist="max",
            meses_hist="count",
        )
    )

    # Historical route-month reference profile
    route_profile = (
        df_hist.groupby(["ruta", "mes"], as_index=False)["kwh"]
        .agg(mediana_ruta="median", media_ruta="mean")
    )
    return baseline, route_profile


def run_isolation_forest(df: pd.DataFrame) -> pd.Series:
    if len(df) < 10:
        return pd.Series(False, index=df.index)

    features = pd.DataFrame(
        {
            "kwh": df["kwh"],
            "ratio_media": np.where(df["media"] > 0, df["kwh"] / df["media"], 1.0),
            "ratio_ruta": np.where(df["mediana_ruta"] > 0, df["kwh"] / df["mediana_ruta"], 1.0),
        },
        index=df.index,
    ).fillna(0.0)

    model = IsolationForest(
        n_estimators=100,
        contamination=0.03,
        random_state=42,
        n_jobs=-1,
    )
    preds = model.fit_predict(features)
    return pd.Series(preds == -1, index=df.index)


def order_key_columns(df: pd.DataFrame) -> pd.DataFrame:
    priority = [
        "ranking_ruta",
        "fraud_score",

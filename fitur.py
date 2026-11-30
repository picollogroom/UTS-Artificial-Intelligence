"""Feature engineering and dataset loading for UTS AI Case 10 (Titanic)."""
from pathlib import Path
import pandas as pd

FEATURE_COLUMNS = ["class", "sex", "age", "class_sex_age"]
DATA_PATH = Path(__file__).resolve().parent / "dataset" / "kasus10_titanic.csv"


def prepare_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create categorical input features and one interaction feature."""
    X = df[["class", "sex", "age"]].copy()
    for col in ["class", "sex", "age"]:
        X[col] = X[col].astype("string").str.strip()
    X["class_sex_age"] = X["class"] + " | " + X["sex"] + " | " + X["age"]
    return X[FEATURE_COLUMNS]


def load_titanic_data(path=DATA_PATH):
    """Prefer the instructor CSV; fallback to R Titanic frequency table if absent.

    The fallback needs internet the first time statsmodels fetches the data.
    It expands the Freq field into passenger-level rows (2,201 total).
    """
    path = Path(path)
    if path.exists():
        df = pd.read_csv(path)
        source = f"CSV file: {path.name}"
    else:
        try:
            from statsmodels.datasets import get_rdataset
            raw = get_rdataset("Titanic", "datasets", cache=True).data.copy()
        except Exception as exc:
            raise RuntimeError(
                "Dataset CSV belum ditemukan di dataset/kasus10_titanic.csv dan "
                "dataset alternatif statsmodels tidak dapat diunduh. Upload/letakkan "
                "CSV kasus10_titanic.csv dari repository dosen ke folder dataset/."
            ) from exc
        raw.columns = [str(c).strip().lower() for c in raw.columns]
        required = {"class", "sex", "age", "survived", "freq"}
        if not required.issubset(raw.columns):
            raise ValueError(f"Kolom sumber dataset tidak sesuai: {list(raw.columns)}")
        raw["freq"] = pd.to_numeric(raw["freq"], errors="coerce").fillna(0).astype(int)
        df = raw.loc[raw.index.repeat(raw["freq"])].drop(columns="freq").reset_index(drop=True)
        source = "R datasets::Titanic (frequency-expanded fallback)"
    df.columns = [str(c).strip().lower() for c in df.columns]
    required = ["class", "sex", "age", "survived"]
    if not set(required).issubset(df.columns):
        raise ValueError(f"Dataset perlu kolom {required}; kolom tersedia: {list(df.columns)}")
    df = df[required].copy()
    for col in required:
        df[col] = df[col].astype("string").str.strip()
    df["survived"] = df["survived"].str.title()
    df.attrs["dataset_source"] = source
    if not set(df["survived"].dropna().unique()).issubset({"Yes", "No"}):
        raise ValueError("Target survived harus berisi kategori Yes/No.")
    return df

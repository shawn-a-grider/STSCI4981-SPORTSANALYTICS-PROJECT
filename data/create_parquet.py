from .get_data import parquet_clean_data
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent

def load_season(
    year: int, 
    raw_dir: str | Path = PROJECT_ROOT / "data/archive", 
    clean_dir: str | Path = PROJECT_ROOT / "data/cleaned", 
    auto_reclean: bool = False
) -> pd.DataFrame:

    raw_folder = Path(raw_dir)
    clean_folder = Path(clean_dir)
    clean_folder.mkdir(parents=True, exist_ok=True)

    parquet_path = clean_folder / f"pbp_{year}_clean.parquet"

    if parquet_path.exists() and not auto_reclean:
        return pd.read_parquet(parquet_path)

    matches = list(raw_folder.glob(f"*{year}*.csv"))
    if not matches:
        raise FileNotFoundError(
            f"couldn't find data for year {year} in '{raw_folder}' "
            f"download and unzip the Kaggle archive and/or enter a valid year"
        )
    if len(matches) > 1:
        raise ValueError(f"multiple datasets for year {year}: {[m.name for m in matches]}")

    raw_csv_path = matches[0]
    parquet_clean_data(str(raw_csv_path), str(parquet_path))
    
    return pd.read_parquet(parquet_path)

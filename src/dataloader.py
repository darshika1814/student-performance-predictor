import pandas as pd
from pathlib import Path

def load_data():
    project_root = Path(__file__).resolve().parents[1]
    data_path = project_root/"data"/"student-por.csv"
    if not data_path.exists():
        raise FileNotFoundError(
            f"Dataset not found at: {data_path}"
        )
    df = pd.read_csv(data_path, sep=";")

    return df

if __name__ == "__main__":
    data = load_data()
    print("Data Loaded Successfully!")
    print(f"Shape: {data.shape}")
    print("\nFirst 5 rows:")
    print(data.head())
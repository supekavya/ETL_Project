import os
import pandas as pd
from extract_iris import extract_data

def transform_data(raw_path):
    # 1. Build base and staged directories
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    staged_dir = os.path.join(base_dir, 'data', 'staged')
    os.makedirs(staged_dir, exist_ok=True)

    # 2. Read raw data
    df = pd.read_csv(raw_path)

    # 3. Handling missing values
    numeric_cols = ["sepal_length", "sepal_width", "petal_length", "petal_width"]  

    # Fill numeric columns with median
    for col in numeric_cols:
        if col in df.columns:
            df[col] = df[col].fillna(df[col].median())

    # Fill species with mode
    if "species" in df.columns:
        df["species"] = df["species"].fillna(df["species"].mode()[0])

    # 4. Feature Engineering
    if {"sepal_length", "sepal_width"}.issubset(df.columns):
        df["sepal_ratio"] = df["sepal_length"] / df["sepal_width"]

    if {"petal_length", "petal_width"}.issubset(df.columns):
        df["petal_ratio"] = df["petal_length"] / df["petal_width"]

    if "petal_length" in df.columns:
        df["is_petal_long"] = (df["petal_length"] > df["petal_length"].median()).astype(int)

    # 5. Drop unnecessary columns (add any if needed)
    df.drop(columns=[], inplace=True, errors='ignore')

    # 6. Save transformed data
    staged_path = os.path.join(staged_dir, "iris_transformed.csv") 
    df.to_csv(staged_path, index=False)

    print(f"Data transformed and saved to: {staged_path}")
    return staged_path


if __name__ == "__main__":
    raw_path = extract_data()
    transform_data(raw_path)  

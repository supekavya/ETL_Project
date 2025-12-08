import os
import pandas as pd

def transform_data(raw_path):
    # 1. Build base and staged directories
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    staged_dir = os.path.join(base_dir, 'data', 'staged')
    os.makedirs(staged_dir, exist_ok=True)

    # 2. Read raw data
    df = pd.read_csv(raw_path)

    # 3. Handling missing values
    numeric_cols = ["age", "fare", "sibsp", "parch"]
    categorical_cols = ["embarked", "deck", "embark_town", "class", "who", "adult_male", "alive", "alone"]

    # Fill numeric columns with median
    for col in numeric_cols:
        if col in df.columns:
            df[col] = df[col].fillna(df[col].median())

    # Fill categorical columns with mode
    for col in categorical_cols:
        if col in df.columns:
            df[col] = df[col].fillna(df[col].mode()[0])

    # 4. Feature Engineering
    if {"sibsp", "parch"}.issubset(df.columns):
        df["family_size"] = df["sibsp"] + df["parch"] + 1

    if "age" in df.columns:
        df["is_adult"] = (df["age"] >= 18).astype(int)

    # 5. Drop unnecessary columns
    df.drop(columns=["alive", "who"], inplace=True, errors='ignore')

    # 6. Save transformed data
    staged_path = os.path.join(staged_dir, "titanic_transformed.csv")
    df.to_csv(staged_path, index=False)

    print(f"Data transformed and saved to: {staged_path}")
    return staged_path


if __name__ == "__main__":
    raw_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "data", "raw", "titanic_raw.csv"
    )
    transform_data(raw_path)

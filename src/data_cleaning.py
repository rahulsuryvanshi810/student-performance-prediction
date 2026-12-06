import numpy as np
import pandas as pd

from src.config import RAW_DATA, CLEAN_DATA

GENDER_MAP = {"male": "Male", "m": "Male", "female": "Female", "f": "Female"}


def load_raw(path=RAW_DATA):
    return pd.read_csv(path)


def clean_data(df, verbose=True):
    df = df.copy()
    n_start = len(df)

    # 1. duplicates
    df = df.drop_duplicates().reset_index(drop=True)

    # 2. gender has spellings like "male", "M", "Female " -> fix them
    df["gender"] = df["gender"].str.strip().str.lower().map(GENDER_MAP)

    # 3. impossible values -> NaN (will be imputed later in the pipeline)
    bad_study = df["study_hours"].notna() & ~df["study_hours"].between(0, 16)
    bad_att = df["attendance"].notna() & ~df["attendance"].between(0, 100)
    df.loc[bad_study, "study_hours"] = np.nan
    df.loc[bad_att, "attendance"] = np.nan

    # 4. id column is not useful for prediction
    df = df.drop(columns="student_id")

    if verbose:
        print(f"Removed duplicates : {n_start - len(df)}")
        print(f"Bad study_hours    : {bad_study.sum()}")
        print(f"Bad attendance     : {bad_att.sum()}")
        print(f"Final shape        : {df.shape}")
    return df


def main():
    df = clean_data(load_raw())
    CLEAN_DATA.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(CLEAN_DATA, index=False)
    print(f"Saved -> {CLEAN_DATA}")


if __name__ == "__main__":
    main()

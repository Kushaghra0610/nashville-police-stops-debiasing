"""
data_prep.py - the group's shared preprocessing for the Nashville traffic stops data.

Every model script imports this file, so all models use exactly the same data.

Predict: search_conducted (was the driver searched?)
Split:   random shuffled split, stratified on the target, seed 42
         80% train / 10% validation / 10% test
Race:    returned separately as a_train / a_val / a_test. It is NEVER a model input,
         only used for reweighing weights, group thresholds and fairness metrics.

Usage:
    from data_prep import prepare
    data = prepare("data/nashville.csv.zip")     # downloads the file if it is missing
    data["X_train"], data["y_train"], data["a_train"], ...
"""
import os
import urllib.request

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

URL = ("https://stacks.stanford.edu/file/druid:yg821jf8611/"
       "yg821jf8611_tn_nashville_2020_04_01.csv.zip")
DEFAULT_FILE = "data/nashville.csv.zip"
SEED = 42

COLUMNS = ["date", "time", "lat", "lng", "precinct", "violation", "subject_age",
           "subject_sex", "vehicle_registration_state", "type",
           "search_conducted", "subject_race"]
NUMERIC = ["lat", "lng", "hour", "subject_age"]


def download(path=DEFAULT_FILE):
    """Download the Stanford Open Policing Nashville file if it is not already there."""
    if os.path.exists(path):
        print("File already downloaded.")
    else:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        print("Downloading Nashville stops data...")
        urllib.request.urlretrieve(URL, path)
        print("Done.")
    print(f"Size: {os.path.getsize(path) / 1e6:.0f} megabytes")
    return path


def load_and_clean(path):
    """Load the needed columns, keep vehicle stops, and build the simple features."""
    df = pd.read_csv(path, usecols=COLUMNS, low_memory=False)
    df = df[df["type"] == "vehicular"]                                  # vehicle stops only
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["search_conducted", "lat", "lng", "date"])   # need target, location, date
    df = df.reset_index(drop=True)

    if pd.api.types.is_numeric_dtype(df["time"]):                       # seconds since midnight
        df["hour"] = df["time"] // 3600
    else:                                                               # "HH:MM" text
        df["hour"] = pd.to_numeric(df["time"].astype(str).str[:2], errors="coerce")

    df["male"] = (df["subject_sex"] == "male").astype(int)
    df["in_state"] = (df["vehicle_registration_state"] == "TN").astype(int)
    df["precinct"] = df["precinct"].fillna("missing").astype(str)
    df["violation"] = df["violation"].fillna("missing").astype(str)
    return df


def split(df, seed=SEED):
    """Random shuffled 80/10/10 split, stratified on the target."""
    train, temp = train_test_split(df, test_size=0.20, shuffle=True,
                                   stratify=df["search_conducted"], random_state=seed)
    val, test = train_test_split(temp, test_size=0.50, shuffle=True,
                                 stratify=temp["search_conducted"], random_state=seed)
    return train.copy(), val.copy(), test.copy()


def make_X(d):
    """Numeric features + one-hot precinct (p_*) and violation (v_*)."""
    X = d[NUMERIC + ["male", "in_state"]]
    X = X.join(pd.get_dummies(d["precinct"], prefix="p", dtype=int))
    X = X.join(pd.get_dummies(d["violation"], prefix="v", dtype=int))
    return X


def prepare(path=DEFAULT_FILE, verbose=True):
    """Run the whole pipeline. Returns a dict with X_*, y_*, a_* for train / val / test."""
    download(path)
    df = load_and_clean(path)
    train, val, test = split(df)

    # fill missing hour / age with the TRAINING median
    for col in ["hour", "subject_age"]:
        median = train[col].median()
        for d in (train, val, test):
            d[col] = d[col].fillna(median)

    X_train = make_X(train)
    X_val = make_X(val).reindex(columns=X_train.columns, fill_value=0)
    X_test = make_X(test).reindex(columns=X_train.columns, fill_value=0)

    scaler = StandardScaler()                                  # fit on train only
    X_train[NUMERIC] = scaler.fit_transform(X_train[NUMERIC])
    X_val[NUMERIC] = scaler.transform(X_val[NUMERIC])
    X_test[NUMERIC] = scaler.transform(X_test[NUMERIC])

    data = {
        "X_train": X_train, "X_val": X_val, "X_test": X_test,
        "y_train": train["search_conducted"].astype(int),
        "y_val": val["search_conducted"].astype(int),
        "y_test": test["search_conducted"].astype(int),
        "a_train": train["subject_race"],                      # NEVER give race to the model
        "a_val": val["subject_race"],
        "a_test": test["subject_race"],
        "scaler": scaler,
        "numeric": NUMERIC,
    }

    if verbose:
        total = len(X_train) + len(X_val) + len(X_test)
        for name in ["train", "val", "test"]:
            X, y = data[f"X_{name}"], data[f"y_{name}"]
            print(f"{name:5} {X.shape}  {len(X) / total:.1%} of stops  search rate {y.mean():.4f}")
        print("Search rate by race (train):")
        print(pd.crosstab(data["a_train"], data["y_train"], normalize="index").round(4))
    return data


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Download and preprocess the Nashville data.")
    ap.add_argument("--data", default=DEFAULT_FILE, help="path of the .csv.zip file")
    prepare(ap.parse_args().data)

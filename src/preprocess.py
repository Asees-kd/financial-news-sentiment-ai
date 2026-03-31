import pandas as pd

def load_data(path):

    df = pd.read_csv(path)

    # select useful columns
    df = df[["Headline", "Final Status"]]

    # rename for model
    df = df.rename(columns={
        "Headline": "text",
        "Final Status": "label"
    })

    # remove empty rows
    df = df.dropna()

    # normalize labels
    df["label"] = df["label"].str.lower()

    return df
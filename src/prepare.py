# downloads the dataset and makes train/val/test splits
# split is done by video, so comments from the same video never end up in both train and test
import re
from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

URL = "https://huggingface.co/datasets/shae2977/hinglish-youtube-sentiments-dataset/resolve/main/yt_hinglish_comments_dataset.csv"
DATA = Path(__file__).resolve().parents[1] / "data"
SEED = 42


def clean(t):
    t = re.sub(r"https?://\S+", " ", t)
    t = re.sub(r"@\w+", " ", t)
    t = re.sub(r"(.)\1{3,}", r"\1\1\1", t)  # sooooo -> sooo, ?????? -> ???
    return re.sub(r"\s+", " ", t).strip()


def main():
    DATA.mkdir(exist_ok=True)
    raw = DATA / "comments.csv"
    if not raw.exists():
        pd.read_csv(URL).to_csv(raw, index=False)

    df = pd.read_csv(raw)
    df["text"] = df["comment"].astype(str).map(clean)
    df = df[df["text"].str.len() > 0]
    before = len(df)
    df = df.drop_duplicates("text")
    print("dropped", before - len(df), "duplicate comments")

    # 5 folds -> 1 for test; then 1 of 6 folds of the rest for val
    sgk = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    tr, te = next(sgk.split(df, df["sentiment"], groups=df["video_id"]))
    train, test = df.iloc[tr], df.iloc[te]
    sgk = StratifiedGroupKFold(n_splits=6, shuffle=True, random_state=SEED)
    tr, va = next(sgk.split(train, train["sentiment"], groups=train["video_id"]))
    train, val = train.iloc[tr], train.iloc[va]

    for name, part in [("train", train), ("val", val), ("test", test)]:
        part[["video_id", "text", "sentiment"]].to_csv(DATA / f"{name}.csv", index=False)
        print(name, len(part), "rows,", part["video_id"].nunique(), "videos,",
              part["sentiment"].value_counts(normalize=True).round(2).to_dict())


if __name__ == "__main__":
    main()

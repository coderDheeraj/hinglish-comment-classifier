# fine-tunes a transformer (default: google/muril-base-cased) on the same splits as the baseline
# on colab T4 this takes ~5 min. on cpu it works but is slow
#   python src/finetune.py --model google/muril-base-cased --epochs 4
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import classification_report, f1_score
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
LABELS = ["Negative", "Neutral", "Positive"]
L2I = {l: i for i, l in enumerate(LABELS)}


def loader(df, tok, max_len, bs, shuffle):
    enc = tok(df.text.tolist(), truncation=True, max_length=max_len, padding="max_length", return_tensors="pt")
    y = torch.tensor(df.sentiment.map(L2I).values)
    ds = torch.utils.data.TensorDataset(enc["input_ids"], enc["attention_mask"], y)
    return DataLoader(ds, batch_size=bs, shuffle=shuffle)


@torch.no_grad()
def predict(model, dl, device):
    model.eval()
    out = []
    for ids, mask, _ in dl:
        logits = model(input_ids=ids.to(device), attention_mask=mask.to(device)).logits
        out.append(logits.argmax(-1).cpu().numpy())
    return np.concatenate(out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="google/muril-base-cased")
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--lr", type=float, default=3e-5)
    p.add_argument("--bs", type=int, default=16)
    p.add_argument("--max_len", type=int, default=96)
    p.add_argument("--train_embeddings", action="store_true")
    a = p.parse_args()

    torch.manual_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    train = pd.read_csv(DATA / "train.csv")
    val = pd.read_csv(DATA / "val.csv")
    test = pd.read_csv(DATA / "test.csv")

    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForSequenceClassification.from_pretrained(
        a.model, num_labels=3, id2label=dict(enumerate(LABELS)), label2id=L2I).to(device)

    # muril's embedding matrix (197k vocab) is most of the model. freezing it saves a lot of memory
    if not a.train_embeddings:
        for prm in model.base_model.embeddings.parameters():
            prm.requires_grad = False

    tr = loader(train, tok, a.max_len, a.bs, True)
    va = loader(val, tok, a.max_len, 64, False)
    te = loader(test, tok, a.max_len, 64, False)

    # class weights because neutral is the smallest class
    counts = train.sentiment.map(L2I).value_counts().sort_index().values
    w = torch.tensor(len(train) / (3 * counts), dtype=torch.float).to(device)
    loss_fn = torch.nn.CrossEntropyLoss(weight=w)

    opt = torch.optim.AdamW([x for x in model.parameters() if x.requires_grad], lr=a.lr, weight_decay=0.01)
    steps = len(tr) * a.epochs
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)

    name = a.model.split("/")[-1]
    save = ROOT / "models" / name
    best = -1
    for ep in range(a.epochs):
        model.train()
        total = 0
        for ids, mask, y in tr:
            logits = model(input_ids=ids.to(device), attention_mask=mask.to(device)).logits
            loss = loss_fn(logits, y.to(device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad()
            total += loss.item()
        f1 = f1_score(val.sentiment.map(L2I), predict(model, va, device), average="macro")
        print(f"epoch {ep + 1}: loss {total / len(tr):.3f}, val macro F1 {f1:.3f}")
        if f1 > best:
            best = f1
            model.save_pretrained(save)
            tok.save_pretrained(save)

    model = AutoModelForSequenceClassification.from_pretrained(save).to(device)
    pred = predict(model, te, device)
    y = test.sentiment.map(L2I).values
    f1 = f1_score(y, pred, average="macro")
    print(f"\ntest macro F1 = {f1:.3f}\n")
    print(classification_report(y, pred, target_names=LABELS, digits=3))
    res = {"model": a.model, "epochs": a.epochs, "lr": a.lr, "best_val_macro_f1": round(best, 4),
           "test_macro_f1": round(f1, 4), "test_accuracy": round(float((pred == y).mean()), 4)}
    (ROOT / "models" / f"{name}_results.json").write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()

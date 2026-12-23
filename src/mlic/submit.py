"""Write a Kaggle submission by averaging finished SigLIP2 label-query runs.

    python -m mlic.extract siglip2-so400m --split test
    python -m mlic.submit submission.csv <run>/seed0 [<run>/seed1 ...] --threshold 0.4

Pass the threshold stored in the ensemble's result.json.
"""

import argparse
import json

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from mlic import finetune, train_head
from mlic.backbones import Backbone
from mlic.data import CLASS_IDS, DATA_ROOT, decode_labels, read_csv
from mlic.extract import device
from mlic.heads import LabelQueryHead
from mlic.metrics import predict


def run_proba(run: str, df: pd.DataFrame, dev: str) -> np.ndarray:
    folder = train_head.RUNS / run
    config = json.loads((folder / "result.json").read_text())["args"]
    tuned = "init" in config
    if tuned:
        parent = train_head.RUNS / config["init"] / f"seed{config['seed']}" / "result.json"
        modality = json.loads(parent.read_text())["args"]["modality"]
    else:
        modality = config["modality"]
    features = train_head.load_features(config["backbone"], "test", "query", modality)
    head = LabelQueryHead(
        {k: v.shape[-1] for k, v in features.items()}, len(CLASS_IDS), modality
    )
    index = np.arange(len(df))
    if not tuned:
        head.load_state_dict(torch.load(folder / "head.pt"))
        return train_head.predict_proba(head.to(dev), features, index, dev)
    model = finetune.Model(Backbone(config["backbone"]), head).to(dev)
    saved = torch.load(folder / "model.pt")
    unexpected = model.load_state_dict(saved, strict=False).unexpected_keys
    assert not unexpected and all(f"head.{k}" in saved for k in head.state_dict())
    data = finetune.Indexed(df.ImageID, model.backbone.transform, index)
    text = {k: v for k, v in features.items() if k.startswith("text")}
    return finetune.predict_proba(model, DataLoader(data, 32, num_workers=4), text, dev)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("output")
    parser.add_argument("runs", nargs="+")
    parser.add_argument("--threshold", type=float, required=True)
    args = parser.parse_args()
    df = read_csv(DATA_ROOT / "test.csv")
    prob = np.mean([run_proba(run, df, device()) for run in args.runs], axis=0)
    df["Labels"] = decode_labels(predict(prob, args.threshold))
    df[["ImageID", "Labels"]].to_csv(args.output, index=False)
    print(f"wrote {len(df)} rows to {args.output}")


if __name__ == "__main__":
    main()

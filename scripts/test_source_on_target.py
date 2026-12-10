"""Evaluate the source-trained classifier on other hospitals (target domains).

Usage (from the repo root):
    python scripts/test_source_on_target.py                      # all hospitals except the source
    python scripts/test_source_on_target.py --hospitals 2        # just the WILDS test hospital
    python scripts/test_source_on_target.py --weights path/to/model_weights.pth
    python scripts/test_source_on_target.py --output-dir results/my_run

Results are written to <output-dir>/source_on_target_<timestamp>.{json,csv}
(default output dir: results/ at the repo root).
"""
import argparse
import csv
import json
from datetime import datetime
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from gda.data import hospital_subset
from gda.models import gda_classifier

REPO_ROOT = Path(__file__).resolve().parents[1]
SOURCE_HOSPITAL = 0
ALL_HOSPITALS = [0, 1, 2, 3, 4]
Device = "cuda" if torch.cuda.is_available() else "cpu"


def load_model(weights_path):
    weights_path = Path(weights_path)
    if not weights_path.is_file():
        raise FileNotFoundError(
            f"No weights found at {weights_path}.\n"
            "Re-run scripts/train_source.py (it saves model_weights.pth in the folder you run it from), "
            "or pass --weights <path>."
        )
    model = gda_classifier().to(Device)
    # The classifier head uses LazyLinear, so run one dummy forward pass to
    # materialise its parameters before loading the state dict.
    with torch.no_grad():
        model(torch.zeros(1, 3, 96, 96, device=Device))
    model.load_state_dict(torch.load(weights_path, map_location=Device, weights_only=True))
    model.eval()
    return model


@torch.no_grad()
def evaluate(model, hospital_id, batch_size, num_workers):
    ds = hospital_subset(hospital_id)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False,
                        num_workers=num_workers, pin_memory=True)
    tp = tn = fp = fn = 0
    bce_sum = 0.0
    for i, (x, y, _) in enumerate(loader):
        x = x.to(Device)
        y = y.to(Device).float().unsqueeze(1)
        p = model(x)
        bce_sum += torch.nn.functional.binary_cross_entropy(p, y, reduction="sum").item()
        pred = (p > 0.5).float()
        tp += ((pred == 1) & (y == 1)).sum().item()
        tn += ((pred == 0) & (y == 0)).sum().item()
        fp += ((pred == 1) & (y == 0)).sum().item()
        fn += ((pred == 0) & (y == 1)).sum().item()
        if i % 50 == 0:
            print(f"  hospital {hospital_id}: batch {i}/{len(loader)}", flush=True)

    n = tp + tn + fp + fn
    return {
        "n": n,
        "acc": (tp + tn) / n,
        "loss": bce_sum / n,
        "sensitivity": tp / max(tp + fn, 1),   # tumor recall
        "specificity": tn / max(tn + fp, 1),   # normal recall
        "pos_rate": (tp + fn) / n,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", default=str(REPO_ROOT / "model_weights_reg.pth"))
    parser.add_argument("--hospitals", type=int, nargs="+",
                        default=[h for h in ALL_HOSPITALS if h != SOURCE_HOSPITAL])
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--output-dir", default=str(REPO_ROOT / "results"))
    args = parser.parse_args()

    model = load_model(args.weights)
    print(f"Loaded {args.weights} on {Device}")

    results = {}
    for h in args.hospitals:
        tag = " (source - includes training data)" if h == SOURCE_HOSPITAL else ""
        print(f"Evaluating hospital {h}{tag} ...")
        results[h] = evaluate(model, h, args.batch_size, args.num_workers)

    print(f"\nSource hospital: {SOURCE_HOSPITAL}")
    print(f"{'hosp':>4} {'n':>8} {'acc':>7} {'loss':>7} {'sens':>7} {'spec':>7} {'%tumor':>7}")
    for h, r in results.items():
        print(f"{h:>4} {r['n']:>8} {r['acc']*100:>6.2f}% {r['loss']:>7.4f} "
              f"{r['sensitivity']*100:>6.2f}% {r['specificity']*100:>6.2f}% {r['pos_rate']*100:>6.2f}%")

    save_results(results, args)


def save_results(results, args):
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    stem = out_dir / f"source_on_target_{stamp}"

    with open(stem.with_suffix(".json"), "w") as f:
        json.dump({
            "timestamp": stamp,
            "weights": str(Path(args.weights).resolve()),
            "source_hospital": SOURCE_HOSPITAL,
            "device": Device,
            "results": {str(h): r for h, r in results.items()},
        }, f, indent=2)

    fields = ["hospital", "n", "acc", "loss", "sensitivity", "specificity", "pos_rate"]
    with open(stem.with_suffix(".csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for h, r in results.items():
            writer.writerow({"hospital": h, **r})

    print(f"\nSaved results to {stem}.json and {stem}.csv")


if __name__ == "__main__":
    main()

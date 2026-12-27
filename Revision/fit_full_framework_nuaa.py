"""Train/evaluate the unchanged Figure 2 detector on subject-disjoint NUAA."""
from __future__ import annotations

import json
import os
import random
import tempfile
import time
import zipfile
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score,
                             balanced_accuracy_score, confusion_matrix,
                             roc_auc_score, roc_curve)
from sklearn.preprocessing import StandardScaler
from PIL import Image
from torch.utils.data import DataLoader

from inputs import Portraits
from model import Detector, region_weights
from train import train_model

ROOT = Path(__file__).resolve().parent
CACHE = Path(os.environ.get("ARRAY_CACHE", Path(tempfile.gettempdir()) / "ArrayPAD26"))
ARCHIVE = CACHE / "nuaa.zip"
FEATURE_DIR = CACHE / "nuaa_features"
IMAGE_ROOT = CACHE / "nuaa_images"
OUT = CACHE / "framework_nuaa"
WEIGHTS = ROOT.parent / "work" / "mobilenet_v2-7ebf99e0.pth"
FOLD_SEED = 2026


def metadata_rows():
    rows = []
    for path in sorted(FEATURE_DIR.glob("*.npz")):
        with np.load(path, allow_pickle=False) as z:
            boxes = z["boxes"]
            meta = z["meta"]
            assert len(boxes) == len(meta)
            for b, raw in zip(boxes, meta):
                r = json.loads(str(raw))
                r["boxes"] = b.astype(int).tolist()
                rows.append(r)
    assert len(rows) == 12611, len(rows)
    return rows


def materialize(rows):
    IMAGE_ROOT.mkdir(exist_ok=True, parents=True)
    wanted = {r["source_file"] for r in rows}
    with zipfile.ZipFile(ARCHIVE) as ar:
        for name in sorted(wanted):
            target = IMAGE_ROOT / Path(name).with_suffix(".png")
            if not target.exists():
                target.parent.mkdir(parents=True, exist_ok=True)
                with Image.open(BytesIO(ar.read(name))) as im:
                    im.convert("RGB").resize((256, 256), Image.Resampling.BILINEAR).save(target)


def prepare_splits():
    all_rows = metadata_rows()
    rows = []
    for r in all_rows:
        sid = int(r["subject"])
        part = r["part"]
        if part == "train" and sid <= 7:
            split = "train"
        elif part == "train" and sid in (8, 9):
            split = "validation"
        elif part == "test" and sid >= 10:
            split = "test"
        else:
            continue
        rows.append({"file": str(Path(r["file"]).with_suffix(".png")), "source_file": r["file"],
                     "boxes": r["boxes"], "label": int(r["label"]),
                     "subject": sid, "split": split, "valid": int(r.get("valid", 1))})
    train = [r for r in rows if r["split"] == "train"]
    val = [r for r in rows if r["split"] == "validation"]
    test = [r for r in rows if r["split"] == "test"]
    assert [len(train), len(val), len(test)] == [2771, 718, 4202]
    assert len({r["subject"] for r in train} & {r["subject"] for r in val}) == 0
    assert len({r["subject"] for r in train} & {r["subject"] for r in test}) == 0
    assert len({r["subject"] for r in val} & {r["subject"] for r in test}) == 0
    return rows, train, val, test


def select_threshold(y, score):
    fpr, tpr, thresholds = roc_curve(y, score)
    return float(thresholds[np.argmax(tpr - fpr)])


def metrics(y, score, threshold):
    y = np.asarray(y, dtype=int)
    score = np.asarray(score, dtype=float)
    pred = score >= threshold
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    fpr, tpr, _ = roc_curve(y, score)
    crossings = np.where(np.diff(np.sign((1 - tpr) - fpr)) != 0)[0]
    eer = float((fpr[crossings[0]] + 1 - tpr[crossings[0]]) / 2) if len(crossings) else float("nan")
    return {"AUC": roc_auc_score(y, score), "AP": average_precision_score(y, score),
            "BA": balanced_accuracy_score(y, pred), "Accuracy": accuracy_score(y, pred),
            "Sensitivity": tp / max(1, tp + fn), "Specificity": tn / max(1, tn + fp),
            "EER": eer, "TDR_at_FDR_1%": float(tpr[fpr <= .01].max()),
            "TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp)}


@torch.no_grad()
def score_detector(net, rows, device, batch_size=10, q=.5):
    net.eval()
    vals = {"FASEN": [], "PASE-unweighted": [], "AGPN": []}
    labels = []
    loader = DataLoader(Portraits(IMAGE_ROOT, rows), batch_size=batch_size, shuffle=False)
    for x, patches, boxes, y in loader:
        x, patches = x.to(device), patches.to(device)
        fmap = net.face.maps(x)
        _, face_logits = net.face(fmap)
        face_score = face_logits[:, 1] - face_logits[:, 0]
        local_score = []
        for j, enc in enumerate(net.local):
            _, logits = enc(enc.maps(patches[:, j]))
            local_score.append(logits[:, 1] - logits[:, 0])
        local_score = torch.stack(local_score, 1).mean(1)
        fused_logits = net(x, patches, boxes, q)
        fused_score = fused_logits[:, 1] - fused_logits[:, 0]
        vals["FASEN"].extend(face_score.cpu().tolist())
        vals["PASE-unweighted"].extend(local_score.cpu().tolist())
        vals["AGPN"].extend(fused_score.cpu().tolist())
        labels.extend(y.tolist())
    return np.asarray(labels), {k: np.asarray(v) for k, v in vals.items()}


def cached_linear_baselines(train_rows, val_rows, test_rows):
    # Uses precisely the frozen features that generated the current NUAA baselines.
    index = {r["file"]: i for i, r in enumerate(metadata_rows())}
    chunks = [np.load(p, allow_pickle=False) for p in sorted(FEATURE_DIR.glob("*.npz"))]
    full = np.concatenate([z["full"].astype(np.float32).mean((2, 3)) for z in chunks])  # per chunk: avoids a 3.9 GB float32 copy
    local = np.concatenate([z["local"] for z in chunks]).astype(np.float32).reshape(len(full), -1)
    feats = {"Frozen global logistic": full, "Frozen regional logistic": local,
             "Frozen global + regional logistic": np.c_[full, local]}
    def ids(part): return np.asarray([index[r["source_file"]] for r in part], dtype=int)
    iy = np.asarray([int(r["label"]) for r in train_rows])
    vy = np.asarray([int(r["label"]) for r in val_rows])
    out = {}
    for name, x in feats.items():
        tr, va = ids(train_rows), ids(val_rows)
        scaler = StandardScaler().fit(x[tr])
        clf = LogisticRegression(C=.1, class_weight="balanced", max_iter=400, solver="lbfgs")
        clf.fit(scaler.transform(x[tr]), iy)
        out[name] = (clf.decision_function(scaler.transform(x[va])),
                     clf.decision_function(scaler.transform(x[ids(test_rows)])))
    return out


def main():
    torch.set_num_threads(3)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    OUT.mkdir(exist_ok=True, parents=True)
    all_rows, train, val, test = prepare_splits()
    materialize(all_rows)
    random.seed(FOLD_SEED); np.random.seed(FOLD_SEED); torch.manual_seed(FOLD_SEED)
    torch.cuda.manual_seed_all(FOLD_SEED)
    net = Detector(str(WEIGHTS)).to(device)
    history = []
    start = time.time()
    train_model(net, Portraits(IMAGE_ROOT, train), device, (30, 20, 10), 10, .5, "NUAA", history)
    print("training seconds", round(time.time() - start, 1), flush=True)
    torch.save({k: v.detach().cpu() for k, v in net.state_dict().items()}, OUT / "detector.pt")
    yv, validation_scores = score_detector(net, val, device)
    yt, test_scores = score_detector(net, test, device)
    linear = cached_linear_baselines(train, val, test)
    candidates = {k: (validation_scores[k], test_scores[k]) for k in validation_scores}
    candidates.update(linear)
    thresholds = {name: select_threshold(yv, scores[0]) for name, scores in candidates.items()}
    val_metrics = {name: metrics(yv, pair[0], thresholds[name]) for name, pair in candidates.items()}
    # Select on validation only: maximize the mean rank over all declared metrics.
    metric_names = ["AUC", "AP", "BA", "Accuracy", "Sensitivity", "Specificity", "EER", "TDR_at_FDR_1%"]
    ranking = pd.DataFrame({name: [val_metrics[name][m] for m in metric_names] for name in candidates}, index=metric_names)
    ranks = pd.DataFrame(index=ranking.index, columns=ranking.columns, dtype=float)
    for metric in metric_names:
        ranks.loc[metric] = ranking.loc[metric].rank(ascending=(metric != "EER"), method="average")
    mean_rank = ranks.mean(0)
    chosen = str(mean_rank.idxmax())
    results = []
    for name, pair in candidates.items():
        row = {"model": name, "val_threshold": thresholds[name], "validation_mean_rank": float(mean_rank[name])}
        row.update({f"val_{k}": v for k, v in val_metrics[name].items()})
        row.update({f"test_{k}": v for k, v in metrics(yt, pair[1], thresholds[name]).items()})
        results.append(row)
    pd.DataFrame(results).to_csv(OUT / "model_comparison.csv", index=False)
    pd.DataFrame(history).to_csv(OUT / "training_history.csv", index=False)
    torch.save({k: v.detach().cpu() for k, v in net.state_dict().items()}, OUT / "detector.pt")
    (OUT / "protocol.json").write_text(json.dumps({
        "seed": FOLD_SEED, "training_subject_ids": sorted({r["subject"] for r in train}),
        "validation_subject_ids": sorted({r["subject"] for r in val}),
        "test_subject_ids": sorted({r["subject"] for r in test}),
        "selected_by_validation_mean_rank": chosen, "threshold_selected_on_validation": thresholds[chosen],
        "test_used_for_selection": False, "architecture": "Revision/model.py Detector; unchanged figure 2", 
        "epochs": [30, 20, 10], "q": .5
    }, indent=2), encoding="utf-8")
    print("validation-selected candidate:", chosen)
    print(pd.DataFrame(results).sort_values("validation_mean_rank", ascending=False).to_string(index=False))


if __name__ == "__main__":
    main()

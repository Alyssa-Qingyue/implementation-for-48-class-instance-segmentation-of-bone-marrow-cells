import os
import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

BASE_DIR = "/root/code/qingyue_chen/detectron2/output_vitdet"
FOLDS = ["fold1", "fold2", "fold3", "fold4", "fold5"]   
OUT_DIR = "/root/code/qingyue_chen/detectron2/output_vitdet_vis"
os.makedirs(OUT_DIR, exist_ok=True)


def read_metrics_json(path):
    ap_data = {}
    with open(path, "r") as f:
        for line in f:
            item = json.loads(line)
            for key in [
                "bbox/AP", "bbox/AP50", "bbox/AP75",
                "segm/AP", "segm/AP50", "segm/AP75"
            ]:
                if key in item:
                    ap_data[key] = item[key]
    return ap_data


# read TensorBoard total_loss
def read_tensorboard_loss(tb_dir):
    ea = EventAccumulator(tb_dir)
    ea.Reload()
    tag = "total_loss"

    if tag not in ea.scalars.Keys():
        print(f"[Warning] {tag} not found in {tb_dir}")
        return None

    events = ea.scalars.Items(tag)
    if len(events) == 0:
        print(f"[Warning] {tag} exists but empty in {tb_dir}")
        return None

    steps = [e.step for e in events]
    values = [e.value for e in events]
    return steps, values


# 1. read 5 folds metrics.json
all_metrics = []

for fold in FOLDS:
    fold_dir = os.path.join(BASE_DIR, fold)
    metrics_path = os.path.join(fold_dir, "metrics.json")

    if not os.path.exists(metrics_path):
        print(f"[Warning] metrics.json not found for {fold}")
        continue

    ap_data = read_metrics_json(metrics_path)
    ap_data["fold"] = fold
    all_metrics.append(ap_data)


df = pd.DataFrame(all_metrics)
df = df.set_index("fold")
df.to_csv(os.path.join(OUT_DIR, "metrics_raw.csv"))


summary = pd.DataFrame({
    "mean": df.mean(),
    "std": df.std()
})
summary.to_csv(os.path.join(OUT_DIR, "metrics_summary.csv"))


# 2. PNG table output
def df_to_png(dataframe, filename, title):
    fig, ax = plt.subplots(figsize=(8, len(dataframe) * 0.6 + 1))
    ax.axis("off")
    ax.table(
        cellText=dataframe.round(4).values,
        colLabels=dataframe.columns,
        rowLabels=dataframe.index,
        loc="center"
    )
    plt.title(title)
    plt.savefig(filename, dpi=300, bbox_inches="tight")
    plt.close()


df_to_png(df, os.path.join(OUT_DIR, "metrics_raw.png"), "5-Fold Raw Metrics")
df_to_png(summary, os.path.join(OUT_DIR, "metrics_summary.png"), "5-Fold Summary")


# 3. 5 folds loss curve plot
for fold in FOLDS:
    fold_dir = os.path.join(BASE_DIR, fold)

    if not os.path.isdir(fold_dir):
        continue

    result = read_tensorboard_loss(fold_dir)
    if result is None:
        continue

    steps, loss = result

    plt.figure(figsize=(6, 4))
    plt.plot(steps, loss)
    plt.title(f"{fold} - Loss Curve")
    plt.xlabel("Iteration")
    plt.ylabel("Total Loss")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, f"loss_{fold}.png"), dpi=300)
    plt.close()


print("5 folds visualization complete!")

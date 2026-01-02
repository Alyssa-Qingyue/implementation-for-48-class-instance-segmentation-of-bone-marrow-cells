import os
import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

BASE_DIR = "/root/code/qingyue_chen/detectron2/output_cascade"
FOLDS = ["fold1", "fold2", "fold3", "fold4", "fold5"]
OUT_DIR = "/root/code/qingyue_chen/detectron2/output_cascade_vis"
#os.makedirs(OUT_DIR, exist_ok=True)

# read detectron2 metrics.json
def read_metrics_json(path):
    ap_data = {}
    with open(path, "r") as f:
        for line in f:
            item = json.loads(line)
            
            # read bbox and segm AP
            for key in ["bbox/AP", "bbox/AP50", "bbox/AP75",
                        "segm/AP", "segm/AP50", "segm/AP75"]:
                if key in item:
                    ap_data[key] = item[key]
    return ap_data


# read TensorBoard loss
def read_tensorboard_loss(tb_file):
    ea = EventAccumulator(tb_file)
    ea.Reload()
    
    # Detectron2 loss name
    tag = "total_loss"

    if tag not in ea.scalars.Keys():
        print(f"[Warning] {tag} not found in {tb_file}")
        return []
    
    events = ea.scalars.Items(tag)
    steps = [e.step for e in events]
    values = [e.value for e in events]
    return steps, values

# 1.read all folds metrics
all_metrics = []

for fold in FOLDS:
    fold_dir = os.path.join(BASE_DIR, fold)

    metrics_path = os.path.join(fold_dir, "metrics.json")
    ap_data = read_metrics_json(metrics_path)
    ap_data["fold"] = fold
    all_metrics.append(ap_data)


# 2. save to CSV
df = pd.DataFrame(all_metrics)
df = df.set_index("fold")
df.to_csv(os.path.join(OUT_DIR, "metrics_raw.csv"))

summary = pd.DataFrame({
    "mean": df.mean(),
    "std": df.std()
})
summary.to_csv(os.path.join(OUT_DIR, "metrics_summary.csv"))


# 3. table PNG output
def df_to_png(dataframe, filename, title):
    fig, ax = plt.subplots(figsize=(8, len(dataframe)*0.6 + 1))
    ax.axis("off")
    table = ax.table(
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

# 4. read loss + plot
for fold in FOLDS:
    fold_dir = os.path.join(BASE_DIR, fold)
    
    tb_files = [f for f in os.listdir(fold_dir) if f.startswith("events.out")]
    if len(tb_files) == 0:
        print(f"[Error] No TensorBoard file found in {fold}")
        continue
    
    tb_path = os.path.join(fold_dir, tb_files[0])
    
    steps, loss = read_tensorboard_loss(tb_path)
    if len(loss) == 0:
        continue
    
    plt.figure(figsize=(6,4))
    plt.plot(steps, loss)
    plt.title(f"{fold} - Loss Curve")
    plt.xlabel("Iteration")
    plt.ylabel("Total Loss")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, f"loss_{fold}.png"), dpi=300)
    plt.close()

print("五折结果全部生成完成")
# boxx单独生成：
# python train_net.py \
#   --num-gpus 2 \
#   --eval-only \
#   --config-file /root/code/qingyue_chen/Mask2Former/out/output_mask2former_new/fold2/config.yaml \
#   MODEL.WEIGHTS /root/code/qingyue_chen/Mask2Former/out/output_mask2former_new/fold2/model_final.pth \
#   OUTPUT_DIR /root/code/qingyue_chen/Mask2Former/out/output_mask2former_new/fold2

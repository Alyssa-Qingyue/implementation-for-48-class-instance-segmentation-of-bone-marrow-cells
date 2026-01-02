import os
import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

BASE_DIR = "/root/code/qingyue_chen/Mask2Former/out/output_mask2former_new"
FOLDS = ["fold1"]   # <<< 修改为只处理 fold1
OUT_DIR = "/root/code/qingyue_chen/Mask2Former/vis"
os.makedirs(OUT_DIR, exist_ok=True)

# 工具函数：读取 detectron2 metrics.json
def read_metrics_json(path):
    records = []
    with open(path, "r") as f:
        for line in f:
            item = json.loads(line)
            if "iteration" in item:
                records.append(item)

    if len(records) == 0:
        return {}

    # 取 iteration 最大的一条
    last = max(records, key=lambda x: x["iteration"])

    ap_data = {}
    for key in [
        "bbox/AP", "bbox/AP50", "bbox/AP75",
        "segm/AP", "segm/AP50", "segm/AP75"
    ]:
        if key in last:
            ap_data[key] = last[key]
        else:
            ap_data[key] = np.nan

    return ap_data


# 工具函数：读取 TensorBoard loss
def read_tensorboard_loss(tb_file):
    ea = EventAccumulator(tb_file)
    ea.Reload()
    tag = "total_loss"

    if tag not in ea.scalars.Keys():
        print(f"[Warning] {tag} not found in {tb_file}")
        return []
    events = ea.scalars.Items(tag)
    steps = [e.step for e in events]
    values = [e.value for e in events]
    return steps, values


# 1. 读取 fold1 的指标
all_metrics = []

for fold in FOLDS:
    fold_dir = os.path.join(BASE_DIR, fold)
    metrics_path = os.path.join(fold_dir, "metrics.json")

    ap_data = read_metrics_json(metrics_path)
    ap_data["fold"] = fold
    all_metrics.append(ap_data)

# 2. 保存 AP 表格
df = pd.DataFrame(all_metrics)
df = df.set_index("fold")
df.to_csv(os.path.join(OUT_DIR, "metrics_raw.csv"))


# 仅 fold1，无需 summary 统计，也可以保留
summary = pd.DataFrame({
    "mean": df.mean(),
    "std": df.std()
})
summary.to_csv(os.path.join(OUT_DIR, "metrics_summary.csv"))

# 3. PNG 表格输出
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

df_to_png(df, os.path.join(OUT_DIR, "metrics_raw.png"), "Fold1 Raw Metrics")
df_to_png(summary, os.path.join(OUT_DIR, "metrics_summary.png"), "Fold1 Summary")


# 4. 读取 loss + 绘图（仅 fold1）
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

print("Fold1 可视化结果生成完成")

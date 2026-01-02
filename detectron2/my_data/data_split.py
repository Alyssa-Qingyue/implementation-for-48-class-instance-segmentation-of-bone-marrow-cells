import json
import os
import pandas as pd
from tqdm import tqdm

excel_path = "/root/data/骨髓细胞数据集/数据划分code/新版本按病人划分5fold_整图.xlsx"
kp_train_path = "/root/code/qingyue_chen/detectron2/my_data/five_folds/annotations/instances_train2017.json"
kp_val_path   = "/root/code/qingyue_chen/detectron2/my_data/five_folds/annotations/instances_val2017.json"

output_root = "/root/code/qingyue_chen/detectron2/my_data/five_folds"
os.makedirs(output_root, exist_ok=True)

# read keypoint json
def load_kp(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

kp_train = load_kp(kp_train_path)
kp_val   = load_kp(kp_val_path)

# merge images and annotations
all_images_list = kp_train["images"] + kp_val["images"]
all_annotations = kp_train["annotations"] + kp_val["annotations"]

# build file_name → image mapping
file_to_image = {img["file_name"]: img for img in all_images_list}

# build image_id → annotations mapping
ann_by_img = {}
for ann in all_annotations:
    ann_by_img.setdefault(ann["image_id"], []).append(ann)

# read Excel
xls = pd.ExcelFile(excel_path)
sheet_names = xls.sheet_names

for sheet in sheet_names:
    if not sheet.startswith("fold"):
        continue

    df = pd.read_excel(xls, sheet_name=sheet)

    # add basename column
    df["basename"] = df["图片地址"].apply(lambda x: str(x).split("/")[-1])

    # fold1train → fold=1, type=train
    import re
    m = re.match(r"fold(\d+)(train|test)", sheet)
    if m is None:
        continue

    fold = int(m.group(1))
    split_type = m.group(2)

    fold_dir = os.path.join(output_root, f"fold{fold}")
    os.makedirs(fold_dir, exist_ok=True)

    json_path = os.path.join(fold_dir, f"{split_type}.json")

    selected_files = set(df["basename"].tolist())

    imgs = []
    anns = []

    # traverse Excel 
    for fname in selected_files:
        if fname in file_to_image:
            img = file_to_image[fname]
            imgs.append(img)
            anns.extend(ann_by_img.get(img["id"], []))

    json_dict = {
        "images": imgs,
        "annotations": anns,
        "categories": kp_train["categories"]
    }

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(json_dict, f, ensure_ascii=False, indent=2)

    print(f"generate {json_path} ，image {len(imgs)} ，annotation {len(anns)}")

print("five folds data split complete!")

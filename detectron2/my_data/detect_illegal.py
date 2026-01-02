import json
import os

# COCO categories 
ORIGINAL_TRAIN_JSON = "/root/data/骨髓细胞数据集/boxes_cocococo/annotations/keypoints_train.json"
FOLD_ROOT = "/root/code/qingyue_chen/detectron2/my_data/five_folds"


# read original categories 
with open(ORIGINAL_TRAIN_JSON, "r", encoding="utf-8") as f:
    big_data = json.load(f)

origin_categories = big_data["categories"]


# auto convert to COCO format
def convert_categories(origin):
    new = []
    for c in origin:
        new.append({
            "supercategory": "cell",
            "id": int(c["name"]) + 1,     
            "name": c["id"]               
        })
    return new


COCO_CATEGORIES = convert_categories(origin_categories)

# old id to new id mapping
old2new = {int(c["name"]): int(c["name"]) + 1 for c in origin_categories}


# fix fold JSON 
def fix_one_json(json_path):
    print(f"\nFixing: {json_path}")
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    data["categories"] = COCO_CATEGORIES

    for ann in data["annotations"]:
        old_id = ann["category_id"]
        ann["category_id"] = old2new[old_id]

        if "keypoints" in ann:
            del ann["keypoints"]

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

    print("Done!")

for fold in range(1, 6):
    fold_dir = os.path.join(FOLD_ROOT, f"fold{fold}")
    for split in ["train.json", "test.json"]:
        path = os.path.join(fold_dir, split)
        if os.path.exists(path):
            fix_one_json(path)

print("\All folds have been fixed to correct COCO format!")

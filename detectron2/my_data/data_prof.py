import json
import os

FOLD_ROOT = "/root/code/qingyue_chen/detectron2/my_data/five_folds"

def fix_json(json_path):
    print(f"Fixing {json_path} ...")
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    anns = data["annotations"]

    # take annotation id rewrite to 1,2,3,...，ensure no duplicate ids
    for new_id, ann in enumerate(anns, start=1):
        ann["id"] = new_id

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

    print(f" Done. {len(anns)} annotations fixed.")


for fold in range(1, 6):
    fold_dir = os.path.join(FOLD_ROOT, f"fold{fold}")
    for split in ["train.json", "test.json"]:
        path = os.path.join(fold_dir, split)
        if os.path.exists(path):
            fix_json(path)

print(" All folds fixed! No duplicate annotation ids anymore.")

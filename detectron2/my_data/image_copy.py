import json
import os
import shutil
from tqdm import tqdm

# original train/val image directories
raw_train_img_dir = "/root/code/qingyue_chen/detectron2/my_data/five_folds/train2017"
raw_val_img_dir   = "/root/code/qingyue_chen/detectron2/my_data/five_folds/val2017"

# five folds root
fold_root = "/root/code/qingyue_chen/detectron2/my_data/five_folds"

def copy_images(json_path, out_dir):
    """read COCO json and copy file_name corresponding images to out_dir"""
    print(f"\nprocessing：{json_path}")
    os.makedirs(out_dir, exist_ok=True)

    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    for img in tqdm(data["images"]):
        fname = img["file_name"]

        # find in train/val dirs
        src1 = os.path.join(raw_train_img_dir, fname)
        src2 = os.path.join(raw_val_img_dir, fname)

        if os.path.exists(src1):
            shutil.copy(src1, os.path.join(out_dir, fname))
        elif os.path.exists(src2):
            shutil.copy(src2, os.path.join(out_dir, fname))
        else:
            print(f"can't find : {fname}")


def process_all_folds():
    for fold in range(1, 6):
        fold_dir = os.path.join(fold_root, f"fold{fold}")

        # train
        train_json = os.path.join(fold_dir, "train.json")
        train_img_dir = os.path.join(fold_dir, "images")
        copy_images(train_json, train_img_dir)

        # test
        test_json = os.path.join(fold_dir, "test.json")
        test_img_dir = os.path.join(fold_dir, "images") 
        copy_images(test_json, test_img_dir)

        print(f"Fold {fold} complete!")


if __name__ == "__main__":
    process_all_folds()
    print("All fold images copied successfully")

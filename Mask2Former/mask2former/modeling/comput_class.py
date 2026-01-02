# comput_class.py
# Strict Class-Balanced Weight Computation (CVPR 2019 Class-Balanced Loss)
# Works for COCO format + 5-fold CV

import argparse
import numpy as np
from pycocotools.coco import COCO


def count_per_class(coco_json, num_classes):
    """
    Count instances per class following COCO category id sorting.
    """
    coco = COCO(coco_json)
    cat_ids = sorted(coco.getCatIds())

    if len(cat_ids) != num_classes:
        raise ValueError(
            f"COCO categories = {len(cat_ids)}, but num_classes = {num_classes}. "
            "Your categories must match exactly."
        )

    counts = np.zeros(num_classes, dtype=np.int64)

    for i, cid in enumerate(cat_ids):
        ann_ids = coco.getAnnIds(catIds=[cid])
        counts[i] = len(ann_ids)

    return counts, cat_ids


def compute_class_balanced_weights(counts, beta, num_classes):
    """
    Paper formula:
        w_i = (1 - beta) / (1 - beta^{n_i})

    Then normalized: sum(w_i) = num_classes
    """
    counts = np.array(counts, dtype=np.float64)
    counts = np.where(counts == 0, 1, counts)  # avoid undefined 0^0, but ideally no class should be 0

    effective_num = 1.0 - np.power(beta, counts)
    weights = (1.0 - beta) / effective_num

    # normalize to sum = num_classes (paper practice)
    weights = weights / np.sum(weights) * num_classes
    return weights


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--coco_json", required=True)
    parser.add_argument("--num_classes", type=int, required=True)
    parser.add_argument("--beta", type=float, default=0.9999)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    print("Loading:", args.coco_json)
    counts, cat_ids = count_per_class(args.coco_json, args.num_classes)

    print("Class counts:")
    print(counts)

    weights = compute_class_balanced_weights(counts, args.beta, args.num_classes)

    print("Computed weights:")
    print(weights)

    np.save(args.out, weights)
    print(f"Saved weights to {args.out}")


if __name__ == "__main__":
    main()
# python /root/code/qingyue_chen/Mask2Former/mask2former/modeling/comput_class.py \
#     --coco_json /root/code/qingyue_chen/detectron2/my_data/five_folds/fold2/train.json \
#     --num_classes 49 \
#     --beta 0.9999 \
#     --out /root/code/qingyue_chen/Mask2Former/my_data/weights/fold2.npy

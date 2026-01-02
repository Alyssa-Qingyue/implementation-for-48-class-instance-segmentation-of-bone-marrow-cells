from detectron2.data import MetadataCatalog

from detectron2.data.datasets import register_coco_instances
import os

# five folds root directory
FOLD_ROOT = "/root/code/qingyue_chen/detectron2/my_data/five_folds"
CELL_CLASSES = [
    "Mast cell",
    "Phagocyte",
    "Endothelial cell",
    "Smear cell",
    "Mitotic figure",
    "Degenerated cell",
    "Normal plasma cell",
    "Abnormal plasma cell",
    "Metastatic cancer cell",
    "Myeloblast",
    "Promyelocyte",
    "Myelocyte",
    "Metamyelocyte",
    "Band neutrophil",
    "Segmented neutrophil",
    "Hypersegmented neutrophil",
    "Dysplastic granulocyte",
    "Abnormal promyelocyte",
    "Eosinophilic myelocyte",
    "Eosinophilic metamyelocyte",
    "Eosinophilic band",
    "Eosinophilic segmented",
    "Basophilic myelocyte",
    "Basophilic metamyelocyte",
    "Basophilic band",
    "Basophilic segmented",
    "Abnormal eosinophil",
    "Pronormoblast",
    "Basophilic normoblast",
    "Polychromatic normoblast",
    "Orthochromatic normoblast",
    "Megaloblastic basophilic normoblast",
    "Megaloblastic polychromatic normoblast",
    "Megaloblastic orthochromatic normoblast",
    "Other dysplastic erythroblast",
    "Lymphoblast",
    "Prolymphocyte",
    "Mature lymphocyte",
    "Reactive lymphocyte",
    "Lymphoma cell",
    "Monoblast",
    "Promonocyte",
    "Mature monocyte",
    "Abnormal monocyte",
    "Megakaryoblast",
    "Promegakaryocyte",
    "Granular megakaryocyte",
    "Platelet-producing megakaryocyte",
    "Bare nucleus megakaryocyte",
]
def register_all_folds():
    print("start to register...")
    for i in range(1, 6):
        fold_dir = os.path.join(FOLD_ROOT, f"fold{i}")
        img_dir = os.path.join(fold_dir, "images")
        train_json = os.path.join(fold_dir, "train.json")
        val_json   = os.path.join(fold_dir, "test.json") 

        train_name = f"bonecell_train_fold{i}"
        val_name   = f"bonecell_val_fold{i}"

        register_coco_instances(train_name, {}, train_json, img_dir)
        register_coco_instances(val_name, {}, val_json, img_dir)

        MetadataCatalog.get(train_name).thing_classes = CELL_CLASSES
        MetadataCatalog.get(val_name).thing_classes = CELL_CLASSES

        print(f"registered: {train_name}, {val_name}")

    print("five folds registration complete")

register_all_folds()

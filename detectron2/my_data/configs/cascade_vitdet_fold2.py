import sys
sys.path.append("/root/code/qingyue_chen/detectron2/my_data")
import data_adjust

from detectron2.config import LazyConfig

_base_ = LazyConfig.load(
    "/root/code/qingyue_chen/detectron2/projects/ViTDet/configs/COCO/cascade_mask_rcnn_vitdet_b_100ep.py"
)

model = _base_.model
dataloader = _base_.dataloader
optimizer = _base_.optimizer
lr_multiplier = _base_.lr_multiplier
train = _base_.train

# dataset
dataloader.train.dataset.names = "bonecell_train_fold2"
dataloader.test.dataset.names = "bonecell_val_fold2"

# classes
model.roi_heads.num_classes = 49

# 只保存权重路径，不传给 ViT 构造函数
BACKBONE_INIT_CHECKPOINT = (
    "/root/code/qingyue_chen/detectron2/my_data/configs/model_final_435fa9.pkl"
)

# training
train.max_iter = 30000
train.output_dir = "/root/code/qingyue_chen/detectron2/output_vitbest/fold2"

dataloader.train.total_batch_size = 8
optimizer.lr = 1e-4


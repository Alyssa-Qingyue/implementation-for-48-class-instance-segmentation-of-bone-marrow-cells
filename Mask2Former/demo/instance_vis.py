import cv2
from detectron2.config import get_cfg
from detectron2.engine import DefaultPredictor
from detectron2.utils.visualizer import Visualizer
from detectron2.data import MetadataCatalog

# ==========================================================
# 你的旧版 config —— 不含 Mask2Former 新字段，完全兼容旧 detectron2
# ==========================================================
CONFIG_FILE = "/root/code/qingyue_chen/Mask2Former/configs/coco/instance-segmentation/ins.yaml"   # ← 你保存的 config 路径
WEIGHTS_FILE = "/root/code/qingyue_chen/Mask2Former/configs/coco/instance-segmentation/model_final_eba159.pkl"
IMAGE_FILE = "/root/code/qingyue_chen/Mask2Former/000000039769.jpg"
OUTPUT_FILE = "instance_output.jpg"

# ==========================================================
# 加载 detectron2 config
# ==========================================================
cfg = get_cfg()
cfg.merge_from_file(CONFIG_FILE)

cfg.MODEL.WEIGHTS = WEIGHTS_FILE
cfg.MODEL.DEVICE = "cuda"
cfg.MODEL.MASK_ON = True    # 启用 mask 分支

# 旧版 Mask2Former 的 Instance head 需要这个字段
# if "MASK_FORMER" not in cfg.MODEL:
#     cfg.MODEL.MASK_FORMER = {}
if "TEST" not in cfg.MODEL.MASK_FORMER:
    cfg.MODEL.MASK_FORMER["TEST"] = {}
cfg.MODEL.MASK_FORMER["TEST"]["INSTANCE_ON"] = True

# ==========================================================
# 构建 Predictor
# ==========================================================
predictor = DefaultPredictor(cfg)

# 加载图片
img = cv2.imread(IMAGE_FILE)

# 推理
outputs = predictor(img)
instances = outputs["instances"].to("cpu")

# ==========================================================
# 可视化实例分割结果（透明彩色 mask）
# ==========================================================
metadata = MetadataCatalog.get("coco_2017_train")

visualizer = Visualizer(
    img[:, :, ::-1],
    metadata=metadata,
    scale=1.0
)

output = visualizer.draw_instance_predictions(instances)

# 保存图片
cv2.imwrite(OUTPUT_FILE, output.get_image()[:, :, ::-1])
print(f"Saved instance segmentation visualization to: {OUTPUT_FILE}")

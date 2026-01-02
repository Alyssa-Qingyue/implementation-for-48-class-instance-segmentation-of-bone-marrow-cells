#!/bin/bash

CONFIG_DIR="/root/code/qingyue_chen/Mask2Former/my_data"
WEIGHT_DIR="/root/code/qingyue_chen/Mask2Former/my_data/weights"
OUTPUT_BASE_DIR="/root/code/qingyue_chen/Mask2Former/out/output_mask2former_new"

for fold in 1 2 3 4 5
do
    CONFIG_FILE="${CONFIG_DIR}/bone_cell_m2f_fold${fold}.yaml"
    OUTPUT_DIR="${OUTPUT_BASE_DIR}/fold${fold}"
    CLASS_W_PATH="${WEIGHT_DIR}/fold${fold}.npy"

    echo "==============================="
    echo "  开始训练 Fold ${fold}"
    echo "  配置文件: ${CONFIG_FILE}"
    echo "  类别权重: ${CLASS_W_PATH}"
    echo "  输出目录: ${OUTPUT_DIR}"
    echo "==============================="

    python /root/code/qingyue_chen/Mask2Former/train_net.py \
        --num-gpus 2 \
        --config-file ${CONFIG_FILE} \
        MODEL.MASK_FORMER.CLASS_WEIGHTS_PATH ${CLASS_W_PATH} \
        OUTPUT_DIR ${OUTPUT_DIR}

    echo "Fold ${fold} 训练完成 "
done

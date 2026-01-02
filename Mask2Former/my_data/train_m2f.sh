#!/bin/bash

CONFIG_DIR="/root/code/qingyue_chen/Mask2Former/my_data"
OUTPUT_BASE_DIR="./output_mask2former"

for fold in 1 2 3 4 5
do
    CONFIG_FILE="${CONFIG_DIR}/bone_cell_m2f_fold${fold}.yaml"
    OUTPUT_DIR="${OUTPUT_BASE_DIR}/fold${fold}"

    echo "==============================="
    echo "  开始训练 Fold ${fold}"
    echo "  配置文件: ${CONFIG_FILE}"
    echo "  输出目录: ${OUTPUT_DIR}"
    echo "==============================="

    python /root/code/qingyue_chen/Mask2Former/train_net.py \
        --num-gpus 2 \
        --config-file ${CONFIG_FILE} \
        OUTPUT_DIR ${OUTPUT_DIR}

    echo "Fold ${fold} 训练完成 "
done

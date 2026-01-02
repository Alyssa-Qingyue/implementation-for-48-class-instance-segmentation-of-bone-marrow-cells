#!/bin/bash
export TORCHDYNAMO_DISABLE=1
CONFIG_DIR="/root/code/qingyue_chen/detectron2/my_data/configs"

for fold in 1 2 3 4 5
do
    CONFIG_FILE="${CONFIG_DIR}/cascade_maskrcnn_fold${fold}.yaml"
    OUTPUT_DIR="/root/code/qingyue_chen/detectron2/output_cascade/fold${fold}"

    echo "==============================="
    echo "  start Fold ${fold}"
    echo "  config: ${CONFIG_FILE}"
    echo "  output directory: ${OUTPUT_DIR}"
    echo "==============================="

    python /root/code/qingyue_chen/detectron2/tools/train_net.py \
        --num-gpus 2 \
        --config-file ${CONFIG_FILE} \
        OUTPUT_DIR ${OUTPUT_DIR}

    echo "Fold ${fold} training complete!"
done

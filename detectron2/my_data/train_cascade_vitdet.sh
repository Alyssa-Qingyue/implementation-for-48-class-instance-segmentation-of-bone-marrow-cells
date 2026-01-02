#!/bin/bash
set -e
export TORCHDYNAMO_DISABLE=1

CONFIG_DIR="/root/code/qingyue_chen/detectron2/my_data/configs"

for fold in 1 2 3 4 5
do
    CONFIG_FILE="${CONFIG_DIR}/cascade_vitdet_fold${fold}.py"

    echo "==============================="
    echo "  start training Fold ${fold}"
    echo "  config: ${CONFIG_FILE}"
    echo "==============================="

    python tools/lazyconfig_train_net.py \
        --config-file ${CONFIG_FILE} \
        --num-gpus 2

    echo "Fold ${fold} training complete!"
done

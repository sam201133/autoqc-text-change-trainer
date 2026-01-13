#!/bin/bash

# Default values
EPOCHS=${EPOCHS:-10}
BATCH_SIZE=${BATCH_SIZE:-64}
LR=${LR:-0.001}
SAVE_NAME=${SAVE_NAME:-"model_v1.pth"}

# Data paths (Assumed mapped or copied to /app/data)
TRAIN_JSON=${TRAIN_JSON:-"/app/data/train.json"}
VAL_JSON=${VAL_JSON:-"/app/data/val.json"}

echo "Starting training..."
echo "Epochs: $EPOCHS"
echo "Batch Size: $BATCH_SIZE"
echo "LR: $LR"

if [ ! -f "$TRAIN_JSON" ]; then
    echo "Warning: Train JSON not found at $TRAIN_JSON"
    echo "Files in data dir:"
    ls -l /app/data
    echo "Data missing. Sleeping to keep container alive for upload..."
    # Start SSHD if not running (just in case)
    mkdir -p /var/run/sshd
    /usr/sbin/sshd
    sleep infinity
fi

python src/train.py \
    --train_json "$TRAIN_JSON" \
    --val_json "$VAL_JSON" \
    --epochs $EPOCHS \
    --batch_size $BATCH_SIZE \
    --lr $LR \
    --save_path "/app/output/$SAVE_NAME"

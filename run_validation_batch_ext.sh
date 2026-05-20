#!/usr/bin/env bash
# Run validation (--test_only) for phase2 checkpoints using the external validation CSV
# as the test set. Results are written to results_ext/test_epoch015, ... results_ext/test_epoch030.
# Test data: /home/elakkiya.r/knee/data-prep/validation/filepath_labels_onehot.csv (all rows are split=test)

set -e

BASE="/home/ai-user/chest_classifier/disk/runs/chest-binary"
CHECKPOINT_DIR="${BASE}/checkpoints"
RESULTS_BASE="${BASE}/results_hil"
IMAGE_DIR="/home/ai-user/chest_classifier/disk/chest_images"
# VALIDATION_CSV="/home/ai-user/chest_classifier/val-data/filepath_labels_onehot.csv"
# VALIDATION_CSV="/home/ai-user/chest_classifier/single_image_onehot_train_ready_extended_cached.csv"
VALIDATION_CSV="/home/ai-user/chest_classifier/val-data/hil/filepath_labels_onehot.csv"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

mkdir -p "$RESULTS_BASE"

for epoch in $(seq 20 25); do
  epoch_pad=$(printf "%03d" "$epoch")
  ckpt="${CHECKPOINT_DIR}/checkpoint_phase2_epoch_${epoch_pad}.pth"
  report_dir="${RESULTS_BASE}/test_epoch${epoch_pad}"

  if [[ ! -f "$ckpt" ]]; then
    echo "Skip epoch ${epoch}: checkpoint not found: $ckpt"
    continue
  fi

  echo "=========================================="
  echo "Epoch ${epoch}: $ckpt -> $report_dir (validation CSV as test)"
  echo "=========================================="
  python main.py --test_only \
    --resume_from "$ckpt" \
    --data_dir "$IMAGE_DIR" \
    --data_csv "$VALIDATION_CSV" \
    --test_report_dir "$report_dir" \
    --output_parent_dir "$BASE"
  echo ""
done

echo "Batch validation (results_ext) finished."

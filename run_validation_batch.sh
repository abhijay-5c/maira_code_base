#!/usr/bin/env bash
# Run validation (--test_only) for the MAIRA checkpoint using the external validation CSV
# as the test set. Results are written to results_prod_hil/test_maira.
# Test data: /home/elakkiya.r/knee/data-prep/validation/filepath_labels_onehot.csv (all rows are split=test)

set -e

BASE="/home/ai-user/chest_classifier/disk/runs/chest-binary"
CHECKPOINT="/home/ai-user/chest_classifier/disk/production_Chest_normal_abnormal_v4/maira.pt"
RESULTS_BASE="${BASE}/results_prod_ext"
IMAGE_DIR="/home/ai-user/chest_classifier/disk/chest_images"
VALIDATION_CSV="/home/ai-user/chest_classifier/val-data/filepath_labels_onehot.csv"
# VALIDATION_CSV="/home/ai-user/chest_classifier/single_image_onehot_train_ready_extended_cached.csv"
# VALIDATION_CSV="/home/ai-user/chest_classifier/val-data/hil/filepath_labels_onehot.csv"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

mkdir -p "$RESULTS_BASE"

if [[ ! -f "$CHECKPOINT" ]]; then
  echo "Checkpoint not found: $CHECKPOINT"
  exit 1
fi

report_dir="${RESULTS_BASE}/test_maira"

echo "=========================================="
echo "Checkpoint: $CHECKPOINT -> $report_dir (validation CSV as test)"
echo "=========================================="
python main.py --test_only \
  --resume_from "$CHECKPOINT" \
  --data_dir "$IMAGE_DIR" \
  --data_csv "$VALIDATION_CSV" \
  --test_report_dir "$report_dir" \
  --output_parent_dir "$BASE"
echo ""

echo "Validation run (results_prod_hil) finished."

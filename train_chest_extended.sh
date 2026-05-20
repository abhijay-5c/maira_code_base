#!/usr/bin/env bash
# Normal/abnormal MAIRA binary training on extended one-hot data (annotation + HIL + CXR).
# 1) Run ../cache_extended_training.sh first so --data_csv points at letterboxed JPEGs.
# 2) Adjust --output_parent_dir / --device / --resume_from as needed.
#
# If validation is OOM-killed, lower val/test batch only (train batch unchanged), e.g.:
#   ./train_chest_extended.sh --val_batch_size_phase1 16 --val_batch_size_phase2 12 --num_workers 4

set -euo pipefail
ROOT="/home/ai-user/chest_classifier"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PYTHONPATH="${HERE}${PYTHONPATH:+:$PYTHONPATH}"

# Prefer cached paths (fast load); fall back to uncached extended CSV if you comment this.
DATA_CSV="${DATA_CSV:-${ROOT}/single_image_onehot_train_ready_extended_cached.csv}"
if [[ ! -f "$DATA_CSV" ]]; then
  echo "Missing $DATA_CSV — run ${ROOT}/cache_extended_training.sh or set DATA_CSV to the extended CSV."
  exit 1
fi

OUT="${OUTPUT_PARENT_DIR:-${ROOT}/disk/maira-binary-chest-extended}"

# Do not use `exec` so we can Slack-notify on signal/OOM kills (exit code >= 128). Python cannot catch SIGKILL.
# Set SKIP_SLACK_EXIT_NOTIFY=1 to disable. Normal Python errors (exit 1) already alert inside main.py.
set +e
"${ROOT}/.venv/bin/python3" "${HERE}/main.py" \
  --anatomy chest \
  --num_classes 2 \
  --data_csv "$DATA_CSV" \
  --data_dir "" \
  --pathology_weight_config_module chest_pathology_weights \
  --use_pathology_sample_weights \
  --use_weighted_sampler \
  --output_parent_dir "$OUT" \
  --allow_train_from_scratch \
  "$@"
code=$?
set -e
if [[ "${SKIP_SLACK_EXIT_NOTIFY:-0}" != "1" && "$code" -ge 128 ]]; then
  SLACK_EXIT_CODE=$code "${ROOT}/.venv/bin/python3" -c "
import os
from slack_alerts import notify_training_process_exit
notify_training_process_exit(int(os.environ['SLACK_EXIT_CODE']))
"
fi
exit "$code"

#!/bin/sh
# Primary evaluation, then the secondary trunc4 baseline. Resumable: rerun to continue. Needs fcvla-6b-a on port 7460.
cd "$(dirname "$0")" || exit 1
PY="${FCVLA_PYTHON:-$HOME/.venvs/fcvla-phase2-rebuilt/bin/python}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
for stage in primary secondary; do
  ok=0
  for attempt in 1 2 3; do
    caffeinate -i "$PY" validate.py --config config/validation.json --stage $stage >> logs/validation_$stage.log 2>&1 && { ok=1; break; }
    echo "stage $stage attempt $attempt failed"; sleep 20
  done
  [ $ok = 1 ] || exit 1
done

#!/usr/bin/env bash
# Everything, in order. Safe to re-run: finished steps and runs are skipped.
#   nohup bash scripts/run_all.sh > run_all.log 2>&1 &      then:  tail -f run_all.log
set -euo pipefail
cd "$(dirname "$0")/.."

python tests/test_metrics.py
[ -f features/genres.json ] || python scripts/extract_features.py
[ -f results/runs/tfidf-lr/seed0/metrics.json ] || python scripts/run_baseline.py
for config in text_only image_only fusion fusion_moddrop; do
  python scripts/run_neural.py --config "configs/$config.yaml" --skip-existing
done
python scripts/aggregate.py
python scripts/error_analysis.py
python scripts/evaluate.py results/runs/fusion/seed0

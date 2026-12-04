#!/usr/bin/env bash
# Usage: ./run.sh [dataset] [metrics_path]   (dataset: cora|citeseer|pubmed)
set -euo pipefail
cd "$(dirname "$0")"
DATASET="${1:-cora}"
METRICS="${2:-metrics_${DATASET}.json}"
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
python -m gcn.train --dataset "$DATASET" --metrics_path "$METRICS"

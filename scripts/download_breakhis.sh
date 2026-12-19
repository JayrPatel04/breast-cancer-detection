#!/usr/bin/env bash
# Download the BreakHis dataset into ./data
#   Option A (default): Kaggle API — needs ~/.kaggle/kaggle.json  (https://www.kaggle.com/settings → API)
#   Option B:           official tarball from UFPR (Spanhol et al., 2016)
set -euo pipefail
mkdir -p data && cd data

if [[ "${1:-kaggle}" == "kaggle" ]]; then
  pip install -q kaggle
  kaggle datasets download -d ambarish/breakhis --unzip
else
  curl -L -o BreaKHis_v1.tar.gz "http://www.inf.ufpr.br/vri/databases/BreaKHis_v1.tar.gz"
  tar -xzf BreaKHis_v1.tar.gz && rm BreaKHis_v1.tar.gz
fi

echo "BreakHis 40X images found: $(find . -name '*-40-*.png' | wc -l)   (expected 1995)"

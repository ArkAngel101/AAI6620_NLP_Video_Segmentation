#!/usr/bin/env bash
# Colab T4 bootstrap (proposal Risk 1 mitigation). Run in a Colab cell: !bash scripts/colab_setup.sh
set -euo pipefail
pip install -q -e ".[asr,eval,tracking]"
nvidia-smi || echo "No GPU attached: Runtime > Change runtime type > T4 GPU"
# Persist checkpoints/caches to Drive so a disconnect doesn't lose training:
#   from google.colab import drive; drive.mount('/content/drive')
#   then set output_dir in configs/*.yaml to /content/drive/MyDrive/lecture_navigator/...

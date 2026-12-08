#!/usr/bin/env bash
# 用途：构建并验证 CPU 融合 pipeline，运行可控子图及可选真实模型的 A/B/C 对照。
# 示例：bash scripts/run-cpu-fusion.sh --suite transformer --hidden-sizes 256,768 --tokens 1,128 --threads 1,8,20
# 示例：bash scripts/run-cpu-fusion.sh --suite chains --threads 1,20 --widths 256,4096 --rows 1,20,2048 --lengths 2,8
# 示例：bash scripts/run-cpu-fusion.sh --model models/qwen3.5-9b/Qwen3.5-9B-Q4_K_M.gguf --prefill 128 --decode 32
# 首次运行：uv venv .venv --python /usr/bin/python3；更多参数见 --help。
set -euo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
source "$root/.venv/bin/activate"
which python
exec python "$root/scripts/fusion/experiment.py" "$@"

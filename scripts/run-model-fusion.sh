#!/usr/bin/env bash
# 用途：通过统一实验入口运行真实模型及合成图的 A/B/C 融合对照。
# 用法：bash scripts/run-model-fusion.sh 模型.gguf [run-cpu-fusion.sh 的参数]
# 示例：bash scripts/run-model-fusion.sh models/qwen3.5-9b/Qwen3.5-9B-Q4_K_M.gguf --threads 1,20 --prefill 128 --decode 32
set -euo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
if [[ ${1:-} == --help || ${1:-} == -h ]]; then
    sed -n '2,4s/^# //p' "${BASH_SOURCE[0]}"
    exec bash "$root/scripts/run-cpu-fusion.sh" --help
fi
model=${1:?请提供本地 GGUF 路径，更多参数见 --help}
shift
exec bash "$root/scripts/run-cpu-fusion.sh" --model "$model" "$@"

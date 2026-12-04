#!/usr/bin/env bash
# 用法：bash scripts/build-model-fusion.sh /完整路径/model.gguf [构建目录]
# 图快照 -> 子图发现 -> Fusion IR -> 降级优化 -> C 内核 -> CPU 后端。
# 首次运行需 uv venv .venv --python /usr/bin/python3，编译器只依赖 Python 标准库。
set -euo pipefail
model=$(realpath -- "${1:?请提供本地 GGUF 路径}")
root=$(cd "$(dirname "$0")/.." && pwd)
build=$(realpath -m -- "${2:-$root/build-model-fusion}")
source "$root/.venv/bin/activate"
which python
cmake -S "$root" -B "$build" -DLLAMA_BUILD_TESTS=ON -DGGML_CPU=ON -DGGML_CPU_GENERATED_FUSION=ON -DGGML_CPU_FUSION_IR= "-DPython3_EXECUTABLE=$VIRTUAL_ENV/bin/python"
cmake --build "$build" --target test-export-graph-ops -j "${CMAKE_BUILD_PARALLEL_LEVEL:-4}"
"$build/bin/test-export-graph-ops" -m "$model" -c 512 -b 128 -ub 128 -np 1 --fusion-graph -o "$build/fusion-graph.json"
python "$root/ggml/src/ggml-cpu/fusion/compiler/compile.py" discover --graph "$build/fusion-graph.json" --output "$build/fusion-ir.json"
cmake -S "$root" -B "$build" "-DGGML_CPU_FUSION_IR=$build/fusion-ir.json"
cmake --build "$build" --target llama-cli -j "${CMAKE_BUILD_PARALLEL_LEVEL:-4}"

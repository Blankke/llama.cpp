#!/usr/bin/env bash
# 用途：采集模型图、编译融合内核、检查实际命中，并对比 CPU 融合开关的结果与性能。
# 用法：bash scripts/run-model-fusion.sh [模型.gguf] [新的输出目录]
# 示例：bash scripts/run-model-fusion.sh
# 示例：FUSION_THREADS="1 8" FUSION_ROUNDS=2 FUSION_REPETITIONS=5 bash scripts/run-model-fusion.sh
# 默认使用本地 Qwen3.5-0.8B-Q8_0；每组每种线程数采样 rounds * repetitions 次，默认 10 次。
# 依赖：Linux、CMake、C/C++ 编译器、GDB、项目 .venv（Python >= 3.10，仅标准库）。
# 若尚无虚拟环境，可先执行：uv venv .venv --python /usr/bin/python3
# 输出目录保留图快照、各层 IR、生成源码、构建日志、原始测量和 comparison.csv；不会覆盖已有目录。
# 融合关闭组禁用 CPU 执行计划中的自动及人工融合；构图时已有的复合算子在两组中保持一致。
set -euo pipefail

usage() {
    sed -n '2,11s/^# \{0,1\}//p' "${BASH_SOURCE[0]}"
}

if [[ ${1:-} == --help || ${1:-} == -h ]]; then
    usage
    exit 0
fi
if (( $# > 2 )); then
    usage >&2
    exit 2
fi

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
model=$(realpath -- "${1:-$root/models/qwen3.5-0.8b/Qwen3.5-0.8B-Q8_0.gguf}")
build=$(realpath -m -- "${2:-$root/build-fusion-0.8b/$(date +%Y%m%d-%H%M%S)-$$}")
rounds=${FUSION_ROUNDS:-2}
repetitions=${FUSION_REPETITIONS:-5}
jobs=${CMAKE_BUILD_PARALLEL_LEVEL:-4}
read -r -a threads <<< "${FUSION_THREADS:-1 8}"

die() { printf '错误：%s\n' "$*" >&2; exit 1; }
progress() { printf '\n[%s/7] %s\n' "$1" "$2"; }
for value in "$rounds" "$repetitions" "$jobs" "${threads[@]}"; do
    [[ $value =~ ^[1-9][0-9]{0,3}$ ]] || die "轮数、重复次数、线程数和构建并行度必须为 1..9999 的整数"
done
(( ${#threads[@]} > 0 )) || die "线程列表不能为空"
declare -A seen_threads=()
for thread in "${threads[@]}"; do
    [[ -z ${seen_threads[$thread]:-} ]] || die "FUSION_THREADS 中存在重复线程数：$thread"
    seen_threads[$thread]=1
done
[[ -f $model ]] || die "找不到模型：$model"
[[ -f $root/.venv/bin/activate ]] || die "请先在项目目录创建 .venv，参见 --help"
for tool in cmake gdb git sha256sum tee cmp diff; do
    command -v "$tool" >/dev/null || die "缺少工具：$tool"
done
# 清除会隐式改变模型、上下文、设备或采样策略的 llama 参数；本次实验显式指定参数。
while IFS= read -r name; do unset "$name"; done < <(compgen -v LLAMA_ARG_ || true)
source "$root/.venv/bin/activate"
which python
python -c 'import sys; assert sys.prefix != sys.base_prefix and sys.version_info >= (3, 10), "需要 Python >= 3.10 的虚拟环境"'

# mkdir 的独占创建防止重复运行覆盖历史结果，失败时保留已完成的产物。
mkdir -p -- "$(dirname -- "$build")"
mkdir -- "$build" || die "输出目录已存在或不可创建，请指定新目录：$build"
experiment="$build/experiment"
mkdir -- "$experiment"
exec > >(tee "$experiment/run.log") 2>&1
trap 'printf "执行失败（行 %s），已完成的产物保留在：%s\n" "$LINENO" "$build" >&2' ERR
printf '输出目录：%s\n模型：%s\n' "$build" "$model"

progress 1 '记录环境和可复现命令'
{
    date -Iseconds
    printf 'model=%s\nbuild=%s\nthreads=%s\nrounds=%s\nrepetitions=%s\n' "$model" "$build" "${threads[*]}" "$rounds" "$repetitions"
    printf 'prompt_tokens=128\ngeneration_tokens=64\nbatch=128\nubatch=128\ngpu_layers=0\n'
    printf 'fusion_off=CPU generated and manual fusion disabled\n'
    uname -a
    if command -v lscpu >/dev/null; then lscpu; fi
    cmake --version
    gdb --version
    python --version
    git -C "$root" rev-parse HEAD
    git -C "$root" status --short
    sha256sum -- "$model"
} > "$experiment/environment.txt"
git -C "$root" diff HEAD --binary > "$experiment/worktree.patch"
# 编译器文件可能尚未加入 Git，另存本次实际使用的编译器和入口脚本。
mkdir -- "$experiment/source"
mkdir -- "$experiment/source/compiler"
cp -- "$root/ggml/src/ggml-cpu/fusion/compiler/"*.py "$experiment/source/compiler/"
cp -- "$root/scripts/build-model-fusion.sh" "${BASH_SOURCE[0]}" "$experiment/source/"
{
    printf '#!/usr/bin/env bash\n# 用法：bash reproduce.sh [新的输出目录]；省略目录时自动创建新的实验目录。\nset -euo pipefail\n'
    printf 'export FUSION_THREADS=%q FUSION_ROUNDS=%q FUSION_REPETITIONS=%q CMAKE_BUILD_PARALLEL_LEVEL=%q\n' "${threads[*]}" "$rounds" "$repetitions" "$jobs"
    printf 'bash %q %q "$@"\n' "$root/scripts/run-model-fusion.sh" "$model"
} > "$experiment/reproduce.sh"

progress 2 '采集计算图、生成 Fusion IR 和 C 内核、构建实验程序'
# 保留优化与调试符号，供独立的 GDB 命中检查使用；两组使用同一份二进制。
{
    cmake -S "$root" -B "$build" -DCMAKE_BUILD_TYPE=RelWithDebInfo \
        -DGGML_NATIVE=ON -DGGML_CPU=ON -DGGML_CUDA=OFF -DGGML_VULKAN=OFF \
        -DGGML_BLAS=OFF -DGGML_LTO=OFF -DLLAMA_BUILD_TOOLS=ON -DLLAMA_BUILD_TESTS=ON \
        -DLLAMA_OPENSSL=OFF "-DPython3_EXECUTABLE=$VIRTUAL_ENV/bin/python"
    GGML_CPU_DISABLE_FUSION=1 CMAKE_BUILD_PARALLEL_LEVEL="$jobs" \
        bash "$root/scripts/build-model-fusion.sh" "$model" "$build"
    cmake --build "$build" --target llama-bench llama-completion test-backend-ops -j "$jobs"
} 2>&1 | tee "$experiment/build.log"

progress 3 '整理可查阅的 IR、生成源码和命中检查命令'
python - "$build" <<'PY'
import json
from pathlib import Path
import re
import sys

build = Path(sys.argv[1])
experiment = build / "experiment"
ir = json.loads((build / "fusion-ir.json").read_text())
generated = build / "ggml/src/ggml-cpu-generated"
loop = json.loads((generated / "fusion-loop-ir.json").read_text())
kernels = [entry["kernel"] for entry in loop["kernels"]]
if not kernels or any(not re.fullmatch(r"kernel_[a-z0-9_]+", name) for name in kernels):
    raise SystemExit("未生成有效内核，请检查 fusion-ir.json")
# 根目录提供同一份生成产物的副本，便于按编译阶段依次查阅。
for name in ("fusion-loop-ir.json", "fusion-kernels.inc"):
    (build / name).write_bytes((generated / name).read_bytes())
coverage = {"graphs": ir["graphs"], "generated_kernels": kernels,
            "note": "候选数量含重叠子图；命中日志记录观察到的内核种类，不是调用次数。"}
(experiment / "coverage.json").write_text(json.dumps(coverage, indent=2, ensure_ascii=False) + "\n")
for mode in ("fused", "unfused"):
    commands = ["set pagination off", "set confirm off", "set breakpoint pending on",
                "set print thread-events off", "set debuginfod enabled off", "set $fusion_hits = 0"]
    for index, name in enumerate(kernels, 1):
        commands += [f"break {name}", "commands", "silent", "set $fusion_hits = $fusion_hits + 1",
                     f'printf "FUSION_HIT {name}\\n"', f"disable {index}", "continue", "end"]
    commands += ["run", "if $_isvoid($_exitcode)", "quit 3", "end",
                 "if $_exitcode != 0", "quit 3", "end",
                 'printf "FUSION_KERNEL_KINDS=%d\\n", $fusion_hits']
    condition = "$fusion_hits == 0" if mode == "fused" else "$fusion_hits != 0"
    commands += [f"if {condition}", "quit 2", "end", "quit 0"]
    (experiment / f"probe-{mode}.gdb").write_text("\n".join(commands) + "\n")
print(f"[##########] 已保留 {len(kernels)} 个内核及对应 IR", flush=True)
for graph in ir["graphs"]:
    print(f"阶段 {graph['stage']}: {graph['nodes']} 个节点，{graph['candidates']} 个候选")
PY

bench=("$build/bin/llama-bench" -m "$model" -ngl 0 -p 128 -n 64 -b 128 -ub 128)
progress 4 '独立检查生成内核实际命中（不计入性能结果）'
for mode in fused unfused; do
    disabled=0
    [[ $mode == unfused ]] && disabled=1
    if ! GGML_CPU_DISABLE_FUSION="$disabled" gdb -q -nx -batch \
        -x "$experiment/probe-$mode.gdb" --args "${bench[@]}" -t 1 -r 1 -o json \
        > "$experiment/kernel-hits-$mode.log" 2>&1; then
        die "内核命中检查失败，请查看 $experiment/kernel-hits-$mode.log（GDB 需要允许调试子进程）"
    fi
done

progress 5 '复用子图数值测试，并对比固定提示词的贪心生成结果'
GGML_CPU_DISABLE_FUSION=0 "$build/bin/test-backend-ops" test -b CPU \
    -o RMS_NORM_MUL_ADD,SILU_MUL > "$experiment/backend-tests.log" 2>&1
prompt='Explain briefly why the sky looks blue.'
printf '%s\n' "$prompt" > "$experiment/prompt.txt"
for mode in fused unfused; do
    disabled=0
    [[ $mode == unfused ]] && disabled=1
    GGML_CPU_DISABLE_FUSION="$disabled" "$build/bin/llama-completion" \
        -m "$model" -ngl 0 -c 512 -b 128 -ub 128 -t 1 -tb 1 -n 64 \
        --temp 0 --seed 1234 --no-conversation --no-display-prompt --simple-io --color off \
        -p "$prompt" < /dev/null > "$experiment/output-$mode.txt" 2> "$experiment/output-$mode.log"
done
if cmp -s "$experiment/output-fused.txt" "$experiment/output-unfused.txt"; then
    printf '固定提示词的输出字节一致；子图数值测试通过。\n' | tee "$experiment/output-check.txt"
else
    diff -u "$experiment/output-unfused.txt" "$experiment/output-fused.txt" > "$experiment/output.diff" || [[ $? == 1 ]]
    die "两组输出不同，请先检查 experiment/output.diff；暂停性能测量"
fi

progress 6 '预热并交替测量融合开关（每种配置默认累计 10 次）'
thread_csv=$(IFS=,; printf '%s' "${threads[*]}")
for ((round=1; round<=rounds; round++)); do
    modes=(fused unfused)
    if (( round % 2 == 0 )); then modes=(unfused fused); fi
    for mode in "${modes[@]}"; do
        disabled=0
        [[ $mode == unfused ]] && disabled=1
        printf '轮次 %s/%s，%s，线程 %s，每项 %s 次\n' "$round" "$rounds" "$mode" "$thread_csv" "$repetitions"
        # llama-bench 默认预热；每次独立启动进程，确保初始化时读取融合环境变量。
        GGML_CPU_DISABLE_FUSION="$disabled" "${bench[@]}" -t "$thread_csv" -r "$repetitions" -o json \
            > "$experiment/bench-$mode-$round.json" 2> "$experiment/bench-$mode-$round.log"
    done
done

progress 7 '汇总原始样本，输出 CSV 与终端对照表'
python - "$build" "$rounds" "$repetitions" "${threads[@]}" <<'PY'
import csv
import json
import math
from pathlib import Path
import statistics
import sys

build = Path(sys.argv[1])
experiment = build / "experiment"
rounds, repetitions = map(int, sys.argv[2:4])
threads = [int(value) for value in sys.argv[4:]]
if len(set(threads)) != len(threads):
    raise SystemExit("FUSION_THREADS 中存在重复线程数")
expected = {(thread, pp, tg) for thread in threads for pp, tg in ((128, 0), (0, 64))}
measurements = {}
for mode in ("fused", "unfused"):
    combined = []
    samples = {key: [] for key in expected}
    for round_id in range(1, rounds + 1):
        records = json.loads((experiment / f"bench-{mode}-{round_id}.json").read_text())
        seen = set()
        for record in records:
            key = (record["n_threads"], record["n_prompt"], record["n_gen"])
            values = record["samples_ns"]
            if (key not in expected or key in seen or record["n_gpu_layers"] != 0
                    or len(values) != repetitions
                    or any(not math.isfinite(value) or value <= 0 for value in values)):
                raise SystemExit(f"无效或重复的测量：{mode}, round={round_id}, key={key}")
            seen.add(key)
            samples[key].extend(values)
            combined.append({**record, "experiment_round": round_id})
        if seen != expected:
            raise SystemExit(f"测量配置不完整：{mode}, round={round_id}")
    (experiment / f"bench-{mode}.json").write_text(json.dumps(combined, indent=2) + "\n")
    measurements[mode] = samples
    print(f"[{'#####' if mode == 'fused' else '##########'}] 已汇总 {mode}", flush=True)

rows = []
for thread, pp, tg in sorted(expected):
    key = (thread, pp, tg)
    row = {"threads": thread, "stage": f"pp{pp}" if pp else f"tg{tg}",
           "samples_per_mode": rounds * repetitions}
    for mode in ("unfused", "fused"):
        ns = measurements[mode][key]
        ts = [(pp + tg) * 1e9 / value for value in ns]
        row[f"{mode}_mean_tokens_s"] = statistics.mean(ts)
        row[f"{mode}_stddev_tokens_s"] = statistics.stdev(ts) if len(ts) > 1 else 0.0
        row[f"{mode}_mean_ms"] = statistics.mean(ns) / 1e6
    row["throughput_change_pct"] = (row["fused_mean_tokens_s"] / row["unfused_mean_tokens_s"] - 1) * 100
    row["latency_reduction_pct"] = (1 - row["fused_mean_ms"] / row["unfused_mean_ms"]) * 100
    rows.append(row)
with (experiment / "comparison.csv").open("w", newline="") as stream:
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
print("\n线程  阶段    未融合 tokens/s       融合 tokens/s         吞吐变化")
for row in rows:
    print(f"{row['threads']:>4}  {row['stage']:<6}  "
          f"{row['unfused_mean_tokens_s']:>9.2f} +/- {row['unfused_stddev_tokens_s']:<7.2f}  "
          f"{row['fused_mean_tokens_s']:>9.2f} +/- {row['fused_stddev_tokens_s']:<7.2f}  "
          f"{row['throughput_change_pct']:>+7.2f}%")
print("\n+/- 表示样本标准差。该表为初步测量，不自动判定统计显著性。")
print("融合开关比较包含已有人工融合；命中记录见 kernel-hits-fused.log。")
print("文本一致与已有子图测试仅覆盖本次输入及用例，不代表所有组合已验证。")
print(f"可查阅产物：{build}")
print(f"指标对照表：{experiment / 'comparison.csv'}")
PY

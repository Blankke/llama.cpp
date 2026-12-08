"""CPU 融合实验编排，仅依赖标准库；通过 bash scripts/run-cpu-fusion.sh --help 使用。

示例：bash scripts/run-cpu-fusion.sh --threads 1,20 --widths 256 --rows 1,80 --lengths 2,8
产物放在 --output 指定的新目录；--build-dir 可复用 CMake 构建缓存。
"""

import argparse
import csv
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import platform
import random
import shlex
import shutil
import statistics
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parents[2]
COMPILER = ROOT / "ggml/src/ggml-cpu/fusion/compiler/compile.py"
MODES = {"A": "off", "B": "manual", "C": "auto"}
TRANSFORMER_PATTERNS = ("ffn_gelu", "ffn_swiglu", "ffn_swiglu_native", "attention", "transformer")


def transformer_arguments(case):
    return ["--pattern", case["pattern"], "--width", case["hidden"], "--rows", case["tokens"],
            "--ffn", case["ffn"], "--heads", case["heads"], "--past", case["past"], "--seed", case["seed"]]


def transformer_configurations(args):
    cases, skipped = [], []
    if args.suite == "chains":
        return cases, skipped
    for pattern, hidden, tokens in itertools.product(args.transformer_patterns.split(","), args.hidden_sizes, args.tokens):
        contexts = args.past if tokens == 1 and pattern in ("attention", "transformer") else [0]
        for past in contexts:
            ffn = hidden * args.ffn_multiplier
            estimate = 4 * (8 * hidden * hidden + 6 * hidden * ffn + 40 * hidden * tokens + 12 * ffn * tokens +
                            12 * args.heads * tokens * (past + tokens) + 8 * hidden * past) + 4 * 1024 * 1024
            case = {"pattern": pattern, "hidden": hidden, "tokens": tokens, "past": past, "heads": args.heads,
                    "ffn": ffn, "seed": 1234, "estimated_bytes": estimate}
            (cases if estimate <= args.max_mib * 1024 * 1024 else skipped).append(case)
    return cases, skipped


def run_transformers(args, cases, builds, environments, out, raw, logs):
    rows, profile_rows = [], []
    total = len(cases) * len(args.threads) * args.rounds
    completed = 0
    for case_id, (case, threads) in enumerate(itertools.product(cases, args.threads), 1):
        samples = {group: [] for group in MODES}
        records, rss = {}, {group: [] for group in MODES}
        order = list(MODES)
        random.Random(case_id).shuffle(order)
        for round_id in range(args.rounds):
            completed += 1
            progress(completed, total, f"{case['pattern']} hidden={case['hidden']} tokens={case['tokens']} past={case['past']} threads={threads}")
            for group in order[round_id % 3:] + order[:round_id % 3]:
                name = f"transformer-{case_id:04}-{group}-{round_id}"
                metadata = run([builds[group] / "bin/test-cpu-fusion", "transformer-bench", "--mode", MODES[group],
                                *transformer_arguments(case), "--threads", threads, "--repeats", args.repeats,
                                "--iterations", args.iterations, "--max-mib", args.max_mib, "--output", raw / f"{name}.json"],
                               logs / f"{name}.log", environments[group], measure=True)
                record = json.loads((raw / f"{name}.json").read_text())
                samples[group].extend(record["samples_us"])
                records[group] = record
                if metadata["peak_rss_kib"] is not None:
                    rss[group].append(metadata["peak_rss_kib"])
                for segment in record["segments"]:
                    profile_rows.append({"case": case_id, "group": group, "round": round_id, "threads": threads, **segment})
        for group, record in records.items():
            error = record["correctness"]
            rows.append({"case": case_id, "group": group, **case, "stage": "decode" if case["tokens"] == 1 else "prefill",
                         "threads": threads, "samples": len(samples[group]), **describe(samples[group]), **error["plan"],
                         "nmse": error["nmse"], "max_abs": error["max_abs"], "max_rel": error["max_rel"],
                         "buffer_bytes": record["buffer_bytes"], "peak_rss_kib": max(rss[group]) if rss[group] else None})
        write_csv(out / "transformer.csv", rows)
        write_csv(out / "segments.csv", profile_rows)
    return rows


def progress(step, total, message):
    print(f"[{step}/{total}] {message}", flush=True)


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def integers(text):
    values = list(dict.fromkeys(int(v) for v in text.split(",")))
    if not values or any(v <= 0 or v > 1048576 for v in values):
        raise argparse.ArgumentTypeError("列表必须包含 1..1048576 的整数")
    return values


def run(command, log, env=None, measure=False, stdout_path=None):
    command = [str(x) for x in command]
    child_env = {k: v for k, v in os.environ.items() if not k.startswith("LLAMA_ARG_")}
    child_env.update(env or {})
    child_env["LC_ALL"] = "C"
    child_env["OMP_DYNAMIC"] = "FALSE"
    metadata = {"command": command, "env": env or {}, "loadavg_before": os.getloadavg()}
    rss_log = log.with_suffix(".time")
    measured_command = command
    if measure and Path("/usr/bin/time").is_file():
        measured_command = ["/usr/bin/time", "-v", "-o", str(rss_log), *command]
    start = time.monotonic()
    with log.open("w") as stream:
        if stdout_path is None:
            result = subprocess.run(measured_command, cwd=ROOT, env=child_env, stdout=stream, stderr=subprocess.STDOUT)
        else:
            with stdout_path.open("w") as stdout:
                result = subprocess.run(measured_command, cwd=ROOT, env=child_env, stdout=stdout, stderr=stream)
    metadata.update(seconds=time.monotonic() - start, exit_code=result.returncode, peak_rss_kib=None, loadavg_after=os.getloadavg())
    if rss_log.exists():
        for line in rss_log.read_text().splitlines():
            if "Maximum resident set size" in line:
                metadata["peak_rss_kib"] = int(line.rsplit(":", 1)[1])
    write_json(log.with_suffix(".command.json"), metadata)
    if result.returncode:
        raise RuntimeError(f"命令失败（{result.returncode}），日志：{log}")
    return metadata


def describe(values):
    if not values or any(not math.isfinite(v) or v <= 0 for v in values):
        raise ValueError("测量样本为空或包含无效耗时")
    ordered = sorted(values)
    return {"mean_us": statistics.mean(values), "median_us": statistics.median(values),
            "p95_us": ordered[math.ceil(len(values) * 0.95) - 1],
            "stddev_us": statistics.stdev(values) if len(values) > 1 else 0.0}


def write_csv(path, rows):
    if rows:
        with path.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def record_toolchains(out, builds):
    configurations = {}
    for group in ("B", "C"):
        for path in builds[group].glob("CMakeFiles/*/CMake*Compiler.cmake"):
            destination = out / "toolchain" / group / path.parent.name / path.name
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, destination)
        commands = json.loads((builds[group] / "compile_commands.json").read_text())
        configurations[group] = {}
        for source in ("ggml-cpu.c", "binary-ops.cpp"):
            entry = next(item for item in commands if Path(item["file"]).name == source)
            arguments = shlex.split(entry["command"])
            configurations[group][source] = [arguments[0], *(arg for arg in arguments[1:]
                if arg.startswith(("-D", "-O", "-m", "-f", "-std=")) and arg != "-DGGML_CPU_GENERATED_FUSION")]
    write_json(out / "compile-comparison.json", configurations)
    if configurations["B"] != configurations["C"]:
        raise ValueError("两组 CPU 编译参数不一致，请检查 compile-comparison.json 或使用新的 --build-dir")


def main():
    allowed = sorted(os.sched_getaffinity(0))
    default_threads = sorted({n for n in (1, 2, 4, 8, 10, 16, len(allowed)) if n <= len(allowed)})
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "build-cpu-fusion" / time.strftime("%Y%m%d-%H%M%S"))
    parser.add_argument("--build-dir", type=Path, help="可选的 CMake 缓存目录，默认位于本次输出目录内")
    parser.add_argument("--model", type=Path, help="可选的本地 GGUF；同时测量 Prefill 和 Decode")
    parser.add_argument("--suite", choices=("transformer", "chains", "all"), default="transformer")
    parser.add_argument("--transformer-patterns", default=",".join(TRANSFORMER_PATTERNS))
    parser.add_argument("--hidden-sizes", type=integers, default=[256, 768])
    parser.add_argument("--tokens", type=integers, default=[1, 32, 128])
    parser.add_argument("--past", type=integers, default=[128, 512], help="单 token 注意力的历史 KV 长度")
    parser.add_argument("--heads", type=int, default=8)
    parser.add_argument("--ffn-multiplier", type=int, default=4)
    parser.add_argument("--threads", type=integers, default=default_threads)
    parser.add_argument("--model-threads", type=integers, help="真实模型的线程扫描，默认与 --threads 相同")
    parser.add_argument("--widths", type=integers, default=[256, 1024, 4096])
    parser.add_argument("--rows", type=integers, default=[1, len(allowed), 4 * len(allowed), 2048])
    parser.add_argument("--lengths", type=integers, default=[2, 4, 8, 16])
    parser.add_argument("--patterns", default="rms,elementwise,silu")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--iterations", type=int, default=10)
    parser.add_argument("--rounds", type=int, default=3, help="Transformer 子图和真实模型每组轮数，三轮轮换顺序")
    parser.add_argument("--prefill", type=int, default=128)
    parser.add_argument("--decode", type=int, default=32)
    parser.add_argument("--max-mib", type=int, default=1024, help="单个合成用例的内存预算")
    parser.add_argument("--jobs", type=int, default=min(8, len(allowed)))
    parser.add_argument("--openmp", choices=("ON", "OFF"), default="ON")
    args = parser.parse_args()
    if args.model_threads is None:
        args.model_threads = args.threads
    if sys.prefix == sys.base_prefix:
        parser.error("请使用项目 .venv：bash scripts/run-cpu-fusion.sh")
    if any(t > min(len(allowed), 512) for t in [*args.threads, *args.model_threads]):
        parser.error("线程数超过当前进程可用 CPU 数或 GGML 上限")
    if any(n < 2 or n > 16 for n in args.lengths):
        parser.error("本实验夹具支持 2..16 节点的链")
    patterns = list(dict.fromkeys(args.patterns.split(",")))
    if any(p not in ("rms", "elementwise", "silu") for p in patterns):
        parser.error("pattern 必须是 rms、elementwise 或 silu")
    if any(p not in TRANSFORMER_PATTERNS for p in args.transformer_patterns.split(",")):
        parser.error("未知 Transformer 子图类型")
    if args.heads < 1 or args.ffn_multiplier < 1 or any(h % args.heads or (h // args.heads) % 2 for h in args.hidden_sizes):
        parser.error("hidden 必须能整除 heads，head_dim 必须为偶数，FFN 倍数必须为正")
    if any(h * args.ffn_multiplier > 1048576 for h in args.hidden_sizes):
        parser.error("FFN 宽度超过测试入口上限")
    if min(args.repeats, args.iterations, args.rounds, args.prefill, args.decode, args.max_mib, args.jobs) < 1:
        parser.error("次数、token 数和内存预算必须为正数")
    if args.model:
        args.model = args.model.resolve(strict=True)
    transformer_cases, transformer_skipped = transformer_configurations(args)
    if args.suite != "chains" and not transformer_cases:
        parser.error("Transformer 配置均超过内存预算")
    for tool in ("cmake", "git", "lscpu", *(["gdb"] if args.model else [])):
        if not shutil.which(tool):
            parser.error(f"缺少工具：{tool}")
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    logs = out / "logs"
    logs.mkdir()
    raw = out / "raw"
    raw.mkdir()
    build = args.build_dir.resolve() if args.build_dir else out / "build"
    builds = {"A": build / "generated", "B": build / "manual", "C": build / "generated"}
    environments = {group: {"GGML_CPU_DISABLE_FUSION": "1" if group == "A" else "0"} for group in MODES}
    settings = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    settings.update(cpu_affinity=allowed, platform=platform.platform(), python=sys.executable,
                    groups={"A": "全部计划融合关闭", "B": "仅人工融合", "C": "生成融合与原生调用，允许人工及普通回退"},
                    timing="复用执行计划与线程池；预热 3 次；每个合成样本为 iterations 次执行的平均耗时；计时区不含数值验证和命中计数",
                    accounting="屏障与中间读写为执行计划理论值；未测 DRAM 流量或各项独立耗时")
    write_json(out / "settings.json", settings)
    write_json(out / "transformer-cases.json", {"cases": transformer_cases, "skipped": transformer_skipped})
    replay = ["bash", str(ROOT / "scripts/run-cpu-fusion.sh"), *sys.argv[1:]]
    (out / "reproduce.sh").write_text("#!/usr/bin/env bash\n# 用法：bash reproduce.sh --output 新目录\nset -euo pipefail\n" + shlex.join(replay) + ' "$@"\n')
    run(["git", "diff", "HEAD", "--binary"], out / "worktree.patch")
    run(["git", "rev-parse", "HEAD"], out / "commit.txt")
    run(["lscpu"], out / "cpu.txt")
    run(["cmake", "--version"], out / "cmake.txt")
    # 保存未提交文件，保证新增测试及编排脚本同样可追溯。
    for name in ("tests/test-cpu-fusion.cpp", "tests/test-numeric.h", "tests/test-fusion-graph.h", "tests/test-transformer-graph.h",
                 "tests/test-fusion-compiler.py", "ggml/src/ggml-cpu/fusion/compiler/analysis.py",
                 "scripts/run-cpu-fusion.sh", "scripts/fusion/experiment.py", "scripts/fusion/probe.py"):
        destination = out / "source" / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / name, destination)

    progress(1, 6, "构建人工基线及图采集入口")
    cmake_args = ["-DCMAKE_BUILD_TYPE=RelWithDebInfo", "-DCMAKE_EXPORT_COMPILE_COMMANDS=ON", "-DGGML_NATIVE=ON",
                  "-DGGML_CPU=ON", "-DGGML_BACKEND_DL=OFF", "-DGGML_CUDA=OFF", "-DGGML_VULKAN=OFF",
                  "-DGGML_BLAS=OFF", "-DGGML_LTO=OFF", "-DLLAMA_BUILD_TESTS=ON", "-DLLAMA_BUILD_TOOLS=ON",
                  "-DLLAMA_BUILD_SERVER=OFF", "-DLLAMA_OPENSSL=OFF", "-DLLAMA_CPU_FUSION_TEST_FIXTURES=ON", f"-DGGML_OPENMP={args.openmp}",
                  f"-DPython3_EXECUTABLE={sys.executable}"]
    run(["cmake", "-S", ROOT, "-B", builds["B"], *cmake_args, "-DGGML_CPU_GENERATED_FUSION=OFF", "-DGGML_CPU_FUSION_IR="], logs / "configure-B.log")
    targets = ["test-cpu-fusion", "test-backend-ops"]
    if args.model:
        targets += ["test-export-graph-ops", "llama-bench"]
    run(["cmake", "--build", builds["B"], "--target", *targets, "-j", args.jobs], logs / "build-B.log", measure=True)
    run([builds["B"] / "bin/test-cpu-fusion", "export", "--output", out / "synthetic-graph.json"], logs / "export-synthetic.log")
    snapshot = json.loads((out / "synthetic-graph.json").read_text())
    run([builds["B"] / "bin/test-cpu-fusion", "transformer-export", "--output", out / "transformer-fixtures.json"], logs / "export-transformer-fixtures.log")
    snapshot["graphs"].extend(json.loads((out / "transformer-fixtures.json").read_text())["graphs"])
    for index, case in enumerate(transformer_cases):
        path = raw / f"graph-transformer-{index:04}.json"
        run([builds["B"] / "bin/test-cpu-fusion", "transformer-export", *transformer_arguments(case),
             "--max-mib", args.max_mib, "--output", path], logs / f"export-transformer-{index:04}.log")
        snapshot["graphs"].extend(json.loads(path.read_text())["graphs"])
    if args.model:
        run([builds["B"] / "bin/test-export-graph-ops", "-m", args.model, "-ngl", "0", "-c", max(512, args.prefill + args.decode),
             "-b", args.prefill, "-ub", args.prefill, "-np", "1", "--fusion-graph", "-o", out / "model-graph.json"], logs / "export-model.log")
        snapshot["graphs"].extend(json.loads((out / "model-graph.json").read_text())["graphs"])
        digest = hashlib.sha256()
        with args.model.open("rb") as stream:
            for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                digest.update(chunk)
        write_json(out / "model.json", {"path": str(args.model), "bytes": args.model.stat().st_size, "sha256": digest.hexdigest()})
    write_json(out / "graph.json", snapshot)
    progress(2, 6, "通过真实图快照发现候选并编译生成内核")
    run([sys.executable, COMPILER, "discover", "--graph", out / "graph.json", "--output", out / "fusion-ir.json"], logs / "discover.log")
    compiled = json.loads((out / "fusion-ir.json").read_text())
    write_json(out / "graph-analysis.json", {"capabilities": compiled["capabilities"], "graphs": compiled["analysis"]})
    run(["cmake", "-S", ROOT, "-B", builds["C"], *cmake_args, "-DGGML_CPU_GENERATED_FUSION=ON",
         f"-DGGML_CPU_FUSION_IR={out / 'fusion-ir.json'}"], logs / "configure-C.log")
    run(["cmake", "--build", builds["C"], "--target", *targets, "-j", args.jobs], logs / "build-C.log", measure=True)
    for group in ("B", "C"):
        shutil.copy2(builds[group] / "CMakeCache.txt", out / f"CMakeCache-{group}.txt")
        shutil.copy2(builds[group] / "compile_commands.json", out / f"compile-commands-{group}.json")
    record_toolchains(out, builds)
    generated = builds["C"] / "ggml/src/ggml-cpu-generated"
    for name in ("fusion-loop-ir.json", "fusion-kernels.inc"):
        shutil.copy2(generated / name, out / name)

    progress(3, 6, "验证数值、实际调用、非法条件回退及参考路径")
    run([sys.executable, ROOT / "tests/test-fusion-compiler.py"], logs / "compiler-tests.log")
    for group, mode in MODES.items():
        for threads in sorted({1, max(args.threads)}):
            run([builds[group] / "bin/test-cpu-fusion", "test", "--mode", mode, "--threads", threads,
                 "--output", raw / f"tests-{group}-{threads}.json"], logs / f"tests-{group}-{threads}.log", environments[group])
            run([builds[group] / "bin/test-cpu-fusion", "transformer-test", "--mode", mode, "--threads", threads,
                 "--output", raw / f"transformer-tests-{group}-{threads}.json"], logs / f"transformer-tests-{group}-{threads}.log", environments[group])
        run([builds[group] / "bin/test-backend-ops", "test", "-b", "CPU", "-o",
             "RMS_NORM_MUL_ADD,SILU_MUL,ADD_ADD,NORM,SCALE,GELU,GELU_ERF,GELU_QUICK,RELU,TANH,SIGMOID,SUB,DIV,SQR,SQRT"],
            logs / f"backend-{group}.log", {**environments[group], "TEST_ARG_HARDWARE_CONCURRENCY": str(max(args.threads)), "TEST_ARG_PARALLEL_WORKERS": "1"})
    for threads in args.threads:
        run([builds["B"] / "bin/test-cpu-fusion", "barrier", "--threads", threads,
             "--output", raw / f"barrier-{threads}.json"], logs / f"barrier-{threads}.log", environments["B"])

    progress(4, 6, "扫描合成图；每个配置交替安排三组，原始样本逐项保存")
    combinations = list(itertools.product(patterns, args.widths, args.rows, args.lengths, args.threads)) if args.suite != "transformer" else []
    rows, skipped = [], []
    rng = random.Random(1234)
    for index, (pattern, width, nrows, length, threads) in enumerate(combinations, 1):
        estimate = width * nrows * 4 * (length + 6) + 1024 * 1024
        if estimate > args.max_mib * 1024 * 1024:
            skipped.append({"pattern": pattern, "width": width, "rows": nrows, "length": length, "threads": threads, "estimated_bytes": estimate})
            continue
        groups = list(MODES)
        rng.shuffle(groups)
        progress(index, len(combinations), f"{pattern} width={width} rows={nrows} length={length} threads={threads} order={''.join(groups)}")
        for group in groups:
            name = f"synthetic-{index:04}-{group}"
            metadata = run([builds[group] / "bin/test-cpu-fusion", "bench", "--mode", MODES[group], "--pattern", pattern,
                            "--width", width, "--rows", nrows, "--length", length, "--threads", threads,
                            "--repeats", args.repeats, "--iterations", args.iterations, "--max-mib", args.max_mib,
                            "--output", raw / f"{name}.json"], logs / f"{name}.log", environments[group], measure=True)
            record = json.loads((raw / f"{name}.json").read_text())
            info = record["correctness"]["plan"]
            rows.append({"case": index, "group": group, "pattern": pattern, "width": width, "rows": nrows, "length": length,
                         "threads": threads, **describe(record["samples_us"]), **info,
                         "buffer_bytes": record["buffer_bytes"], "peak_rss_kib": metadata["peak_rss_kib"]})
        write_csv(out / "synthetic.csv", rows)
    write_json(out / "skipped.json", skipped)
    if args.suite != "transformer" and not rows:
        raise ValueError("所有合成配置均超过内存预算")
    transformer_rows = run_transformers(args, transformer_cases, builds, environments, out, raw, logs)

    progress(5, 6, "真实模型独立命中诊断及 Prefill / Decode 三组对照" if args.model else "本次未指定真实模型")
    model_rows = []
    if args.model:
        samples = {}
        peak_rss = {}
        for group in MODES:
            probe_env = {**environments[group], "FUSION_PROBE_OUTPUT": str(raw / f"model-plan-{group}.json"),
                         "FUSION_PROBE_IR": str(out / "fusion-loop-ir.json"), "FUSION_PROBE_MODE": MODES[group]}
            run(["gdb", "-q", "-nx", "-batch", "-ex", f"source {ROOT / 'scripts/fusion/probe.py'}", "--args",
                 builds[group] / "bin/llama-bench", "-m", args.model, "-ngl", "0", "-p", args.prefill, "-n", args.decode,
                 "-b", args.prefill, "-ub", args.prefill, "-t", "1", "-r", "1", "-o", "json"], logs / f"model-probe-{group}.log", probe_env)
        for round_id in range(args.rounds):
            order = list(MODES)
            order = order[round_id % 3:] + order[:round_id % 3]
            for group in order:
                for threads in args.model_threads:
                    name = f"model-{group}-{threads}-{round_id}"
                    progress(round_id + 1, args.rounds, f"真实模型 {group} threads={threads}")
                    # stdout 专供 llama-bench JSON，stderr 和进程峰值内存独立保存。
                    command = [str(builds[group] / "bin/llama-bench"), "-m", str(args.model), "-ngl", "0", "-p", str(args.prefill),
                               "-n", str(args.decode), "-b", str(args.prefill), "-ub", str(args.prefill), "-t", str(threads),
                               "-r", str(args.repeats), "-o", "json"]
                    metadata = run(command, logs / f"{name}.log", environments[group], measure=True, stdout_path=raw / f"{name}.json")
                    peak_rss.setdefault((group, threads), []).append(metadata["peak_rss_kib"])
                    records = json.loads((raw / f"{name}.json").read_text())
                    expected = {(args.prefill, 0), (0, args.decode)}
                    seen = set()
                    for record in records:
                        key = (record["n_prompt"], record["n_gen"])
                        if key not in expected or key in seen or record["n_threads"] != threads or record["n_gpu_layers"] != 0 or len(record["samples_ns"]) != args.repeats:
                            raise ValueError(f"模型测量配置不一致：{name}")
                        seen.add(key)
                        samples.setdefault((group, threads, *key), []).extend(v / 1000 for v in record["samples_ns"])
                    if seen != expected:
                        raise ValueError(f"模型测量配置缺失：{name}")
        for (group, threads, pp, tg), values in sorted(samples.items()):
            measured_rss = [v for v in peak_rss[group, threads] if v is not None]
            model_rows.append({"group": group, "threads": threads, "stage": "prefill" if pp else "decode", "tokens": pp + tg,
                               "samples": len(values), **describe(values), "mean_tokens_s": statistics.mean((pp + tg) * 1e6 / v for v in values),
                               "process_peak_rss_kib": max(measured_rss) if measured_rss else None})
        write_csv(out / "model.csv", model_rows)

    progress(6, 6, f"实验完成：{out}")
    print(f"合成配置 {len(rows) // 3} 个，超出内存预算跳过 {len(skipped)} 个；完整样本见 raw/。", flush=True)
    print(f"Transformer 配置 {len(transformer_rows) // 3} 个；transformer.csv 包含延迟和精度，segments.csv 为独立执行段诊断。", flush=True)
    if rows:
        print("synthetic.csv 同时报告三组延迟、计划构建、实际命中和理论访存/屏障变化。", flush=True)
    print("理论读写节省不等于 DRAM 流量；计时差包含向量化、缓存、调度和同步的共同作用。", flush=True)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as error:
        sys.exit(str(error))

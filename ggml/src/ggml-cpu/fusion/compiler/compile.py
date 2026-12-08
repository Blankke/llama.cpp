#!/usr/bin/env python3
"""离线融合编译器，仅依赖标准库。先 source .venv/bin/activate 并用 which python 确认解释器。

用法：python ggml/src/ggml-cpu/fusion/compiler/compile.py discover --graph build/graph.json --output build/fusion-ir.json
      python ggml/src/ggml-cpu/fusion/compiler/compile.py emit --ir build/fusion-ir.json --output build/fusion-kernels.inc --lowered build/fusion-loop-ir.json
"""

import argparse
import json
from pathlib import Path
import sys

from codegen import emit
from discover import discover


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    discovery = commands.add_parser("discover")
    discovery.add_argument("--graph", required=True)
    discovery.add_argument("--output", required=True)
    generation = commands.add_parser("emit")
    generation.add_argument("--ir", required=True)
    generation.add_argument("--output", required=True)
    generation.add_argument("--lowered", required=True)
    args = parser.parse_args()
    if sys.prefix == sys.base_prefix:
        parser.error("请在项目虚拟环境中运行融合编译器")
    try:
        source = args.graph if args.command == "discover" else args.ir
        print("[1/3] 读取输入", flush=True)
        document = json.loads(Path(source).read_text(encoding="utf-8"))
        print("[2/3] 分析依赖与构造 IR" if args.command == "discover" else "[2/3] 校验、降级与优化 IR", flush=True)
        if args.command == "discover":
            result = discover(document)
            write_json(args.output, result)
            print(f"[3/3] 已写出 {len(result['fusions'])} 种 Fusion IR", flush=True)
        else:
            code, lowered = emit(document)
            Path(args.output).write_text(code, encoding="utf-8")
            write_json(args.lowered, lowered)
            calls = sum("native_call" in item for item in lowered["kernels"])
            print(f"[3/3] 已生成 {len(lowered['kernels']) - calls} 个融合内核及 {calls} 个原生调用适配器", flush=True)
    except (ValueError, KeyError, TypeError, OSError) as error:
        parser.exit(1, f"融合编译失败：{error}\n")


if __name__ == "__main__":
    main()

"""真实模型的独立 GDB 诊断；由 run-cpu-fusion.sh 自动调用。

用法：设置 FUSION_PROBE_OUTPUT、FUSION_PROBE_IR、FUSION_PROBE_MODE 后，
gdb -q -nx -batch -ex 'source scripts/fusion/probe.py' --args build/bin/llama-bench ...
只统计执行计划及首次内核调用，不将调试耗时用于性能结论。
"""

import json
import os
from pathlib import Path
from typing import TypedDict

# GDB 的内嵌解释器提供此模块。
import gdb  # ty: ignore[import-not-found]


class ProbeReport(TypedDict):
    graph_invocations: int
    planned_generated_calls: int
    planned_manual_calls: int
    planned_native_calls: int
    planned_ordinary_nodes: int
    planned_empty_nodes: int
    ordinary_ops: dict[str, int]
    planned_barriers_elided: int
    observed_kernel_kinds: list[str]
    errors: list[str]
    ok: bool


gdb.execute("set pagination off")
gdb.execute("set confirm off")
gdb.execute("set breakpoint pending on")
gdb.execute("set print thread-events off")
gdb.execute("set debuginfod enabled off")
mode = os.environ["FUSION_PROBE_MODE"]
names = [entry["kernel"] for entry in json.loads(Path(os.environ["FUSION_PROBE_IR"]).read_text())["kernels"]]
report: ProbeReport = {"graph_invocations": 0, "planned_generated_calls": 0, "planned_manual_calls": 0,
                       "planned_native_calls": 0,
                       "planned_ordinary_nodes": 0, "planned_empty_nodes": 0, "ordinary_ops": {}, "planned_barriers_elided": 0, "observed_kernel_kinds": [], "errors": [], "ok": False}


class KernelProbe(gdb.Breakpoint):
    def stop(self):
        report["observed_kernel_kinds"].append(self.location)
        self.enabled = False
        return False


class PlanProbe(gdb.Breakpoint):
    def stop(self):
        try:
            frame = gdb.newest_frame()
            graph = frame.read_var("cgraph").dereference()
            fusion = frame.read_var("fusion").dereference()
            report["graph_invocations"] += 1
            ordinary = 0
            for i in range(int(graph["n_nodes"])):
                node = graph["nodes"][i].dereference()
                if int(node["flags"]) & 16 and str(node["op"]) not in {
                    "GGML_OP_NONE", "GGML_OP_VIEW", "GGML_OP_RESHAPE", "GGML_OP_PERMUTE", "GGML_OP_TRANSPOSE"
                }:
                    ordinary += 1
                    if any(int(node["ne"][dim]) == 0 for dim in range(4)):
                        report["planned_empty_nodes"] += 1
                    op = str(node["op"])
                    report["ordinary_ops"][op] = report["ordinary_ops"].get(op, 0) + 1
            for i in range(int(fusion["count"])):
                step = fusion["steps"][i]
                length = int(step["last"]) - int(step["first"]) + 1
                ordinary -= length
                for index in range(int(step["first"]), int(step["last"]) + 1):
                    op = str(graph["nodes"][index].dereference()["op"])
                    report["ordinary_ops"][op] -= 1
                report["planned_barriers_elided"] += length - 1
                if str(step["kind"]) == "GGML_CPU_FUSION_NATIVE_CALL":
                    report["planned_native_calls"] += 1
                elif str(step["kind"]) == "GGML_CPU_FUSION_GENERATED":
                    report["planned_generated_calls"] += 1
                else:
                    report["planned_manual_calls"] += 1
            report["planned_ordinary_nodes"] += ordinary
        except Exception as error:
            report["errors"].append(str(error))
        return False


PlanProbe("ggml_cpu_compute_with_fusion_plan", internal=True)
KernelProbe("ggml_cpu_run_manual_rms_mul", internal=True)
if mode == "auto":
    for name in names:
        KernelProbe(name, internal=True)
print("[1/2] 运行独立命中诊断", flush=True)
gdb.execute("run")
exit_code = gdb.parse_and_eval("$_exitcode")
observed = report["observed_kernel_kinds"]
ok = exit_code.type.code != gdb.TYPE_CODE_VOID and int(exit_code) == 0 and not report["errors"] and report["graph_invocations"] > 0
if mode == "off":
    ok = ok and not observed and report["planned_generated_calls"] == 0 and report["planned_manual_calls"] == 0 and report["planned_native_calls"] == 0
elif mode == "manual":
    ok = ok and "ggml_cpu_run_manual_rms_mul" in observed and report["planned_generated_calls"] == 0 and report["planned_native_calls"] == 0
else:
    ok = ok and any(name.startswith("kernel_") for name in observed) and report["planned_generated_calls"] > 0
report["ok"] = bool(ok)
Path(os.environ["FUSION_PROBE_OUTPUT"]).write_text(json.dumps(report, indent=2) + "\n")
print("[2/2] 已保存计划统计及实际内核命中", flush=True)
gdb.execute("quit 0" if ok else "quit 1")

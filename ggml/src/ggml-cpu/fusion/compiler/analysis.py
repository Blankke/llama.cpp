"""全图计算模式与执行能力分析；用法：compile.py discover 自动将结果写入 Fusion IR。

节点调用保留 GGML 的类型、布局和工作区语义；只有 generated 区域省略中间存储。
"""

from collections import Counter
from math import prod

from ir import OPS


PATTERNS = {
    "elementwise": "ADD ADD1 SUB MUL DIV SQR SQRT LOG SCALE ABS SGN NEG STEP TANH ELU RELU SIGMOID GELU GELU_ERF GELU_QUICK SILU EXP SOFTPLUS CLAMP",
    "reduction": "NORM RMS_NORM L2_NORM GROUP_NORM SOFT_MAX SUM SUM_ROWS MEAN ARGMAX",
    "matrix": "MUL_MAT MUL_MAT_ID OUT_PROD",
    "layout": "VIEW RESHAPE PERMUTE TRANSPOSE CONT",
    "indexing": "GET_ROWS GET_ROWS_BACK SET_ROWS CONCAT REPEAT REPEAT_BACK CPY DUP SET ACC FILL",
    "composite": "ROPE GLU FLASH_ATTN_EXT DIAG_MASK_INF DIAG_MASK_ZERO SSM_CONV GATED_DELTA_NET",
}
KINDS = {op: kind for kind, ops in PATTERNS.items() for op in ops.split()}
METADATA = {"VIEW", "RESHAPE", "PERMUTE", "TRANSPOSE", "NONE"}
NATIVE_UNARY = {op for op, (_, backend_op, _) in OPS.items() if backend_op == "GGML_OP_UNARY"} | {"ABS", "SGN", "STEP", "ELU", "EXP", "SOFTPLUS"}


def valid_native_call(call):
    op, unary = call["op"], call["unary"]
    return unary in NATIVE_UNARY if op == "UNARY" else op in KINDS and op not in NATIVE_UNARY | METADATA and unary is None


def operation(tensor):
    return tensor.get("unary") if tensor["op"] == "UNARY" else tensor["op"]


def native_call(tensor):
    op = operation(tensor)
    if op not in KINDS or tensor["op"] in METADATA:
        return None
    return {"op": tensor["op"], "unary": op if tensor["op"] == "UNARY" else None}


def eligibility(tensor):
    op = operation(tensor)
    if tensor["op"] in METADATA:
        return "metadata"
    if tensor["empty"] or not tensor["compute"]:
        return "inactive"
    if op not in OPS:
        return "native_kernel" if op in KINDS else "unknown_operator"
    if tensor["dtype"] != "f32":
        return "dtype"
    if not tensor["contiguous"]:
        return "layout"
    return "generated_candidate"


def scan_graph(graph):
    tensors = {t["id"]: t for t in graph["tensors"]}
    if len(tensors) != len(graph["tensors"]):
        raise ValueError("图快照包含重复的张量编号")
    records = []
    for index, tid in enumerate(graph["nodes"]):
        t = tensors[tid]
        sources = [tensors[src] for src in t["src"] if src != -1]
        op = operation(t)
        if op == "MUL_MAT" and len(sources) < 2:
            raise ValueError("MUL_MAT 缺少矩阵输入")
        category = "metadata" if t["op"] == "NONE" else KINDS.get(op, "unknown")
        if t["op"] in ("CPY", "CONT", "DUP") and sources and sources[0]["dtype"] != t["dtype"]:
            category = "conversion"
        records.append({
            "index": index, "id": tid, "op": op, "name": t["name"], "category": category,
            "execution": eligibility(t), "shape": t["shape"], "strides": t["strides"], "dtype": t["dtype"],
            "inputs": [s["id"] for s in sources], "uses": t["uses"], "output": t["output"],
            "empty": t["empty"], "compute": t["compute"],
            "view_src": t["view_src"], "view_offset": t.get("view_offset", 0),
            "logical_output_bytes": 0 if t["op"] in METADATA else t.get("nbytes"),
            "matmul_flops": 2 * sources[0]["shape"][0] * prod(t["shape"]) if op == "MUL_MAT" else None,
        })
    return {"stage": graph["stage"], "categories": dict(Counter(t["category"] for t in records)),
            "execution": dict(Counter(t["execution"] for t in records)), "nodes": records}


def capabilities():
    return [{"op": op, "category": kind, "execution": "generated" if op in OPS else
             "metadata" if op in METADATA else "native_call"} for op, kind in sorted(KINDS.items())]

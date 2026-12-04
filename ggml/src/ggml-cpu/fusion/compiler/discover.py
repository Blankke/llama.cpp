"""从 GGML 图快照发现候选并构建 Fusion IR；用法：由 compile.py discover 调用。"""

from ir import Binding, Fusion, Input, Node, OPS, Output, Parameter, validate


def operation(tensor):
    return tensor.get("unary") if tensor["op"] == "UNARY" else tensor["op"]


def supported(tensor):
    return (tensor["dtype"] == "f32" and tensor["contiguous"] and not tensor["empty"]
            and tensor["compute"] and operation(tensor) in OPS)


def make_ir(chain, tensors):
    internal = {t["id"]: f"v{i}" for i, t in enumerate(chain)}
    inputs = {}
    nodes = []
    shape = chain[-1]["shape"]
    for i, tensor in enumerate(chain):
        op = operation(tensor)
        args = []
        for slot, tid in enumerate(tensor["src"][:OPS[op][0]]):
            if tid in internal:
                args.append(internal[tid])
                continue
            src = tensors[tid]
            if src["dtype"] != "f32" or not src["contiguous"] or src["empty"]:
                raise ValueError("外部输入类型或布局不支持")
            if src["shape"] == shape:
                index_map = "identity"
            elif src["shape"] == [shape[0], 1, 1, 1]:
                index_map = "row"
            else:
                raise ValueError("广播方式不支持")
            if tid not in inputs:
                inputs[tid] = Input(f"x{len(inputs)}", Binding(i, slot), index_map)
            args.append(inputs[tid].id)
        parameters = {"epsilon": Parameter(i)} if op == "RMS_NORM" else {}
        nodes.append(Node(f"v{i}", op, tuple(args), i, parameters=parameters))
    ir = Fusion(tuple(inputs.values()), tuple(nodes), Output(nodes[-1].id, len(nodes) - 1))
    validate(ir)
    return ir


def discover(snapshot):
    if snapshot.get("format") != "ggml-fusion-graph" or snapshot.get("version") != 1:
        raise ValueError("无效的 GGML 图快照格式")
    candidates = {}
    stats = []
    for graph in snapshot["graphs"]:
        tensors = {t["id"]: t for t in graph["tensors"]}
        nodes = [tensors[tid] for tid in graph["nodes"]]
        found = 0
        for first in range(len(nodes)):
            chain = []
            for node in nodes[first:first + 31]:
                if not supported(node):
                    break
                if chain:
                    prev = chain[-1]
                    if (prev["uses"] != 1 or prev["output"] or prev["view_src"] != -1
                            or prev["id"] not in node["src"] or node["shape"] != prev["shape"]):
                        break
                chain.append(node)
                if len(chain) < 2:
                    continue
                try:
                    ir = make_ir(chain, tensors)
                except ValueError:
                    break
                key = ir.key()
                if key not in candidates:
                    candidates[key] = {"ir": ir.to_dict(), "occurrences": []}
                candidates[key]["occurrences"].append({
                    "stage": graph["stage"], "first": first, "count": len(chain),
                    "shape": node["shape"], "names": [t["name"] for t in chain],
                })
                found += 1
        stats.append({"stage": graph["stage"], "nodes": len(nodes), "candidates": found})
    return {"format": "fusion-ir", "version": 1, "graphs": stats, "fusions": list(candidates.values())}

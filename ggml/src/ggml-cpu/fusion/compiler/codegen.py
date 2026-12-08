"""循环 IR 生成 C 内核及注册描述；用法：由 compile.py emit 调用。"""

import hashlib

from ir import Fusion, OPS
from lower import lower
from analysis import valid_native_call


SCALAR_RULES = {
    "add": lambda a: f"{a[0]} + {a[1]}",
    "mul": lambda a: f"{a[0]} * {a[1]}",
    "sub": lambda a: f"{a[0]} - {a[1]}",
    "div": lambda a: f"{a[0]} / {a[1]}",
    "sqr": lambda a: f"{a[0]} * {a[0]}",
    "sqrt": lambda a: f"sqrtf({a[0]})",
    "neg": lambda a: f"-{a[0]}",
    "relu": lambda a: f"({a[0]} > 0.0f ? {a[0]} : 0.0f)",
    "tanh": lambda a: f"tanhf({a[0]})",
    "sigmoid": lambda a: f"1.0f / (1.0f + expf(-{a[0]}))",
    "gelu": lambda a: f"fusion_gelu_f32({a[0]})",
    "gelu_erf": lambda a: f"0.5f * {a[0]} * (1.0f + erff({a[0]} * SQRT_2_INV))",
    "gelu_quick": lambda a: f"fusion_gelu_quick_f32({a[0]})",
    "silu": lambda a: f"ggml_silu_f32({a[0]})",
    "normalize": lambda a: f"({a[0]} - mean_{a[1]}) * {a[1]}",
    "scale": lambda a: f"{a[0]} * {a[1]} + {a[2]}",
}


def emit_rms_scale(reduction, names, pointers):
    name = names[reduction.id]
    x = pointers[reduction.input]
    return [f"        double sum_{name} = 0.0;",
            "        for (int64_t col = 0; col < width; ++col) {",
            f"            sum_{name} += (double) ({x}[col] * {x}[col]);",
            "        }",
            f"        const float {name} = 1.0f / sqrtf((float) (sum_{name} / width) + eps_{name});"]


def emit_norm_scale(reduction, names, pointers):
    name, x = names[reduction.id], pointers[reduction.input]
    return [f"        double sum_{name} = 0.0;",
            "        for (int64_t col = 0; col < width; ++col) {",
            f"            sum_{name} += (double) {x}[col];",
            "        }",
            f"        const float mean_{name} = (float) sum_{name} / width;",
            f"        double variance_{name} = 0.0;",
            "        for (int64_t col = 0; col < width; ++col) {",
            f"            const float centered = {x}[col] - mean_{name};",
            f"            variance_{name} += (double) (centered * centered);",
            "        }",
            f"        const float {name} = 1.0f / sqrtf((float) (variance_{name} / width) + eps_{name});"]


REDUCTION_RULES = {"rms_scale": emit_rms_scale, "norm_scale": emit_norm_scale}


def emit_kernel(ir):
    loop = lower(ir)
    suffix = hashlib.sha256(ir.key().encode()).hexdigest()[:16]
    name = "kernel_" + "_".join(n.op.lower() for n in ir.nodes) + "_" + suffix
    # 生成器自己分配 C 标识符，用户提供的值名不会直接写入源码。
    names = {x.id: f"in{i}[col]" for i, x in enumerate(ir.inputs)}
    pointers = {x.id: f"in{i}" for i, x in enumerate(ir.inputs)}
    names.update({r.id: f"scale{i}" for i, r in enumerate(loop.reductions)})
    names.update({s.id: f"value{i}" for i, s in enumerate(loop.body)})
    lines = [f"static void {name}(const struct ggml_compute_params * params, struct ggml_tensor * const * nodes) {{",
             f"    struct ggml_tensor * output = nodes[{ir.output.binding}];",
             "    const int64_t width = output->ne[0];",
             "    const int64_t nrows = ggml_nrows(output);"]
    for r in loop.reductions:
        lines += [f"    float eps_{names[r.id]};",
                  f"    memcpy(&eps_{names[r.id]}, (const char *) nodes[{r.parameter_node}]->op_params + {r.parameter_offset}, sizeof(float));"]
    for i, s in enumerate(loop.body):
        for p, (node, offset) in enumerate(s.parameters):
            lines += [f"    float param_{i}_{p};",
                      f"    memcpy(&param_{i}_{p}, (const char *) nodes[{node}]->op_params + {offset}, sizeof(float));"]
    lines += ["    for (int64_t row = params->ith; row < nrows; row += params->nth) {"]
    for i, x in enumerate(ir.inputs):
        offset = "row * width" if x.index_map == "identity" else "0"
        if x.index_map == "broadcast":
            lines += [f"        const struct ggml_tensor * tensor{i} = nodes[{x.binding.node}]->src[{x.binding.src}];",
                      f"        const int64_t row{i} = (row % output->ne[1]) % tensor{i}->ne[1] + tensor{i}->ne[1] *",
                      f"            (((row / output->ne[1]) % output->ne[2]) % tensor{i}->ne[2] + tensor{i}->ne[2] *",
                      f"            ((row / (output->ne[1] * output->ne[2])) % tensor{i}->ne[3]));"]
            offset = f"row{i} * width"
        lines.append(f"        const float * in{i} = (const float *) nodes[{x.binding.node}]->src[{x.binding.src}]->data + {offset};")
    for r in loop.reductions:
        lines += REDUCTION_RULES[r.op](r, names, pointers)
    lines += ["        float * dst = (float *) output->data + row * width;",
              "        for (int64_t col = 0; col < width; ++col) {"]
    for i, s in enumerate(loop.body):
        expr = SCALAR_RULES[s.op]([names[a] for a in s.args] + [f"param_{i}_{p}" for p in range(len(s.parameters))])
        lines.append(f"            const float {names[s.id]} = {expr};")
    lines += [f"            dst[col] = {names[loop.output]};", "        }", "    }", "}"]
    # 语义节点描述保持原图拓扑；优化仅影响内核内的计算，匹配不能随 CSE 丢失依赖。
    refs = {x.id: -i - 1 for i, x in enumerate(ir.inputs)}
    refs.update({n.id: i for i, n in enumerate(ir.nodes)})
    lines.append(f"static const struct fusion_input_spec inputs_{suffix}[] = {{")
    for x in ir.inputs:
        index_map = "FUSION_INDEX_" + x.index_map.upper()
        lines.append(f"    {{ {x.binding.node}, {x.binding.src}, {index_map} }},")
    lines += ["};", f"static const struct fusion_node_spec nodes_{suffix}[] = {{"]
    for n in ir.nodes:
        arity, op, unary = OPS[n.op]
        args = [refs[a] for a in n.args] + [0] * (2 - arity)
        lines.append(f"    {{ {op}, {unary}, {arity}, {{ {args[0]}, {args[1]} }} }},")
    lines.append("};")
    registry = f"    {{ {len(ir.nodes)}, {len(ir.inputs)}, nodes_{suffix}, inputs_{suffix}, {name} }},"
    return "\n".join(lines), registry, {"kernel": name, "loop": loop.to_dict()}


def emit(document):
    if document.get("format") != "fusion-ir" or document.get("version") != 2:
        raise ValueError("无效的 Fusion IR 格式")
    code = ["// 自动生成自 Fusion IR。\n"]
    registry = []
    lowered = []
    seen = set()
    for item in document["fusions"]:
        ir = Fusion.from_dict(item["ir"])
        if ir.key() in seen:
            continue
        seen.add(ir.key())
        kernel, entry, loop = emit_kernel(ir)
        code.append(kernel)
        registry.append(entry)
        lowered.append(loop)
    code += ["static const struct kernel_spec registered[] = {", *registry,
             "    { 0, 0, NULL, NULL, NULL },", "};", ""]
    calls = []
    for call in document["native_calls"]:
        op, unary = call["op"], call["unary"]
        if not valid_native_call(call):
            raise ValueError("无效的已有 CPU 内核调用")
        name = "call_ggml_" + (unary or op).lower()
        code += [f"static void {name}(const struct ggml_compute_params * params, struct ggml_tensor * const * nodes) {{",
                 "    struct ggml_compute_params native_params = *params;",
                 "    ggml_cpu_compute_forward(&native_params, nodes[0]);", "}"]
        calls.append(f"    {{ GGML_OP_{op}, GGML_UNARY_OP_{unary or 'COUNT'}, {name} }},")
        lowered.append({"kernel": name, "native_call": call})
    code += ["static const struct native_spec registered_native[] = {", *calls,
             "    { GGML_OP_COUNT, GGML_UNARY_OP_COUNT, NULL },", "};", ""]
    return "\n".join(code), {"format": "fusion-loop-ir", "version": 2, "kernels": lowered}

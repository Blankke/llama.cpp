"""Fusion IR 的降级和优化；用法：由 codegen.py 调用 lower()。"""

from dataclasses import asdict, dataclass

from ir import Fusion, validate


@dataclass(frozen=True)
class Scalar:
    id: str
    op: str
    args: tuple[str, ...]


@dataclass(frozen=True)
class Reduction:
    id: str
    input: str
    parameter_node: int
    parameter_offset: int
    op: str = "rms_scale"
    axis: str = "col"
    square_dtype: str = "f32"
    accumulator_dtype: str = "f64"


@dataclass
class LoopIR:
    reductions: list[Reduction]
    body: list[Scalar]
    output: str

    def to_dict(self):
        return asdict(self)


def lower_elementwise(node, state, occupied):
    state.body.append(Scalar(node.id, node.op.lower(), node.args))


def lower_rms(node, state, occupied):
    # 归约作用域由参数依赖决定，与节点在组合中的位置无关。
    scale = f"scale_{node.binding}"
    while scale in occupied:
        scale += "_"
    occupied.add(scale)
    epsilon = node.parameters["epsilon"]
    state.reductions.append(Reduction(scale, node.args[0], epsilon.node, epsilon.offset))
    state.body.append(Scalar(node.id, "mul", (node.args[0], scale)))


LOWERING_RULES = {"ADD": lower_elementwise, "MUL": lower_elementwise,
                  "SILU": lower_elementwise, "RMS_NORM": lower_rms}


def optimize(loop):
    # 精确公共子表达式消除；保留运算顺序和 F32 舍入边界，不做浮点重结合。
    aliases = {}
    expressions = {}
    body = []
    for scalar in loop.body:
        args = tuple(aliases.get(arg, arg) for arg in scalar.args)
        key = (scalar.op, args)
        if key in expressions:
            aliases[scalar.id] = expressions[key]
        else:
            expressions[key] = scalar.id
            body.append(Scalar(scalar.id, scalar.op, args))
    output = aliases.get(loop.output, loop.output)
    live = {output}
    kept = []
    for scalar in reversed(body):
        if scalar.id in live:
            kept.append(scalar)
            live.update(scalar.args)
    return LoopIR([r for r in loop.reductions if r.id in live], list(reversed(kept)), output)


def lower(ir: Fusion):
    validate(ir)
    loop = LoopIR([], [], ir.output.value)
    occupied = {x.id for x in ir.inputs} | {n.id for n in ir.nodes}
    for node in ir.nodes:
        LOWERING_RULES[node.op](node, loop, occupied)
    return optimize(loop)

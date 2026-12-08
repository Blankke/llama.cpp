"""Fusion IR 数据模型与校验；用法：由发现、降级和代码生成模块导入。"""

from dataclasses import asdict, dataclass, field
import json


# 这里只登记语义和 GGML 对应关系，具体降级规则在 lower.py 中独立注册。
OPS = {
    "ADD": (2, "GGML_OP_ADD", "GGML_UNARY_OP_COUNT"),
    "MUL": (2, "GGML_OP_MUL", "GGML_UNARY_OP_COUNT"),
    "SUB": (2, "GGML_OP_SUB", "GGML_UNARY_OP_COUNT"),
    "DIV": (2, "GGML_OP_DIV", "GGML_UNARY_OP_COUNT"),
    "SQR": (1, "GGML_OP_SQR", "GGML_UNARY_OP_COUNT"),
    "SQRT": (1, "GGML_OP_SQRT", "GGML_UNARY_OP_COUNT"),
    "SCALE": (1, "GGML_OP_SCALE", "GGML_UNARY_OP_COUNT"),
    "SILU": (1, "GGML_OP_UNARY", "GGML_UNARY_OP_SILU"),
    "GELU": (1, "GGML_OP_UNARY", "GGML_UNARY_OP_GELU"),
    "GELU_ERF": (1, "GGML_OP_UNARY", "GGML_UNARY_OP_GELU_ERF"),
    "GELU_QUICK": (1, "GGML_OP_UNARY", "GGML_UNARY_OP_GELU_QUICK"),
    "RELU": (1, "GGML_OP_UNARY", "GGML_UNARY_OP_RELU"),
    "TANH": (1, "GGML_OP_UNARY", "GGML_UNARY_OP_TANH"),
    "SIGMOID": (1, "GGML_OP_UNARY", "GGML_UNARY_OP_SIGMOID"),
    "NEG": (1, "GGML_OP_UNARY", "GGML_UNARY_OP_NEG"),
    "NORM": (1, "GGML_OP_NORM", "GGML_UNARY_OP_COUNT"),
    "RMS_NORM": (1, "GGML_OP_RMS_NORM", "GGML_UNARY_OP_COUNT"),
}


@dataclass(frozen=True)
class Binding:
    node: int
    src: int


@dataclass(frozen=True)
class Input:
    id: str
    binding: Binding
    index_map: str
    dtype: str = "f32"
    layout: str = "contiguous"


@dataclass(frozen=True)
class Parameter:
    node: int
    offset: int = 0
    dtype: str = "f32"


@dataclass(frozen=True)
class Node:
    id: str
    op: str
    args: tuple[str, ...]
    binding: int
    dtype: str = "f32"
    parameters: dict[str, Parameter] = field(default_factory=dict)


@dataclass(frozen=True)
class Output:
    value: str
    binding: int


@dataclass(frozen=True)
class Domain:
    shape_binding: str = "output"
    column_axis: int = 0
    row_axes: tuple[int, ...] = (1, 2, 3)


@dataclass(frozen=True)
class Fusion:
    inputs: tuple[Input, ...]
    nodes: tuple[Node, ...]
    output: Output
    domain: Domain = Domain()

    def to_dict(self):
        return asdict(self)

    def key(self):
        return json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))

    @classmethod
    def from_dict(cls, value):
        inputs = []
        for item in value["inputs"]:
            fields = dict(item)
            binding = Binding(**fields.pop("binding"))
            inputs.append(Input(binding=binding, **fields))
        nodes = []
        for item in value["nodes"]:
            fields = dict(item)
            args = tuple(fields.pop("args"))
            parameters = {key: Parameter(**param) for key, param in fields.pop("parameters").items()}
            nodes.append(Node(args=args, parameters=parameters, **fields))
        domain_fields = dict(value["domain"])
        row_axes = tuple(domain_fields.pop("row_axes"))
        domain = Domain(row_axes=row_axes, **domain_fields)
        ir = cls(tuple(inputs), tuple(nodes), Output(**value["output"]), domain)
        validate(ir)
        return ir


def validate(ir: Fusion):
    """表示可以表达 DAG；当前 CPU 后端只接受连续 F32、行向量广播和外部输入上的行归约。"""
    if not 2 <= len(ir.nodes) <= 31 or not 1 <= len(ir.inputs) <= 62:
        raise ValueError("融合子图应包含 2..31 个节点及 1..62 个外部输入")
    if ir.domain != Domain():
        raise ValueError("当前后端要求输出张量第 0 维为列，其余维展平为行")
    defined = set()
    external = {x.id: x for x in ir.inputs}
    for x in ir.inputs:
        if not isinstance(x.id, str) or x.id in defined:
            raise ValueError("输入值编号必须唯一")
        if x.dtype != "f32" or x.layout != "contiguous" or x.index_map not in ("identity", "row", "broadcast"):
            raise ValueError("当前后端只支持连续 F32 的 identity/row/broadcast 索引映射")
        if type(x.binding.node) is not int or not 0 <= x.binding.node < len(ir.nodes):
            raise ValueError("输入绑定节点越界")
        if type(x.binding.src) is not int or not 0 <= x.binding.src < 2:
            raise ValueError("输入绑定槽位越界")
        defined.add(x.id)
    for i, node in enumerate(ir.nodes):
        if not isinstance(node.id, str) or node.id in defined or type(node.binding) is not int or node.binding != i:
            raise ValueError("节点编号必须唯一，绑定必须按执行顺序排列")
        if node.op not in OPS or node.dtype != "f32":
            raise ValueError("不支持的算子或数据类型")
        if len(node.args) != OPS[node.op][0] or any(arg not in defined for arg in node.args):
            raise ValueError("算子元数错误或存在未定义、前向、循环依赖")
        if node.op in ("RMS_NORM", "NORM"):
            source = external.get(node.args[0])
            if source is None or source.index_map != "identity":
                raise ValueError("当前行归约要求 identity 映射的外部输入")
            epsilon = node.parameters.get("epsilon")
            if (epsilon is None or node.parameters != {"epsilon": Parameter(i)} or type(epsilon.node) is not int
                    or type(epsilon.offset) is not int):
                raise ValueError("归一化 epsilon 必须绑定本节点 op_params 中的 F32 参数")
        elif node.op == "SCALE":
            if (node.parameters != {"scale": Parameter(i), "bias": Parameter(i, 4)} or
                    any(type(p.node) is not int or type(p.offset) is not int for p in node.parameters.values())):
                raise ValueError("SCALE 参数必须绑定本节点的 scale/bias")
        elif node.parameters:
            raise ValueError("当前逐元素算子不接受额外参数")
        defined.add(node.id)
    for x in ir.inputs:
        node = ir.nodes[x.binding.node]
        if x.binding.src >= len(node.args) or node.args[x.binding.src] != x.id:
            raise ValueError("外部输入绑定与依赖边不一致")
    if type(ir.output.binding) is not int or ir.output != Output(ir.nodes[-1].id, len(ir.nodes) - 1):
        raise ValueError("当前执行计划要求唯一输出绑定最后一个节点")
    live = {ir.output.value}
    for node in reversed(ir.nodes):
        if node.id not in live:
            raise ValueError("子图包含未连接到输出的节点")
        live.update(node.args)
    if any(x.id not in live for x in ir.inputs):
        raise ValueError("子图包含未使用的外部输入")

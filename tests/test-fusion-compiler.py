#!/usr/bin/env python3
"""融合编译器契约测试；使用示例：source .venv/bin/activate && which python
python tests/test-fusion-compiler.py
"""

from dataclasses import replace
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ggml/src/ggml-cpu/fusion/compiler"))

from analysis import capabilities, valid_native_call
from codegen import emit
from discover import discover
from ir import Binding, Fusion, Input, Node, Output, Parameter, validate
from lower import lower


def tensor(tid, op, src=(), shape=(16, 4, 2, 1), **extra):
    value = {"id": tid, "name": f"t{tid}", "op": op, "src": list(src), "shape": list(shape),
             "strides": [4, 64, 256, 512], "dtype": "f32", "contiguous": True, "empty": False,
             "compute": True, "output": False, "uses": 1, "view_src": -1}
    value.update(extra)
    return value


def snapshot(tensors, nodes):
    return {"format": "ggml-fusion-graph", "version": 1,
            "graphs": [{"stage": "test", "tensors": tensors, "nodes": nodes}]}


class CompilerTests(unittest.TestCase):
    def test_native_calls_retain_operator_semantics(self):
        for op in ("MUL_MAT", "SOFT_MAX", "ROPE", "GET_ROWS", "CPY", "GLU", "FILL", "SSM_CONV", "GATED_DELTA_NET"):
            document = discover(snapshot([tensor(0, "NONE"), tensor(1, "NONE"), tensor(2, op, (0, 1))], [2]))
            self.assertEqual(document["fusions"], [])
            code, lowered = emit(document)
            self.assertIn("ggml_cpu_compute_forward(&native_params, nodes[0])", code)
            self.assertEqual(lowered["kernels"][0]["native_call"]["op"], op)

    def test_metadata_does_not_claim_compute_or_memory_savings(self):
        document = discover(snapshot([tensor(0, "VIEW", view_src=1, view_offset=64), tensor(1, "NONE")], [0]))
        self.assertEqual(document["native_calls"], [])
        node = document["analysis"][0]["nodes"][0]
        self.assertEqual((node["execution"], node["logical_output_bytes"], node["view_offset"]), ("metadata", 0, 64))

    def test_attention_head_broadcast(self):
        tensors = [tensor(0, "NONE"), tensor(1, "NONE", shape=(16, 4, 1, 1)),
                   tensor(2, "SCALE", (0,)), tensor(3, "ADD", (2, 1), output=True)]
        document = discover(snapshot(tensors, [2, 3]))
        ir = Fusion.from_dict(document["fusions"][0]["ir"])
        self.assertEqual(ir.inputs[1].index_map, "broadcast")
        code, _ = emit(document)
        self.assertIn("FUSION_INDEX_BROADCAST", code)
        self.assertIn("param_0_1", code)

    def test_external_consumer_stops_elision(self):
        tensors = [tensor(0, "NONE"), tensor(1, "NONE"), tensor(2, "ADD", (0, 1), uses=2),
                   tensor(3, "MUL", (2, 1))]
        document = discover(snapshot(tensors, [2, 3]))
        self.assertFalse(document["fusions"])
        self.assertEqual(document["analysis"][0]["boundaries"][0]["reason"], "external_consumers")

    def test_matmul_is_boundary_for_elementwise_codegen(self):
        tensors = [tensor(0, "NONE"), tensor(1, "NONE"), tensor(2, "MUL_MAT", (0, 1)),
                   tensor(3, "ADD", (2, 1)), tensor(4, "UNARY", (3,), unary="GELU")]
        document = discover(snapshot(tensors, [2, 3, 4]))
        self.assertEqual([n["op"] for n in document["fusions"][0]["ir"]["nodes"]], ["ADD", "GELU"])
        self.assertIn({"op": "MUL_MAT", "unary": None}, document["native_calls"])

    def test_scale_parameters_prevent_wrong_cse(self):
        nodes = tuple(Node(f"v{i}", "SCALE", ("x",), i,
                           parameters={"scale": Parameter(i), "bias": Parameter(i, 4)}) for i in range(2))
        ir = Fusion((Input("x", Binding(0, 0), "identity"),),
                    (*nodes, Node("out", "ADD", ("v0", "v1"), 2)), Output("out", 2))
        validate(ir)
        self.assertEqual(len(lower(ir).body), 3)
        invalid = replace(nodes[0], parameters={"scale": Parameter(False), "bias": Parameter(0, 4)})
        with self.assertRaises(ValueError):
            validate(replace(ir, nodes=(invalid, *ir.nodes[1:])))

    def test_reject_unknown_native_operator(self):
        for call in ({"op": "UNARY", "unary": "MUL_MAT"}, {"op": "RELU", "unary": None},
                     {"op": "VIEW", "unary": None}, {"op": "malicious();", "unary": None}):
            self.assertFalse(valid_native_call(call))
            with self.assertRaises(ValueError):
                emit({"format": "fusion-ir", "version": 2, "fusions": [], "native_calls": [call]})

    def test_capabilities_distinguish_generation_and_calls(self):
        by_op = {item["op"]: item["execution"] for item in capabilities()}
        self.assertEqual(by_op["MUL_MAT"], "native_call")
        self.assertEqual(by_op["RESHAPE"], "metadata")
        self.assertEqual(by_op["NORM"], "generated")


if __name__ == "__main__":
    if sys.prefix == sys.base_prefix:
        sys.exit("请先激活项目 .venv")
    print("[1/1] 验证扫描、原生调用、广播、参数和融合边界", flush=True)
    unittest.main(verbosity=2)

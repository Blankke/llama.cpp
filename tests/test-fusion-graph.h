#pragma once

#include "json.h"
#include "../ggml/src/ggml-impl.h"

#include <map>
#include <vector>

// 快照只记录事实；融合候选发现、语义表示和代码生成由离线编译器完成。
inline common_json export_fusion_graph(ggml_cgraph * graph, const char * stage) {
    std::map<const ggml_tensor *, int> ids;
    std::vector<const ggml_tensor *> tensors;
    auto add = [&](const ggml_tensor * t) {
        if (t && ids.emplace(t, (int) tensors.size()).second) {
            tensors.push_back(t);
        }
    };
    for (int i = 0; i < graph->n_nodes; ++i) {
        add(graph->nodes[i]);
    }
    for (size_t i = 0; i < tensors.size(); ++i) {
        for (const auto * src : tensors[i]->src) {
            add(src);
        }
        add(tensors[i]->view_src);
    }
    common_json result = {{"stage", stage}, {"nodes", common_json::array()}, {"tensors", common_json::array()}};
    for (int i = 0; i < graph->n_nodes; ++i) {
        result["nodes"].push_back(ids.at(graph->nodes[i]));
    }
    for (size_t i = 0; i < tensors.size(); ++i) {
        const auto * t = tensors[i];
        common_json item = {
            {"id", i}, {"name", t->name}, {"op", ggml_op_name(t->op)}, {"dtype", ggml_type_name(t->type)},
            {"shape", common_json::array()}, {"strides", common_json::array()}, {"src", common_json::array()},
            {"contiguous", ggml_is_contiguous(t)}, {"empty", ggml_is_empty(t)},
            {"compute", (t->flags & GGML_TENSOR_FLAG_COMPUTE) != 0},
            {"output", (t->flags & GGML_TENSOR_FLAG_OUTPUT) != 0},
            {"view_src", t->view_src ? ids.at(t->view_src) : -1},
            {"view_offset", t->view_offs}, {"nbytes", ggml_nbytes(t)},
            {"uses", i < (size_t) graph->n_nodes ? ggml_node_get_use_count(graph, (int) i) : 0},
        };
        for (int dim = 0; dim < GGML_MAX_DIMS; ++dim) {
            item["shape"].push_back(t->ne[dim]);
            item["strides"].push_back(t->nb[dim]);
        }
        for (const auto * src : t->src) {
            item["src"].push_back(src ? ids.at(src) : -1);
        }
        if (t->op == GGML_OP_UNARY) {
            item["unary"] = ggml_unary_op_name(ggml_get_unary_op(t));
        }
        if (t->op == GGML_OP_GLU) {
            item["glu"] = ggml_glu_op_name(ggml_get_glu_op(t));
        }
        if (t->op == GGML_OP_RMS_NORM || t->op == GGML_OP_NORM) {
            float eps;
            memcpy(&eps, t->op_params, sizeof(eps));
            item["eps"] = eps;
        }
        result["tensors"].push_back(item);
    }
    return result;
}

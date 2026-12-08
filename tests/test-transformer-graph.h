// 用法：由 test-cpu-fusion 的 transformer-test / transformer-bench 构建标准 Transformer 子图。
// 独立随机权重，显式残差和 KV 输入；构图不为融合重排节点。
#pragma once

#include "ggml.h"

#include <cmath>
#include <limits>
#include <random>
#include <string>
#include <vector>

struct transformer_config {
    int hidden = 256;
    int tokens = 32;
    int heads = 8;
    int ffn = 1024;
    int past = 0;
    uint32_t seed = 1234;
    ggml_type weight_type = GGML_TYPE_F32;
};

struct transformer_input {
    ggml_tensor * tensor;
    float scale;
    float shift;
};

struct transformer_graph {
    ggml_context * ctx;
    transformer_config cfg;
    std::vector<transformer_input> inputs;
    std::vector<ggml_tensor *> checkpoints;
    ggml_tensor * x;
    ggml_tensor * output;
    ggml_tensor * mask = nullptr;
    ggml_tensor * positions = nullptr;

    ggml_tensor * input(const std::string & name, int64_t n0, int64_t n1, int64_t n2, float scale, float shift = 0.0f, ggml_type type = GGML_TYPE_F32) {
        auto * t = ggml_new_tensor_3d(ctx, type, n0, n1, n2);
        ggml_set_name(t, name.c_str());
        ggml_set_input(t);
        inputs.push_back({t, scale, shift});
        return t;
    }

    ggml_tensor * norm(ggml_tensor * value, bool rms, const std::string & name) {
        auto * result = rms ? ggml_rms_norm(ctx, value, 1e-6f) : ggml_norm(ctx, value, 1e-5f);
        result = ggml_mul(ctx, result, input(name + ".weight", cfg.hidden, 1, 1, 0.1f, 1.0f));
        if (!rms) {
            result = ggml_add(ctx, result, input(name + ".bias", cfg.hidden, 1, 1, 0.02f));
        }
        ggml_set_name(result, name.c_str());
        checkpoints.push_back(result);
        return result;
    }

    ggml_tensor * linear(ggml_tensor * value, int features, const std::string & name, bool bias) {
        auto * weight = input(name + ".weight", value->ne[0], features, 1, 1.0f / std::sqrt(float(value->ne[0])), 0.0f, cfg.weight_type);
        auto * result = ggml_mul_mat(ctx, weight, value);
        ggml_set_name(result, (name + ".matmul").c_str());
        if (bias) {
            result = ggml_add(ctx, result, input(name + ".bias", features, 1, 1, 0.02f));
        }
        return result;
    }

    ggml_tensor * ffn(ggml_tensor * residual, bool gelu, bool composite) {
        auto * value = norm(residual, !gelu, "ffn.norm");
        auto * up = linear(value, cfg.ffn, "ffn.up", gelu);
        ggml_tensor * activation;
        if (gelu) {
            activation = ggml_gelu(ctx, up);
        } else {
            auto * gate = linear(value, cfg.ffn, "ffn.gate", false);
            activation = composite ? ggml_swiglu_split(ctx, gate, up) : ggml_mul(ctx, ggml_silu(ctx, gate), up);
        }
        ggml_set_name(activation, "ffn.activation");
        checkpoints.push_back(activation);
        return ggml_add(ctx, linear(activation, cfg.hidden, "ffn.down", true), residual);
    }

    ggml_tensor * attention(ggml_tensor * residual) {
        const int head_dim = cfg.hidden / cfg.heads;
        auto * value = norm(residual, true, "attention.norm");
        auto * qkv = linear(value, 3 * cfg.hidden, "attention.qkv", true);
        auto * q = ggml_view_3d(ctx, qkv, head_dim, cfg.heads, cfg.tokens, head_dim * sizeof(float), qkv->nb[1], 0);
        auto * k = ggml_view_3d(ctx, qkv, head_dim, cfg.heads, cfg.tokens, head_dim * sizeof(float), qkv->nb[1], cfg.hidden * sizeof(float));
        auto * v = ggml_view_3d(ctx, qkv, head_dim, cfg.heads, cfg.tokens, head_dim * sizeof(float), qkv->nb[1], 2 * cfg.hidden * sizeof(float));
        positions = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, cfg.tokens);
        ggml_set_input(positions);
        ggml_set_name(positions, "attention.positions");
        q = ggml_rope(ctx, q, positions, head_dim, GGML_ROPE_TYPE_NEOX);
        k = ggml_rope(ctx, k, positions, head_dim, GGML_ROPE_TYPE_NEOX);
        if (cfg.past) {
            k = ggml_concat(ctx, input("attention.k_cache", head_dim, cfg.heads, cfg.past, 0.5f), k, 2);
            v = ggml_concat(ctx, input("attention.v_cache", head_dim, cfg.heads, cfg.past, 0.5f), v, 2);
        }
        q = ggml_permute(ctx, q, 0, 2, 1, 3);
        k = ggml_permute(ctx, k, 0, 2, 1, 3);
        auto * scores = ggml_mul_mat(ctx, k, q);
        ggml_set_name(scores, "attention.qk");
        scores = ggml_scale(ctx, scores, 1.0f / std::sqrt(float(head_dim)));
        mask = input("attention.mask", cfg.past + cfg.tokens, cfg.tokens, 1, 0.0f);
        scores = ggml_add(ctx, scores, mask);
        auto * probabilities = ggml_soft_max(ctx, scores);
        ggml_set_name(probabilities, "attention.softmax");
        checkpoints.push_back(probabilities);
        auto * vt = ggml_cont(ctx, ggml_permute(ctx, v, 1, 2, 0, 3));
        auto * context = ggml_mul_mat(ctx, vt, probabilities);
        ggml_set_name(context, "attention.pv");
        context = ggml_cont(ctx, ggml_permute(ctx, context, 0, 2, 1, 3));
        context = ggml_reshape_2d(ctx, context, cfg.hidden, cfg.tokens);
        return ggml_add(ctx, linear(context, cfg.hidden, "attention.output", true), residual);
    }

    transformer_graph(ggml_context * context, const transformer_config & config, const std::string & pattern) : ctx(context), cfg(config) {
        x = input("hidden_states", cfg.hidden, cfg.tokens, 1, 1.0f);
        if (pattern == "attention" || pattern == "transformer") {
            output = attention(x);
            if (pattern == "transformer") {
                output = ffn(output, false, true);
            }
        } else {
            output = ffn(x, pattern == "ffn_gelu", pattern == "ffn_swiglu_native");
        }
        ggml_set_name(output, "hidden_states.output");
        ggml_set_output(output);
    }

    void reset() const {
        std::mt19937 rng(cfg.seed);
        std::uniform_real_distribution<float> random(-1.0f, 1.0f);
        for (const auto & item : inputs) {
            for (int64_t i = 0; i < ggml_nelements(item.tensor); ++i) {
                const float value = item.shift + item.scale * random(rng);
                if (item.tensor->type == GGML_TYPE_F16) {
                    static_cast<ggml_fp16_t *>(item.tensor->data)[i] = ggml_fp32_to_fp16(value);
                } else {
                    static_cast<float *>(item.tensor->data)[i] = value;
                }
            }
        }
        if (positions) {
            for (int i = 0; i < cfg.tokens; ++i) {
                static_cast<int32_t *>(positions->data)[i] = cfg.past + i;
            }
        }
        if (mask) {
            for (int q = 0; q < cfg.tokens; ++q) {
                for (int k = 0; k < cfg.past + cfg.tokens; ++k) {
                    static_cast<float *>(mask->data)[q * (cfg.past + cfg.tokens) + k] =
                        k <= cfg.past + q ? 0.0f : -std::numeric_limits<float>::infinity();
                }
            }
        }
    }
};

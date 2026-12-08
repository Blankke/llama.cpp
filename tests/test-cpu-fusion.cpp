// 用法：test-cpu-fusion test --mode auto --threads 4
//       test-cpu-fusion export --output graph.json
//       test-cpu-fusion bench --mode auto --width 4096 --rows 80 --length 8 --threads 20
// 复用 CPU 执行计划；命中计数只存在于本测试，计时前恢复原始内核入口。
#include "ggml-cpp.h"
#include "ggml-cpu.h"
#include "ggml-cpu-impl.h"
#include "fusion-plan.h"
#include "test-fusion-graph.h"
#include "test-numeric.h"
#include "test-transformer-graph.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

using clock_type = std::chrono::steady_clock;

static double elapsed_us(clock_type::time_point start) {
    return std::chrono::duration<double, std::micro>(clock_type::now() - start).count();
}

static void require(bool ok, const std::string & message) {
    if (!ok) {
        throw std::runtime_error(message);
    }
}

struct config {
    std::string pattern = "rms";
    int width = 256;
    int rows = 20;
    int length = 4;
    bool broadcast = true;
    std::string condition = "packed";
    float epsilon = 1e-6f;
    int heads = 8;
    int ffn = 1024;
    int past = 0;
    uint32_t seed = 1234;
};

static bool is_transformer(const std::string & pattern) {
    return pattern == "ffn_gelu" || pattern == "ffn_swiglu" || pattern == "ffn_swiglu_native" ||
           pattern == "attention" || pattern == "transformer";
}

struct graph_case {
    config cfg;
    ggml_context_ptr ctx;
    ggml_backend_buffer_ptr buffer;
    ggml_cgraph * graph;
    ggml_tensor * input;
    ggml_tensor * weight;
    ggml_tensor * output;
    std::vector<ggml_tensor *> observed;
    size_t bytes;
    std::unique_ptr<transformer_graph> transformer;

    explicit graph_case(const config & c) : cfg(c) {
        ctx.reset(ggml_init({ggml_tensor_overhead() * 256 + ggml_graph_overhead_custom(256, false), nullptr, true}));
        require(ctx != nullptr, "context allocation failed");
        graph = ggml_new_graph_custom(ctx.get(), 256, false);
        if (is_transformer(c.pattern)) {
            transformer.reset(new transformer_graph(ctx.get(), {c.width, c.rows, c.heads, c.ffn, c.past, c.seed,
                c.condition == "f16_weights" ? GGML_TYPE_F16 : GGML_TYPE_F32}, c.pattern));
            input = transformer->x;
            weight = nullptr;
            output = transformer->output;
            observed = transformer->checkpoints;
            observed.push_back(output);
            for (auto * t : observed) {
                ggml_set_output(t);
            }
            ggml_build_forward_expand(graph, output);
            buffer.reset(ggml_backend_alloc_ctx_tensors_from_buft(ctx.get(), ggml_backend_cpu_buffer_type()));
            require(buffer != nullptr, "tensor allocation failed");
            bytes = ggml_backend_buffer_get_size(buffer.get());
            reset();
            return;
        }
        const ggml_type type = c.condition == "f16" ? GGML_TYPE_F16 : GGML_TYPE_F32;
        const size_t element_size = ggml_type_size(type);
        ggml_tensor * x;
        if (c.condition == "broadcast_nd") {
            input = ggml_new_tensor_4d(ctx.get(), type, c.width, 3, 2, 2);
            x = input;
        } else if (c.condition == "strided") {
            input = ggml_new_tensor_2d(ctx.get(), type, c.width + 3, c.rows);
            x = ggml_view_2d(ctx.get(), input, c.width, c.rows, input->nb[1], 0);
        } else if (c.condition == "partial_alias") {
            input = ggml_new_tensor_1d(ctx.get(), type, int64_t(c.width) * c.rows + 1);
            x = ggml_view_2d(ctx.get(), input, c.width, c.rows, c.width * element_size, 0);
        } else {
            input = ggml_new_tensor_2d(ctx.get(), type, c.width, c.rows);
            x = input;
        }
        weight = c.condition == "broadcast_nd" ? ggml_new_tensor_4d(ctx.get(), type, c.width, 1, 2, 1) :
            ggml_new_tensor_2d(ctx.get(), type, c.condition == "scalar" ? 1 : c.width,
                              c.broadcast || c.condition == "scalar" ? 1 : c.rows);
        ggml_set_name(input, "input");
        ggml_set_name(weight, "weight");
        ggml_set_input(input);
        ggml_set_input(weight);
        ggml_tensor * current = x;
        ggml_tensor * first = nullptr;
        for (int i = 0; i < c.length; ++i) {
            if (i == 1 && c.condition == "view_mid") {
                current = ggml_view_2d(ctx.get(), current, c.width, c.rows, current->nb[1], 0);
            }
            if (i == 0 && c.pattern == "rms") {
                current = ggml_rms_norm(ctx.get(), current, c.epsilon);
            } else if (i == 0 && c.pattern == "silu") {
                current = ggml_silu(ctx.get(), current);
            } else if (i == 1 && c.condition == "unsupported_op") {
                current = ggml_sin(ctx.get(), current);
            } else if (i == 0 && c.pattern == "norm") {
                current = ggml_norm(ctx.get(), current, c.epsilon);
            } else if (i == 0 && c.pattern == "scale") {
                current = ggml_scale_bias(ctx.get(), current, 0.75f, 0.125f);
            } else if (i == 0 && c.pattern == "sub") {
                current = ggml_sub(ctx.get(), current, weight);
            } else if (i == 0 && c.pattern == "div") {
                current = ggml_div(ctx.get(), current, weight);
            } else if (i == 0 && c.pattern == "sqr") {
                current = ggml_sqr(ctx.get(), current);
            } else if (i == 0 && c.pattern == "sqrt") {
                current = ggml_sqrt(ctx.get(), current);
            } else if (i == 0 && c.pattern == "gelu") {
                current = ggml_gelu(ctx.get(), current);
            } else if (i == 0 && c.pattern == "gelu_erf") {
                current = ggml_gelu_erf(ctx.get(), current);
            } else if (i == 0 && c.pattern == "gelu_quick") {
                current = ggml_gelu_quick(ctx.get(), current);
            } else if (i == 0 && c.pattern == "relu") {
                current = ggml_relu(ctx.get(), current);
            } else if (i == 0 && c.pattern == "tanh") {
                current = ggml_tanh(ctx.get(), current);
            } else if (i == 0 && c.pattern == "sigmoid") {
                current = ggml_sigmoid(ctx.get(), current);
            } else if (i == 0 && c.pattern == "neg") {
                current = ggml_neg(ctx.get(), current);
            } else if (i % 2 == 0) {
                current = ggml_add(ctx.get(), current, weight);
            } else {
                current = ggml_mul(ctx.get(), current, weight);
            }
            ggml_format_name(current, "chain_%d", i);
            if (i == 0) {
                first = current;
            }
        }
        output = current;
        ggml_set_output(output);
        ggml_build_forward_expand(graph, output);
        observed.push_back(output);
        if (c.condition == "output") {
            ggml_set_output(first);
            observed.push_back(first);
        } else if (c.condition == "consumer") {
            auto * side = ggml_add(ctx.get(), first, weight);
            ggml_set_output(side);
            ggml_build_forward_expand(graph, side);
            observed.push_back(side);
        }
        buffer.reset(ggml_backend_alloc_ctx_tensors_from_buft(ctx.get(), ggml_backend_cpu_buffer_type()));
        require(buffer != nullptr, "tensor allocation failed");
        bytes = ggml_backend_buffer_get_size(buffer.get());
        if (c.condition == "exact_alias" || c.condition == "partial_alias") {
            output->data = static_cast<char *>(input->data) + (c.condition == "partial_alias" ? element_size : 0);
        }
        reset();
    }

    void reset() {
        if (transformer) {
            transformer->reset();
            return;
        }
        for (auto * t : {input, weight}) {
            for (int64_t i = 0; i < ggml_nelements(t); ++i) {
                float v = t == weight ? 0.95f + float(i % 17) * 0.005f :
                                cfg.condition == "zero" ? 0.0f : float((i * 13 + 7) % 101 - 50) * 0.02f;
                if (cfg.pattern == "sqrt") {
                    v = std::abs(v);
                }
                if (t->type == GGML_TYPE_F16) {
                    static_cast<ggml_fp16_t *>(t->data)[i] = ggml_fp32_to_fp16(v);
                } else {
                    static_cast<float *>(t->data)[i] = v;
                }
            }
        }
    }

    std::vector<float> values() const {
        std::vector<float> result;
        for (const auto * t : observed) {
            for (int64_t i = 0; i < ggml_nelements(t); ++i) {
                result.push_back(t->type == GGML_TYPE_F16 ? ggml_fp16_to_fp32(static_cast<ggml_fp16_t *>(t->data)[i]) :
                                                          static_cast<float *>(t->data)[i]);
            }
        }
        return result;
    }
};

struct executor {
    ggml_threadpool_t pool;
    ggml_cplan plan;
    ggml_cpu_fusion_plan fusion;
    std::vector<uint8_t> work;
    double plan_us;

    executor(graph_case & g, int threads) {
        auto params = ggml_threadpool_params_default(threads);
        pool = ggml_threadpool_new(&params);
        require(pool != nullptr, "threadpool allocation failed");
        plan = ggml_graph_plan(g.graph, threads, pool);
        work.resize(plan.work_size);
        plan.work_data = work.data();
        const auto start = clock_type::now();
        fusion = ggml_cpu_make_fusion_plan(g.graph, &plan);
        plan_us = elapsed_us(start);
    }

    ~executor() {
        free(fusion.steps);
        ggml_threadpool_free(pool);
    }

    void run(graph_case & g, const ggml_cpu_fusion_plan & f) {
        require(ggml_cpu_compute_with_fusion_plan(g.graph, &plan, &f) == GGML_STATUS_SUCCESS, "graph compute failed");
    }
};

static bool is_generated(const graph_case & g, const ggml_cpu_fusion_step & step) {
    GGML_UNUSED(g);
    return step.kind == GGML_CPU_FUSION_GENERATED;
}

struct probe {
    const graph_case * graph;
    const ggml_cpu_fusion_plan * original;
    int threads;
    std::vector<int> calls;
};

// 只有测试运行会替换函数指针，每个工作线程只写自己的计数槽。
static probe * active_probe;

static void counted_kernel(const ggml_compute_params * params, ggml_tensor * const * nodes) {
    auto & p = *active_probe;
    for (int i = 0; i < p.original->count; ++i) {
        const auto & step = p.original->steps[i];
        if (nodes == p.graph->graph->nodes + step.first) {
            ++p.calls[i * p.threads + params->ith];
            step.compute(params, nodes);
            return;
        }
    }
    GGML_ABORT("unknown fusion step");
}

static common_json plan_info(const graph_case & g, const executor & e) {
    int generated = 0, manual = 0, native_calls = 0, covered = 0, saved_barriers = 0, compute_nodes = 0;
    int generated_threads_min = e.plan.n_threads, generated_threads_max = 0;
    int64_t saved_bytes = 0;
    for (int i = 0; i < g.graph->n_nodes; ++i) {
        const auto * node = g.graph->nodes[i];
        if (!ggml_op_is_empty(node->op) && (node->flags & GGML_TENSOR_FLAG_COMPUTE)) {
            ++compute_nodes;
        }
    }
    for (int i = 0; i < e.fusion.count; ++i) {
        const auto & step = e.fusion.steps[i];
        if (step.kind == GGML_CPU_FUSION_NATIVE_CALL) {
            ++native_calls;
        } else if (is_generated(g, step)) {
            ++generated;
            const int active = int(std::min<int64_t>(ggml_nrows(g.graph->nodes[step.last]), e.plan.n_threads));
            generated_threads_min = std::min(generated_threads_min, active);
            generated_threads_max = std::max(generated_threads_max, active);
        } else {
            ++manual;
        }
        covered += step.last - step.first + 1;
        saved_barriers += step.last - step.first;
        for (int j = step.first; j < step.last; ++j) {
            saved_bytes += 2 * ggml_nbytes(g.graph->nodes[j]);
        }
    }
    return {{"generated", generated}, {"manual", manual}, {"native_calls", native_calls}, {"ordinary_nodes", compute_nodes - covered},
            {"dispatches", compute_nodes - covered + e.fusion.count}, {"barriers_elided", saved_barriers},
            {"intermediate_bytes_elided", saved_bytes}, {"plan_us", e.plan_us},
            {"threads_effective", e.plan.n_threads}, {"generated_threads_min", generated ? generated_threads_min : 0},
            {"generated_threads_max", generated_threads_max}};
}

static common_json compare(const std::vector<float> & reference, const std::vector<float> & actual, const char * name = "aggregate") {
    require(!reference.empty() && reference.size() == actual.size(), "empty output or size mismatch");
    double max_abs = 0.0, max_rel = 0.0;
    size_t max_abs_index = 0, max_rel_index = 0;
    for (size_t i = 0; i < reference.size(); ++i) {
        require(std::isfinite(reference[i]) && std::isfinite(actual[i]), "non-finite output");
        const double delta = std::abs(double(actual[i]) - reference[i]);
        if (delta > max_abs) {
            max_abs = delta;
            max_abs_index = i;
        }
        // 近零分母使用 F32 epsilon，仅作诊断；验收使用现有 NMSE 标准。
        const double relative = delta / std::max(double(std::abs(reference[i])), double(std::numeric_limits<float>::epsilon()));
        if (relative > max_rel) {
            max_rel = relative;
            max_rel_index = i;
        }
    }
    const double error = nmse(reference.data(), actual.data(), actual.size());
    if (!std::isfinite(error) || error > test_default_nmse_err) {
        fprintf(stderr, "%s: NMSE=%.9e max_abs=%.9e max_rel=%.9e threshold=%.9e\n", name, error, max_abs, max_rel, test_default_nmse_err);
    }
    require(std::isfinite(error) && error <= test_default_nmse_err, "NMSE exceeds test-backend-ops default: " + std::to_string(error));
    return {{"nmse", error}, {"max_abs", max_abs}, {"max_rel", max_rel},
            {"max_abs_index", max_abs_index}, {"max_abs_reference", reference[max_abs_index]}, {"max_abs_actual", actual[max_abs_index]},
            {"max_rel_index", max_rel_index}, {"max_rel_reference", reference[max_rel_index]}, {"max_rel_actual", actual[max_rel_index]}};
}

static common_json verify(graph_case & g, executor & e, const std::string & mode, bool expect_full) {
    const ggml_cpu_fusion_plan empty = {nullptr, 0};
    e.plan.use_ref = true;
    auto ref_plan = ggml_cpu_make_fusion_plan(g.graph, &e.plan);
    const bool ref_empty = ref_plan.count == 0;
    free(ref_plan.steps);
    require(ref_empty, "reference path must disable fusion");
    e.run(g, empty);
    const auto reference = g.values();
    g.reset();
    e.plan.use_ref = false;
    e.run(g, empty);
    auto baseline_error = compare(reference, g.values());
    g.reset();
    for (auto * t : g.observed) {
        const uintptr_t address = reinterpret_cast<uintptr_t>(t->data);
        const uintptr_t input = reinterpret_cast<uintptr_t>(g.input->data);
        if (address >= input && address - input < ggml_nbytes(g.input)) {
            continue;
        }
        // 防止未写出的输出沿用上一条路径的结果而误通过。
        for (int64_t i = 0; i < ggml_nelements(t); ++i) {
            if (t->type == GGML_TYPE_F16) {
                static_cast<ggml_fp16_t *>(t->data)[i] = ggml_fp32_to_fp16(std::numeric_limits<float>::quiet_NaN());
            } else {
                static_cast<float *>(t->data)[i] = std::numeric_limits<float>::quiet_NaN();
            }
        }
    }

    const auto info = plan_info(g, e);
    const int generated = info.at("generated").get<int>();
    const int manual = info.at("manual").get<int>();
    if (mode == "off") {
        require(e.fusion.count == 0, "disabled fusion matched a kernel");
    } else if (g.transformer) {
        if (mode == "auto") {
            require(generated > 0 && info.at("native_calls").get<int>() > 0, "Transformer graph did not execute generated regions and compiled native calls");
            require(info.at("ordinary_nodes").get<int>() == 0, "Transformer graph has uncompiled compute nodes");
        } else {
            require(generated == 0 && info.at("native_calls").get<int>() == 0, "manual graph used compiled kernels");
        }
    } else if (expect_full && mode == "auto") {
        require(generated == 1 && manual == 0 && info.at("ordinary_nodes").get<int>() == 0, "generated kernel did not cover the complete chain");
    } else if (expect_full && mode == "manual") {
        require(generated == 0 && manual == (g.cfg.pattern == "rms" ? 1 : 0), "manual baseline selected unexpected kernels");
    } else {
        require(generated == 0, "unsupported graph selected a generated kernel");
        if (g.cfg.pattern != "rms") {
            require(manual == 0, "fallback graph selected a manual kernel");
        } else {
            require(manual == 1, "strided RMSNorm + MUL did not use the manual fallback");
        }
    }

    probe p{&g, &e.fusion, e.plan.n_threads, std::vector<int>(e.fusion.count * e.plan.n_threads, 0)};
    std::vector<ggml_cpu_fusion_step> counted;
    for (int i = 0; i < e.fusion.count; ++i) {
        auto step = e.fusion.steps[i];
        step.compute = counted_kernel;
        counted.push_back(step);
    }
    active_probe = &p;
    e.run(g, {counted.data(), int(counted.size())});
    active_probe = nullptr;
    for (const int count : p.calls) {
        require(count == 1, "selected kernel was not executed exactly once by each worker");
    }
    const auto actual = g.values();
    size_t offset = 0;
    common_json outputs = common_json::array();
    for (const auto * t : g.observed) {
        const size_t count = ggml_nelements(t);
        auto error = compare(std::vector<float>(reference.begin() + offset, reference.begin() + offset + count),
                             std::vector<float>(actual.begin() + offset, actual.begin() + offset + count), t->name);
        error["name"] = t->name;
        outputs.push_back(error);
        offset += count;
    }
    auto result = compare(reference, actual);
    result["outputs"] = outputs;
    result["baseline"] = baseline_error;
    result["plan"] = info;
    result["verified_kernel_calls"] = e.fusion.count;
    return result;
}

static std::vector<config> positive_cases() {
    std::vector<config> cases;
    for (const auto * pattern : {"rms", "elementwise", "silu"}) {
        for (const int length : {2, 3, 4, 8, 16}) {
            for (const bool broadcast : {false, true}) {
                for (const int rows : {1, 3}) {
                    cases.push_back({pattern, 17, rows, length, broadcast, "packed", 1e-6f});
                }
            }
        }
    }
    for (const char * pattern : {"norm", "scale", "sub", "div", "sqr", "sqrt", "gelu", "gelu_erf", "gelu_quick", "relu", "tanh", "sigmoid", "neg"}) {
        for (const int width : {1, 17, 256}) {
            cases.push_back({pattern, width, 3, 3, true, "packed", 1e-5f});
        }
    }
    for (const char * pattern : {"rms", "norm", "elementwise"}) {
        cases.push_back({pattern, 17, 12, 4, true, "broadcast_nd", 1e-5f});
    }
    return cases;
}

static common_json test_all(int threads, const std::string & mode) {
    const float zero[] = {0.0f}, one[] = {1.0f};
    require(nmse(zero, zero, 1) == 0.0 && std::isinf(nmse(zero, one, 1)), "invalid NMSE for zero reference");
    auto cases = positive_cases();
    for (const int width : {1, 5, 256, 4097}) {
        for (const char * pattern : {"rms", "elementwise", "silu"}) {
            cases.push_back({pattern, width, 20, 4, true, "packed", 1e-5f});
        }
    }
    cases.push_back({"rms", 257, 3, 2, true, "zero", 1e-6f});
    cases.push_back({"rms", 257, 3, 2, true, "exact_alias", 1e-6f});
    cases.push_back({"elementwise", 257, 3, 4, false, "exact_alias", 1e-6f});
    for (const char * condition : {"consumer", "output", "strided", "scalar", "f16", "partial_alias", "view_mid", "unsupported_op"}) {
        cases.push_back({"elementwise", 17, 3, 2, true, condition, 1e-6f});
    }
    // 自动内核拒绝非连续输入时，已有人工 RMSNorm + MUL 路径仍可正确执行。
    cases.push_back({"rms", 17, 3, 2, true, "strided", 1e-6f});
    common_json results = common_json::array();
    for (const auto & c : cases) {
        graph_case g(c);
        executor e(g, threads);
        const bool positive = c.condition == "packed" || c.condition == "zero" || c.condition == "exact_alias" || c.condition == "broadcast_nd";
        auto result = verify(g, e, mode, positive);
        result["pattern"] = c.pattern;
        result["condition"] = c.condition;
        result["width"] = c.width;
        result["rows"] = c.rows;
        result["length"] = c.length;
        results.push_back(result);
        fprintf(stderr, "\r[%zu/%zu] CPU fusion tests", results.size(), cases.size());
    }
    fprintf(stderr, "\n");
    return {{"passed", cases.size()}, {"threads", threads}, {"mode", mode}, {"cases", results}};
}

static common_json benchmark(const config & c, int threads, const std::string & mode, int repeats, int iterations) {
    graph_case g(c);
    executor e(g, threads);
    auto correctness = verify(g, e, mode, true);
    g.reset();
    for (int i = 0; i < 3; ++i) {
        e.run(g, e.fusion);
    }
    common_json samples = common_json::array();
    for (int r = 0; r < repeats; ++r) {
        const auto start = clock_type::now();
        for (int i = 0; i < iterations; ++i) {
            e.run(g, e.fusion);
        }
        samples.push_back(elapsed_us(start) / iterations);
    }
    return {{"mode", mode}, {"pattern", c.pattern}, {"width", c.width}, {"rows", c.rows}, {"length", c.length},
            {"broadcast", c.broadcast}, {"threads", threads}, {"buffer_bytes", g.bytes},
            {"iterations", iterations}, {"samples_us", samples}, {"correctness", correctness}};
}

static std::vector<config> transformer_cases() {
    std::vector<config> cases;
    for (const char * pattern : {"ffn_gelu", "ffn_swiglu", "ffn_swiglu_native", "attention", "transformer"}) {
        for (const int tokens : {1, 7}) {
            for (const uint32_t seed : {1234u, 2026u, 31415u}) {
                config c;
                c.pattern = pattern;
                c.width = 64;
                c.rows = tokens;
                c.heads = 4;
                c.ffn = 128;
                c.past = tokens == 1 ? 15 : 0;
                c.seed = seed;
                cases.push_back(c);
                c.condition = "f16_weights";
                cases.push_back(c);
            }
        }
    }
    return cases;
}

static common_json test_transformers(int threads, const std::string & mode) {
    const auto cases = transformer_cases();
    common_json results = common_json::array();
    for (const auto & c : cases) {
        graph_case g(c);
        executor e(g, threads);
        auto result = verify(g, e, mode, false);
        result["pattern"] = c.pattern;
        result["tokens"] = c.rows;
        result["past"] = c.past;
        result["seed"] = c.seed;
        result["weights"] = c.condition == "f16_weights" ? "f16" : "f32";
        results.push_back(result);
        fprintf(stderr, "\r[%zu/%zu] Transformer fusion tests", results.size(), cases.size());
    }
    fprintf(stderr, "\n");
    return {{"passed", cases.size()}, {"threads", threads}, {"mode", mode}, {"cases", results}};
}

static common_json profile_segments(graph_case & g, executor & e, int iterations) {
    common_json result = common_json::array();
    g.reset();
    e.run(g, e.fusion);
    int cursor = 0;
    for (int first = 0; first < g.graph->n_nodes;) {
        auto * node = g.graph->nodes[first];
        if (ggml_op_is_empty(node->op) || !(node->flags & GGML_TENSOR_FLAG_COMPUTE)) {
            ++first;
            continue;
        }
        int last = first;
        const ggml_cpu_fusion_step * original = nullptr;
        if (cursor < e.fusion.count && e.fusion.steps[cursor].first == first) {
            original = &e.fusion.steps[cursor++];
            last = original->last;
        }
        auto graph = *g.graph;
        graph.nodes += first;
        graph.n_nodes = last - first + 1;
        ggml_cpu_fusion_step local{};
        if (original) {
            local = *original;
            local.first = 0;
            local.last -= first;
        }
        const ggml_cpu_fusion_plan plan = {original ? &local : nullptr, original ? 1 : 0};
        const auto start = clock_type::now();
        for (int i = 0; i < iterations; ++i) {
            require(ggml_cpu_compute_with_fusion_plan(&graph, &e.plan, &plan) == GGML_STATUS_SUCCESS, "segment profiling failed");
        }
        result.push_back({{"first", first}, {"last", last}, {"name", node->name}, {"op", ggml_op_name(node->op)},
                          {"kind", !original ? "ordinary" : original->kind == GGML_CPU_FUSION_GENERATED ? "generated" :
                                   original->kind == GGML_CPU_FUSION_NATIVE_CALL ? "native_call" : "manual"},
                          {"isolated_us", elapsed_us(start) / iterations}});
        first = last + 1;
    }
    return result;
}

static common_json benchmark_transformer(const config & c, int threads, const std::string & mode, int repeats, int iterations) {
    graph_case g(c);
    executor e(g, threads);
    auto correctness = verify(g, e, mode, false);
    g.reset();
    for (int i = 0; i < 3; ++i) {
        e.run(g, e.fusion);
    }
    common_json samples = common_json::array();
    for (int r = 0; r < repeats; ++r) {
        const auto start = clock_type::now();
        for (int i = 0; i < iterations; ++i) {
            e.run(g, e.fusion);
        }
        samples.push_back(elapsed_us(start) / iterations);
    }
    return {{"mode", mode}, {"pattern", c.pattern}, {"hidden", c.width}, {"tokens", c.rows}, {"past", c.past},
            {"heads", c.heads}, {"ffn", c.ffn}, {"seed", c.seed}, {"threads", threads}, {"buffer_bytes", g.bytes},
            {"samples_us", samples}, {"correctness", correctness}, {"segments", profile_segments(g, e, 3)},
            {"profile_note", "独立执行段包含图启动开销，用于定位热点；不能相加或当作原图耗时占比"}};
}

#ifndef _WIN32
static std::vector<double> barrier_samples;
static int barrier_iterations;

static void barrier_kernel(const ggml_compute_params * params, ggml_tensor * const * nodes) {
    GGML_UNUSED(nodes);
    const auto start = clock_type::now();
    for (int i = 0; i < barrier_iterations; ++i) {
        ggml_barrier(params->threadpool);
    }
    barrier_samples[params->ith] = elapsed_us(start) / barrier_iterations;
}

static common_json calibrate_barrier(int threads) {
    graph_case g({"elementwise", 256, threads, 2, true, "packed", 1e-6f});
    executor e(g, threads);
    ggml_cpu_fusion_step step = {0, g.graph->n_nodes - 1, barrier_kernel, GGML_CPU_FUSION_MANUAL};
    const ggml_cpu_fusion_plan calibration = {&step, 1};
    barrier_samples.resize(e.plan.n_threads);
    barrier_iterations = 100;
    e.run(g, calibration);
    barrier_iterations = 1000;
    e.run(g, calibration);
    common_json samples = common_json::array();
    for (const double value : barrier_samples) {
        samples.push_back(value);
    }
    return {{"threads", threads}, {"threads_effective", e.plan.n_threads}, {"iterations", barrier_iterations},
            {"per_thread_us_per_barrier", samples}, {"note", "空载线程池屏障标定，包含循环开销；不能替代真实算子间的等待时间"}};
}
#endif

int main(int argc, char ** argv) {
    try {
        const std::string command = argc > 1 ? argv[1] : "test";
        if (command == "--help") {
            puts("test-cpu-fusion {test|export|bench|barrier|transformer-test|transformer-export|transformer-bench} [--mode off|manual|auto] [--output FILE] [--threads N]\n"
                 "bench: --pattern rms|elementwise|silu --width N --rows N --length 2..31 --broadcast 0|1 --repeats N --iterations N --max-mib N\n"
                 "transformer-bench: --pattern ffn_gelu|ffn_swiglu|ffn_swiglu_native|attention|transformer --width N --rows N --heads N --ffn N --past N --seed N\n"
                 "mode asserts the selected path; off requires GGML_CPU_DISABLE_FUSION=1, manual requires a build without generated kernels");
            return 0;
        }
        config c;
        std::string mode = "manual", output;
        int threads = 4, repeats = 7, iterations = 10, max_mib = 1024;
        for (int i = 2; i < argc; i += 2) {
            require(i + 1 < argc, "missing option value");
            const std::string key = argv[i], value = argv[i + 1];
            if (key == "--mode") { mode = value; }
            else if (key == "--output") { output = value; }
            else if (key == "--pattern") { c.pattern = value; }
            else {
                size_t consumed = 0;
                const int n = std::stoi(value, &consumed);
                require(consumed == value.size() && n >= 0 && n <= 1048576, "invalid integer option");
                if      (key == "--threads")    { threads = n; }
                else if (key == "--width")      { c.width = n; }
                else if (key == "--rows")       { c.rows = n; }
                else if (key == "--length")     { c.length = n; }
                else if (key == "--broadcast")  { require(n <= 1, "broadcast must be 0 or 1"); c.broadcast = n != 0; }
                else if (key == "--repeats")    { repeats = n; }
                else if (key == "--iterations") { iterations = n; }
                else if (key == "--max-mib")    { max_mib = n; }
                else if (key == "--heads")      { c.heads = n; }
                else if (key == "--ffn")        { c.ffn = n; }
                else if (key == "--past")       { c.past = n; }
                else if (key == "--seed")       { c.seed = uint32_t(n); }
                else { throw std::runtime_error("unknown option: " + key); }
            }
        }
        require(threads > 0 && threads <= GGML_MAX_N_THREADS && repeats > 0 && iterations > 0, "invalid execution parameters");
        require(c.width > 0 && c.rows > 0 && c.length >= 2 && c.length <= 31, "invalid graph dimensions");
        require(c.pattern == "rms" || c.pattern == "elementwise" || c.pattern == "silu" || is_transformer(c.pattern), "unknown pattern");
        require(mode == "off" || mode == "manual" || mode == "auto", "unknown fusion mode");
        // 同时计入张量存储、参考输出、比较输出及分配余量，分配之前检查预算。
        require(c.heads > 0 && c.ffn > 0, "invalid Transformer dimensions");
        if (is_transformer(c.pattern)) {
            require(c.width % c.heads == 0 && (c.width / c.heads) % 2 == 0, "RoPE requires an even head dimension");
        }
        const uint64_t estimate = is_transformer(c.pattern) ? sizeof(float) *
            (8 * uint64_t(c.width) * c.width + 6 * uint64_t(c.width) * c.ffn + 40 * uint64_t(c.width) * c.rows +
             12 * uint64_t(c.ffn) * c.rows + 12 * uint64_t(c.heads) * c.rows * (uint64_t(c.past) + c.rows) +
             8 * uint64_t(c.width) * c.past) + 4 * 1024 * 1024 :
            uint64_t(c.width) * c.rows * sizeof(float) * (c.length + 6) + 1024 * 1024;
        require(estimate <= uint64_t(max_mib) * 1024 * 1024, "memory budget exceeded");
        ggml_cpu_init();
        common_json result;
        if (command == "export" || command == "transformer-export") {
            result = {{"format", "ggml-fusion-graph"}, {"version", 1}, {"graphs", common_json::array()}};
            auto cases = command == "export" ? positive_cases() : transformer_cases();
            if (command == "transformer-export" && is_transformer(c.pattern)) {
                cases = {c};
            }
            for (const auto & item : cases) {
                graph_case g(item);
                const std::string stage = is_transformer(item.pattern) ? item.pattern + (item.rows == 1 ? ":decode" : ":prefill") : "synthetic";
                result["graphs"].push_back(export_fusion_graph(g.graph, stage.c_str()));
            }
        } else if (command == "transformer-test") {
            result = test_transformers(threads, mode);
        } else if (command == "transformer-bench") {
            require(is_transformer(c.pattern), "transformer-bench requires a Transformer pattern");
            result = benchmark_transformer(c, threads, mode, repeats, iterations);
        } else if (command == "test") {
            result = test_all(threads, mode);
        } else if (command == "bench") {
            result = benchmark(c, threads, mode, repeats, iterations);
#ifndef _WIN32
        } else if (command == "barrier") {
            result = calibrate_barrier(threads);
#endif
        } else {
            throw std::runtime_error("unknown command: " + command);
        }
        if (output.empty()) {
            puts(result.dump().c_str());
        } else {
            std::ofstream stream(output);
            stream << result.dump(2) << '\n';
            require(stream.good(), "cannot write output: " + output);
        }
        return 0;
    } catch (const std::exception & e) {
        fprintf(stderr, "test-cpu-fusion: %s\n", e.what());
        return 1;
    }
}

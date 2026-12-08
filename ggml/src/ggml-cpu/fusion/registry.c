// 离线编译器把 Fusion IR 同时翻译为 C 内核和匹配描述符，二者通过函数指针关联。
// 本文件在 CPU 执行计划构建阶段检查真实子图是否满足描述符约束；命中后返回节点范围和内核入口。
// 匹配过程只读取原图，不替换节点或修改分配计划；工作线程随后执行内核并跳过融合段的其余节点。
#include "fusion-plan.h"
#include "ggml-cpu-impl.h"
#include "vec.h"

enum fusion_index_map {
    // 输入与输出四维形状相同，生成内核按 row * width + col 访问。
    FUSION_INDEX_IDENTITY,
    // 输入只有一个行向量，各输出行共享该向量，生成内核只按 col 访问。
    FUSION_INDEX_ROW,
    FUSION_INDEX_BROADCAST,
};

// 一个外部输入的运行时绑定。node 是融合段内的相对下标，src 是该节点的输入槽位。
// 例如 { 1, 0, ... } 表示从第二个节点的 src[0] 取得张量，不假设它一定是权重或前一节点的输出。
struct fusion_input_spec {
    int node;
    int src;
    enum fusion_index_map index_map;
};

// 一个语义节点的运算和有序依赖。GGML 将 SiLU 等运算放在 UNARY 下，因此还需要 unary 区分具体语义。
// args 的非负值引用融合段内的节点，负值 -i-1 引用 inputs[i]；例如 { 0, -2 } 表示节点 0 的结果与外部输入 1。
struct fusion_node_spec {
    enum ggml_op op;
    enum ggml_unary_op unary;
    int n_args;
    int args[2]; // 仅前 n_args 项有效；当前基础算子最多有两个输入。
};

// 一个候选内核的完整匹配契约。nodes 保留原图依赖，即使内核内部经过公共子表达式消除，也不能省略匹配检查。
// 当前契约只允许一个输出，绑定最后一个节点；count 因此同时决定匹配长度和执行时跳过的节点范围。
struct kernel_spec {
    int count;
    int n_inputs;
    const struct fusion_node_spec * nodes;
    const struct fusion_input_spec * inputs;
    ggml_cpu_fusion_kernel compute;
};

struct native_spec {
    enum ggml_op op;
    enum ggml_unary_op unary;
    ggml_cpu_fusion_kernel compute;
};

// Match the native GELU path, including its optional FP16 lookup table.
static float fusion_gelu_f32(float x) {
    float y;
    ggml_vec_gelu_f32(1, &y, &x);
    return y;
}

static float fusion_gelu_quick_f32(float x) {
    float y;
    ggml_vec_gelu_quick_f32(1, &y, &x);
    return y;
}

// 生成文件提供内核函数、输入和节点描述数组，以及 registered 注册表。
// 描述符下标、节点数、输入数和参数绑定已经由编译器校验；这里检查的是本次运行的真实张量。
#include "fusion-kernels.inc"

// 内核使用 float 指针和紧密行索引，所以类型、连续布局、有效存储和非空形状必须同时满足。
static bool packed_f32(const struct ggml_tensor * t) {
    return t && t->data && t->type == GGML_TYPE_F32 && ggml_is_contiguous(t) && !ggml_is_empty(t);
}

// 检查最终输出写回是否会破坏尚未读取的输入。此检查只针对实际被内核读取的外部输入。
// 完全同址、同形状可以逐元素写回：线程独占输出行，行归约在该行写回之前完成。
// 部分重叠或广播向量与多行输出共享存储会造成跨元素、跨线程覆盖，必须拒绝。
static bool safe_read(const struct ggml_tensor * t, const struct ggml_tensor * dst) {
    if (!packed_f32(t)) {
        return false;
    }
    const uintptr_t a = (uintptr_t) t->data;
    const uintptr_t b = (uintptr_t) dst->data;
    if (a == b) {
        return ggml_are_same_shape(t, dst);
    }
    // 按地址顺序比较起点距离与前一个区间长度，避免用“地址 + 长度”计算区间末端时溢出。
    return a < b ? b - a >= ggml_nbytes(t) : a - b >= ggml_nbytes(dst);
}

// first 是 CPU 图的绝对节点下标；从这里开始，描述符中的节点编号都相对于 nodes。
// 调用方已确认融合段未越过图末尾。检查失败只表示本内核不适用，由上层继续尝试其他内核或原执行路径。
static bool matches_ir(const struct kernel_spec * spec, const struct ggml_cgraph * graph, int first) {
    struct ggml_tensor * const * nodes = graph->nodes + first;
    const struct ggml_tensor * dst = nodes[spec->count - 1];
    if (!packed_f32(dst)) {
        return false;
    }
    // 编译器限制每个子图最多 31 个节点，每个节点最多两个输入，因此外部输入最多 62 个。
    // inputs 解析一次后供依赖检查复用；uses 统计子图内部对每个中间结果的引用边数。
    const struct ggml_tensor * inputs[62];
    int uses[31] = { 0 };
    for (int i = 0; i < spec->n_inputs; ++i) {
        const struct fusion_input_spec * binding = &spec->inputs[i];
        const struct ggml_tensor * input = nodes[binding->node]->src[binding->src];
        if (!safe_read(input, dst)) {
            return false;
        }
        // 广播方式已经写入 IR，运行时必须与它一致，不能根据当前形状临时选择另一种索引算法。
        if (binding->index_map == FUSION_INDEX_IDENTITY) {
            if (!ggml_are_same_shape(input, dst)) {
                return false;
            }
        } else {
            if (input->ne[0] != dst->ne[0] ||
                    (binding->index_map == FUSION_INDEX_ROW && !ggml_is_vector(input))) {
                return false;
            }
            for (int dim = 1; dim < GGML_MAX_DIMS; ++dim) {
                if (dst->ne[dim] % input->ne[dim] != 0) {
                    return false;
                }
            }
        }
        // 外部输入必须在进入融合段前就可用。若它其实是段内节点，跳过原节点后就可能读到未计算的数据。
        // 段内数据流应由 args 的非负引用表达，并由生成内核的局部值传递。
        for (int j = 0; j < spec->count; ++j) {
            if (input == nodes[j]) {
                return false;
            }
        }
        inputs[i] = input;
    }
    for (int j = 0; j < spec->count; ++j) {
        const struct ggml_tensor * node = nodes[j];
        const struct fusion_node_spec * expected = &spec->nodes[j];
        // 各语义节点共享输出迭代域；COMPUTE 标记保证不会把原图要求跳过的节点重新执行。
        if (!packed_f32(node) || !ggml_are_same_shape(node, dst) || node->op != expected->op ||
                !(node->flags & GGML_TENSOR_FLAG_COMPUTE)) {
            return false;
        }
        if (node->op == GGML_OP_UNARY && ggml_get_unary_op(node) != expected->unary) {
            return false;
        }
        for (int a = 0; a < expected->n_args; ++a) {
            const int ref = expected->args[a];
            if (ref >= 0) {
                // 内部依赖只能指向已排在前面的节点，并且必须匹配对应输入槽位中的同一个张量。
                // 逐边检查可以区分算子序列相同、数据依赖不同的子图，也允许一个中间值被多个内部节点使用。
                if (ref >= j || node->src[a] != nodes[ref]) {
                    return false;
                }
                uses[ref]++;
            } else if (node->src[a] != inputs[-ref - 1]) {
                // 同一个 IR 外部值的所有引用必须绑定同一张量；形状相同不足以证明数据流相同。
                return false;
            }
        }
    }
    for (int j = 0; j < spec->count - 1; ++j) {
        // 图中总引用数必须等于内部引用数，否则省略中间结果写回会影响外部消费者。
        // 这个 GGML 辅助函数还会拒绝中间节点的输出保留标记和 view_src，避免遗漏可观察的中间存储。
        // 最后一个节点仍会写回最终结果，因此允许它被外部使用，不在这里检查。
        if (!ggml_node_has_n_uses(graph, first + j, uses[j])) {
            return false;
        }
    }
    return true;
}

bool ggml_cpu_match_compiled(const struct ggml_cgraph * graph, int first, struct ggml_cpu_fusion_step * step) {
    int longest = 0;
    for (size_t k = 0; k < sizeof(registered)/sizeof(registered[0]); ++k) {
        const struct kernel_spec * spec = &registered[k];
        // 先过滤不可能改善当前选择的记录，再检查边界与首算子，最后才进行完整匹配。
        // 注册表末尾有 count == 0 的哨兵；第一个条件会短路，避免访问哨兵的空 nodes 指针。
        if (spec->count <= longest || spec->count > graph->n_nodes - first || graph->nodes[first]->op != spec->nodes[0].op) {
            continue;
        }
        if (matches_ir(spec, graph, first)) {
            // 保存包含两端的绝对节点范围及函数指针。更长的合法匹配可以覆盖当前选择；同长度保留先命中的记录。
            // 长度只是当前选择策略，尚不代表该内核经过性能收益评估。
            *step = (struct ggml_cpu_fusion_step) { first, first + spec->count - 1, spec->compute, GGML_CPU_FUSION_GENERATED };
            longest = spec->count;
        }
    }
    // 返回 false 时不应读取 step；上层会尝试人工融合或逐节点执行。
    if (longest > 0) {
        return true;
    }
    const struct ggml_tensor * node = graph->nodes[first];
    if (!(node->flags & GGML_TENSOR_FLAG_COMPUTE) || ggml_is_empty(node)) {
        return false;
    }
    for (size_t k = 0; k < sizeof(registered_native)/sizeof(registered_native[0]); ++k) {
        const struct native_spec * spec = &registered_native[k];
        if (node->op == spec->op && (node->op != GGML_OP_UNARY || ggml_get_unary_op(node) == spec->unary)) {
            *step = (struct ggml_cpu_fusion_step) { first, first, spec->compute, GGML_CPU_FUSION_NATIVE_CALL };
            return true;
        }
    }
    return false;
}

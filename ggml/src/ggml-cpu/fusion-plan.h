#pragma once

#include "ggml-cpu.h"

#ifdef __cplusplus
extern "C" {
#endif

struct ggml_compute_params;

// nodes 指向当前子图的连续节点段，生成内核按 IR 的绑定读取输入与参数。
typedef void (*ggml_cpu_fusion_kernel)(const struct ggml_compute_params *, struct ggml_tensor * const * nodes);

// first 和 last 都是当前 CPU 子图中的节点下标，包含两端。内核从图中取得本次输入与输出，
// 例如 [20, 21] 表示一次完成第 20 个 RMS_NORM 和第 21 个 MUL，并把结果写入 MUL 的输出。
struct ggml_cpu_fusion_step {
    int first;
    int last;
    ggml_cpu_fusion_kernel compute;
};

#ifdef GGML_CPU_GENERATED_FUSION
bool ggml_cpu_match_generated(const struct ggml_cgraph * graph, int first, struct ggml_cpu_fusion_step * step);
#endif

// 按起点递增保存互不重叠的融合段；未列入的节点仍由普通算子分派处理。
// 计划只适用于构建它的那段图及其布局、依赖和计算标记。调用方持有 steps，执行结束后用 free 释放。
struct ggml_cpu_fusion_plan {
    struct ggml_cpu_fusion_step * steps;
    int count;
};

struct ggml_cpu_fusion_plan ggml_cpu_make_fusion_plan(const struct ggml_cgraph * graph, const struct ggml_cplan * cplan);
enum ggml_status ggml_cpu_compute_with_fusion_plan(struct ggml_cgraph * graph, struct ggml_cplan * cplan,
                                                   const struct ggml_cpu_fusion_plan * fusion);

#ifdef __cplusplus
}
#endif

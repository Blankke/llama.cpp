# llama.cpp

![llama.cpp](https://raw.githubusercontent.com/ggml-org/llama-brand/refs/heads/master/logo/svg/cover/llama-cpp/cover-llama-cpp-dark.svg)

<div align="center">

<b>LLM inference in C/C++</b>

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](https://opensource.org/licenses/MIT)
[![Release](https://img.shields.io/github/v/release/ggml-org/llama.cpp?color=brightgreen)](https://github.com/ggml-org/llama.cpp/releases?q=tag:v1)
[![Nightly](https://img.shields.io/github/v/release/ggml-org/llama.cpp?label=nightly&filter=b*&color=orange)](https://github.com/ggml-org/llama.cpp/releases?q=b)
[![Server](https://img.shields.io/github/actions/workflow/status/ggml-org/llama.cpp/server.yml?label=Server)](https://github.com/ggml-org/llama.cpp/actions/workflows/server.yml)
[![Docker](https://img.shields.io/github/actions/workflow/status/ggml-org/llama.cpp/docker.yml?label=Docker)](https://github.com/ggml-org/llama.cpp/actions/workflows/docker.yml)
[![Winget](https://img.shields.io/github/actions/workflow/status/ggml-org/llama.cpp/winget.yml?label=Winget)](https://github.com/ggml-org/llama.cpp/actions/workflows/winget.yml)

[v1.0.0](https://huggingface.co/blog/ggml-org/llama-cpp-v1) / [ggml](https://github.com/ggml-org/ggml) / [ops](https://github.com/ggml-org/llama.cpp/blob/master/docs/ops.md) / [maintainer PRs](https://github.com/ggml-org/llama.cpp/pulls?q=is%3Apr%20is%3Aopen%20draft%3AFalse%20(author%3Asanmai%20OR%20author%3Argerganov%20OR%20author%3AKitaitiMakoto%20OR%20author%3Adanbev%20OR%20author%3Aaldehir%20OR%20author%3Amax-krasnyansky%20OR%20author%3ACISC%20OR%20author%3Aggerganov%20OR%20author%3Aam17an%20OR%20author%3Ajhen0409%20OR%20author%3Abartowski1182%20OR%20author%3Anikwen%20OR%20author%3Ahipudding%20OR%20author%3Aravi9%20OR%20author%3AServeurpersoCom%20OR%20author%3Athelittlefireman%20OR%20author%3Apwilkin%20OR%20author%3Areeselevine%20OR%20author%3Angxson%20OR%20author%3Ajeffbolznv%20OR%20author%3Amarty1885%20OR%20author%3A0cc4m%20OR%20author%3ATitaniumtown%20OR%20author%3Aangt%20OR%20author%3AIMbackK%20OR%20author%3Aarthw%20OR%20author%3AJohannesGaessler%20OR%20author%3AORippler%20OR%20author%3Aruixiang63%20OR%20author%3Axctan%20OR%20author%3AmasterFoad%20OR%20author%3Aallozaur%20OR%20author%3AAndreas-Krebbel%20OR%20author%3Ayomaytk%20OR%20author%3Aaendk%20OR%20author%3Awine99%20OR%20author%3Agaugarg-nv%20OR%20author%3Ataronaeo%20OR%20author%3Aforforever73%20OR%20author%3Achaxu01%20OR%20author%3Alhez%20OR%20author%3AAlekseiNikiforovIBM%20OR%20author%3Anetrunnereve%20OR%20author%3Afairydreaming%20OR%20author%3Aynankani)%20sort%3Aupdated-desc) / [dev stats](https://github.com/ggml-org/llama.cpp-dev) / [lib llama API](https://github.com/ggml-org/llama.cpp/issues/9289) / [llama-server REST API](https://github.com/ggml-org/llama.cpp/issues/9291)

</div>

## Description

The main goal of `llama.cpp` is to enable LLM (and MLLM) inference with minimal setup and state-of-the-art performance on a wide range of hardware - locally and in the cloud.

The `llama.cpp` project is built on top of the [ggml](https://github.com/ggml-org/ggml) library.

### 本 fork 的 CPU 融合实验

实验脚本面向 Linux/WSL2，使用项目 `.venv`（Python >= 3.10，仅标准库）、CMake 和 C/C++ 编译器。入口自动激活虚拟环境，采集 GGML 图，经过发现、IR 和代码生成后构建两份相同配置的 CPU 后端，并运行三组对照：A 关闭 CPU 执行计划融合，B 仅人工融合，C 使用生成融合内核和编译后的原生内核调用，并保留人工及普通回退。

默认实验按常见 Transformer 层结构构造 GELU FFN、拆分及原生 SwiGLU FFN、多头因果注意力和一层 Transformer。使用独立随机矩阵、偏置、归一化权重、残差分支及 QKV view/permute；单 token 注意力包含历史 KV，Prefill 包含因果掩码。FFN 宽度默认是隐藏维度的四倍。结构级子图实验使用 F32 权重；独立精度测试同时覆盖 F32/F16 矩阵权重及三个随机种子。真实 GGUF 模型另行进行端到端测量。

编译器区分三类执行对象：逐元素/归一化组合生成循环；矩阵乘、Softmax、RoPE、GLU、索引及搬运等生成调用 GGML CPU 内核的适配器；view/reshape/permute/transpose 保留元数据依赖。原生调用复用原工作区、线程池和同步，不计入消除中间读写的收益。当前自动循环支持 ADD、MUL、SUB、DIV、SQR、SQRT、SCALE、SiLU、GELU/GELU_ERF/GELU_QUICK、ReLU、Tanh、Sigmoid、NEG、LayerNorm 和 RMSNorm；支持连续 F32 及第 0 维不广播的逐维重复广播。GELU 复用原 CPU 路径的查表语义。

```bash
# 首次创建环境；已有 .venv 时跳过。
uv venv .venv --python /usr/bin/python3

# 默认扫描 Transformer 子图、隐藏维度、token 数、KV 长度和可用 CPU 线程数。
bash scripts/run-cpu-fusion.sh

# 完整 Transformer 对照；三轮轮换 A/B/C 顺序，每组共 15 个计时样本。
bash scripts/run-cpu-fusion.sh --suite transformer --hidden-sizes 256,768 --tokens 1,128 --past 128,512 --threads 1,2,4,8,10,16,20 --rounds 3 --repeats 5 --iterations 3

# 长链机制实验单独选择 chains；all 同时运行两类实验。
bash scripts/run-cpu-fusion.sh --suite chains --threads 1,20 --widths 256,4096 --rows 1,20,2048 --lengths 2,8

# 综合测试可指定本地更大模型，独立测量 Prefill 和 Decode；诊断需要 GDB。
bash scripts/run-model-fusion.sh models/qwen3.5-9b/Qwen3.5-9B-Q4_K_M.gguf --threads 1,20 --prefill 128 --decode 32
```

参数详见 `bash scripts/run-cpu-fusion.sh --help`。`--output` 指定新的结果目录，`--build-dir` 复用编译缓存，`--openmp OFF` 可测原生线程池，`--max-mib` 限制合成用例内存。`--model-threads` 可为耗时较长的真实模型单独指定线程扫描。默认保存在 `build-cpu-fusion/<时间>/`。

独立测试 `test-cpu-fusion` 检查完整融合链、实际调用、输出保留、外部消费者、类型、布局、广播和别名回退，并与 CPU 参考实现比较。Transformer 测试分别检查归一化输出、FFN 激活、注意力概率和最终输出，避免整体 NMSE 掩盖局部差异。NMSE 计算和默认阈值 `1e-7` 与 `test-backend-ops` 共用；最大绝对/相对误差作为诊断指标，相对误差分母下限为 F32 epsilon。原有算子测试同时执行。只有测试程序包含调用计数，性能计时使用原始内核入口。

`transformer.csv` 保存结构级子图的三组延迟、精度、融合段数和原生调用数。`graph-analysis.json` 保存全图分类、形状、步长、依赖、别名及候选停止原因。`segments.csv` 是主计时结束后独立执行各段的诊断，包含每段的图启动和同步开销，用于查找热点；各段耗时不能相加作为原图耗时，也不能直接换算热点占比。

`synthetic.csv` 记录各组延迟分布、计划构建耗时、命中、普通节点数、理论屏障/中间读写节省、张量分配及进程峰值 RSS；每个合成计时样本是 `--iterations` 次执行的平均值，`raw/` 保留样本和正确性结果。模型结果见 `model.csv`，独立 GDB 诊断记录计划调用数及实际命中的内核种类。理论读写节省不能直接换算为 DRAM 流量，三组延迟差共同包含缓存、向量化、节点调度及同步的影响；保留原图时，张量分配通常不会减少。

`raw/barrier-<线程数>.json` 单独标定现有线程池的空载屏障成本，包含循环开销。该数值辅助分析线程扩展趋势，不能直接乘以屏障数作为真实子图的同步耗时；真实算子的负载不均衡会改变等待时间。

构建完成后可独立重跑正确性检查（将路径替换为实际构建目录）：

```bash
ctest --test-dir build-cpu-fusion/<时间>/build/manual -R '^test-cpu-fusion' --output-on-failure
ctest --test-dir build-cpu-fusion/<时间>/build/generated -R '^test-cpu-fusion' --output-on-failure
```

生成构建的完整夹具测试需要 `LLAMA_CPU_FUSION_TEST_FIXTURES=ON`；实验脚本已设置。普通模型专用 IR 构建只自动注册关闭融合测试，避免把未注册的合成组合误报为内核缺陷。Fusion IR 使用版本 2，新增原生调用描述；旧实验输入应通过 `compile.py discover` 从图快照重新生成，统一入口会自动完成。

融合编译器和实验脚本的静态检查沿用仓库 CI 的 `ty` 版本：

```bash
source .venv/bin/activate
which python
uv pip install --python "$VIRTUAL_ENV/bin/python" ty==0.0.100
ty check --exit-zero-on-warning scripts/fusion ggml/src/ggml-cpu/fusion/compiler tests/test-fusion-compiler.py
python tests/test-fusion-compiler.py
```

## Quick start

A few options to get `llama.cpp` installed on your machine:

```bash
# curl
curl -LsSf https://llama.app/install.sh | sh

# powershell
irm https://llama.app/install.ps1 | iex
```

- Visit https://llama.app and follow the instructions
- Run with Docker - see our [Docker documentation](docs/docker.md)
- Download pre-built binaries from the [releases page](https://github.com/ggml-org/llama.cpp/releases)
- Build from source by cloning this repository - check out [our build guide](docs/build.md)

Once installed:

```sh
# Download and run a model directly from Hugging Face
llama cli -hf ggml-org/Qwen3.5-0.8B-GGUF

# Launch OpenAI-compatible API server
llama serve -hf ggml-org/Qwen3.5-0.8B-GGUF
```

<table align="center">
    <tr>
        <td align="center" width=50%>
            <img width="1310" height="888" alt="VLM session with `llama cli`" src="https://github.com/user-attachments/assets/88726b48-1713-48aa-a525-95a02e78afc4" />
            <i>VLM session with <b>llama cli</b></i>
        </td>
        <td align="center">
            <img width="1392" height="958" alt="Llama Chat, the built-in chat app, against `llama serve` running Qwen 3.6" src="https://github.com/user-attachments/assets/b402f972-2e32-4def-8771-8d849f08cf2e" />
            <i>Llama Chat, the built-in chat app, against <b>llama serve</b></i>
        </td>
    </tr>
<table>

## Documentation

#### Tools

- [cli](tools/cli/README.md)
- [completion](tools/completion/README.md)
- [server](tools/server/README.md)
- [Text-to-speech (TTS) models](docs/multimodal/tts.md)
- [GBNF grammars](grammars/README.md)

#### Development

- [How to build](docs/build.md)
- [Running on Docker](docs/docker.md)
- [Build on Android](docs/android.md)
- [Multi-GPU usage](docs/multi-gpu.md)
- [Performance troubleshooting](docs/development/token_generation_performance_tips.md)
- [GGML tips & tricks](https://github.com/ggml-org/llama.cpp/wiki/GGML-Tips-&-Tricks)
- [XCFramework](docs/xcframework.md)
- [Completions](docs/completions.md)
- [Models](docs/models.md)
- [Release process](docs/release.md)

## Contributing

- Contributors can open PRs
- Collaborators will be invited based on contributions
- Maintainers can push to branches in the `llama.cpp` repo and merge PRs into the `master` branch
- Any help with managing issues, PRs and projects is very appreciated!
- Read the [CONTRIBUTING.md](CONTRIBUTING.md) for more information

## Acknowledgements

- [yhirose/cpp-httplib](https://github.com/yhirose/cpp-httplib) - Single-header HTTP server, used by `llama-server` - MIT license
- [nothings/stb](https://github.com/nothings/stb) - Single-header image format decoder, used by multimodal subsystem - Public domain
- [nlohmann/json](https://github.com/nlohmann/json) - Single-header JSON library, used by various tools/examples - MIT License
- [mackron/miniaudio](https://github.com/mackron/miniaudio) - Single-header audio format decoder, used by multimodal subsystem - Public domain
- [sheredom/subprocess.h](https://github.com/sheredom/subprocess.h) - Single-header process launching solution for C and C++ - Public domain

## web server
```
./build/bin/llama-server \
  -hf SoAIHQ/Qwen3.5-9B-GGUF:Q4_K_M \
  -c 8192 \
  -t 10 \
  --host 127.0.0.1 \
  --port 9931
```
and open http://localhost:9931

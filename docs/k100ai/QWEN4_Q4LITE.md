# Qwen4-35B-A3B（Strata `q4lite`）海光 K100AI 优化归档与 SGLang 选型评估

[返回首页](../../README.md) · [K100AI 文档索引](README.md) · [SGLang R41 生产方案](https://github.com/DocPang/k100ai-sglang-qwen4-35b)

> **核心选型建议：在海光 K100AI（64 GiB HBM）上部署 Qwen4-35B-A3B，生产环境强烈建议直接使用 [SGLang R41 方案（DocPang/k100ai-sglang-qwen4-35b）](https://github.com/DocPang/k100ai-sglang-qwen4-35b)，而非本页的 Strata `q4lite` 实验分支。**
>
> **原因一句话总结**：K100AI 拥有 64 GiB HBM，完全放得下更高精度的 `EXPERTS-INT8` + BF16 骨架 + `1.35M–1.59M` L1 KV。SGLang R41 在**模型精度（INT8/BF16 vs 4-bit）、多并发吞吐（`C=8` 达 `248.4 tok/s`）、1M 上下文（100% NIAH 召回）、4K 多模态视觉与 Agent 工具调用生态**上全面占优；Strata `q4lite` 仅在单并发（`C=1`）纯文本中文问答上具备约 `+20%–55%` 延迟优势（`91.19 tok/s` 均值 / `102.19 tok/s` 峰值），本文档与补丁保留作为 `gfx928` 底层算子与 FlashHead/MTP 优化的工程参考。

---

## 1. 为什么生产环境建议直接用 SGLang？（`C=1` 与 `C>1` 全面对比）

### 1.1 单并发性能对比（Single-Concurrency，`C=1`）

| 指标 / 场景 | Strata `q4lite`（`4-bit Balanced` · 最终无损栈） | SGLang R41 `No-Spec`（`EXPERTS-INT8`） | SGLang R41 `DFlash2 bs=6`（`EXPERTS-INT8`） | 选型观察 |
| :--- | ---: | ---: | ---: | :--- |
| **Plain 无投机 Decode（`C=1`）** | **`71.42–71.77 tok/s`**（`13.9 ms/tok`） | `57.0–59.0 tok/s` | — | 4-bit 权重量化使 `q4lite` 裸解码领先约 `+22%` |
| **中文问答 / OA 办公（`C=1` 投机）** | **`91.19 tok/s` 均值**（`K=1` 峰 `97.36`；`K=2` 均 `91.01` 峰 **`102.19`**） | `57.9 tok/s`（ZH chat） | `49.1 tok/s`（`AL=1.52`） | `q4lite` 在单并发中文短问答上最快 |
| **中文深度思考（`C=1` 投机）** | 依赖 MTP（`step1=0.715`），无完整 thinking/tool 服务化 | `57.0 tok/s` | **`68.6 tok/s`**（`AL=1.90`） | 思考链场景 SGLang DFlash2 接受率稳定抬升 |
| **英文代码 / 数学推理（`C=1` 投机）** | 受限于单层 MTP（`K=1/2` 均值 `~91 tok/s`） | `59.0 tok/s` | **`109.7 tok/s`**（EN code `AL=3.33`）；**`139.2 tok/s`**（Post-1M MATH） | 高可预测任务上 SGLang DFlash2 反超 `q4lite` |
| **权重精度** | 4-bit Balanced（`~24.5 GiB` 总显存） | **W8A8 INT8 专家 + BF16 骨架** | **W8A8 INT8 专家 + BF16 骨架** | 64 GiB 显存下无需牺牲精度换 4-bit |

### 1.2 多并发与生产能力对比（Multi-Concurrency，`C>1` & 全功能）

| 能力维度 | Strata `q4lite`（实验分支） | SGLang R41（生产推荐） |
| :--- | :--- | :--- |
| **多并发吞吐（`C=8`）** | 原生面向单流设计，无 Continuous Batching / RadixCache | **No-Spec `C=8` 达 `248.4 tok/s`**（ZH chat）/ **`239.9 tok/s`**（ZH think）；**DFlash2 `C=8` 达 `230.7 tok/s` E2E / `287.8 tok/s` Decode**（`C=24` 活跃 Decode `780.6 tok/s`） |
| **单卡 L1 KV 与超长上下文** | 常规上下文（`--kv int8` 可省 50% KV 显存） | 单卡 L1 KV **`1,346,496`（DFlash2）~ `1,588,160`（No-Spec）tokens**，**1M 上下文（`1,000,138` tok）NIAH 100% 召回** + 三级 HiCache |
| **多模态视觉（4K VL）** | 不支持 | 原生支持 **4K 视觉（`3840×2160`，`8.75 s`）** + `QWEN4_VL_MAX_CONCURRENCY=1` 零 OOM 护栏 |
| **API 与 Agent 生态** | 轻量 CLI / 简易服务 | 完整 OpenAI API、Tool Calling、Structured Outputs、Thinking 解析、Router 缓存感知路由 |
| **典型适用场景** | 仅适合 **24–32 GiB 低显存卡** 或 **纯单人离线低延迟测试** | **海光 K100AI 64 GiB 单卡/多卡生产部署默认首选** |

---

## 2. Strata `q4lite` 在 K100AI（`gfx928`）上的全栈优化进展（`C=1` A/B 实测）

> 统一测试口径：单卡海光 K100AI（`gfx928`，64 GiB HBM，实测 D2D 带宽 `678.8 GB/s`，DTK 26.10），模型 `Qwen4-35B-A3B-Balanced`（`~24.5 GiB` 总显存：trunk `2.77 GiB` + experts `18.20 GiB` + packed S8 `2.77 GiB` + MTP `~0.94 GiB`），5 条办公/问答 Prompt（`oa_prompts.txt`，`--gen 150`，`temperature=0`，`C=1`）。

| 优化阶段 | 关键改动 | Plain (`C=1`) | Spec `K=1` (`C=1`) | Spec `K=2` (`C=1`) | Spec `K=3` (`C=1`) | 逐 Token 一致性 |
| :--- | :--- | ---: | ---: | ---: | ---: | :---: |
| **Baseline（无 Graph）** | 上游 `Strata-main` 原始 `q4lite` | `56.48 tok/s` | — | `54.46 tok/s`（`24.6 ms/轮`） | — | 基线 |
| **Baseline（`STRATA_Q4_GRAPH=1`）** | 开启 HIP Graph | `58.35 tok/s` | — | `55.52 tok/s`（`28.8 ms/轮`） | — | `5/5 IDENTICAL` |
| **Wave 2–6A 算子融合** | HC/FWHT 融合、S8 打包、Wave64 Router/TopK/Argmax、256 线程 MoE `k_gemv` | `71.48 tok/s` | `75.77 tok/s`（`step1 0.446`，峰 `87.48`） | `68.19 tok/s`（`23.2 ms/轮`，峰 `81.80`） | — | `5/5 IDENTICAL` |
| **+ CPU `n-gram` 后缀草稿** | `STRATA_SPEC_NGRAM=1`（3–4 token 历史精确匹配，全词表 Head） | `71.48 tok/s` | `76.52 tok/s`（`step1 0.456`） | — | — | `5/5 IDENTICAL` |
| **最终无损推荐栈（+ 512 簇 `FlashHead` MTP-only + `n-gram`）** | `STRATA_FLASHHEAD=flashhead_v2_512.bin`、`P=32`（默认仅用于 MTP，Target 走全词表 `lm_head`） | **`71.42–71.77 tok/s`**（`+27.1%`） | **`91.19 tok/s`**（`x1.28`，`step1 0.715`，`18.8 ms/轮`，峰 **`97.36`**） | **`91.01 tok/s`**（`x1.27`，`step1 0.701 / step2 0.573`，`23.0 ms/轮`，峰 **`102.19`**） | `80.44 tok/s`（`x1.13`，`28.2 ms/轮`，峰 `96.66`） | **`5/5 IDENTICAL`（150/150 bit-exact）** |
| **长上下文显存节省档（`--kv int8`）** | 启用 INT8 KV 缓存（显存减半） | `70.78 tok/s` | `75.13 tok/s`（无 FlashHead） | — | — | `5/5 IDENTICAL` |

### 为什么 `K=3` 反而不如 `K=1/K=2`？
MoE 架构在 K100AI 上每增加 1 个待验证的 draft token，verify 阶段会多激活约 `4.2–5.2 ms` 的专家权重访存；因此单层 MTP 在 `K=1`（`91.19 tok/s`）与 `K=2`（`91.01 tok/s`，峰值 `102.19 tok/s`）处达到吞吐甜点，`K=3` 因每轮耗时涨至 `28.2 ms` 回落至 `80.44 tok/s`。

---

## 3. 核心技术改动清单（17 个源码文件补丁 + 离线建表脚本）

所有修改已整理为干净统一补丁 [`patches/k100ai/qwen4-q4lite/strata-q4lite-gfx928-opt.patch`](../../patches/k100ai/qwen4-q4lite/strata-q4lite-gfx928-opt.patch) 与离线聚类脚本 [`scripts/k100ai/build_flashhead_v2.py`](../../scripts/k100ai/build_flashhead_v2.py)：

1. **`gfx928` Wave64 核心算子重写（Wave 2–6A）**：
   - `q4_hc.hpp/cu` & `q4_mixers_fn.cu`：融合 HyperConnection 与 FWHT128 量化流程，降低中间显存往返。
   - `q4_gemv.hpp/cu` & `q4_moe.cu`：针对 `gfx928` `sdot4` 指令重构 S8 打包布局与 256 线程 MoE `k_gemv`，消除 Wave64 寄存器溢出与 bank 冲突。
   - `q4_router.cu` & `q4_glue.cu`：Wave64 原生 Router / TopK / Argmax 归约内核。
   - `q4_gdn.cu`、`fused_gdn.cu`、`ling32_layers.cu`：GDN 与解码热路径 `gfx928` 适配。
2. **512 簇 `FlashHead`（默认 100% 无损 MTP-only 模式）**：
   - 离线脚本 `scripts/k100ai/build_flashhead_v2.py` 对 `lm_head`（S8_64）在 GPU 上执行 farthest-point 初始化 + 40 轮球面 k-means（512 簇）+ P95 范数缩放（MIPS 优化）+ S8_64 中心量化，生成仅 **`2.1 MB`** 的索引表 `flashhead_v2_512.bin`。
   - 运行时 MTP 阶段通过 `gemv_flashhead_argmax`（`P=32`）仅读取 `~33 MB` 候选行（对比全词表 `540 MB`），并与全词表共享同一套 `k_fwht128_quant_q8_64_slot + sdot4` 计算路径；Target 阶段默认仍走完整 `lm_head` 校验，使 `step1` 接受率从 `0.446` 跃升至 **`0.715`**，同时保持 **150/150 token IDs 逐比特精确一致**。
3. **零开销 CPU `n-gram` 后缀草稿（`STRATA_SPEC_NGRAM=1`）**：
   - 在 `q4_mtp.cu` 的 `SpecDecoder::decode` 中加入 3–4 token 历史精确后缀匹配，命中即零 GPU 开销出草稿，未命中无缝回退到 MTP，100% 无损。

### 已验证并默认关闭的实验性路径（避免精度漂移）
- **`STRATA_FLASHHEAD_TARGET=1`（近似 Target Head，默认关闭）**：开启后 Plain decode 可从 `71.5` 再提至 `73.7–74.5 tok/s`（`+2.5–3.0 tok/s`），但 2048 维空间 512 簇球面 k-means（`mean_cos ≈ 0.50`）即使在 `P=64` 下仍偶发漏掉中文候选词（`first_diff=10`），故默认关闭以保证严格无损。
- **`STRATA_ATTN_LANECELL=1`（单步 Attention 变体，默认关闭）**：在 `qsa_decode_attn.cu` 补齐 `N=1` 的 `lane_cell_attn()` 分支后 Plain 可达 `72.1–72.4 tok/s`，但因 `N=1` 与 `N=2/3` 归约顺序不同导致 `4/5` Prompt 出现浮点顺序漂移（仅 `1/5 identical`），故默认保持关闭。

---

## 4. 补丁应用与复现步骤（供研究与单并发参考）

```bash
# 1. 在上游 Strata-main 源码根目录应用本仓库补丁
cd /path/to/Strata-main
git apply /path/to/strata-k100ai/patches/k100ai/qwen4-q4lite/strata-q4lite-gfx928-opt.patch

# 2. 在海光 DTK 26.10 镜像中编译 q4lite（gfx928）
cmake -S engine/src/q4lite -B build-q4lite-gfx928 \
  -DCMAKE_BUILD_TYPE=Release -DGPU_TARGETS=gfx928
cmake --build build-q4lite-gfx928 -j$(nproc)

# 3. 离线生成 512 簇 FlashHead 索引表（约 2.1 MB，需加载已打包的 head S8 文件）
python3 /path/to/strata-k100ai/scripts/k100ai/build_flashhead_v2.py \
  /path/to/head_s8.bin /path/to/flashhead_v2_512.bin 512 40

# 4. 运行最终无损栈（推荐 K=1 或 K=2；不设置 STRATA_FLASHHEAD_TARGET 与 STRATA_ATTN_LANECELL）
export STRATA_Q4_GRAPH=1
export STRATA_FLASHHEAD=/path/to/flashhead_v2_512.bin
export STRATA_FLASHHEAD_P=32
export STRATA_SPEC_NGRAM=1

./build-q4lite-gfx928/q4_bench \
  --model /path/to/Qwen4-35B-A3B-Balanced \
  --spec-k 1 --gen 150
```

# 更新记录

## v0.4.2-qwen4（2026-12-25）— 新增 Qwen4-35B-A3B `q4lite` 实验归档与 SGLang 生产选型建议

- 新增 **Qwen4-35B-A3B-Balanced（Strata `q4lite`）** 在海光 K100AI（`gfx928`，DTK 26.10）上的 17 文件统一优化补丁 `patches/k100ai/qwen4-q4lite/strata-q4lite-gfx928-opt.patch`、512 簇球面 k-means 离线建表脚本 `scripts/k100ai/build_flashhead_v2.py` 与完整技术评估文档 `docs/k100ai/QWEN4_Q4LITE.md`。
- 单卡 `C=1` 实测（`oa_prompts.txt` 5 条 Prompt，`--gen 150`，`temperature=0`）：
  - **Plain 无投机**：`56.48 → 71.42–71.77 tok/s`（**`+27.1%`**）。
  - **最终无损推荐栈**（`STRATA_Q4_GRAPH=1` + 512 簇 MTP-only `FlashHead P=32` + `STRATA_SPEC_NGRAM=1`）：`K=1` 达 **`91.19 tok/s`**（`step1=0.715`，峰 **`97.36`**），`K=2` 达 **`91.01 tok/s`**（峰 **`102.19 tok/s`**），严格 **`5/5 IDENTICAL`（150/150 bit-exact）**；`--kv int8` 验证 `5/5 IDENTICAL`。
  - 默认关闭 `STRATA_FLASHHEAD_TARGET` 与 `STRATA_ATTN_LANECELL`（已实证存在中文词漏召回或浮点归约顺序漂移）。
- **明确生产选型结论**：在 64 GiB K100AI 上部署 Qwen4-35B-A3B，**生产环境强烈建议直接使用 [SGLang R41（DocPang/k100ai-sglang-qwen4-35b）](https://github.com/DocPang/k100ai-sglang-qwen4-35b)**（INT8/BF16 精度更高、`C=8` 多并发 `248.4 tok/s`、1M 上下文 100% NIAH、`1.35M–1.59M` L1 KV 与 4K 视觉/Agent 全功能完备）；本仓库 `q4lite` 补丁仅作为单并发低延迟与底层算子参考归档。

## v0.4.2 — Qwen3.8-Flash-Next 单卡 Decode 暴涨 +45%（长短上下文与 Prefill 协同版）

- 新增 Qwen3.8-Flash-Next `IQ3_S` 单卡冠军二进制 `bin/strata-qwen-iq3s-v042` 与生产配置 `configs/k100ai/qwen-iq3s-v042.json`，启用 `STRATA_Q6_PACKED=4`、`STRATA_HC_Q8_PACKED=4`、`STRATA_ECOSPEC_ADAPT=2`（`DRAFT_MS=2.67`）并移除 `STRATA_PREFILL_TIMING` 隐式同步开销。
- 单卡 `C=1` 真实文本冷启动长上下文实测（`--prefill 8192`，`24,576/24,576` 专家 100% 驻留 VRAM）：
  - **32K**（`32,768`→`256`）：Decode **`122.4 tok/s`**（较 v0.4.1 **`+44.7%`**），Prefill **`2,962.9 tok/s`**。
  - **128K**（`131,072`→`256`）：Decode **`108.2 tok/s`**（较 v0.4.1 **`+42.4%`**），Prefill **`2,748.0 tok/s`**。
  - **256K**（`261,632`→`256`）：Decode **`99.9 tok/s`**（较 v0.4.1 **`+51.6%`**），Prefill **`2,552.0 tok/s`**。
- 单卡 `C=1` 六任务多样化实测：`--prefill 8192` 达 **`107.2` 算术均值 / `97.6` 调和均值 / `140.6 tok/s` 峰值**（`--prefill 512` 达 **`107.5` / `97.9` / `140.1 tok/s`**），严格 **`0/6` 逐 token 精确一致**；纯文本部署可安全使用 `--prefill 12288`（32K Prefill 再增 `+4.4%`）。
- DeepSeek-V4.1-Flash 双卡/四卡统一二进制 `bin/strata-dsv41` 与配置保持与 v0.4.1 一致。

[发布说明](docs/k100ai/release-notes/v0.4.2.md)

## v0.4.1 — DeepSeek-V4.1-Flash 双卡 + 四卡统一提速版

- 统一纯净二进制 `bin/strata-dsv41` 覆盖双卡 GGUF 2.00bpw 交错 YOCO 与四卡 EXL3 2.9bpw 全显存常驻 + 无锁 P2P Direct AllReduce + `shfl32` 零 LDS 寄存器 Shuffle。

[发布说明](docs/k100ai/release-notes/v0.4.1.md)

## v0.4.0 — Qwen3.8-Flash-Next 全功能提速 + DeepSeek 双卡交错 YOCO

- Qwen3.8-Flash-Next 接入 DFlash2 投机解码、GPU 视觉与 256K 上下文；DeepSeek-V4.1-Flash 解锁双卡交错 YOCO 流水线。

[发布说明](docs/k100ai/release-notes/v0.4.0.md)

## v0.3.2 — Qwen IQ3_S 默认 256K 上下文

- 默认上下文 262,144 tokens，显存 KV 驻留 65,536 tokens。
- Qwen API 模型名统一为 `qwen3.8-flash-next`。
- 加入固定 32K 和近 256K 检索验证、发布归档命令和更新后的文档入口。
- Qwen R112 与 DeepSeek 引擎二进制沿用原版本。

[发布说明](docs/k100ai/release-notes/v0.3.2.md)

## v0.3.1 — Qwen3.8-Flash-Next IQ3_S 精确引擎

本小版本新增 Qwen3.8-Flash-Next IQ3_S 单卡生产引擎
`bin/strata-qwen-iq3s-r112`，并把已验证的精确路径和运行参数固化为发布
模板。DeepSeek-V4.1-Flash 的三套生产配置与二进制保持与 v0.3.0 一致。

- 32K 输入、256 输出：原生 Decode `45.7–45.9 tok/s`。
- 同一请求的 MTP：Decode `68.4–71.7 tok/s`，四次中位 `70.0 tok/s`。
- Prefill：32K 发布复测中，原生为 `2,856.4–2,869.4 tok/s`，MTP 为
  `2,837.3–2,851.3 tok/s`，各测四次。另用八个 8K prompt 测得
  `2,665.1–2,719.3 tok/s`。
- 默认完整路由 top-10、QSA 精确选择、目标模型验证 MTP，关闭
  prompt-lookup 后缀投机，不使用 Top-k 截断或其他近似 Prefill 算法。
- 四个原生与四个 MTP 请求均通过 input exact、output exact 和 retrieval
  门禁。
- `scripts/k100ai/serve-k100ai.sh qwen` 改为默认启动 IQ3_S，
  `qwen-iq3xxs` 保留旧 IQ3_XXS 快速档。
- 新增 `fetch-qwen-iq3s.sh`，自动恢复下载、校验并构造 IQ3_S pack 与
  MTP runtime。238 KB 的 zh60k draft vocabulary 随发布包提供。
- 修正 IQ3_XXS 分片下载目录，并让 IQ3_S / IQ3_XXS 脚本在大文件下载前
  自动补齐固定 llama.cpp 提交 `3cf0325` 的 `gguf-py`。

发布、口径和来源见
[`docs/k100ai/release-notes/v0.3.1.md`](docs/k100ai/release-notes/v0.3.1.md)。

## v0.3.0 — DeepSeek-V4.1 与 Qwen3.8-Flash-Next

本版保留完整 K100AI 项目以及 Qwen3.8-Flash-Next 的两套生产引擎，并固化
DeepSeek-V4.1-Flash R001-R179 的最终优化结果。

Qwen3.8-Flash-Next：

- 默认 `bin/strata-0.1.47`：单卡，8K/40K 验证，Decode `79.37 tok/s`。
- 对照 `bin/strata-0.1.55`：保留用于兼容与 A/B。

DeepSeek-V4.1-Flash：

- EXL3 四卡 TP1：4K 输入约 `1,374 tok/s`、32K 输入约 `1,825 tok/s`。
- EXL3 四卡 TP4：4K 输入约 `1,013 tok/s`、32K 输入约 `1,121 tok/s`，
  DSpark Decode `43.9 tok/s`。
- GGUF 双卡 TP2：4K 输入约 `505 tok/s`、32K 输入约 `625 tok/s`，
  DSpark Decode 中位数 `42.05 tok/s`。

DeepSeek 三套配置均通过 `+2%` PPL 门限和固定四项 API 测试。R179 四卡
32K 实测改善分别为 `3.63%`、`3.20%`，没有达到外部给定的 `14.5 s` /
`24 s` 目标。

本版保留原有应用、源码、配置、测试和发布工具；只移除研究实验档案、历史基准
输出和临时日志。详细说明见
[`docs/k100ai/README.md`](docs/k100ai/README.md)。

## v0.2.3 — DeepSeek 长输出基准与性能口径澄清

本版公开 DeepSeek-V4.1-Flash 的十档长输出测速，并修正此前
“69.19 tok/s”容易被误读为通用持续吞吐的问题：

- 69.19 tok/s 是 25-token 输入、64-token 规则重复输出、DSpark 开启时的短输出峰值。
- 该输出为 `455,14083,2645,344,260,1688,2645,16` 连续重复 8 次；11 轮内接受
  54 个 offered drafts 中的 52 个，命中率 96.3%。
- 同一短序列在 DSpark 关闭时为 24.32 / 24.25 tok/s，因此 2.82× 仅适用于该对照。
- 单并发、Greedy、256-token 混合内容输出的正常观测区间为 14.5–27.7 tok/s。
- 16K 档的 3.0 tok/s 是异常点：前约 128-token 阶段为 1.69 tok/s，随后约
  111-token 阶段恢复到 27.50 tok/s；相邻 12K、32K 档正常。

DeepSeek 十档结果：

| 目标输入 | 实际 prompt | TTFT | 预填充 | 输出 | 输出 tokens | 说明 |
| ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 512 | 556 | 2.079 s | 121.6 tok/s | 26.8 tok/s | 256 | 正常 |
| 2,048 | 2,092 | 3.685 s | 274.9 tok/s | 14.5 tok/s | 256 | 正常 |
| 4,096 | 4,141 | 5.768 s | 349.7 tok/s | 16.9 tok/s | 256 | 正常 |
| 8,192 | 8,237 | 9.948 s | 415.0 tok/s | 22.0 tok/s | 160 | 自然 EOS |
| 12,288 | 12,333 | 13.632 s | 452.4 tok/s | 25.8 tok/s | 256 | 正常 |
| 16,384 | 16,429 | 37.289 s | 201.8 tok/s | **3.0 tok/s** | 256 | **异常，排除出正常区间统计** |
| 32,768 | 32,813 | 38.409 s | 426.9 tok/s | 27.7 tok/s | 256 | 正常 |
| 65,536 | 65,581 | 81.431 s | 399.8 tok/s | 26.0 tok/s | 256 | 正常 |
| 131,072 | 131,117 | 191.209 s | 333.8 tok/s | 24.2 tok/s | 256 | 正常 |
| 257,901 | 257,945 | 355.155 s | 363.5 tok/s | 26.3 tok/s | 256 | 正常 |

排除 16K 异常后，正常测速档的 decode 中位数约为 **25.8 tok/s**。本版没有把短输出
DSpark 峰值当作长输出、任意内容或 1M 上下文的持续性能。本版还包含 gfx928
MMAC/QSA 研究路径、操作符质量门和发布文档更新；这些路径继续通过环境变量显式开启。

本版二进制：

| 文件 | 大小 | SHA-256 |
| --- | ---: | --- |
| `bin/strata`（Qwen 0.1.47 默认快速档） | 45,674,152 B | `bdbfd934cf605074213c78529ba3f01236381ef2252ad562ade6369d6f4056f9` |
| `bin/strata-0.1.55`（Qwen 当前对照档） | 49,496,856 B | `25d4ea83b883443d0a8bc68686c72f613cd0923a2897c2f7e9063939025e904e` |
| `bin/strata-dsv41` | 22,812,816 B | `1b0610416b3cce179983f3e439c2d4dc173122c9dc432b485450107b9116d811` |
| `bin/ds4_gguf_test` | 19,044,176 B | `6159e5e04a602f0362f23501194d63cce0bc47c2089f0b3be4dd088d486f9ee6` |

本版发布归档：

| 文件 | 大小 | SHA-256 |
| --- | ---: | --- |
| `strata-v0.2.9-k100ai-dual.tar.gz` | 70,790,149 B | `e318437e0bd5aff676dd022a737267c933a5f0df9c393fb83f1b8603073e2871` |
| `strata-v0.2.9-k100ai-dual-source.tar.gz` | 76,881,571 B | `deeffa4bc7086656b84ab8ec0507623a9fe78c44a46fdfff5c1a12038968e5b3` |
| `validation-evidence.tar.gz` | 59,981 B | `702c54ebd44d40de2dc40b0dda6ab2ab7d02712761511f28a829a5c585c9c764` |

## v0.2.2 — Qwen + DeepSeek 双模型与可复现发布

本版把 `strata-k100ai` 从单一 Qwen Docker 部署整理包，升级为面向 Hygon K100AI / gfx928 的双模型运行包：

- Qwen3.8-Flash-Next：默认 0.1.47 快速引擎，保留 0.1.55 对照引擎。
- DeepSeek-V4.1-Flash：独立 0.1.55 引擎，四卡、1M context、FP4 KV 与 DSpark。
- 两个模型都通过同一套 OpenAI / Anthropic 兼容 API 提供服务。
- 运行包与源码包分别发布，并加入确定性归档、固定镜像、固定模型 revision、二进制哈希断言和隔离安装验证。

上游基线为 **Strata v0.2.9**。本版不是 v0.2.1 的增量补丁；目录结构、启动入口和兼容范围都有变化。

## 成绩与速度

Qwen 在单卡 K100AI 64 GiB、gfx928、IQ3_XXS、INT8 KV、24,576 expert slots、prefill cap 20,480、MTP `spec=6` 下完成 matched A/B：

| 输入 | 0.1.47 快速档 | 快速档吞吐 | 0.1.55 | 0.1.55 吞吐 | 快速档倍数 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 8,190 tokens | **4,375 ms** | **1,846.2 tok/s** | 7,860 ms | 1,033.6 tok/s | **1.80×** |
| 40,057 tokens | **19,066 ms** | **2,086.1 tok/s** | 34,361 ms | 1,161.3 tok/s | **1.80×** |

- Qwen 0.1.47 decode：**79.37 tok/s**，MTP accepted **56** / offered **57**。
- Qwen 0.1.55 在 4,095-token prompt + 64-token decode：**75.83 tok/s**，MTP accepted **48** / offered **48**。
- DeepSeek 条件是 4× K100AI、IQ2_XXS、FP4 KV、DSpark：64-token decode **69.19 tok/s**，accepted **52** / offered **54**。
- DeepSeek 4,095-token prompt：**300.45 tok/s** prefill；后续 8-token decode 为 **48.32 tok/s**。

Qwen 快速档不是 bitwise：

| 输入 | Top-1 | Max abs | Mean abs | Relative L2 | Cosine |
| ---: | --- | ---: | ---: | ---: | ---: |
| 8,191 | 一致 | 2.00396 | 0.27595 | 13.04% | 0.991468 |
| 40,058 | 一致 | 4.22781 | 0.42068 | 16.71% | 0.987025 |

40,058-token 快速档和 0.1.55 的前 8 个 greedy token 完全相同。本版接受数值漂移以换取约 1.8× 的 prompt 吞吐，同时保留 0.1.55 作为 canonical 对照。

## 主要变化

### 双模型运行包

`strata-v0.2.9-k100ai-dual.tar.gz` 包含四个 gfx928 二进制：

| 文件 | 角色 | 大小 | SHA-256 |
| --- | --- | ---: | --- |
| `bin/strata` | Qwen 0.1.47 默认快速档 | 45,674,152 B | `bdbfd934cf605074213c78529ba3f01236381ef2252ad562ade6369d6f4056f9` |
| `bin/strata-0.1.55` | Qwen 0.1.55 对照档 | 49,484,096 B | `437308792b7ec08724aa90e4b11736b4f40f41c10613faa9688fbdc1723ba7ab` |
| `bin/strata-dsv41` | DeepSeek-V4.1-Flash | 22,576,544 B | `6543311f453bee2c6d61653a24f0b6282f9cb3568b17a8b889c2c5e073b12286` |
| `bin/ds4_gguf_test` | DeepSeek GGUF 算子自检 | 18,816,624 B | `0d6c8455d76815b810a38c5529bc868087e71641008e0c86843ecd8b34dd815c` |

发布页提供运行包的 `.sha256` sidecar，包内另有 `SHA256SUMS`。模型权重、MTP runtime、DeepSeek pack 和 `draft_vocab.bin` 均未进入归档。

### Qwen 使用双引擎策略

默认 `bin/strata` 继续使用已经验证的 0.1.47 K100AI 快速路径，并启用 MTP：

- gfx928 native prompt MMAC
- F16 prompt GEMM
- fused gate/up
- Q2_0 down
- HC upmix

包内同时提供 `bin/strata-0.1.55`。该引擎包含 `8544d2fa` 的 gfx928 int8 expert MMAC，可用于 canonical 对照：

- gate/up：`IQ3_XXS,IQ3_S,IQ4_XS`
- down：`Q2_0`

这不是简单“保留两个文件”：两条引擎路径分别从固定源码构建，并各自带哈希断言。

### DeepSeek-V4.1-Flash

新增 `bin/strata-dsv41` 和 `bin/ds4_gguf_test`：

- 4× K100AI
- 1,048,576-token context
- FP4 KV
- 15,360 expert slots
- Engram 2 layers / 48 lookups
- DSpark drafting
- `cpu_experts=0`、`ram_experts=0`
- 冻结 placement profile，服务使用 `--profile-readonly`

DeepSeek pack 由固定 backbone shard、Engram 和 DSpark 生成。所有下载使用逐文件 ModelScope revision，并在生成后逐文件比对 SHA-256。

### 优化内容

| 范围 | 本版采用的优化 |
| --- | --- |
| K100AI 平台 | gfx928 HIP 兼容层、DTK 2604 编译链接、rocBLAS/hipBLASLt 接口和 ggml/llama.cpp MMQ 衔接 |
| Qwen prompt attention | 默认 0.1.47 使用 native gfx928 prompt MMAC；0.1.55 暂未恢复这条路径 |
| gate/up | fused gate/up、exact IQ2 展开、wsg16 tile；0.1.55 exact 集合覆盖 IQ3_XXS、IQ3_S、IQ4_XS |
| down | Q2_0 展开与 int8 MMAC、IQ4_NL exact pre-expansion、staging 和行 tile 调整 |
| Prompt GEMM | F16 prompt GEMM、形状相关 GEMM tile、stride padding 和验证过的 Tensile solution |
| Hyper-connection | HC upmix、split/staged read、down prefetch 和单 LDS plane 分块 |
| GDN 与路由 | 八 lane GDN 递归、去掉无用 FP32 写回、常驻 expert 排序和 native/MMQ/fused 分派 |
| MTP | 外置 Q2_0 MTP runtime、`spec=6`、接受阈值 0.7、draft graph 预热和会话缓存 |
| DeepSeek 四卡 | 每卡 10 层的 `10,10,10,10` 切分、全部 routed experts 驻留 HCU、1024-token prefill chunk |
| DeepSeek KV 与 Engram | 1M FP4 resident KV、2 层 Engram、48 lookups，CPU/RAM expert lane 为 0 |
| DeepSeek drafting | DSpark Q8_0、置信度 0.65，并在 API metrics 中记录 offered/accepted drafts |
| 服务与安全 | OpenAI/Anthropic API、metrics、127.0.0.1 绑定、单次容器清理和 HCU 预检查 |
| 可复现性 | 固定镜像 digest、固定模型 revision、逐文件 SHA-256、canonical 构建路径和确定性归档 |

Qwen 0.1.55 的 prompt 回归没有被写成“已优化”：最终单卡 prompt 仍比 0.1.47 慢约 1.8 倍，本版选择把 0.1.47 作为默认快速档。

### 可复现发布

新增 `strata-v0.2.9-k100ai-dual-source.tar.gz`，发布页提供对应的 `.sha256` sidecar。

源码包包含：

```text
main/
qwen-fast-0.1.47/
llama.cpp/
BUILD_INPUTS.json
```

固定输入：

- 打包源码：v0.2.2 tag commit；准确值同时记录在 `BUILD.json` 和 `BUILD_INPUTS.json`
- 当前引擎源码：`8544d2fa6cddf61fb47edc0c3bd8a5d7d638140e`
- Qwen 快速引擎源码：`2150b1acdb48c386a9afcd64e63e2369b5a5e108`
- 上游基线：`c62d5e3a15b40ea51c96aae9e8d36928965f53ab`

两个归档均为确定性 tar/gzip：排序路径、零时间戳、空 owner/group。连续生成两次，运行包与源码包均得到相同哈希。

### 安装与启动

本版 README 以**人工步骤**为默认安装路径，不要求调用全自动下载或启动脚本。文档逐项列出：

- Python 依赖的完整 `pip --target` 安装命令
- Qwen 两个 GGUF 的精确文件名、ModelScope snapshot、URL、大小和 SHA-256
- Qwen pack 的独立转换命令与六个输出文件摘要
- MTP 所需的 31 个 tensor 名称、来源 shard 和 SHA-256
- DeepSeek 五个 backbone shard、Engram 与 DSpark 的精确下载 URL
- DeepSeek pack 的独立生成命令和八个输出摘要
- HCU 设备、容器占用、Docker 挂载、端口、启动、检查和停止命令

上述步骤见新版 README 的“手动安装与运行”。只有在用户已经理解并核对人工步骤后，才可选择使用发布包内脚本减少重复输入：

```bash
bash scripts/k100ai/setup-runtime.sh
bash scripts/k100ai/preflight.sh
```

脚本不是唯一入口，也不是复现证据。launcher 仍会检查外部资产和 HCU0-3 占用；它不会自动停止其他研究容器，只清理本次创建的容器。

## 验证结果

最终候选包在独立空目录完成解包和 runtime 安装：

- 运行包内部 `SHA256SUMS`：全部通过
- runtime 依赖安装：首次安装通过
- runtime 依赖安装：重复执行通过
- preflight：每轮 GPU 测试前后均报告 `HCU0-3 are free`

真实 GPU API：

| 测试 | 结果 |
| --- | --- |
| Qwen 默认 0.1.47 | 262,144 context，MTP，46 offered / 28 accepted |
| Qwen 0.1.55 | 262,144 context，MTP，46 offered / 28 accepted |
| DeepSeek | 1,048,576 context，FP4 KV，DSpark，14 offered / 14 accepted |
| 人工直接 Docker 启动 | Qwen 与 DeepSeek 均加载成功；DeepSeek 请求返回 2/2 接受的 drafts |

DeepSeek `ds4_gguf_test` 完成：

- KV packing
- sparse attention
- BF16 / MXFP4 / Q8_0 MMV
- token/window experts
- CPU lanes
- SwiGLU
- combine
- expertise sets
- 量化格式

最终结果：

```text
ALL OK (0 failed)
```

DeepSeek profile 测试前后均为：

```text
8db93e483b34b15dbf63a0826601f1db2107a8cfea73774e7d21d8559e0a9568
```

源码测试：

- `tests.terminal.test_drafting`：40/40
- `serve.test_dsv41`：64 通过，1 个依赖模型 pack 的测试跳过
- `serve.test_server`：360/360

## 下载

发布页应上传：

- `strata-v0.2.9-k100ai-dual.tar.gz`
- `strata-v0.2.9-k100ai-dual.tar.gz.sha256`
- `strata-v0.2.9-k100ai-dual-source.tar.gz`
- `strata-v0.2.9-k100ai-dual-source.tar.gz.sha256`
- `RELEASE.json`
- `RELEASE.json.sha256`
- 验证日志归档

模型权重和模型派生运行资产不在发布附件中。下载与生成命令见新版 README。

## 升级与兼容性

### 从 v0.2.1 升级

请安装到新的空目录，不要覆盖旧部署：

1. 下载本版运行包和源码包。
2. 校验归档与内部 `SHA256SUMS`。
3. 运行 `setup-runtime.sh`。
4. 准备新的 Qwen pack/MTP 和 DeepSeek pack。
5. 使用 `serve-k100ai.sh` 启动。

旧版目录中的 `install.sh`、`start.sh`、`compose.yaml` 和 `deployment.env` 不属于本版运行契约。

### 视觉功能

v0.2.1 的 GPU 图片编码器不包含在本版本中。Qwen 和 DeepSeek 都以 `--vision off` 运行，`/health` 会报告 `images=false`。需要视觉能力的部署应继续使用 v0.2.1，或等待单独的视觉发布。

### API 模型名

- Qwen：`qwen3.8-flash-next`
- DeepSeek：`deepseek-v4.1-flash`

旧的 `qwen3.8-flash-next-strata` 名称不再由本版配置使用。

## 已知限制

- 仅支持 Hygon K100AI `gfx928` + DTK 2604；原生 NVIDIA/CUDA 未构建。
- Qwen 0.1.55 的 prompt attention 性能回归尚未修复。
- Qwen 默认 0.1.47 是有实测边界的 drift-accepted 快速档。
- 未灌满 262,144-token Qwen 或 1,048,576-token DeepSeek 窗口做语义质量评测。
- 本版视觉关闭。
- 模型资产许可证需要使用者自行确认；运行包不重新分发模型权重。

## 文档

- [README](https://github.com/DocPang/strata-k100ai/blob/v0.2.2/README.md)
- [运行与模型资产](https://github.com/DocPang/strata-k100ai/blob/v0.2.2/docs/k100ai/README.md)
- [独立复现](https://github.com/DocPang/strata-k100ai/blob/v0.2.2/docs/k100ai/REPRODUCIBILITY.md)
- [验证结果](https://github.com/DocPang/strata-k100ai/blob/v0.2.2/docs/k100ai/VALIDATION.md)
- [来源与提交](https://github.com/DocPang/strata-k100ai/blob/v0.2.2/docs/k100ai/PROVENANCE.md)

## 致谢与许可

本项目基于 [Strata](https://github.com/Niko1221/Strata)、[llama.cpp](https://github.com/ggml-org/llama.cpp)、ISTA-DASLab 的 Qwen/DeepSeek GGUF、Unsloth 的 DSpark，以及 Hygon DTK/HyHAL 构建。

项目代码遵循 MIT License。模型、量化文件、DTK/HyHAL 和上游依赖分别遵循各自许可证。

## 历史版本

- [v0.2.1](https://github.com/DocPang/strata-k100ai/releases/tag/v0.2.1)：Qwen3.8-Flash-Next GPU 多模态视觉。
- [v0.2.0](https://github.com/DocPang/strata-k100ai/releases/tag/v0.2.0)：K100AI 优化集重基到 Strata 0.2.2。
- [v0.1.0-rc.7](https://github.com/DocPang/strata-k100ai/releases/tag/v0.1.0-rc.7)：rocBLAS Tensile solution 按形状锁定。
- [更早版本](https://github.com/DocPang/strata-k100ai/releases)：rc.1–rc.6 和首个公开部署包。

# Strata for K100AI 文档索引

[返回首页](../../README.md)

## 核心指南（v0.4.2）

- **[完整安装与从零复现指南](INSTALL.md)**：DTK 镜像选择、全部权重/视觉/MTP/DSpark 出处与校验和、原生 Docker 启动命令
- **[运行、调优与多卡共享缓存池指南](RUNTIME.md)**：显存与速度参数调优、双卡共享缓存池部署、视觉与 API 调用示例
- **[Qwen4-35B-A3B（`q4lite`）优化归档与 SGLang 选型评估](QWEN4_Q4LITE.md)**：单卡 `C=1` `91.19 tok/s`（峰 `102.19`）全栈优化、512 簇无损 `FlashHead` 补丁，以及**为何 K100AI 64 GiB 生产环境强烈建议直接使用 [SGLang R41](https://github.com/DocPang/k100ai-sglang-qwen4-35b)**
- **[v0.4.2 更新说明](release-notes/v0.4.2.md)**：Qwen3.8-Flash-Next 单卡 Decode 暴涨 `+45%`（32K `122.4` / 256K `99.9` / 6 任务均速 `107.5 tok/s`）
- **[v0.4.1 更新说明](release-notes/v0.4.1.md)**：DeepSeek-V4.1-Flash 双卡 GGUF 交错 YOCO + 四卡 EXL3 全显存常驻统一提速版
- **[v0.4.0 更新说明](release-notes/v0.4.0.md)**：完整 `v0.3.2` → `v0.4.0` 同口径成绩对照、技术改动与升级指南

## 历史记录与归档

- [全部版本发布说明](release-notes/README.md)
- [v0.3.2 发布说明](release-notes/v0.3.2.md)
- [Qwen 历史基准记录](QWEN31.md)
- [DeepSeek 历史基准记录](DEEPSEEK41.md)
- [源码复现指南](REPRODUCIBILITY.md) · [来源与校验](PROVENANCE.md) · [验证记录](VALIDATION.md)

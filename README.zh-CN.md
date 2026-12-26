# AxonMill

[English](README.md) · **简体中文**

[![CI](https://github.com/WarpFoundry/AxonMill/actions/workflows/check.yml/badge.svg?branch=main)](https://github.com/WarpFoundry/AxonMill/actions/workflows/check.yml)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)
![Platform](https://img.shields.io/badge/platform-Linux%20x86__64%20%7C%20Python%203.12-087f8c)

**在部署前验证模型的两条导出路径。** AxonMill 将同一个 BF16 解码器分别导出为 Torch Export 和 ONNX，核对执行计划和张量字节，再生成一份 MuxRT 可加载的模型目录。只有构建机需要 Python。

![验证 Torch Export 和 ONNX 的执行计划与张量后生成 MuxRT 制品](docs/pipeline.svg)

[文档](docs/README.md) · [完整测评](docs/measurements.zh-CN.md) · [MuxRT](https://github.com/WarpFoundry/MuxRT)

> **开发预览** · 当前可从源码构建 BF16 文本推理流程。逐题精度仍在验证中。

## 快速开始

在 Linux x86_64 构建机上使用 Python 3.12。从仓库根目录运行，指定可信的本地模型和一个尚不存在的输出目录。

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install '.[graph]'
axonmill hybrid-bundle "$HOME/models/Qwen3.5-0.8B" verified --capacity 1024 > build.json
```

构建成功后，保留记录文件摘要的 `build.json`，把 `verified/` 整个目录复制到设备。在 MuxRT 运行包目录执行下面的命令。

```sh
bin/muxrt chat /path/to/verified "What is the capital of France?" 16
```

## 支持的模型

**Qwen3.5-0.8B、2B 和 4B** · 仅覆盖 BF16 文本生成。三个规格均验证过两条图导入路径。可通过[导出选项](docs/hybrid.md)分别生成两份制品，独立测试每个入口。

## 推理引擎对比

**Hyperflare 0.7.8 → MuxRT 0.2.0 加载 AxonMill 制品** · RTX 5060 Ti 16 GiB，输入 512 个 token，权重与 KV 缓存均为 BF16。Hyperflare 使用本地配方对齐 KV 精度。两边使用相同权重与输入 ID，单并发贪心解码，关闭剪枝、投机解码和前缀复用。

| Qwen3.5 | 首 token（ms）↓ | 解码（tok/s）↑ | 解码提升 | 正确率 ↑ |
|---|---:|---:|---:|---:|
| 0.8B | 16.83–17.25 → 16.19–16.52 | 238.9–239.4 → 261.9–262.5 | **+9.5–9.8%** | 27.9% → 29.2% |
| 2B | 36.67–37.11 → 36.32–36.57 | 104.5 → 132.3–132.4 | **+26.6–26.7%** | 36.7% → 37.5% |
| 4B | 84.51–85.30 → 82.51–83.47 | 48.0 → 54.5–54.6 | **+13.5–13.8%** | 52.1% → 52.3% |

范围取自四轮中位数，解码按后续 15 个 token 计算，正确率来自 384 道 MMLU-Pro 留出题。0.8B 和 2B 使用 MuxRT `5ea78f6a`，4B 复测使用 `73bcd188`。总分有所提高，2B 和 4B 仍有参考模型答对而本方案答错的题。Hyperflare 的分数也存在跨轮波动。

这些数值反映引擎和制品的组合表现，不能单独归因于图编译。

## 参与项目

正在适配新模型？欢迎分享模型版本、导出参数和第一个失败的算子。提交前可查看[贡献指南](docs/development.md#contributing)。点 **Star** 收藏项目，或通过 **Watch → Custom → Releases** 订阅新版本。

## 许可证

项目采用 Apache-2.0 许可证。模型权重和依赖项遵循各自的许可证。

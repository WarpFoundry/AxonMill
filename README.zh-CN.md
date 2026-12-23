# AxonMill

[English](README.md) · **简体中文**

[![CI](https://github.com/WarpFoundry/AxonMill/actions/workflows/check.yml/badge.svg?branch=main)](https://github.com/WarpFoundry/AxonMill/actions/workflows/check.yml)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)
![Platform](https://img.shields.io/badge/platform-Linux%20x86__64%20%7C%20Python%203.12-087f8c)

[文档](docs/README.md) · [基准测试](docs/benchmarks.md) · [参与贡献](docs/development.md#contributing)

AxonMill 是面向端侧推理的可扩展离线计算图编译与优化工具。它基于同一份权重核对 Torch Export 和 ONNX 两种执行计划，生成一份可由 [MuxRT](https://github.com/WarpFoundry/MuxRT) 直接加载的模型。

- 部署前对比两种计算图，校验张量是否一致。
- 支持扩展优化策略和自定义算子，无需修改推理引擎。
- Python 和计算图依赖只需安装在构建机上。

## 快速开始

在 Linux x86_64 构建机上使用 Python 3.12，从源码根目录执行以下命令。请使用可信的本地权重，指定全新的输出目录，并为两份临时权重副本预留磁盘空间。

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install '.[graph]'
axonmill hybrid-bundle "$HOME/models/Qwen3.5-0.8B" verified --capacity 1024 > build.json
```

保留记录计算图和模型摘要的 `build.json`。将整个 `verified` 目录复制到推理设备，在解压后的 MuxRT 运行时目录执行以下命令。

```sh
bin/muxrt chat /path/to/verified "法国的首都是哪里？" 16
```

## 支持的模型

AxonMill 0.1.0 搭配 MuxRT 0.2.0，支持单张 NVIDIA 显卡上的 BF16 文本生成。

### 推理引擎对比

在 RTX 5060 Ti 上，MuxRT 分别通过 Torch Export、ONNX 和直接加载权重三种方式运行每个模型。每种方式各返回 848 条响应，三者的 token ID 和对数概率完全一致。下表统计 384 道开发用题的答对数。“失分题数”指 Hyperflare 答对而 MuxRT 答错的题数。

| Qwen3.5 | MuxRT | Hyperflare 0.7.8 | 失分题数 |
|---|---:|---:|---:|
| 0.8B | 109 | 106 | 0 |
| 2B | 131 | 130 | 2 |
| 4B | 185 | 188 | 3 |

0.8B 和 2B 均采用交替请求，每种图导入方式分别启动新的 Hyperflare 进程。关闭 MuxRT 可选层缓存的测试中，两个规模各有一道题的 Hyperflare 对数概率出现波动。4B 采用同卡分时测试。合并新旧两次对照的正确答案后，MuxRT 分别漏掉 3 道和 4 道题。详细数据见 [MuxRT 时延与显存对比](https://github.com/WarpFoundry/MuxRT#local-benchmarks)。两端的引擎和加载方式均有差异，无法单独衡量计算图导出的加速效果。

## 许可证

项目采用 Apache-2.0 许可证。模型权重和依赖项遵循各自的许可证。

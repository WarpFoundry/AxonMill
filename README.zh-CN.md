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

| Qwen3.5 | Torch Export 和 ONNX | 验证范围 |
|---|---|---|
| 0.8B | 均支持 | 编译器与推理引擎联合验证 |
| 2B | 均支持 | 原始模型与导出模型的输出一致 |
| 4B | 均支持 | 已验证分组递归头 |

仅 0.8B 通过了本机与 Hyperflare 的配对测试。2B 和 4B 直接加载原始权重的分时测试中，正确答案保留和时延均未达标。这组测试无法衡量计算图导出带来的加速效果。

## 许可证

项目采用 Apache-2.0 许可证。模型权重和依赖项遵循各自的许可证。

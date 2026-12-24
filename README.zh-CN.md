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

AxonMill 0.1.0 搭配 MuxRT 0.2.0，已验证 Qwen3.5 的 0.8B、2B 和 4B 均可通过 Torch Export 和 ONNX 导入。以下数据衡量单张 NVIDIA 显卡上的 BF16 文本生成表现，包含导出模型与推理引擎的共同影响。

## 推理引擎对比

### Hyperflare 与 MuxRT

**Qwen3.5 · RTX 5060 Ti（16 GiB）· 2026 年 12 月 24 日**。MuxRT 0.2.0 和 Hyperflare 0.7.8 使用相同的权重、分词器和输入 ID。权重与 KV 缓存均为 BF16，上下文为 1,024 个 token，单并发贪心解码，关闭剪枝、投机解码和前缀复用。

每组第一行为 Hyperflare 基线，第二行为 MuxRT 加载 AxonMill 制品的结果。输入 512 个 token，首 token 延迟（TTFT）包含预填充和服务开销，解码速度按后续 15 个 token 计算。范围取自四轮中位数，节省时间和增幅按轮配对计算。正确率来自 384 道 MMLU-Pro 留出题。

| 模型 | 引擎 | TTFT（ms）↓ | 节省（ms） | 解码（tok/s）↑ | 增幅 | 正确率 ↑ |
|---|---|---:|---:|---:|---:|---:|
| 0.8B | Hyperflare | 16.83–17.25 | — | 238.9–239.4 | — | 27.9% |
| 0.8B | MuxRT | 16.19–16.52 | +0.59–0.85 | 261.9–262.5 | +9.5–9.8% | 29.2% |
| 2B | Hyperflare | 36.67–37.11 | — | 104.5 | — | 36.7% |
| 2B | MuxRT | 36.32–36.57 | +0.35–0.64 | 132.3–132.4 | +26.6–26.7% | 37.5% |
| 4B | Hyperflare | 84.74–85.57 | — | 48.0 | — | 52.1% |
| 4B | MuxRT | 82.99–84.99 | -0.19 … +1.97 | 54.4–54.6 | +13.5–13.8% | 52.3% |
| [4B 复测](evidence/admission-4b/) | Hyperflare | 84.51–85.30 | — | 48.0 | — | 52.1% |
| [4B 复测](evidence/admission-4b/) | MuxRT | 82.51–83.47 | +1.17–2.52 | 54.5–54.6 | +13.5–13.8% | 52.3% |

前三组使用 MuxRT `5ea78f6a`。4B 复测使用 MuxRT `73bcd188` 和 AxonMill `de6a135`。留出集通过 24/24 项延迟检查。两种导入方式均答对 201/384 题，覆盖 Hyperflare 答对的全部 200 题，但漏掉了原始 BF16 模型答对的第 531 题。 开发集通过 24/24 项延迟检查，漏掉 Hyperflare 答对的 1 题和原始模型答对的 2 题。

**发布验收仍未通过。** 原三组测试共通过 143/144 项延迟检查，但漏掉了 Hyperflare 答对的 2 题。计入原始 BF16 模型和 MuxRT 对照配置后，去重共漏 9 题。

<details>
<summary>MuxRT 73bcd188 安装包 · 设备预填充与工作进程显存</summary>

| 模型 | 16 token（ms） | 128 token（ms） | 512 token（ms） | 采样峰值（MiB） |
|---|---:|---:|---:|---:|
| 0.8B | 4.24 | 5.44 | 15.03 | 1,520 |
| 2B | 9.69 | 11.32 | 35.26 | 5,552 |
| 4B | 23.00–23.01 | 27.73–27.75 | 81.93–82.00 | 13,170 |

[六组实测](https://github.com/WarpFoundry/MuxRT/tree/e2f3308f/replays/evidence/graph-checkpoint/hyperflare-bf16/device-73bcd188/)使用 AxonMill de6a135。设备耗时取 Torch Export 和 ONNX 两个入口的中位数范围，不含服务开销。显存单独测量，每 10 ms 采样一次，可能漏掉短时峰值。

</details>

<details>
<summary>5ea78f6a · 正确答案保留情况和输入 16、128、512 个 token 时的测速数据</summary>

各列按**开发题 / 独立题**排列。两组 MMLU-Pro 子集各 384 题。开发题用于选择策略，独立题排除了历史使用过的 2,944 个题号。漏题指对照至少一次答对、MuxRT 加载 AxonMill 制品后答错的题。最后一列合并 Hyperflare、原始 BF16 模型和 MuxRT 对照配置的结果，同一道题只计一次。

| 模型 | Hyperflare 答对 | MuxRT 答对 | 延迟达标项 | 相对 Hyperflare 漏题 | 相对全部对照漏题 |
|---|---:|---:|---:|---:|---:|
| 0.8B | 106 / 107 | 109 / 112 | 24/24 · 24/24 | 0 / 0 | 0 / 0 |
| 2B | 131–132 / 141 | 136 / 144 | 24/24 · 24/24 | 0 / 1 | 0 / 5 |
| 4B | 189 / 200 | 190 / 201 | 24/24 · 23/24 | 1 / 0 | 3 / 1 |

MuxRT 在 2B 独立题集漏掉第 11074 题，在 4B 开发题集漏掉第 11095 题。2B 开发题中，Hyperflare 对第 4832 题的答案随顺序变化。4B 独立题测试中有一项首 token 延迟比对照慢 0.19 ms。

原始 BF16 模型在开发题上按规模从小到大分别答对 103、133、189 题。AxonMill 两种导入方式在 0.8B 和 2B 上都保留了原始模型答对的全部开发题，4B 漏掉第 2479 和 11059 题。下表为独立题结果，4B 总分与原始模型相同，但漏掉第 531 题，新答对了第 7422 题。

| 模型 | 原始 BF16 | MuxRT 直接加载 | MuxRT 加载 AxonMill 制品 | 导出路径相对原始模型的漏题数 |
|---|---:|---:|---:|---:|
| 0.8B | 111 | 112 | 112 | 0 |
| 2B | 148 | 144 | 144 | 5 |
| 4B | 201 | 200 | 201 | 1 |

| 模型 | 输入 token 数 | Hyperflare TTFT（ms） | MuxRT TTFT（ms） | Hyperflare 后 15 步（ms） | MuxRT 后 15 步（ms） |
|---|---:|---:|---:|---:|---:|
| 0.8B | 16 | 9.76–10.06 | 4.79–5.34 | 62.41–62.53 | 55.37–55.56 |
| 0.8B | 128 | 10.29–10.51 | 6.27–6.66 | 62.46–62.66 | 55.67–55.77 |
| 0.8B | 512 | 16.83–17.25 | 16.19–16.52 | 62.64–62.79 | 57.15–57.26 |
| 2B | 16 | 20.28–20.49 | 10.14–10.44 | 143.14–143.25 | 112.40–112.48 |
| 2B | 128 | 20.62–20.85 | 11.89–12.16 | 143.26–143.34 | 112.56–112.67 |
| 2B | 512 | 36.67–37.11 | 36.32–36.57 | 143.50–143.56 | 113.31–113.41 |
| 4B | 16 | 44.78–44.89 | 23.37–23.91 | 311.98–312.07 | 271.54–272.44 |
| 4B | 128 | 45.49–45.77 | 28.14–28.66 | 312.13–312.17 | 272.07–272.42 |
| 4B | 512 | 84.74–85.57 | 82.99–84.99 | 312.60–312.76 | 274.76–275.57 |

每项检查比较同一导入方式（Torch Export 或 ONNX）、轮次、输入长度和阶段的延迟中位数。每个模型测两轮，共 24 项。每个中位数取自预热两次后的八次请求。增幅按同轮原始数据计算，保留一位小数。

0.8B 交替发送请求，关闭 MuxRT 可选层缓存，Hyperflare 和 MuxRT 的显存采样峰值分别为 1,658 和 1,520 MiB。2B、4B 在同一张卡上轮换进程，开启可选层缓存。两者均采用 AxonMill 计算图舍入，预填充策略分别为 `matrix` 和 `mixer-matrix`。[测量记录与复算方法](https://github.com/WarpFoundry/MuxRT/tree/6b81fbae262cff00dbcd9e8440575918061710d4/replays/evidence/graph-checkpoint/hyperflare-bf16/fresh-panels-5ea78f6a/)

</details>

### vLLM、SGLang 与 MuxRT · 2026 年 12 月 22 日

每对数值按**对照引擎 / MuxRT** 排列。[早期解码版本](https://github.com/WarpFoundry/MuxRT/tree/6e8c981c5665dd13aacd144ef9d4e6942d72b6e8/replays/evidence/graph-checkpoint/decoder-runtime-suite/) 使用 AxonMill 177379b，上下文为 640 个 token，在同一张 RTX 5060 Ti 上单并发贪心解码。两端均使用 BF16 权重和 KV 缓存，关闭剪枝、投机解码和前缀复用。输入 512 个 token，解码速度按首 token 后的 15 个 token 计算。显存峰值来自采样，漏题指对照引擎答对而 MuxRT 答错的题。

| 模型 | 对照引擎 | 首 token（ms）↓ | 解码（tok/s）↑ | 峰值显存（MiB）↓ | 答对数 / 384 ↑ | 漏题 ↓ |
|---|---|---:|---:|---:|---:|---:|
| SmolLM2-135M-Instruct | vLLM 0.35.0 | 6.45 / 6.86 | 713.1 / 600.8 | 634 / 546 | 43 / 44 | 0 |
| SmolLM2-135M-Instruct | SGLang 1.0.0 | 7.25 / 6.93 | 765.4 / 600.7 | 1218 / 546 | 44 / 44 | 1 |
| Qwen3-0.6B | vLLM 0.35.0 | 16.91 / 18.63 | 275.9 / 251.5 | 1762 / 1474 | 87 / 86 | 2 |
| Qwen3-0.6B | SGLang 1.0.0 | 16.38 / 18.59 | 289.1 / 251.9 | 2358 / 1474 | 87 / 86 | 1 |

四组测试中，MuxRT 峰值显存低 13.9–55.2%，解码速度慢 8.9–21.5%。这个输入长度下，只有 SmolLM2 对比 SGLang 时首 token 更快。两个模型均未通过验收。

<details>
<summary>历史版本、默认配置和策略实验</summary>

在 RTX 5060 Ti 上，MuxRT 分别通过 Torch Export、ONNX 和直接加载权重三种方式运行每个模型。每种方式各返回 848 条响应，三者的 token ID 和对数概率完全一致。下表统计 384 道开发用题的答对数。“失分题数”指 Hyperflare 答对而 MuxRT 答错的题数。

| Qwen3.5 | MuxRT | Hyperflare 0.7.8 | 失分题数 |
|---|---:|---:|---:|
| 0.8B | 109 | 106 | 0 |
| 2B | 131 | 130 | 2 |
| 4B | 185 | 188 | 3 |

以下为单独测得的 BF16 单并发结果。**输入 512 个 token 时的解码吞吐**（token/s，越高越好）。本组 2B 和 4B 开启可选层缓存，0.8B 关闭。

| Qwen3.5 | Hyperflare 0.7.8 | MuxRT | MuxRT 增幅 |
|---|---:|---:|---:|
| 0.8B | 239.0–239.3 | 263.3–263.7 | +10.2% |
| 2B | 104.5–104.6 | 132.2–132.3 | +26.5% |
| 4B | 47.9 | 54.5 | +13.7% |

0.8B 和 2B 均采用交替请求，每种图导入方式分别启动新的 Hyperflare 进程。关闭 MuxRT 可选层缓存的测试中，两个规模各有一道题的 Hyperflare 对数概率出现波动。4B 采用同卡分时测试。合并新旧两次对照的正确答案后，MuxRT 分别漏掉 3 道和 4 道题。详细数据见 [MuxRT 时延与显存对比](https://github.com/WarpFoundry/MuxRT#local-benchmarks)。两端的引擎和加载方式均有差异，无法单独衡量计算图导出的加速效果。

**2B 新方案答对 136/384 题，保留了两次 Hyperflare 测试和默认 MuxRT 答对的全部题目。** 4B 答对 190/384 题，仍漏掉 1 道 Hyperflare 答对的题。Hyperflare 重复运行时部分题目的对数概率发生变化，发布验收仍未通过。

<details>
<summary>12 月 24 日复核 · Qwen3.5 的预填充方案与 Hyperflare 对比</summary>

[2026 年 12 月 24 日的记录](https://github.com/WarpFoundry/MuxRT/tree/8d30f59a/replays/evidence/graph-checkpoint/hyperflare-bf16/block-policies/)使用同一张 RTX 5060 Ti、相同权重和输入、BF16 权重及 KV 缓存、单会话贪心解码。AxonMill 为每个检查点固定一种方案，MuxRT 使用同一执行程序。Hyperflare 0.7.8 沿用同卡分时测试存档，本轮未重跑。

| 模型 | 引擎与方案 | 首 token (ms) | 后续 15 token (ms) | 答对 / 384 | 漏题（本次对照 / 历次并集） | 时延达标 |
|---|---|---:|---:|---:|---:|---:|
| 2B | Hyperflare | 36.61–37.12 | 143.48–143.54 | 130 | — | — |
| 2B | MuxRT · scalar | 36.88–36.89 | 113.47–113.52 | 131 | 2 / 3 | 11/12 |
| 2B | MuxRT · matrix | 36.07–36.78 | 113.31–113.32 | 130 | 2 / 4 | 11/12 |
| 2B | MuxRT · delta-matrix | 36.33–36.60 | 113.29–113.46 | 132 | 2 / 3 | 12/12 |
| 2B | MuxRT · gqa-matrix | 36.21–36.23 | 113.28–113.31 | 133 | 1 / 2 | 12/12 |
| 2B | MuxRT · ffn-matrix | 36.07–36.19 | 113.29–113.38 | 136 | 0 / 1 | 24/24 |
| 2B | MuxRT · matrix + graph | 36.10–36.88 | 113.28–113.37 | 136 | 0 / 0 | 24/24 |
| 4B | Hyperflare | 84.47–84.83 | 312.98–313.08 | 188 | — | — |
| 4B | MuxRT · scalar | 83.53–84.06 | 275.46–275.49 | 185 | 3 / 4 | 12/12 |
| 4B | MuxRT · matrix | 83.22–84.00 | 274.82–275.14 | 189 | 1 / 2 | 12/12 |
| 4B | MuxRT · delta-matrix | 83.02–83.91 | 274.75–275.47 | 188 | 2 / 3 | 12/12 |
| 4B | MuxRT · gqa-matrix | 83.05–83.27 | 274.80–276.58 | 188 | 2 / 3 | 12/12 |
| 4B | MuxRT · mixer-matrix | 83.16–83.96 | 274.75–275.05 | 189 | 1 / 1 | 24/24 |
| 4B | MuxRT · mixer-matrix + graph | 83.03–83.85 | 274.78–275.92 | 190 | 1 / 1 | 24/24 |

[分阶段复测](https://github.com/WarpFoundry/MuxRT/tree/main/replays/evidence/graph-checkpoint/hyperflare-bf16/stage-tails/)在 2B 上仅对前馈网络使用矩阵尾行，在 4B 上仅对注意力和递归部分使用矩阵尾行。分阶段方案每行合并 Torch Export 和 ONNX 的 24 项时延检查，使用上表相同的 Hyperflare 存档。

2B 仅在前馈层使用矩阵计算时，按图舍入使答对数从 136 降至 130。改为[所有阶段都使用矩阵计算并按图舍入](https://github.com/WarpFoundry/MuxRT/tree/main/replays/evidence/graph-checkpoint/hyperflare-bf16/rounding-pairs/)后，答对数回到 136。Torch Export 和 ONNX 的输出一致，两个入口各通过 12 项时延对照。

时延列为输入 512 个 token 时的两轮中位数范围，每轮预热 2 次后测 8 次。时延达标数按 16、128、512 三种输入长度、两个阶段和两轮逐项比较，用时不超过基线即达标。delta-matrix 合并 Torch Export 和 ONNX 的范围，两条路径各通过 12 项。漏题列依次统计 MuxRT 漏掉的重建版基线正确题数、合并新旧两版基线后漏掉的不同题数。384 题用于开发选型。

</details>

</details>

## 许可证

项目采用 Apache-2.0 许可证。模型权重和依赖项遵循各自的许可证。

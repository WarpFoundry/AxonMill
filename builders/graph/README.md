# Torch 和 ONNX 原生图导入

**常用参考**　[因果注意力](#导入标准因果-sdpa) · [会话容量](#自回归会话容量与每步批量) · [自定义调用](#直接绑定-torch-和-onnx-自定义调用) · [原生 CUDA 库](#将矩阵子图绑定到原生-cuda-库)

当前安装及验收见[离线构建指南](../README.md)。下文保留迁移前各阶段的技术记录。涉及 MuxRT 旧目录、历史脚本及性能回放的命令对应 MuxRT 795d1c3a。

这是独立构建工具。Torch 前端读取 `torch.export.save` 保存的 `.pt2`。ONNX 前端直接读取 `.onnx`。两者都从输出反向找出必要节点，删除未使用的权重和分支，按首次使用顺序和投影对齐要求排列常量，生成相同格式的算子图及执行计划 v1（见 MuxRT）。CUDA 工作进程只读取原生制品。导入时只使用可信的模型文件和工作进程。

## 可选的线性层执行后端

增量 BF16 贪心图可在计划中用 `linear_providers` 指定权重与后端的映射，例如
`{"w2":"cublas"}`。同一权重的所有线性层共用原始行布局。已参与打包融合的权重
不能重复指定。当前仅支持每步一个请求，构建工作进程需要 cuBLAS 头文件，
选用这个后端时需要可动态加载的 cuBLAS 13。默认计划仍可独立运行。

按阶段选择后端时可写 `{"w2":{"prefill":"cublas","decode":"native"}}`，也可以对调。
阶段由执行计划决定，单 token 提示仍走预填充。两个阶段共享一份行布局权重，
原生阶段无法使用默认的打包布局，因此要同时评估首 token 和后续解码。

若需要保留原生解码的打包权重，可用
`{"prefill":"cublas","decode":"native","decode_layout":"packed","prefill_storage":"shared"}`。
工作进程为共享缓冲区预留最大一张入选矩阵的空间，每次预填充投影在同一 CUDA 流上
恢复 BF16 行布局并调用 cuBLAS 13。省略 `prefill_storage` 时每张入选矩阵各保留一份行布局。
两种方式均计入常驻预算，实测峰值另行检查。

共享缓冲区绑定可增加 `"min_rows":128`，取值为 2 到 `prefill_rows` 之间的整数。
工作进程按当次投影的实际行数选择路径。低于门槛时直接使用原生打包权重，
达到门槛时才恢复行布局并调用 cuBLAS。例如 513 行输入分成 512 行和 1 行时，
只有第一块触发布局转换。省略门槛保持原行为。该选项不会减少缓冲区预留，也不改变解码阶段。

若每个后端绑定都采用 cuBLAS 预填充和原生打包解码，计划可同时提供
`linear_dispatch` 的单行选择。工作进程先将选择绑定到原生指令，再分配预填充使用的
共享缓冲区或独立权重副本。组合计划不接受多行选择、未绑定的形状或不匹配的设备 SM 数量。
单行选择也适用于原生路径上只计算最后一行的投影。

MuxRT 在导入时校验映射与真实执行节点，装载时复核物理计划。
[两种图的试验](https://github.com/WarpFoundry/MuxRT/tree/main/replays/evidence/graph-checkpoint/linear-providers)中，
不同归约顺序可能改变生成结果，建议使用 AxonMill 的双面板对照后再决定是否启用。

## 导入标准因果 SDPA

静态 BF16 图可直接使用 PyTorch 的 `scaled_dot_product_attention`。Q、K、V
从二维矩阵经 `view(rows, heads, width).transpose(0, 1)` 分头，头数允许用 -1 推导。
返回值用 `transpose(0, 1).reshape_as(q)` 恢复原查询矩阵形状。各投影可以交错出现，
分头和恢复形状的中间值只能在该段内使用。要求因果模式、默认缩放、零 dropout、无外加掩码。
查询头数与 KV 头数不同时须开启 `enable_gqa` 且前者为后者的整数倍。

构建器将该段和 ONNX opset 23 的因果 Attention 在默认缩放下归一到 `causal_sdpa`。
显式 BF16 分步计算仍导入为 `causal_gqa`。AxonMill 导出这种表达式时写入节点元数据
`muxrt.attention.arithmetic=bf16-steps`，后处理应保留它。旧 ONNX 若没有该标记也没有独立的查询缩放，
无法辨认原始分步语义，需由源图重新导出并生成计划。已打包的 causal_gqa 保持原行为。
两类节点参与图摘要校验，含新节点的制品须使用新版执行器。生成阶段沿用原生分页状态和会话调度。

在仓库根目录执行以下联合检查。`HOST` 为已安装图构建器的 muxrt 路径，
`AXONMILL` 为独立优化项目根目录。测试使用临时目录，结束后清理导出图和模型包。

```sh
python3 -m builders.graph.check_sdpa "$HOST" "$AXONMILL/axonmill/compilers"
```

## 按会话预算自动选择历史存储

AxonMill 可以在构建机上调用已安装的 MuxRT 图导入器，对两种来源执行同一套候选检查。
`HOST` 指向带有图构建器的安装目录中的 `bin/muxrt`。预算单位为 MiB，覆盖所有会话槽。
以下两个命令使用独立的目标目录。

```sh
planner="$AXONMILL/axonmill/compilers/prefix.py"
python3 -I "$planner" source.pt2 torch-deploy --muxrt "$HOST" --fit-history --max-session-mib 64
python3 -I "$planner" source.onnx onnx-deploy --muxrt "$HOST" --fit-history --max-session-mib 64
```

`history-choice.json` 记录各候选的工作区字节数、选中方案和回退原因。
容量相同保留完整历史。运行时沿用标准部署接口，无需安装 AxonMill。
复验双分支样例（见 MuxRT）时，从 MuxRT 仓库执行以下命令。
解压安装包即可使用 `muxrt stream` 调用常驻 SDK，无需另行构建示例程序。

```sh
python3 -m replays.benchmarks.graph_history "$HOST" "$planner"
```

## 自回归会话容量与每步批量

单图增量贪心解码可以分别设置驻留会话数和每步最多执行的请求数。流式调用等待续写时仍持有状态，其他会话可以先执行。

```sh
"$(dirname "$HOST")/axonmill-graph" --muxrt "$HOST" decoder.onnx deployed --plan prefix-plan.json --batch-size 2 --max-sessions 4
```

批宽为 1 到 8，未指定会话上限时沿用批宽。会话上限可从批宽设到 64，实际准入还受显存限制。
导入时把上限写入 `max_sessions`，调度器按 `step_batch.forward` 组批，批宽为 1 时使用串行执行。
单会话工作区按执行器检查结果预留。总会话预算按全部槽位核算，另计常驻权重和执行开销。
导入、单计划检查及多计划检查使用同一组参数。历史双计划路由和旧版批宽策略要求会话上限等于批宽。

同一计划的多个批宽可一次准备。输入可用未规划的逻辑图目录、Torch Export 或 ONNX。输出按参数顺序编号，下例的 0、1、2 分别对应批宽 1、2、4。

```sh
axonmill-graph --muxrt "$HOST" BASE TRIALS --plan prefix-plan.json --max-sessions 4 --stage-widths 1 2 4
axonmill-graph --muxrt "$HOST" --measure-widths TRIALS/0 TRIALS/1 TRIALS/2 --fixed-sessions 4
```

批宽必须互异，介于 1 和 8 之间且不超过固定会话数。每个批宽单独送入原生工作进程检查。整组在所有检查通过后才交付。私有试验目录内可硬链接同一份权重，文件系统不支持时复制。试验期间不要原地修改权重。

固定容量测量可使用 `axonmill-graph --muxrt "$HOST" --measure-widths serial pair quad --fixed-sessions 4`。
可附加 `--width-workloads widths.json` 指定[长短混合请求](https://github.com/WarpFoundry/MuxRT/blob/main/replays/evidence/graph-checkpoint/mixed-widths/widths.json)。
`decoder-width-workloads-v1` 至少包含两组不同的请求，按文件顺序执行。
每组 `prompt_lengths` 指定各请求输入长度，`generated` 给出每个请求生成的 token 数。
输入长度与生成长度之和减一不得超过图容量。计时和跟踪使用相同的词表内合成 ID。
测量报告用 `workloads_sha256` 记录规范化 JSON 摘要。未传文件时继续使用原有短请求。

将批宽 1 放在首位，所有候选使用同一图、权重和会话容量。AxonMill 的
`select-decoder-width-v1` 据此输出策略。用 `axonmill-graph --muxrt "$HOST" --select` 选择本地部署时，
设备、主程序、调度器和会话预算必须匹配。详见[测量与选包流程](https://github.com/WarpFoundry/MuxRT/blob/main/replays/evidence/graph-checkpoint/fixed-widths/README.md)。
[实测与复现](https://github.com/WarpFoundry/MuxRT/blob/main/replays/evidence/graph-checkpoint/session-capacity/README.md)覆盖取消、复用和并发续写。

## 迁移旧版 Torch 图

MuxRT 只导入受支持的标准 Torch 图和 ONNX 图。包含私有 RMS、分组 RMS、旋转位置编码、GQA 或去噪注意力调用的旧 `.pt2` 需要从原始权重重新导出，或在 AxonMill 仓库中执行一次离线迁移。

```sh
python -m axonmill.compilers.upgrade_torch /abs/old.pt2 /abs/new.pt2
muxrt import /abs/checkpoint /abs/deployment --graph /abs/new.pt2
```

仅加载可信归档。上述默认命令要求静态图、已保存的示例输入和单个无副作用的输出。它按旧调用的数学定义重建参考计算，逐值检查示例输出后写入新文件，不覆盖原件或已有目标。示例相等只覆盖该组输入。已有原生部署和 ONNX 图无需迁移。

第三方 Torch 图可在离线迁移命令末尾追加 `--provider my_rules:register`，可重复指定。
由可信模块显式注册自定义调用的参数定义、参考函数和展开规则，见 AxonMill 的 docs/strategies.md。
展开结果仍须满足导入器支持的 ATen 子集。该流程不保留原始私有内核。

同一模块也可按域、名称和域版本为 ONNX 注册参考函数及标准函数体。使用独立离线工具转换后再导入。

```sh
python3 -m axonmill.compilers.upgrade_onnx input.onnx standard.onnx \
  --provider my_rules:register --example sample0 --example sample1
axonmill-graph --muxrt "$HOST" standard.onnx deployment
```

样例目录按输入顺序存放 TensorProto 文件 input_0.pb、input_1.pb 等。支持静态输入或下述动态矩阵，
单个自定义调用仅有一个输出、权重内嵌且无子图和局部函数的推理图。直接导入仍拒绝自定义域。
[双入口复验](https://github.com/WarpFoundry/MuxRT/blob/main/replays/evidence/graph-checkpoint/custom-import/README.md)覆盖原生包和 CUDA 输出。

含自定义调用的 BF16 矩阵图可在 AxonMill 迁移时指定 `--row-range MIN MAX`。
输入和输出须共享同一符号行，校验样例须包含两个端点，有内部行数时也须覆盖至少一个。
Torch 将导出时保存的样例计入覆盖，额外的 `--example` 指向单个张量文件。
ONNX 的每个 `--example` 指向含 `input_0.pb` 的目录。生成的 ONNX 文件使用模型元数据
`muxrt.graph.row_range` 记录两个闭区间端点，值为 JSON 整数数组。导入时须显式指定
相同或更窄的范围。没有此字段的 ONNX 文件仍使用原有导入规则。
[双入口动态回放](https://github.com/WarpFoundry/MuxRT/blob/main/replays/evidence/graph-checkpoint/dynamic-custom-import/README.md)
覆盖离线分解、部署范围检查和原生库替换。

## 导入首维可变的 BF16 矩阵

```sh
axonmill-graph --muxrt "$HOST" input.pt2 torch-deployment --row-range 1 8
axonmill-graph --muxrt "$HOST" input.onnx onnx-deployment --row-range 1 8
```

输入和输出必须共享一个符号行维度，列数各自固定。Torch 的区间须落在导出约束内，
ONNX 使用输入输出声明的同名符号。范围包含两端。运行时用扁平数组 `values`
的长度除以输入列数得到行数，拒绝不完整的行和越界输入。返回的 `shape` 记录实际行数。

工作区按上限规划，执行计划缓存按实际行数区分。支持保持行轴的逐点操作、
末轴 softmax、常量右矩阵乘法、线性投影和 RMS 归一化。转置动态行轴、将固定行数
的矩阵当作动态逐点输入及前缀追加状态均不在此契约内。

使用 `--row-range 1 12 --batch-size 4` 可让不同长度的请求共享合适的 CUDA 调用。
批宽为 1 到 8，每个请求独立预留工作区。逐点运算与 RMS 归一化可按请求分组。
对满足对齐条件的线性投影，最多 8 行的请求可以共享投影，长请求独立执行。
没有可合批操作的图不能申请多会话。原生库按请求调用，其他节点仍可合批。
AxonMill 的 `compete_matrices` 会按实际分组、输出、延迟、峰值和预算选择批宽。
参见[混合长度实测与复验](https://github.com/WarpFoundry/MuxRT/blob/main/replays/evidence/graph-checkpoint/matrix-batching/README.md)。

原生库必须通过每个允许行数的描述检查。AxonMill 用两端和可用的内部行数做输出校验。
[双入口 CUDA 回放](https://github.com/WarpFoundry/MuxRT/blob/main/replays/evidence/graph-checkpoint/dynamic-rows/README.md)
验证了同一进程内交替处理不同长度。构建器和工作进程须同时升级。

## 显式迭代同一张图

对输入输出形状相同的单输入、单输出 BF16 矩阵图，可以启用有界迭代。
例如下列命令用于列宽为 4、行数可变的导出图。固定形状时省略行范围和批宽。

```sh
axonmill-graph --muxrt "$HOST" step.onnx iterative --row-range 1 12 --batch-size 2 --max-iterations 5
echo '{"id":"a","model":"graph","task":"forward","input":{"values":[1,0,0,0],"iterations":3}}' | muxrt run iterative/deploy.json
```

Torch 的 `.pt2` 使用相同参数。部署上限为 2 到 4294967295 的整数，启用后每个请求
必须给出 1 到上限之间的整数。首轮读取请求，每轮提交后下一轮直接读取同一会话
的输出，最后一轮返回结果。工作区为上一轮和当前轮的输出分别预留空间。
不支持任意图内循环、多路反馈或与前缀计划组合。

原生算子只执行当前轮。AxonMill 可替换已识别图中的封闭子图并校验单轮及多轮输出。
未识别的 Torch 或 ONNX 自定义节点仍需导入映射或等价分解。
参见[迭代、子图替换及调度实测](https://github.com/WarpFoundry/MuxRT/blob/main/replays/evidence/graph-checkpoint/iterations/README.md)。

## 直接绑定 Torch 和 ONNX 自定义调用

对于没有分解规则的纯函数，可以从原始导出图直接生成带原生调用的部署包。
例如在受信任的构建环境中运行

```sh
axonmill-graph --muxrt "$HOST" input.pt2 deployment --bindings bindings.json \
  --operator-library provider.so --row-range 1 8 --max-iterations 3
```

固定形状、单步执行时省略最后两项。绑定文件由离线工具提供。
[双入口回放](https://github.com/WarpFoundry/MuxRT/blob/main/replays/evidence/graph-checkpoint/direct-bindings/direct_calls.json) 中
各来源的 `bindings` 对象即为完整示例。`matrix-bindings-v1` 通过 SHA-256 关联源文件和库。
每个调用声明域、名称、有序张量参数名、版本、原生操作名和 `pure-bf16-same-shape` 契约。
Torch 使用默认重载和空版本，构建进程只声明签名。ONNX 使用精确域版本，
要求内嵌权重，不接受带属性的自定义调用。一个库可以实现多个操作。

当前仅支持同形、无副作用的 BF16 矩阵输入与单个独立输出。禁止状态修改及别名写入。
库与契约均须来自可信提供者。构建器校验接口和形状，无法证明声明的语义。
用 AxonMill `direct_calls` 和独立样本检验部署输出。
执行器复用已有原生 ABI，不依赖构建机的框架或提供者代码。

已绑定原生调用的部署仍可作为子图替换的基础包。已有原生节点可作为边界，
不得被新区域覆盖。已有库的顺序和文件摘要必须与原包及绑定记录一致。
选择器回退到原图时保留已有库。
参见[混合图实测](https://github.com/WarpFoundry/MuxRT/blob/main/replays/evidence/graph-checkpoint/mixed-regions/README.md)。

## 将矩阵子图绑定到原生 CUDA 库

图构建器随包提供 operator_abi.h（见 MuxRT）。
只接受显式指定的可信共享库。检查阶段和运行阶段都会执行库内代码。
图文件不能自行指定库路径。首个库固定为 graph_ops.so，后续按编号命名为 graph_ops_1.so 等。
选择图部署时，包内 `graph_ops*.so` 文件必须与声明的槽位完全对应。
未使用原生算子库的批处理和增量解码候选也会拒绝残留库。离线策略复算由
AxonMill 独立工具执行，详见[复算示例](https://github.com/WarpFoundry/MuxRT/blob/main/replays/evidence/graph-checkpoint/plan-competition/README.md#offline-replay)。
每图最多 16 个不同的库。单库包沿用原格式。多库包使用 worker_options.operator_abi 2，
各库仍实现 C ABI 1。工作进程在加载前检查编号连续性，按节点编号分派，并复用已加载的句柄。

```sh
axonmill-graph --muxrt "$HOST" input.onnx direct --bindings pair.json \
  --operator-library first.so --extra-library second.so
axonmill-graph --muxrt "$HOST" base candidate --plan regions-v2.json \
  --operator-library second.so --retained-library first.so
```

直接导入时使用 `matrix-bindings-v2`，每项调用需提供从 0 开始的整数 `slot`。
按序重复 `--extra-library` 指定其余库。区域替换的 version 2 计划通过顶层 `slot`
选择本轮替换使用的库，可复用现有编号或在末尾新增一个库。
`--retained-library` 按编号顺序列出其余库，跳过本轮选中的库。
两种格式均使用 library_sha256 绑定首个库，extra_library_sha256 数组绑定其余库。
构建器在检查前核对各文件摘要。参见[双库回放及计划样例](https://github.com/WarpFoundry/MuxRT/blob/main/replays/evidence/graph-checkpoint/library-slots/README.md)。

```sh
axonmill-graph --muxrt "$HOST" base candidate --plan regions.json --operator-library /abs/provider.so
```

regions.json 包含 version 1、graph_sha256、weights_sha256、library_sha256 和 regions。
每个区域声明按拓扑排序的 nodes、按实现约定排序的去重外部 inputs 和 operation 名称。
区域输出沿用末节点形状，中间值不能有区域外读者。导入器重新计算依赖、临时存储和工作区，
按实际写入的权重和库核对摘要。mapping.json 保留原始提案，库文件列入部署清单。

ABI 1 支持 BF16 矩阵前向图，行数可以固定或指定范围。每次调用有 1 至 16 个连续行主序输入和一个独立输出。
插件在无 GPU 的检查环境也要能验证形状，执行时只使用传入的 CUDA 流和缓冲区，
禁止私自分配、同步、持有指针或跨 C 接口抛出异常。该契约依赖可信实现，未提供代码沙箱。
增量解码、库内跨请求批处理和私有工作区不在此版接口范围内。

可在 AxonMill 的 native_regions 命令中用一个或多个 `--provider 模块:对象`
按归一图的计算关系发现区域，免去手填节点编号。提供方只在离线构建阶段运行。
多个提案重叠时优先保留最先提交的区域。MuxRT 仍按同一格式验证具体节点、
边界输入、图和库的摘要。没有合适的区域时保留原始部署。

若多个库都能替换同一段子图，可以使用 AxonMill 的 `compete_regions`
分别构建、验证和测量，最终只发布一个部署目录。默认调用安装版测量命令，调用方可替换测量入口。
AxonMill 通过 `axonmill-graph --muxrt "$HOST" --select` 校验最终目录，在线执行无需加载
离线提供方。参见[双库选择与原图回退](https://github.com/WarpFoundry/MuxRT/blob/main/replays/evidence/graph-checkpoint/region-competition/README.md)。

直接导入只检查结构和 ABI。AxonMill 的 native_regions 命令另行比较原图和候选输出。
参见[双入口复验](https://github.com/WarpFoundry/MuxRT/blob/main/replays/evidence/graph-checkpoint/native-regions/README.md)。

## 用安装版测量候选图

安装与宿主匹配的图构建器和 CUDA 探针。在单卡环境下，对本地可信部署执行

```sh
axonmill-graph --muxrt "$HOST" --measure --base base --candidate trial candidate \
  --screen screen.json --holdout holdout.json --repeats 7 > run.json
```

可重复指定 `--candidate 名称 目录`。默认比较静态图，增量解码加 `--decoder`，
并发解码加 `--bursts round-robin`，动态矩阵加 `--matrix-bursts round-robin`。
输入面板需相互独立。该命令启动实际部署，包括其原生工作进程和算子库。
宿主路径由当前安装确定，不接受 `--host` 覆盖。返回值为含设备与制品摘要、
输出摘要、时间和显存采样的 JSON。采样可能漏掉短暂显存峰值。

AxonMill 的四个比较命令默认使用此接口，在离线进程中生成候选和选择策略。
运行成品无需加载测量模块。仍可用 `--measure MODULE:FUNCTION` 显式指定可信测量回调。
[安装版双入口验证](https://github.com/WarpFoundry/MuxRT/blob/main/replays/evidence/graph-checkpoint/installed-measurement/README.md)
覆盖四种模式。

## 按本机实测结果选择静态原生图

使用安装版或[源码入口](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/replays/benchmarks/graph_variants.py) 对原图和多个原生区域方案分别预热，
正反顺序启动进程，记录每个请求的客户端延迟、输出摘要和进程组显存。
AxonMill 的 select_regions 从筛选组选择候选，留出组未达标时回到预算内的原图。
[复验记录](https://github.com/WarpFoundry/MuxRT/blob/main/replays/evidence/graph-checkpoint/region-selection/README.md)包含测量命令和原始数据。

```sh
axonmill-graph --muxrt "$HOST" --select policy.json base first both --max-session-mib 64
```

该命令输出唯一匹配的 deploy.json 路径。graph-static-v1 策略由可信的离线工具生成。
选择时核对实际 GPU、驱动、宿主、清单、权重、工作进程、共享库和会话预算。
更换设备或文件后需重新评测。该命令不会重新运行优化器或评测请求。

## 单会话增量解码的多方案选择

`axonmill-graph --muxrt "$HOST" --measure --decoder` 接收同一张逻辑图、相同权重及工作进程的多个物理计划。
每组输入至少包含三个仅有 token_ids 的请求，筛选组和留出组按顺序匹配长度，
至少覆盖两种长度，提示内容不得重复。每个请求先生成一个 token，随后在原会话续写 16 个。
两段独立计时并核对全部输出，原始数据交给 AxonMill 的 select_regions 选择。

追加 `--top-scores` 可输出 `decoder-replay-v2`。计时结束后，独立进程连续生成 17 个 token，
逐步记录分数最高的八个 token 及原始分数（词表小于八时记录全部），并核对生成序列与分段计时一致。
该进程不计入延迟和峰值内存。AxonMill 的 `--require-top-scores` 要求所有报告包含这些数据，
逐项比对候选和原始计划。默认仍可使用旧报告。

`axonmill-graph --muxrt "$HOST" --select` 接受 graph-decoder-v1 策略，按设备和制品摘要匹配
唯一部署目录。[三种分块的实测与命令](https://github.com/WarpFoundry/MuxRT/blob/main/replays/evidence/graph-checkpoint/decoder-variants/README.md)
包括输入、进程启动顺序、显存和延迟记录。此流程只覆盖单会话，批量请求沿用原有批处理验收。

## 多请求解码的批宽选择

在同一张图、相同权重和工作进程下，以单会话为对照，用
`axonmill-graph --muxrt "$HOST" --measure --bursts round-robin` 测量不同批宽。AxonMill 离线筛选，
AxonMill 在 `axonmill-graph --muxrt "$HOST" --select` 时核对设备、驱动、宿主、部署文件和调度策略。
对没有写入调度器的旧版部署，选择和运行时都要保持 `export MUXRT_POLICY=round-robin`。
会话预算按每槽容量乘以批宽计算，与整个进程组的显存采样峰值分开检查。

[复验命令与样本](https://github.com/WarpFoundry/MuxRT/blob/main/replays/evidence/graph-checkpoint/burst-selection/README.md)
使用增量解码图。此结果不扩展静态自定义算子 ABI 的适用范围。

## 自动发布增量解码部署

AxonMill 的 `compete_decoder` 接受归一化的 Torch 与 ONNX 基础部署。
用 `--blocks` 比较单会话预填充分块，用 `--widths` 配合 `--scheduler`
比较同一计划的合批宽度。每种流量独立生成一个目录。构建、测量和排名入口均可替换。

发布前，MuxRT 核验设备、宿主、产物和总会话预算。AxonMill 逐条生成完整响应，
与分段续写或合批对照的留出组逐请求核对。发布后用 `axonmill-graph --muxrt "$HOST" --select`
校验目录内的 `competition/policy.json`。新版 AxonMill 在测量前把合批调度器写入 `deploy.json`，策略保存该文件的摘要。
`run` 和 `serve` 自动使用部署中的调度器，显式配置冲突时拒绝启动。
原生服务不需要加载离线报告，设备、预算和文件摘要仍需用上述选择命令检查。
参见[调度器绑定验证](https://github.com/WarpFoundry/MuxRT/blob/main/replays/evidence/graph-checkpoint/scheduler-binding/README.md)。
参见[实测与复验命令](https://github.com/WarpFoundry/MuxRT/blob/main/replays/evidence/graph-checkpoint/decoder-competition/README.md)。

## 独立优化器接口

联合验收接收一个可信的外部可执行文件。旧脚本第三个参数是源码目录，现改为可执行文件路径。
本次验证使用 AxonMill 的 Linux 工具，在其仓库根目录创建一次，目标文件须尚不存在。

```sh
mkdir -p dist
python3 -B -S -m axonmill.compilers.build_optimizer dist/axonmill-graph
export OPTIMIZER="$PWD/dist/axonmill-graph"
```

回到 MuxRT 仓库运行下文的复验。规划进程可以使用 Python 标准库，图导入器使用独立的前端环境。
本机原生推理进程不调用优化器。替换实现需支持所运行的验收命令，失败返回非零状态。

| 命令 | 约定 |
| --- | --- |
| `decoder-v1 --muxrt HOST --graph SOURCE --output DIR` | 对单个 .onnx 或 .pt2 生成可运行部署和 prefix-plan.json |
| `denoiser-v1 --muxrt HOST --graph SOURCE --output DIR --base BASE --checkpoint MODEL --observations TRACE` | 使用同一检查点和阶段观测生成部署和 denoiser-plan.json，两种前端的计划文件须一致 |
| `verify-v1 REPORT` | 离线核对报告、两种输入格式、流式输出和混合执行记录 |

前两项输出到新目录，含 deploy.json 及 package。可选的 `--feedback` 在三个命令间透传，
要求部署额外提供 plan-choice.json。执行文件摘要覆盖单文件制品。若另有外部配置或计划，
还应比对部署中的计划和权重摘要。脚本只执行调用方指定的可信工具。

## 一次规划并分别导入两种自回归图

AxonMill 的独立工具可对同一检查点的两个导出文件使用一份计划。任选一个入口做规划，
另一个入口独立归一化并校验计划。工具在新目录下生成 onnx 和 pt2 两个独立部署及 pair.json。
每个部署都能直接交给原生宿主。导入时须保留 ONNX 引用的外部权重。

```sh
"$OPTIMIZER" decoder-v1 --muxrt "$HOST" --graph "$EXPORTS/decoder.onnx" \
  --peer-graph "$EXPORTS/decoder.pt2" --output "$PAIR" --prefill-rows 512
python3 -m replays.benchmarks.graph_release "$HOST" "$OPTIMIZER" \
  "$EXPORTS/decoder.onnx" "$EXPORTS/decoder.pt2" --pair "$PAIR" \
  --prompt 1 8 15 --count 4 > decoder.json
"$OPTIMIZER" verify-decoder-v1 decoder.json --require-pair --require-prefix-replay
```

单会话贪心解码可以在构建时添加 `--stream-turns 16`，将每轮执行步数上限写入两个部署包。
可选的 `--cpu-placement` 支持 `inherit`、`compact` 和 `pair`。省略两个选项会保留导入器默认配置。
修改配置需要重新构建，直接改写 deploy.json 会导致配对校验失败。
[双基准实测](https://github.com/WarpFoundry/MuxRT/tree/main/replays/evidence/graph-checkpoint/paired-stream)使用制品内的配置。

`--pair` 对现有制品执行原生复验，校验来源、映射、规划器、宿主、部署配置、计划、权重和工作进程摘要。
它不会再次运行策略搜索。若需要独立比较两个入口的策略决策，仍使用不带 `--pair` 的原流程。
[实测报告与反例](https://github.com/WarpFoundry/MuxRT/tree/main/replays/evidence/graph-checkpoint/decoder-pair)覆盖两种规划顺序。

## 只保留一份运行包

对常规 BF16 导出图，`axonmill-graph --muxrt "$HOST" decoder.pt2 source.json --inspect-source`
会写入 graph-source-v1 报告。将文件替换为 decoder.onnx 也可使用。
graph_sha256 覆盖归一化后的逻辑图，weights_sha256 按原生顺序覆盖所有活跃权重，
包括 ONNX 引用的外部数据。检查过程不写权重文件，不调用 GPU 工作进程。

AxonMill 的 `decoder-v1 --single-deployment` 用上述接口检查第二份图与主入口计划。
生成的 sources.json 记录两份来源及唯一部署的信息。
完整双入口发布验证仍使用两个独立包及 pair.json。

## 从两个归档复验

在 MuxRT 源码根目录运行。DIST 应包含同版本的可信 Linux 主包、图导入器及各自的 .sha256 文件。
EXPORTS 中放置 decoder.onnx、decoder.pt2、denoiser.onnx、
denoiser.pt2。每对文件须来自同一检查点。CHECKPOINT 指向对应的 DDPM CIFAR-10 检查点。
使用带 CUDA 的 Linux 主机及具备两种前端依赖、NumPy 和 safetensors 的 Python 3.11 以上环境。

```sh
.github/scripts/smoke-graph-suite.sh "$VERSION" "$DIST" "$OPTIMIZER" "$EXPORTS" "$CHECKPOINT" > suite.json
```

该命令校验归档、解压、调用两个规划器，先检查独立输出，再对每个前端启动一个共用 GPU 的服务，
用双客户端复验交错调度、输出与进程退出。需要随主包安装的 `muxrt-cuda-probe` 和上述独立优化器。
它将工作目录和缓存限制在
TMPDIR 下的临时目录，退出后自动删除。只保留重定向的报告。此检查不运行性能基线。

可用同一个 `"$OPTIMIZER" verify-v1 /path/to/suite.json`
离线复核交错执行记录（见 MuxRT）。检查器只读取记录，不启动 GPU。

### 仅用轻量包验收

下节两次调用中的 `--graph-runtime` 均换为 `--graph-only`，DIST 只需同版本的轻量宿主和图构建器归档及校验文件。导入和部署使用相同宿主的两次独立解压。构建器的 providers 目录包含 DDPM 和 SD 1.5 VAE 的匹配信息和工作进程，图字段为空，导入时须从导出文件生成。运行时使用部署制品自带的工作进程。

### 分开验收构建机与轻量部署机

在上述两个归档之外，将同版本 `muxrt-graph-runtime` 及其校验文件放入 DIST。
`--graph-runtime` 放在版本号之前。导入时使用完整版的检查点插件及图构建器，
执行时使用单独解压的轻量宿主和 CUDA 探测程序。部署制品自身包含已选工作进程。
独立扩散对照、解码续写及两个任务的混合服务均使用轻量宿主。

```sh
suite=.github/scripts/smoke-graph-suite.sh
"$suite" --graph-runtime "$VERSION" "$DIST" "$OPTIMIZER" "$EXPORTS" "$CHECKPOINT" > fixed.json
"$suite" --graph-runtime "$VERSION" "$DIST" "$OPTIMIZER" "$EXPORTS" "$CHECKPOINT" --feedback > adaptive.json
"$OPTIMIZER" verify-v1 adaptive.json --control fixed.json \
  --runtime-archive "$DIST/muxrt-graph-runtime-$VERSION-linux-x86_64.tar.gz"
```

传入可信运行包时，AxonMill 复核归档和包内两个可执行文件的摘要。
仅有报告时可省略 `--runtime-archive`，此时只能比较报告中记录的身份。
[本机双入口验收数据](https://github.com/WarpFoundry/MuxRT/tree/main/replays/evidence/graph-checkpoint/isolated-runtime)包含固定及自适应计划。

## 安装目录联合检查

在仓库根目录提供同一解码器的两种导出、安装版主程序和外部规划器。构建环境 PATH 中的
python3 需能读取两个源文件。检查脚本只使用 Python 标准库和本仓库代码。

```sh
python3 -S -m replays.benchmarks.graph_release "$HOST" "$OPTIMIZER" \
  "$EXPORTS/decoder.onnx" "$EXPORTS/decoder.pt2" --prompt 1 8 15 --count 4 > smoke.json
"$OPTIMIZER" verify-decoder-v1 smoke.json --require-prefix-replay
```

脚本在独立临时目录构建，并在返回或异常退出时删除该目录。运行时 PATH 仅含主程序和 CUDA 探测器。
各入口使用空的独立缓存，检查首次与重复请求、跨入口生成结果，报告构建产物摘要是否相同。
从第二个输出 token 开始，脚本把原始提示和此前生成的 token 作为新请求逐步重算，每次只取下一个 token。
两路报告的 `prefix_replay` 均须按顺序覆盖全部解码步。复核使用支持该参数的 AxonMill（3eb2aaf 起）。
这是正确性检查，耗时不能用于衡量正常解码速度。
同一布局下，两份部署权重须逐字节一致，且与各自计划和选优记录中的摘要相符。允许计划、清单不同。
换布局时另行验证数值等价性。独立复核要求提示和输出各至少两个 token。
使用反馈或外部策略时，复核命令也要传入相同的 `--feedback`、`--strategy` 或 `--pipeline` 选项。
发布前需单独核对检查点与性能和质量（见 MuxRT）。

保留历史判定。当前 `graph_baseline` 将两种启动顺序分别写入 `by_order`。
AxonMill 的 `decoder-parity-v3` 直接读取原始请求，分别检验合并样本与两个启动顺序下的首 token 和后续解码耗时。融合前后答案必须一致，且保留对照答对的每道题。
各项允许持平，任一项退化都会拒绝候选。参见历史样本复算（见 MuxRT）。
以下命令对当前示例应返回 1，表示实测未达标。输入无效时返回 2。

```sh
r=replays/evidence/graph-checkpoint/prefill-sweep
root=$PWD
(cd "$AXONMILL" && python3 -S -m axonmill.compilers.qualify_decoder \
  "$root/replays/evidence/agent-mix/channel/labels.json.gz" "$root/$r/answers.json" \
  "$root/$r/abba-512.json" --require-pass) > parity.json
```

## 使用安装包

Linux x86_64 首版使用 decoder-runtime 和 decoder-builder。前者提供宿主与设备探针，后者提供原生工作进程。调度和生成阶段只需部署制品。

在源码根目录构建并验证轻量包时，设置 `VERSION` 为版本号，`OUT` 为新建的空目录。宿主构建需要 Rust、g++、nlohmann-json 和 jq。构建 CUDA 工作进程需要 CUDA 工具链。最后一步需要 NVIDIA GPU、Torch 和 ONNX。

```sh
.github/scripts/package-release.sh "$VERSION" --graph-only
.github/scripts/package-graph-builder.sh "$VERSION"
.github/scripts/smoke-graph-builder.sh "$VERSION" --graph-only
for part in runtime builder; do
    tar -C "$OUT" -xzf "dist/muxrt-graph-$part-$VERSION-linux-x86_64.tar.gz"
done
python3 -IB builders/graph/check_runtime.py "$OUT/muxrt-$VERSION-linux-x86_64"
```

解压同版本宿主与原生工作进程后，按照[安装说明](../README.md)安装 AxonMill 图前端。仅在构建机上激活装有对应框架的 Python 环境。进入解压后的主目录执行以下命令，各自使用新目标目录。

```sh
bin/axonmill-graph --muxrt bin/muxrt model.onnx onnx-base
bin/axonmill-graph --muxrt bin/muxrt model.pt2 torch-base
bin/axonmill-graph --muxrt bin/muxrt onnx-base candidate --plan plan.json
bin/muxrt run candidate/deploy.json < requests.jsonl
```

前两条命令使用 AxonMill 的图前端，无需启用搜索策略。第三条复用基础目录和外部计划，构建多个候选时无需再次读取原始模型。基础目录须来自无计划的图导入，并保留 mapping.json、package/muxrt_model.json 和 package/weights.bin。可以移除原 worker。重新打包仅提取逻辑图、来源映射和权重，按计划核对逻辑图及写入新包的权重摘要。新 worker 重新检查依赖、生成状态与执行计划，并计算资源额度。此步只需 Python 标准库。也可直接向带 `--plan` 的命令传入原始模型。

离线导入器使用 PATH 中的 `python3 -I -B`，忽略 PYTHONPATH 和用户站点目录，仅执行随导入器安装的 worker。请使用可信虚拟环境、安装包和模型。部署机只需要所选宿主包和生成的部署目录。可单独移除构建机的 `libexec/muxrt-graph`。

## 从源码运行

从仓库根目录执行。构建使用 C++17、nlohmann/json、CUDA 13、Rust 和 Cargo。若头文件位于自定义目录，请先设置 `CPATH`。本机测试使用 Python 3.12、Torch 2.14.0、ONNX 1.24.0、NumPy 2.3.5。单独导入 ONNX 不需要 Torch。仅运行 Torch 导入时不需要 ONNX。

```sh
cargo build --locked --release -p muxrt --bin muxrt
g++ -std=c++17 -O2 src/plugins/devices/cuda/native/probe.cpp -ldl -o target/release/muxrt-cuda-probe
tmp=$(mktemp -d)
MUXRT_GRAPH_ARCH=sm_120 extensions/graph-cuda/build.sh "$tmp/worker"
python -m builders.graph.check target/release/muxrt "$tmp/worker"
```

以上测试会生成两个临时模型、两种格式和独立的 ONNX 样例，真实调用共享服务与 Rust SDK。使用其他 GPU 时按设备选择编译目标。以下是已有图的独立导入命令，输出目录须尚未创建。

```sh
python -m builders.graph model.pt2 "$tmp/torch" --worker "$tmp/worker"
python -m builders.graph model.onnx "$tmp/onnx" --worker "$tmp/worker"
target/release/muxrt resolve "$tmp/onnx/deploy.json"
target/release/muxrt run "$tmp/onnx/deploy.json" < requests.jsonl
```

对于输入形状为 2 × 3 的图，每行请求形如

```json
{"id":"a","model":"graph","task":"forward","input":{"values":[1,2,3,4,5,6]}}
```

输入和输出按行展开。结果位于 `ok.shape` 和 `ok.values`。部署目录中的 `mapping.json` 记录源节点名称、图与权重的 SHA-256，供构建端追溯。模型包中的 `muxrt_model.json` 携带 `worker_options.graph`、节点依赖和资源预算，`weights.bin` 保存连续 BF16 权重。运行时按算子形状重新检查依赖、权重边界和执行计划，使用 TensorRegistry、TensorModel、会话内存和 CUDA 固定池。缓存只含静态形状和执行选择。

## 原生图检查与会话预算

打包器会执行 `--worker` 指定的程序。只使用自己构建或已信任的 Linux 原生二进制，目标目录所在文件系统需要允许执行。旧版二进制不提供 `--inspect-graph` 时请按上文重新编译。现有已安装包可继续由原版本执行。跨架构构建时需要能运行目标工作进程的环境。

两个前端都先导入逻辑图，再把权重写到临时包。打包器通过标准输入向 `worker --inspect-graph PACKAGE_DIR` 传递 JSON，包含 `options.graph`、`max_sessions` 和可选的合批设置。检查过程只读映射权重并在 CPU 上核对因果掩码，不分配设备显存。原生程序以 JSON 返回 version 1、execution_plan、state_spec、workspace_bytes 和 scratch_slots。打包器核对历史状态集合后发布目录。失败时清理临时制品。

`mapping.json` 的 workspace_bytes 包含每会话页、目录和临时槽上界，scratch_slots 是各槽的字节数。规划器比较栈式复用和按大小匹配，以总字节数较小者为准。预算覆盖诊断模式需要的全部提示 logits。部署时重新从逻辑图生成执行计划，核对状态和会话额度。运行时无需读取 mapping.json 或调用优化器。

## 当前支持范围

- 单个二维 BF16 输入或一维整数 token 输入，二维 BF16 图输出，每维 1 至 262144，矩阵元素总数最多 2³⁰。线性投影最多 65535 行，分组查询注意力最多 8192 个位置，实际规模还受内存及传输限制。不指定计划时每请求一次完整前向。
- 原生实现覆盖矩阵乘、二维转置、同形加法和逐元素乘法、ReLU、最后一维 Softmax。普通矩阵注意力的因果掩码由原图显式相加。下文的分组查询注意力内置因果约束。矩阵乘使用 FP32 累加，节点输出舍入到 BF16。
- ONNX 支持默认域 opset 13 至 23 中上述子集，验证样例使用 opset 17。Torch 前端接受对应 ATen 调用，详见 [frontends.py](frontends.py)。不支持的操作或布局拒绝构建。当前没有自动替换任意自定义内核的能力。
- 图执行使用参考 CUDA 算子和保守的静态显存额度。接受下述有界前缀计划。增量贪心图支持有限宽度的[跨请求投影合批](#跨请求投影合批)。尚未覆盖通用动态形状或大模型性能验收。

### 共享投影权重

对于二维 BF16 激活和不可变矩阵 W，Torch 的 `x @ W.t()`、ONNX 的
`Transpose(W) → MatMul` 和无偏置的 `Gemm(transB=1)` 统一导入为
`linear(x, W)`。没有第三个输入时接受 beta 为 0 或 1。输入表和输出头
可以引用同一个常量。仅在其他消费者需要转置矩阵时生成一次转置。
超过线性投影行数上限的显式矩阵乘保留原路径。动态 K 仍有独立的转置
节点，是否建立分页视图由外部计划提出并由原生执行器验证。

导入后的节点编号和图摘要可能变化。已有包仍按原图执行，重新导入后请
重新生成外部计划。参见双入口回归（见 MuxRT）。

## 有界前缀与自动状态推导

MuxRT 自带基础导入和完整前向。增量分析独立部署在 AxonMill，其他生产者也可按下述约定提供 JSON。旧的 `--mode prefix` 和 `--mode replay` 分别迁移到外部生成器默认模式和 `--replay`。旧双缓冲增量包需用新工具重新生成。运行已生成的包无需优化器。

先按上文生成基础包。以下命令假设环境变量 `AXONMILL` 指向该项目的独立检出目录，输入也可改为同一份 Torch 源和对应的基础包。

```sh
planner="$AXONMILL/axonmill/compilers/prefix.py"
python3 -I "$planner" "$tmp/onnx" "$tmp/plan.json"
python -m builders.graph "$tmp/onnx" "$tmp/optimized" --worker "$tmp/worker" --plan "$tmp/plan.json"
python -m builders.graph.check_prefix target/release/muxrt "$tmp/worker"
python -m builders.graph.check_prefix target/release/muxrt "$tmp/worker" --optimizer "$planner"
```

第一条检查使用预先写好的测试计划，只验证引擎。第二条检查在隔离的 Python 子进程内生成计划，验证两个项目的文件接口。

### 前缀计划 v1

| 字段 | 规则 |
|---|---|
| `version` | 整数 1 |
| `graph_sha256`、`weights_sha256` | 基础包 `mapping.json` 中未加前缀计划的图及权重摘要。分别对 `json.dumps(graph, sort_keys=True).encode()` 和 `weights.bin` 原始字节求 SHA-256。摘要校验对应关系，不能验证来源可信度。 |
| `axes` | 逐节点标注 `rows`、`keys`、`scores`、`bias` 或 `probability`，首尾均为 `rows`。 |
| `history` | 增量模式保留转置键和参与注意力的值。返回完整前缀时还保留最终输出。重算时为空数组。 |
| `score_windows` | 可选的分数矩阵 ID 到最大可见跨度的映射。独立于历史页回收，仅增量计划可用。 |
| `history_windows` | 可选的状态 ID 到最大回看跨度的映射，含当前行。仅增量计划可用。共享历史取所有读者需要的最大跨度，不限长的消费者禁止缩减。 |
| `contiguous_history` | 可选，仅接受增量贪心计划中的 `true`。完整历史和采样反馈使用 `direct-rows-v1-16-<id>`，按容量乘以行宽一次分配，无页目录，后续按行偏移访问。有限窗口沿用原布局。省略时仍按需分页。 |
| `coalesce_rows` | 可选，取值为 2 到 `prefill_rows` 的整数，要求完整连续历史且无窗口。续传时，若剩余提示行数同时满足该值和请求的分块上限，可跨逻辑页一次写入。默认仍先补齐当前页。 |
| `history_pages` | 可选的物理页数映射，仅限已证明窗口的状态。检查器按最大写入块独立计算并核对。 |
| `key_views` | 可选，仅增量计划使用。键是转置节点 ID，值必须为该节点的直接输入 ID。历史由行张量持有。引擎核对原图后跳过该转置，按原始轴语义从行页读取键。未声明时继续支持独立存储。 |
| `fallback` | 空值 null 表示请求追加。非空原因字符串表示每轮重算当前前缀。 |

输入第一维为容量 T，第二维为特征宽度 D。一次提供 L × D 个元素，1 ≤ L ≤ T。一个请求内逐步执行前缀 1 到 L，最后返回完整的 L 行。自回归输入见下节。整数生成入口可按下文的输入边界追加。

CUDA 装载器（见 MuxRT）独立核验轴、算子、实际权重和状态。显式 Softmax 路径要求每个未来位置为 BF16 负无穷。当前及历史位置允许有限偏置或负无穷，每行至少一个有限值。该规则覆盖静态滑动窗口和带空洞的因果掩码，假设投影、点积和可见位置的加法不会溢出。未屏蔽未来位置或仅使用有限负数时应重算。检查器与设备装载器分别读取实际权重，拒绝未经证明的复用声明。

只有固定的加性掩码适用。使用同一掩码的层在一次装载中共享检查结果，重新装载仍会检查。新规则沿用 v1 计划和原有分页布局。旧 worker 会拒绝此类增量计划，部署时需更新 worker 或显式选择重算。参见滑动窗口回放（见 MuxRT）。

AxonMill 的 `--compact-scores` 可单独使用，也可与历史页策略组合。
CUDA worker 逐一复核同一分数矩阵所有读者的加性掩码。若首行绝对位置为 P，跨度为 W，
则从不大于 max(0, P + 1 − W) 的最大 32 倍数开始计算，让 Softmax 各项保持原来的线程分配。
最大块为 B 时，分数、偏置和概率各行最多预留 min(容量, W + B − 1 + 31) 列。
权重掩码和 K/V 页仍按绝对位置读取。诊断字段 `score_origin` 为首列的绝对位置，
`columns` 为实际列数。需更新构建器和 worker，按新检查结果重新规划临时空间。
参见双分支回放（见 MuxRT）。

可在 AxonMill 生成计划时指定 `--window-history`。MuxRT 按整个预填充块的
第一个查询计算最早可读页，验证跨度后才允许回收。旧构建器和 worker 必须一起
更新。检查器需原样确认 `history_windows`。未声明的状态、最终完整输出和
采样历史仍按原方式保留。此选项只影响会话内部页的使用，不改变调度预留。
见历史页回收测试（见 MuxRT）。

指定 `--ring-history` 会同时分析窗口。设页宽为 16、最大块为 B、跨度为 W，
一次新写最多用 R = ceil(B / 16) 页。为上轮仍持有的历史预留
ceil((B + W − 1) / 16) 页，另留 R 页写入和最多 R − 1 页尾部空隙。
仅在总数小于完整容量时声明 `history_pages`。目录仍使用绝对页号。
原生提供方通过 `RowLayout.ring_block` 声明最大块，持有旧视图时可能无法
环绕写入，需释放旧视图后重试。见环形历史预留（见 MuxRT）。

原生提供方使用 `RowLayout.window` 时必须按绝对页号访问
`[first_page(), count())`。页表前部的地址可能已失效，不允许直接遍历整张表。
多页连续写入共用一次分配，最后一个引用释放时整块归还。原生头文件已变化，
使用它的插件需要重新编译。

[原生执行器](https://github.com/WarpFoundry/MuxRT/blob/main/src/platform/native/include/muxrt/tensor_pages.hpp)按会话额度管理每页 16 行的历史。转置键按连续向量存储，每步只写新行，整轮成功才提交。恢复策略为重放。未启用环形区的状态仍按容量预留空间。开启 `MUXRT_MEASURE_WORKER_STEPS=1` 并请求 `trace` 后，`resources.operators` 记录计算范围、当前输出逻辑字节数和右操作数访问的页数 `rhs_pages`。这些数值不代表实际显存峰值。

## 从整数输入生成 token

Torch 前端接受一维 int32 或 int64 的输入及入口处的普通 `aten.embedding.default`。ONNX 对应常量表和轴 0 的 `Gather`。输入为合法的非负词表 ID。没有外部计划时，提供等于导出容量的 `token_ids`，返回完整前向结果。

仅当模型输出是逐位置的词表 logits 时，才能选择 `--greedy`。这个语义由制品生产者指定。引擎会核对形状，但无法凭词表宽度辨认输出的含义。以下示例沿用前文的临时目录与独立生成器路径。

```sh
python -m builders.graph lm.pt2 "$tmp/base" --worker "$tmp/worker"
python3 -I "$planner" "$tmp/base" "$tmp/greedy.json" --greedy
python -m builders.graph "$tmp/base" "$tmp/lm" --worker "$tmp/worker" --plan "$tmp/greedy.json"
target/release/muxrt run "$tmp/lm/deploy.json" < generate.jsonl
python -m builders.graph.check_generation target/release/muxrt "$tmp/worker" --optimizer "$planner"
```

`generate.jsonl` 单行示例

```json
{"id":"g","model":"graph","task":"forward","input":{"token_ids":[1,8,15],"max_new_tokens":4}}
```

外部计划沿用前缀 v1 并声明 `"generation":"greedy"`。引擎将采样节点绑定到图末尾，选择最大值并在相等时取最小 ID。向量历史与整数反馈页在同一步提交。下一步嵌入从已提交的样本页读取 ID。每步校验采样结果，遇到非有限 logits 时拒绝提交。增量采样仅使用当前块的 logits。重算计划使用同一采样方式，逐轮计算全部前缀。

设输入长度为 P，生成长度为 N，两者必须为正，且 P + N − 1 不超过导出容量。响应 `ok.token_ids` 只包含生成的 N 个 ID。请求输入 `trace_logits=true` 配合 `trace=true` 和工作进程采样开关可记录逐步 logits，仅限小规模诊断，存在设备回传和日志开销。当前只支持单序列贪心选择，未包含分词器或停止词。

## 分块预填充与单步解码

AxonMill 对可证明稳定的贪心生成图写入 `prefill_rows`，默认取导出容量和 128 中的较小值，可用 `--prefill-rows` 指定 1 到 512 行。强制重算及缺乏因果证明的计划继续逐位置重算。旧计划不带该字段时沿用原来的阶段。

MuxRT 将这类新计划绑定为 `prefill` 与 `decode` 两个阶段。物理页保持 16 行。页首可申请多页共享的连续空间，实际行数受请求上限、计划上限和已到达提示余量限制。若前一轮停在页内，先补到该页末尾。每个新页单独计入额度并登记地址。映射失败、完成回调失败或推进数不符时，整批新页一起回滚。请求中的 `prefill_rows` 须为 1 到制品上限之间的整数。例子如下。

```json
{"id":"c","model":"graph","task":"forward","input":{"token_ids":[1,8,15,22],"max_new_tokens":3,"prefill_rows":2}}
```

该请求运行两轮预填充，再运行两轮解码。最后一个提示位置给出第一个生成 ID。解码每轮使用前一个已提交的 ID。分块保留每个请求的独立进度，兼容的节点可跨请求合批。所有状态组的写入行数必须等于进度回执，任一组不符时整轮回滚。

若可证明增量执行安全，且贪心图末端为逐行线性投影，AxonMill 可用 `last_logits` 指定最后一个节点。普通执行只对块末行做词表投影和采样。块内其他位置的输入 ID 已知，反馈槽清零，不能用于生成。完整诊断模式保留全行投影，便于检查中间 logits。旧计划和强制重算保持全量语义。使用 `--all-logits` 可以单独关闭末行优化。对照旧方案时同时使用 `--prefill-rows 16 --all-logits`。

AxonMill 的 `--skip-prompt-logits` 需同时满足 `last_logits` 条件。MuxRT 校验 `skip_prompt_logits` 为布尔真并在检查时返回确认。若当前块结束后仍有提示输入，或 `more_prompt` 表示还要续传，引擎省略该请求本轮的词表投影和采样，清零反馈槽，继续提交状态。被省略的位置没有 Top‑8 和非有限值检查。`MUXRT_MEASURE_WORKER_STEPS=bindings` 记录 `skipped_prompt_logits`。`MUXRT_MEASURE_WORKER_STEPS=1` 恢复全行投影。默认关闭，见对照结果（见 MuxRT）。

AxonMill 322cadb 还会在最后一次状态写入和外部调用之后标记可跳过的图尾。
`prompt_tail` 为首个可省略节点的逻辑编号，从 0 开始计数。MuxRT 独立检查这个区间，
拒绝包含输入、历史写入或外部调用的切分。每个请求按实际提示进度决定是否参与合批。
绑定跟踪用 `skipped_prompt_tail` 记录被省略的物理指令，词表投影仍用原标记。
不含该字段的旧计划保留原行为。见[两种图的验证记录](https://github.com/WarpFoundry/MuxRT/tree/main/replays/evidence/graph-checkpoint/prompt-tail)。

可选字段 `last_rows` 按执行顺序列出紧邻 `last_logits` 前的连续节点。默认计划沿直接相连的逐行 RMS 归一化与残差加法回溯。AxonMill 的可选参数 `--terminal-projections` 允许继续通过线性投影、SiLU、ReLU 和逐行乘法，并追踪最后汇合的并行分支。每个节点都必须被后面的入选节点或词表投影使用，且不能写入历史。加法与乘法要求两侧都是动态行。检查发生在门控融合之前。投影行数可能改变执行内核，启用前需实测分数与延迟。检查器重新验证并回报节点列表。串行和合批均按每个输入自身的行数选择末行，支持已缩减到一行的输入与完整残差相加。完整诊断模式恢复所有行，检查器仍按诊断上界预留空间。旧计划可省略本字段。

基础图的 `mapping.json` 含有 `terminal_query: true` 时，末行后缀的首个节点也可为 `causal_gqa` 或 `causal_sdpa`。
该节点自身不能写历史。查询只读取本块末行，K/V 仍追加完整块。单请求和合批均从各自的 K 历史得到绝对位置，
并检查 V 历史长度一致。完整诊断仍计算所有查询行。AxonMill 把这个方案作为独立候选，与原方案同时测量。

当构建器还报告 `terminal_query_dag: true` 时，后缀内部可包含多次因果查询、分支和合流。
优化器只沿 Q 传播末行需求。执行器从实际图先收集所有 K/V 写入者，检查后缀连续、各节点均被后续计算使用，
并拒绝缩小任意历史写入者。每个查询使用对应请求当前完整的 K/V 历史。两种能力都由未规划图的执行器检查结果提供。
[双入口自动选计划实测](https://github.com/WarpFoundry/MuxRT/tree/main/replays/evidence/graph-checkpoint/query-dag)记录候选生成、拒绝和多会话对照。

以下命令使用同一制品切换请求上限，测量常驻 SDK 的首个返回及后续 16 个 ID 耗时。模型、测量协议和结果见验收记录（见 MuxRT）。

```sh
python -m replays.benchmarks.graph_prefill target/release/muxrt "$tmp/worker" "$planner"
```

## 保留页的在线续写

使用共享服务的 `append_input` 或 SDK 的 `Executor::append_input`。只在收到输入边界后继续。会话及页表仍在原生工作进程内，直到请求完成、取消或工作进程退出。两个模式互斥。

- `more_prompt=true` 表示提示还未输完。每段处理完毕后，服务返回累计的 `partial.accepted_tokens`。后续块提供非空的 `data.token_ids`。最后一块设置 `end=true`，引擎按初次请求的生成长度继续解码。
- `more_generation=true` 表示希望在生成指定数量的 token 后暂停。默认返回的 `partial.token_ids` 是到目前为止生成的全部 ID，`partial.position` 是已处理的输入位置数。后续块提供正数 `data.max_new_tokens`，表示这次额外生成的数量。最后一块设置 `end=true`，最终回复也包含全部生成 ID。客户端显示增量时需按已显示的长度截取。

下面三行是分三次发给共享服务的请求，每次等待回复后再发送下一行。`muxrt stream` 的第一行相同，后两行只提供 `chunk` 对象的内容。

```json
{"id":"live","model":"graph","task":"forward","input":{"token_ids":[1,8,15],"max_new_tokens":14,"more_generation":true}}
{"append_input":"live","chunk":{"sequence":0,"end":false,"data":{"max_new_tokens":16}}}
{"append_input":"live","chunk":{"sequence":1,"end":true,"data":{"max_new_tokens":3}}}
```

增量图在接受新输入时释放工作进程请求对象里的旧提示 ID，只保留本段输入和绝对位置。
已提交的 KV 和预测历史仍由执行器管理。完整回放图继续保留全部提示。请求不能设置内部字段
`_prompt_begin` 和 `_prediction_begin`。

在第一行的 `input` 中增加 `"stream_delta":true` 后，各次 `partial.token_ids` 和最后的 `ok.token_ids` 只返回本次新增的 ID。上例依次返回 14、16、3 个 ID，客户端按顺序拼接。生成位置仍为绝对位置。只有成功接受续写块才会移动输出起点，重试被拒绝的块不会漏掉 token。选项仅适用于支持该字段的贪心生成工作进程。旧工作进程可能忽略此字段，客户端应检查每次返回的数量。该选项不改变 KV 历史或采样。

每个未结束的请求必须至少留一个可用位置。上例要求图容量至少 35，词表覆盖所有输入 ID。收到可重试的拒绝时，使用服务返回的 `next_sequence` 修正该块。若不再继续，可用 `{"cancel":"live"}` 释放会话。此接口不提供跨进程持久化。

## 真实 BF16 检查点回放

AxonMill 提供独立导出适配器。它保留原始解码层和 MLP 的前向，使用显式的无状态算子边界。MuxRT 运行时只认识计算图、算子和状态，不读取模型类型。本地已验证 SmolLM2-135M-Instruct 和 Qwen3-0.6B 的导入与原生回放。需要另备 Python 构建环境、Transformers、Safetensors 和本地检查点。以下命令在 MuxRT 根目录执行，工作进程和 SDK 按上文构建。

```sh
exports=$(mktemp -d)
python "$AXONMILL/axonmill/compilers/export_decoder.py" "$CHECKPOINT" "$exports" --capacity 32
python -m replays.benchmarks.graph_checkpoint target/release/muxrt "$tmp/worker" \
    "$AXONMILL/axonmill/compilers/prefix.py" "$CHECKPOINT" "$exports"
```

Qwen3-0.6B 使用 AxonMill 7a10454 或兼容版本，将容量改为 64。检查点回放逐个释放不同格式和计划的临时部署包。若系统临时目录空间有限，运行前将 TMPDIR 指向有足够空间的本地目录。再以完全相同的导出文件和工作进程运行以下对照，保留两次报告。

```sh
python -m replays.benchmarks.graph_checkpoint target/release/muxrt "$tmp/worker" \
    "$AXONMILL/axonmill/compilers/prefix.py" "$CHECKPOINT" "$exports" \
    --reference-accumulation fp32-serial --require-reference-match
for f in onnx pt2; do
  "$(dirname "$HOST")/axonmill-graph" --muxrt "$HOST" "$exports/decoder.$f" "$exports/base-$f"
  python -I "$AXONMILL/axonmill/compilers/check_weights.py" "$CHECKPOINT" "$exports/base-$f"
done
python -I "$AXONMILL/axonmill/compilers/prefix.py" "$exports/base-onnx" "$exports/p32.json" \
    --greedy --pair-projections --prefill-rows 32
"$(dirname "$HOST")/axonmill-graph" --muxrt "$HOST" "$exports/base-pt2" "$exports/paired" --plan "$exports/p32.json"
```

HOST 指向含图构建组件的安装版宿主。两个参考设置只改变 PyTorch 的浮点累加配置。原生内核、输入和计划保持不变。

输出的 `decoder.pt2` 和 `decoder.onnx` 可按上文分别构建基础包、生成计划和增量包。复现命令对普通文本使用检查点分词器，部署接受 token ID。检查脚本对原生路径之间的差异报错，对外部参考输出独立报告 `exact_reference_match` 和每个不符的位置。默认命令正常退出并不表明参考精度已通过。追加 `--require-reference-match` 可在输出完整报告后，因任意贪心 ID 不一致返回失败。追加 `--prompts replays/benchmarks/graph_prompts.json` 可运行另一组提示，也可以提供自有的 UTF-8 JSON 字符串数组。默认替换内置提示集。复现 256 个位置的对照时同时传入 `--prompts replays/benchmarks/graph_prompts.json --include-default-prompts`，依次运行内置和附加的两组提示。提示编码长度加 15 个反馈 ID 须在图容量内。

主参考始终逐步重算。报告的 `reference_controls` 固定相同的正确前缀，单独比较 Transformers 整段因果前向和启用 KV 缓存的逐步执行。每步检查缓存长度。对照中的位置为从零开始的提示索引和生成步索引。`native_vs_cached` 单列与缓存参考的差异。参考内部误差不扣除，不用于放宽主验收条件。

| 原生算子 | Torch 图 | ONNX 图 | 语义 |
|---|---|---|---|
| linear | aten.linear | Gemm | 无偏置，权重布局为输出 × 输入，ONNX 使用 transB=1 |
| rms | aten.rms_norm、aten.mul | RMSNormalization | FP32 归一化，正 epsilon，BF16 特征缩放 |
| rms 带 width | aten.reshape、aten.rms_norm、aten.mul、aten.reshape_as | Reshape、RMSNormalization、Reshape | 每个 token 内连续分组，组间共享缩放向量 |
| silu | aten.silu | Cast、Neg、Exp、Add、Div、Cast | 逐元素 SiLU |
| rotary | view、chunk、neg、cat、mul、add、reshape_as | RotaryEmbedding | 旋转每个头的前后半维，按绝对位置读取正余弦表 |
| causal_sdpa | scaled_dot_product_attention | 默认缩放的因果 Attention | 与下行相同的头布局，保留 FP32 归一化分母 |
| causal_gqa | view、transpose、repeat_interleave、matmul、缩放、因果掩码、softmax | Attention | 三个二维 Q、K、V 输入，头宽 1 至 256，查询头数为 KV 头数的整数倍 |

[Torch 注意力导入](torch_attention.py)校验按导出顺序连续出现的完整子图。RoPE 使用
`[-第二半, 第一半]` 旋转，正弦和余弦常量沿头维广播。因果注意力将每个 KV 头连续重复到
对应查询头数，按头宽的平方根倒数缩放点积，在主对角线上方加负无穷，按末维执行
FP32 softmax，再转回 BF16 与 V 相乘。中间结果被外部节点读取、改变掩码或调整计算顺序都将
拒绝导入。当前仅识别这些已验证的
静态序列，其他等价图仍需单独适配。

Torch 新图必须显式指定正 epsilon，先用无权重的 rms_norm 得到 BF16 行，再以一维常量向量左乘。内置权重可能改变舍入位置，导入器拒绝这种写法。折叠的中间值只能有一个消费者，诊断记录使用末节点名。

分组归一化只接受重排为 [-1, width]、沿末轴归一化、恢复为原始二维形状的完整子图。width 必须整除特征数，等于缩放向量长度。物理执行把每个组作为一行调用现有 BF16 RMS 内核。图中 token 行数、增量依赖和 KV 页布局不变。省略 width 时每个 token 整行归一化。

以上 ONNX 导出仅使用默认域 opset 23。旋转位置编码使用单批次半宽角度表。注意力要求因果约束、FP32 softmax 和一致的头宽。若提前缩放查询，导入器验证缩放系数与头宽相符。SiLU 中间值为 FP32，输出时舍入到 BF16。MuxRT 的 ONNX 导入无需安装 Torch。张量核路径要求支持 BF16 MMA 的 NVIDIA 架构，矩阵维度不对齐时使用标量累加路径。当前只覆盖单序列、固定容量、普通因果掩码和共享 KV 头，不支持任意 ONNX 模型。

## 单次使用的 SiLU 与乘法融合

外部前缀计划可用 `silu_mul` 指定乘法 ID 到 SiLU ID 的映射。构建器校验依赖和使用次数，在物理计划中跳过中间节点，将乘法改为读取 SiLU 之前的输入和另一分支。CUDA 工作进程从保留的逻辑图重新校验，再核对整个执行计划。两条分支必须是不同的行张量。共享或持久化的 SiLU 输出不能移除。内核在乘法前保留 BF16 舍入。未提供该字段时仍执行独立算子。

在上一节的容量 32 导出目录上比较两种计划。基准需要支持 `--no-fusion` 的 AxonMill 前缀编译器，输入可以换成 `decoder.onnx`。普通部署无需安装编译器。

```sh
python -m replays.benchmarks.graph_gates target/release/muxrt "$tmp/worker" \
    "$AXONMILL/axonmill/compilers/prefix.py" "$exports/decoder.pt2"
```

## 固定执行计划比较 CUDA 工作进程

指定 `--baseline-worker` 后两边使用同一计划。基准校验计划文件逐字节相同，记录摘要，计时外检查所有提示位置的 logits 以及两端的完整生成 ID。在相同环境构建旧版和新版可执行文件后运行以下命令。此处参考版本为 `0c7e79f6`，工作进程使用 `MUXRT_GRAPH_ARCH=sm_120` 构建。

```sh
for source in "$exports/decoder.pt2" "$exports/decoder.onnx"; do
    python -m replays.benchmarks.graph_gates target/release/muxrt "$tmp/worker" \
        "$AXONMILL/axonmill/compilers/prefix.py" "$source" --baseline-worker "$OLD_WORKER"
done
```

核函数耗时由 AxonMill 的可选 CUPTI 工具另行测量，使用说明见其 `docs/prefix-plan.md`。部署和上面的独立计时都无需该工具。

## 只读检查临时空间

使用安装版构建器的 `--inspect-plan` 可直接检查未规划的基础包。输入必须是基础包目录和
`--plan`，输出是新 JSON 文件。报告 v1 包含 version、manifest 和 mapping。
manifest 描述该候选将生成的部署，mapping 包含当前 worker 的节点临时空间上限和布局。
检查时仅运行安装版或显式指定的 worker，不执行基础包内的程序。权重参与摘要和原生检查，
检查期间应保持基础包不变。检查结果不含可执行文件，发布时还会重新校验。

离线优化器可用 `"$(dirname "$HOST")/axonmill-graph" --muxrt "$HOST" base reports.json --plan plans.json --inspect-plans`
一次检查同一基础包的多份计划。输入为非空 JSON 数组，报告按输入顺序返回。
每组只计算一次权重摘要。多份计划由匹配版本的原生 worker 在同一进程内检查，
只读映射一次权重，基础图和批大小只传一次。各份计划独立计算执行图、状态和工作区。
旧 worker 仍可执行单份检查，批量检查需要同步更新构建器和 worker。
[双入口复验](https://github.com/WarpFoundry/MuxRT/blob/main/replays/evidence/graph-checkpoint/plan-groups/README.md)覆盖不同生成模式和多会话。
图或权重身份不匹配、
检查期间权重文件发生变更或任一计划失败时，整组失败，不写出部分报告。
此模式与 `--inspect-plan` 互斥，不接受算子库绑定。候选生成、计时和选择由 AxonMill 负责。

以下使用已解压的 HOST 和匹配的图构建器。base 可从容量 528 的 Torch 或 ONNX 构建。
手动生成 inspection.json 仅用于审查，最后一个命令会自行完成检查、优化与最终打包。

```sh
compiler="$AXONMILL/axonmill/compilers/prefix.py"
python3 -I "$compiler" base plan.json --greedy --prefill-rows 512 --pair-projections --fuse-rms-rotary
"$(dirname "$HOST")/axonmill-graph" --muxrt "$HOST" base inspection.json --plan plan.json --inspect-plan
python3 -I "$compiler" base optimized --muxrt "$HOST" --greedy --prefill-rows 512 \
  --pair-projections --fuse-rms-rotary --compact-diagnostics --max-session-mib 15
```

上述预算针对实测 SmolLM2 样例（见 MuxRT）。
只需分配临时槽时用 `--pack-scratch` 代替 `--compact-diagnostics`，按实际情况调整预算。
源码版检查命令为 `python3 -m builders.graph base inspection.json --worker "$worker" --plan plan.json --inspect-plan`。

## 单卡 BF16 的 vLLM 对照

此基准需要 Linux、单张 NVML 可见的 CUDA 卡、提供 muxrt stream 的发行包、本地 vLLM 0.35.0 环境，以及共享词嵌入的 BF16 检查点。沿用上文的模型、外部工具目录及编译好的工作进程，使用新目录和容量 528。先导出两种图并核对权重、部署清单和工作进程，再选其中一份运行。

```sh
work=$(mktemp -d)
python "$AXONMILL/axonmill/compilers/export_decoder.py" "$CHECKPOINT" "$work" --capacity 528
python -m builders.graph "$work/decoder.onnx" "$work/base" --worker "$tmp/worker"
python -I "$AXONMILL/axonmill/compilers/prefix.py" "$work/base" "$work/plan.json" --greedy
for ext in pt2 onnx; do
    python -m builders.graph "$work/decoder.$ext" "$work/$ext" --worker "$tmp/worker" --plan "$work/plan.json"
    python "$AXONMILL/axonmill/compilers/check_weights.py" "$CHECKPOINT" "$work/$ext" > "$work/$ext-audit.json"
done
cmp "$work/pt2-audit.json" "$work/onnx-audit.json"
for file in muxrt_model.json weights.bin worker; do
    cmp "$work/pt2/package/$file" "$work/onnx/package/$file"
done
python -m replays.benchmarks.graph_baseline target/release/muxrt "$work/onnx" \
    "$CHECKPOINT" "$work/onnx-audit.json" --capture-lengths > "$work/paired.json"
python -m unittest replays.benchmarks.test_graph_baseline
```

移除 `--capture-lengths` 可观察 vLLM 在当前容量和单序列限制下的默认捕获配置。独立采集 GPU 时间线时使用 AxonMill 的 `graph_profile.py`，指定 `--prompt-tokens 512 --decode-steps 15`。基准比较首个 ID 和后续 15 个 ID 的客户端时间，输出全部样本、生成结果和显存采样。随机提示只衡量执行代价和引擎间输出一致性，任务质量需另行评估。

### Session scratch

The builder budgets temporary BF16 storage from physical input edges after
alias and fusion lowering. The worker reconstructs the stack layout independently. It also tries a
best-fit assignment and uses it only when the total reservation shrinks.
Each output reserves a slot before its last-use inputs are released. Repeated
reads count separately and dead outputs retire immediately. Each slot costs
its largest aligned output. Leases reject reuse while another reader holds
the buffer. Paged state and directories stay in the separate dynamic region
of the same session reservation. The manifest allows full logits for traces,
while ordinary greedy execution can reserve just the last row where proven.
Rebuild the worker when packaging with the smaller session budget.

### CUDA projection and page dispatch

For aligned BF16 projections the worker uses a 32 × 32 output tile when
the prompt has at least 32 rows, the output feature count is divisible by
32 and the grid contains at least 256 warps. The threshold was screened
on an RTX 5060 Ti. Smaller grids keep the 8 × 16 tile to expose more
parallel work. Both variants accumulate the same 16-element K fragments
in order. The scalar fallback is unchanged.

The native RowLayout mapper now receives a contiguous run as
`(directory, first, base, pages, stride)`. Out-of-tree C++ providers using
the old per-page callback must update and recompile. Map directory entries
`first+i` to byte addresses `base+i*stride`. Only new entries may change.
A failed turn leaves the previous length visible and subsequent attempts
rewrite the run. The graph package format is unchanged.

### CUDA causal attention

For head widths divisible by 16, the CUDA worker can share a KV tile
across eight adjacent query rows. The starting position must be divisible
by eight and the end position must not exceed 1024. A group never crosses
a 16-key tile boundary. Each row reduces only its visible prefix. The
last tile masks values before multiplication to avoid future values
affecting earlier rows. Leftover rows, single-token steps, unaligned
starts and longer sequences keep single-query execution. This changes
neither the graph nor the stored KV layout.

### Projection weight layout

The worker scans the physical uses of each constant during load. A linear
right-hand operand can be packed in place if all its other consumers
are projections or embedding lookups. The base address must be 16-byte aligned, both matrix
dimensions must be multiples of 16. For a 16-row panel up to 48 KiB the
loader uses shared memory. Larger panels use one reusable block of up to
8 MiB from the fixed pool during load. This covers a full 16-row BF16 panel
at the maximum supported width of 262144. The loader writes disjoint stripes
into this temporary block, then copies each stripe back before reusing the
block on the same stream. A refused reservation fails loading before the
model serves any requests. Prompt and feedback lookups translate the
selected row and feature directly to packed fragment offsets. A third use
such as ordinary matrix multiplication requires canonical rows for all
consumers. Embedding-only weights remain untouched. This preserves the
package bytes and resident allocation.

Packed projections read four consecutive 32-bit words per lane for each
16-channel fragment. Both layouts use the same FP32 MMA reduction order.
Single-row calls with input widths divisible by 192 load twelve fragments
per iteration. Causal attention handles complete 16-key pages separately
from the masked last page. In particular, a query exactly at the end of a
page still processes that page once.

### 宽投影回放

使用上文 Qwen3-0.6B 的 64 行导出、32 行提示计划、同一 release 宿主和 SDK。分别以 MUXRT_GRAPH_ARCH=sm_120 从 10328a35 和当前源码构建两个工作进程。AxonMill fea1415 或兼容版会检查分块打包内核启动次数。COLLECTOR 指向此前构建的 CUPTI 采集库。

```sh
host=target/release/muxrt
profiler="$AXONMILL/axonmill/compilers/graph_profile.py"
for mode in baseline candidate; do
  worker="$CONTROL_WORKER"
  if [ "$mode" = candidate ]; then worker="$tmp/worker"; fi
  python -m builders.graph "$exports/base-onnx" "$exports/$mode" --worker "$worker" --plan "$exports/p32.json"
  python -I "$profiler" "$host" "$exports/$mode" "$COLLECTOR" \
    --prompt-tokens 32 --decode-steps 15 --verify-projections > "$exports/$mode.json"
done
python -m builders.graph "$exports/base-pt2" "$exports/torch" --worker "$tmp/worker" --plan "$exports/p32.json"
python -m replays.benchmarks.graph_layouts "$host" "$exports/baseline" "$exports/candidate" --prompt-tokens 32
python -m replays.benchmarks.graph_layouts "$host" "$exports/baseline" "$exports/torch" --prompt-tokens 47
```

回放要求部署清单和权重文件逐字节一致。单独比较提示中每个位置的完整 logits，采样每个 SDK 进程组的显存峰值，再同时保持两个 SDK 进程预热，交替计时 24 对。47 个提示 ID 跨过 32 行预填充块。计时不含加载开销。setup.pack_projection_wide 仅记录 GPU 打包内核耗时，不含设备内复制。mapping.json 中每份宽权重的 staging_bytes 表示一次最多处理的字节数，整个模型只需预留其中最大值。

To compare with the row-major embedding path, build the control worker
from MuxRT f283a999 and the candidate from the current checkout with the
same CUDA architecture. Use the capacity-528 ONNX export and the same
installed host for both workers.

```sh
python -m replays.benchmarks.graph_gates target/release/muxrt "$tmp/worker" \
    "$AXONMILL/axonmill/compilers/prefix.py" "$work/decoder.onnx" \
    --baseline-worker "$CONTROL_WORKER"
```

The SDK comparison uses the default unpaired plan. For paired gate and
vLLM measurements use the [paired commands](#共享输入的门控投影) below.
The same worker performs both row-major and packed lookup tests in
`builders.graph.check_generation`.

## 去噪图发布前检查

源码和安装版回放共用 observe_phase。两步观测包含执行器、插件描述与权重的 SHA-256。
旧记录缺少 weights_sha256 时请重新采集。观测文件使用新路径。若只使用静态视图，
仍可按下节生成独立 JSON 计划。完整发布沿用下节的变量，先创建基础部署并采集。

```sh
check=replays/benchmarks/native_stock/denoise_installed.py
"$HOST" import "$CHECKPOINT" base --graph "$EXPORTS/denoiser.onnx"
python3 "$check" "$HOST" base --observations base-trace.json
PYTHONPATH="$AXONMILL" python3 -m axonmill.compilers.denoiser_plan base candidate \
  --observations base-trace.json --channel-views --nearest-views \
  --muxrt "$HOST" --checkpoint "$CHECKPOINT" --graph "$EXPORTS/denoiser.pt2"
python3 "$check" "$HOST" candidate base --observations joint-trace.json
PYTHONPATH="$AXONMILL" python3 -m axonmill.compilers.denoiser_plan candidate final \
  --observations joint-trace.json --scratch \
  --muxrt "$HOST" --checkpoint "$CHECKPOINT" --graph "$EXPORTS/denoiser.onnx"
python3 "$check" "$HOST" final candidate base
```

AxonMill 在暂存目录核对导入结果并保留 denoiser-plan.json，运行时无需读取该文件。
物理拓扑变化后重新采集再规划临时槽。

## 空间注意力独立回放

DDPM 去噪器和 SD1.5 VAE 共用空间注意力匹配。输入按 NCHW 展平空间维，交换序列和通道，
插入长度为 1 的头维。无掩码、默认缩放的 SDPA 结果去掉头维并恢复查询张量原形。
只有完整的路径生成原生 attention 节点。旧三维 ONNX Attention 仍按单头属性校验。
含私有调用的归档请先[迁移旧版 Torch 图](#迁移旧版-torch-图)。

在 AxonMill 根目录运行以下命令。独立对照需要 CPU ONNX Runtime 和 CUDA 版 Torch。

```sh
python -m axonmill.compilers.export_denoiser "$CHECKPOINT" "$EXPORTS"
python -m axonmill.compilers.export_vae "$SD15" "$EXPORTS"
python -m axonmill.compilers.check_standard_onnx "$EXPORTS" --denoiser "$CHECKPOINT" --vae
```

在 MuxRT 仓库按下节导入 DDPM，并运行
`replays/benchmarks/native_stock/denoise_import.py` 检查错误头数、因果掩码和输出形状来源。
VAE 使用插件验证步骤（见 MuxRT）。

## 安装版去噪图导入

安装同版本主包、DDPM 插件和图导入器。构建时使用 Python 3.11 以上、NumPy、safetensors 和对应的源框架。以下从 MuxRT 仓库运行验证命令，HOST 指向安装版的 bin/muxrt。CHECKPOINT 和 EXPORTS 使用绝对路径。单独构建基础部署包只需第一组命令中的任意一条，不需要优化器。

```sh
"$HOST" import "$CHECKPOINT" onnx --graph "$EXPORTS/denoiser.onnx"
"$HOST" import "$CHECKPOINT" pt2 --graph "$EXPORTS/denoiser.pt2"
check=replays/benchmarks/native_stock/denoise_installed.py
python3 "$check" "$HOST" onnx pt2 --observations trace.json
PYTHONPATH="$AXONMILL" python3 -m axonmill.compilers.denoiser_plan onnx plan.json \
    --channel-views --observations trace.json --minimum-bytes 4194304
"$HOST" import "$CHECKPOINT" joint-onnx --graph "$EXPORTS/denoiser.onnx" --plan plan.json
"$HOST" import "$CHECKPOINT" joint-pt2 --graph "$EXPORTS/denoiser.pt2" --plan plan.json
python3 "$check" "$HOST" onnx pt2 joint-onnx joint-pt2
```

主程序根据检查点选择已安装的插件。导入器只更新暂存目录中插件描述的 denoiser 字段，核对导出图中每份权重和检查点。原生 worker 检查算子实现、依赖和形状，生成去噪阶段、状态及资源额度。部署目录包含检查点文件副本，不要求部署机保留插件或 Python。模型名取检查点目录名，任务为 diffuse。

[外部计划示例](https://github.com/WarpFoundry/MuxRT/blob/main/replays/evidence/denoise-plan/installed-plan.json)采用 denoiser-implementations-v1。graph_sha256 覆盖基础 denoiser 对象按键排序、无多余空白的 JSON，weights_sha256 覆盖完整 safetensors 文件。choices 每项只允许 node 和 implementation，节点从 2 开始编号，0 和 1 保留给输入与时间编码。优化器不能改写连线、选择可执行文件或覆盖任务。旧的完整描述文件生成命令仍可用于源码验证。

## DDPM 去噪图

[去噪图前端](denoiser.py)由安装版导入命令调用，接收可信的静态 FP32 图、原始检查点和引擎提供的插件模板。使用 Python 3.11 以上、NumPy 和 safetensors。按输入格式分别安装 Torch 或 ONNX。导入 ONNX 无需 Torch。预构建的插件已带有生成好的描述文件，部署时无需安装导出器和导入器。

在 AxonMill 仓库运行 `python -m axonmill.compilers.export_denoiser "$CHECKPOINT" "$EXPORTS"`，或提供符合下述约定的等价图。在 MuxRT 根目录运行以下命令。

```sh
work=$(mktemp -d)
for format in pt2 onnx; do
  "$HOST" import "$CHECKPOINT" "$work/$format" --graph "$EXPORTS/denoiser.$format"
done
cmp "$work/onnx/package/plugin.json" "$work/pt2/package/plugin.json"
cmp "$work/pt2/package/plugin.json" extensions/ddpm-cuda/plugin.json
sh extensions/ddpm-cuda/build.sh "$work/current"
cargo build --locked --release -p muxrt --bin muxrt
python replays/benchmarks/native_stock/denoise_import.py target/release/muxrt \
  "$CHECKPOINT" "$EXPORTS" "$work/current/ddpm" > "$work/import.json"
cmp "$work/import.json" replays/evidence/denoise-plan/import.json
```

此入口限于 DDPM CIFAR-10 32 的单样本去噪子图。输入为 sample [1,3,32,32] 和 code [1,128]，输出为同图像形状的噪声预测。新 Torch 空间图只使用 ATen，旧 denoise::attention 仅保留导入兼容。ONNX 使用标准 opset 23。GroupNormalization 直接使用逐通道仿射参数，SiLU 由 Sigmoid 和 Mul 表达。空间注意力将 NCHW 转成单批次序列，执行 Attention 后按查询的原始形状还原。注意力为单头、无掩码，按空间位置计算，缩放因子为 1/16。归一化使用 32 组，epsilon 为 1e-6。导入器核对图中参数及别名对应的原始权重，合并重复表达式，按输出依赖顺序编号并匹配已有 CUDA 算子。

生成文件中 denoiser.version 为 1，编号 0、1 分别指向 sample 和 code，后续从 2 起按数组顺序编号。节点仅可引用更小的编号，最后一个节点输出噪声。project 可带残差，kernel 为 0 时引用二维权重。norm 可带时间偏置。两者的 activate 表示末尾 SiLU。其余节点为 attention、concat 和 nearest。修改图后需重新检查、打包。宿主只调度完整去噪步。

## 标准 ONNX 迁移与独立验证

文本和去噪示例均从同一次 Torch Export 捕获写出两种制品。两个导入器相互独立。旧 `muxrt.graph` 和 `muxrt.denoise` 自定义域文件需要按上文从检查点重新导出。已构建的原生包及普通矩阵图不受影响。这里验证的子集不涵盖任意标准 ONNX 网络。

把两种模型的导出文件放在同一个目录，设置 `EXPORTS`、`DECODER` 和 `DENOISER` 为绝对路径。从 MuxRT 根目录运行以下命令。独立验证使用 AxonMill 的开发环境和 ONNX Runtime CPU 1.32。单独指定一个检查点即可仅验证该模型。

```sh
python -m unittest builders.graph.test_standard_onnx
(cd "$AXONMILL" && OPENBLAS_NUM_THREADS=3 python -m axonmill.compilers.check_standard_onnx "$EXPORTS" --decoder "$DECODER" --denoiser "$DENOISER")
```

[独立参考报告](https://github.com/WarpFoundry/MuxRT/blob/main/replays/evidence/graph-checkpoint/standard-onnx.json)记录标准域算子、文件摘要和两种 CPU 参考结果。文本使用 ONNX ReferenceEvaluator，去噪使用 ONNX Runtime。文本默认报告首选 token 分歧，添加 `--require-reference-match` 可将分歧视为失败。[原生回放](https://github.com/WarpFoundry/MuxRT/blob/main/replays/evidence/graph-checkpoint/standard-native.json)使用另一组输入，比较 Torch 和 ONNX 的全量重算、增量运行及外部参考。两项测试独立判定。

## BF16 节点误差定位

在上述容量 32 的解码器导出目录上执行。默认参考保留 Torch 对 BLAS、低精度中间归约及分段累加的设置。`fp32-serial` 单独指定 cuBLASLt 偏好并关闭低精度中间归约和 split-K，以对照原生投影的 FP32 累加顺序。需要本机验证的 Torch 2.14 CUDA 后端选项，cuBLASLt 偏好接口仍属实验功能。两次运行使用同一工作进程。各自从相同提示出发生成参考前缀，若参考 ID 分叉，后续输入可能不同。

```sh
audit=$(mktemp -d)
export MUXRT_GRAPH_ARCH=sm_120
extensions/graph-cuda/build.sh "$audit/worker"
for mode in default fp32-serial; do
    python -m replays.benchmarks.graph_checkpoint target/release/muxrt "$audit/worker" \
        "$AXONMILL/axonmill/compilers/prefix.py" "$CHECKPOINT" "$exports" \
        --prompts replays/benchmarks/graph_prompts.json --include-default-prompts \
        --reference-accumulation "$mode" > "$audit/$mode.json"
done
```

`--require-reference-match` 要求相同参考前缀下每步首选 ID 与自由生成轨迹均一致。`--require-exact-logits` 还要求全词表逐元素一致。两项均先写报告再以退出码判定。报告中的 `largest_errors` 记录每条有非零误差的提示上绝对误差最大的生成步，并列时取最早一步。

下列命令抓取默认参考的首选分歧和串行参考的最大误差位置。测试在临时目录单独编译，关闭门融合与末行裁剪，要求一个预填充块能容纳整个前缀。逐节点记录发生在输出释放前，仅用于精度分析。抓取结果包含原始 token 和激活，不要提交或公开。使用绝对路径指定两个仓库与导出目录。

```sh
for mode in default fp32-serial; do
    select=top1_mismatches
    options=--accumulation-controls
    if [ "$mode" = fp32-serial ]; then
        select=largest_errors
        options=--details
    fi
    python -m replays.benchmarks.graph_intermediates target/release/muxrt "$exports/decoder.pt2" \
        "$AXONMILL/axonmill/compilers/prefix.py" "$CHECKPOINT" "$audit/$mode.json" \
        "$audit/$mode" --select "$select"
    (cd "$AXONMILL" && python -m axonmill.compilers.node_error "$exports/decoder.pt2" \
        "$audit/$mode" "$options" > "$audit/$mode-nodes.json")
done
```

`node_error` 仅导入 Torch 源图，校验源文件摘要和记录顺序。完整重算定位首个分歧；逐算子重放改用捕获的原生操作数，隔离局部误差。控制组固定前缀、原生输入与权重，只修改 Torch 的矩阵乘设置。详见实测结果（见 MuxRT）。

## 跨请求投影合批

沿用上节容量 32 的导出目录和工作进程。以下命令在单卡环境中对每种入口独立打包并测量。计时阶段同时保留四个已加载实例，轮流向每个实例发送同一批请求。预留足够显存。

```sh
runs=$(mktemp -d)
for ext in pt2 onnx; do
    src="$exports/decoder.$ext"
    python -m builders.graph "$src" "$runs/$ext-base" --worker "$audit/worker"
    python -I "$AXONMILL/axonmill/compilers/prefix.py" "$runs/$ext-base" "$runs/$ext.json" --greedy
    for w in 1 2 4 8; do
        python -m builders.graph "$src" "$runs/$ext-$w" --worker "$audit/worker" \
            --plan "$runs/$ext.json" --batch-size "$w"
    done
    python -m replays.benchmarks.graph_batch target/release/muxrt \
        "$runs/$ext-1" "$runs/$ext-2" "$runs/$ext-4" "$runs/$ext-8" > "$runs/$ext-report.json"
    python -I "$AXONMILL/axonmill/compilers/select_batch.py" "$runs/$ext-report.json" \
        --max-session-mib 16 > "$runs/$ext-policy.json"
    deploy=$(python -m builders.graph.batch "$runs/$ext-policy.json" target/release/muxrt \
        "$runs/$ext-1" "$runs/$ext-2" "$runs/$ext-4" "$runs/$ext-8" --max-session-mib 16) || exit 1
    echo '{"id":"demo","model":"graph","task":"forward","input":{"token_ids":[20,21,22],"max_new_tokens":4}}' | \
        target/release/muxrt run "$deploy"
done
```

默认宽度 1。宽度 2 至 8 需要带 prefill_rows 的增量贪心计划和可合批的线性层。每个请求仍独立生成一条序列。打包器写入 max_sessions、open_batch、step_batch。实例执行器按相同阶段和节点收集就绪请求，图扩展向 CUDA 传递每行的输入和输出地址。单个投影输入超过 8 行时可单独执行。KV 页、输出、错误和释放归各自会话。AxonMill 根据回放结果（见 MuxRT）离线推荐批宽。预算只计算每会话预留之和，部署还需扣除驻留与工作显存。

### 解码器逐行算子合批

在增量贪心图上，短块的 RMS、旋转位置编码、融合 RMS 与旋转位置编码、加法、乘法、ReLU、SiLU 及融合 SiLU 乘法可合批。只合并行轴已证明安全的节点。每个请求最多 8 行，超出时该请求单独执行。投影仍使用原来的跨请求行布局。新路径和 DDPM 共用 CUDA 请求描述，每个请求按自己的起始位置偏移旋转表及逐行常量，较短请求跳过多余线程块。KV 页由各请求独立持有。

### 跨请求分页注意力

增量贪心图启用合批后，同阶段同节点的 causal_gqa 或 causal_sdpa 使用现有 CUDA 请求描述。完整的八查询块和尾部各自组成一个网格，按请求选择 Q、KV 页目录和输出地址。单请求仍走原有分派。注意力不受投影每个请求 8 行的限制。绑定轨迹中的 attention_tile_requests 和 attention_tail_requests 分别给出两个网格的参与请求数，零代表本请求未参与。token_requests 记录参与宽度的最大值，单独执行记零。不能把各请求的计数直接相加作为启动次数。见测量结果（见 MuxRT）。

按上节构造各宽度部署。复验时使用同一份带临时槽与末行投影的计划，两个版本分别放在 OLD、NEW 下，对照版本为 6cefcdc4。SmolLM2 使用容量 32、预填充上限 32，Qwen3 使用容量 528、预填充上限 64，均开启配对门投影，Qwen3 还开启融合 RMS 与旋转。两者均设 diagnostic_rows 为 1，完整分数诊断按单行提示块运行。另用 check_generation 在不同长度混合块上验证逐元素结果。

```sh
python -m replays.benchmarks.graph_batch --compare-workers "$HOST" "$OLD/w4" "$NEW/w4"
python -m replays.benchmarks.graph_batch "$HOST" "$NEW/w1" "$NEW/w2" "$NEW/w4" > "$REPORT"
python -I "$AXONMILL/axonmill/compilers/select_batch.py" "$REPORT" --max-session-mib 4 --require-shared prefill.rms prefill.rotary prefill.add decode.rms decode.rotary decode.add > "$POLICY"
python -m builders.graph.batch "$POLICY" "$HOST" "$NEW/w1" "$NEW/w2" "$NEW/w4" --max-session-mib 4
python -m builders.graph.check_generation "$HOST" "$WORKER" --optimizer "$AXONMILL/axonmill/compilers/prefix.py"
```

以上预算与算子名适用于 SmolLM2 的实测制品。完整分数诊断会改变提示块大小。shared_requests 和 diagnostic_operator_widths 仅记录该诊断的投影峰值与各类算子覆盖情况。每组计时结束后另用相同输入和生成长度回放，设置 MUXRT_MEASURE_WORKER_STEPS=bindings，保留部署提示块和末行投影。回放输出须与无跟踪计时输出摘要一致。每组 binding_widths 记录对应的算子覆盖情况，跨组取最小值得到 operator_widths。旧的解码器报告仍可按时间与预算筛选，使用 --require-shared 前须重新测量。

operator_widths 根据阶段和物理算子命名，例如融合后使用 decode.rms_rotary。每类节点的值是各节点实际达到的最大合批数中的最小值，零表示至少有一个节点没有合批。只在需要每个节点在每组回放中都曾达到候选宽度时传入 --require-shared。诊断结果受输入和调度顺序影响，不能用来推断生产环境始终满批。比较两个工作进程时须固定宽度，报告不能用于选择宽度。

### 离线批宽建议契约

`graph-batch-v1` 仅供部署前选包。任意生产者都可写出相同字段。离线工具核对 schema、batch_size、筛选上限 max_session_mib 及实际预留 total_session_mib，同时执行本地预算上限。候选包中应恰有一个匹配批宽。hardware 沿用单卡策略格式中的型号、驱动和计算能力三列。host_sha256、worker_sha256 和 weights_sha256 分别绑定原生宿主、工作进程和权重文件。graph_sha256 绑定去除 max_sessions、step_batch 和 open_batch 后的整个包描述，计算方式见 [batch.py](batch.py)。显式检查这三个字段与目标批宽一致。性能评分只用于离线分析。

用可信来源的建议和包，摘要用于检测错配，不证明来源。校验仅覆盖选包当时的文件和设备，部署时保持制品不变，迁移后重新验证。共享服务与 SDK 仍只需要原生部署文件。原有手动批宽选项保留用于生成测量候选。运行 `python -m unittest builders.graph.test_batch` 可无 GPU 检查拒绝路径。

## 单查询注意力对照

沿用上文 528 容量的 vLLM 对照流程，生成计划时显式传入 `--greedy --prefill-rows 512`。旧程序从 f509eb9d 构建。两版均指定 MUXRT_GRAPH_ARCH=sm_120，分别用各自的工作进程重新打包、核对双入口与参数，运行相同的 `graph_baseline --capture-lengths` 命令。另按 AxonMill 的 docs/prefix-plan.md 构建 CUPTI 采集库，并指定其路径为 COLLECTOR。

```sh
for length in 16 128 512; do
    python -I "$AXONMILL/axonmill/compilers/graph_profile.py" target/release/muxrt \
        "$work/onnx" "$COLLECTOR" --prompt-tokens "$length" --decode-steps 15 > "$work/attention-$length.json"
done
python -m builders.graph.check_generation target/release/muxrt "$tmp/worker" \
    --optimizer "$AXONMILL/axonmill/compilers/prefix.py"
python -m unittest replays.benchmarks.test_graph_baseline
```

单查询尾部、头宽 64、可见行数在 128 至 1024 之间且单个线程块的共享内存足够时，CUDA 内核在计算 QK 和 Softmax 期间异步暂存当前头的 V。每行使用 72 个 BF16 位置，分数区按 16 字节对齐。设备额度由单卡工作进程查询，超出时沿用直接读取。两种路径保持原有归约顺序和掩码语义，分页状态归执行器管理。见配对记录（见 MuxRT）。

## 按实测成本选择投影

单流 BF16 增量生成可复用本机校准结果。默认关闭。对已打包的普通线性层和融合门控投影分别校准，两者使用独立的形状键。候选保持相同 MMA 归约顺序。单行且输入宽度为 64 的倍数时比较加载分组，完整提示块至少 32 行且输出宽度为 32 的倍数时比较分块与普通投影。部分提示块、合批和其他算子继续使用默认分派。单行候选也适用于仅计算末行的输出投影。

普通投影默认按设备和形状分派。工作进程在装载时读取流式多处理器数量。
对连续且打包的单行输入，输入宽度为 256 的倍数且每个多处理器平均不超过
4 个输出块时，优先一次预取 16 个 MMA 分块。对输出宽度按 32 对齐、
行数按 64 对齐的预填充，若每个多处理器平均至少有 12 个 64×32 输出块，
优先在 64 行间复用权重。其他形状保留原偏好。上述阈值源于单卡实验。

单行输入宽度按 256 对齐或完整提示块至少 64 行且输出宽度按 32 对齐时，
普通投影最多校准三个候选。候选 0 代表当前设备默认实现。重启回放时应校验
实际内核名、加载深度和行组数。v2 记录与旧投影缓存隔离。

单行融合门控投影在输入宽度为 64 的倍数时可比较两种实现。默认由一个线程束同时计算两路投影。候选 split_gate 由两个线程束各计算一路，通过每块 64 字节共享内存传递其中一路的 16 个 FP32 结果，保留线性层、SiLU 和乘积的 BF16 舍入点。候选无需额外的全局工作区。提示块和合批门控保持默认实现。

在构建机上使用相同 GPU、工作进程和部署包。沿用下文的基础图、采集器和 `sm_120` 工作进程，输入容量至少 464。使用 AxonMill a7c1c4f 或兼容版本，校准目标必须是新目录。

```sh
host=target/release/muxrt
planner="$AXONMILL/axonmill/compilers/prefix.py"
profiler="$AXONMILL/axonmill/compilers/graph_profile.py"
python -I "$planner" "$work/base" "$work/p448.json" --greedy --pair-projections --prefill-rows 448
python -m builders.graph "$work/base" "$work/p448" --worker "$tmp/worker" --plan "$work/p448.json"
python -I "$profiler" "$host" "$work/p448" "$COLLECTOR" --prompt-tokens 448 --decode-steps 15 \
    --calibrate-projections "$work/qualified" > "$work/trial.json"
python -m builders.graph.check_tuning "$host" "$tmp/worker" "$planner"
```

AxonMill 在隔离目录中使用 `MUXRT_GRAPH_TUNING=calibrate` 发起真实生成请求。引擎使用当前 CUDA 流和既有 TensorTuning，预热每个候选后交替采集七轮。中位数改善不超过 5% 时保留默认项。记录与解析后的计划 ID、GPU、驱动、运行时、部署清单、权重、工作进程和矩阵形状绑定。校准过程允许写入试验记录，仅供离线使用。

优化器在重启后按实际内核重新采集，核对输出 ID 和节点归属。每个改变的形状都须经独立 CUPTI 采样确认耗时下降超过 5%，才会发布缓存。无变化或复测未通过时不会生成目标目录。仅当 `trial.json` 的 `qualification.accepted` 为真时继续。

```sh
python -m replays.benchmarks.graph_tuning "$host" "$work/p448" "$work/qualified"
MUXRT_CACHE="$work/qualified" MUXRT_GRAPH_TUNING=reuse "$host" run "$work/p448/deploy.json" < requests.jsonl
```

仅校准融合门控时，使用 AxonMill eb333b9 或兼容版本。沿用同一份配对计划，选择新的缓存目录。独立测量通过并发布缓存后再运行 SDK 对照。

```sh
python -I "$profiler" "$host" "$work/p448" "$COLLECTOR" --prompt-tokens 448 --decode-steps 15 \
    --gates-only --calibrate-projections "$work/gates" > "$work/gates.json"
python -m replays.benchmarks.graph_tuning "$host" "$work/p448" "$work/gates" --gates-only
```

服务进程使用 MUXRT_GRAPH_TUNING=reuse、MUXRT_GRAPH_TUNING_SCOPE=gates 与对应的 MUXRT_CACHE。SDK 对照运行前会在独立进程比较三个提示长度下的完整 logits。诊断时保留全部末层投影，计时时恢复生产形状。

#### 联合筛选预填充与解码候选

AxonMill 298234b 起可以按算子类别和矩阵维度筛选计时记录。同一形状在任一阶段未通过门槛时，丢弃整条记录。普通投影与配对门控分开判断。每个保留的候选在重启复测中仍须超过门槛。复用已有记录无需启动优化器。以下命令沿用上文的 p448，清除仅校准门控的环境设置，使用新的缓存目录。

```sh
unset MUXRT_GRAPH_TUNING_SCOPE
python -I "$profiler" "$host" "$work/p448" "$COLLECTOR" --prompt-tokens 448 --decode-steps 15 \
    --calibrate-projections "$work/joint" --filter-regressions --minimum-gain 10 > "$work/joint.json"
python -m replays.benchmarks.graph_tuning "$host" "$work/p448" "$work/joint" \
    --qualification "$work/joint.json" --check-prompt-logits
```

默认要求每项改动的 GPU 耗时下降超过 5%。此处用更严格的 10% 验证筛除与回退。检查 qualification.accepted，失败时不会生成缓存目录。计时结果受设备与负载影响。SDK 回放从报告核对预期的命中、未命中、候选及计时值。可选的完整提示 logits 检查要求至少一项预填充分派发生变化，可能产生大量诊断数据。448 行测试的单次响应约 154 MB，计时路径不传输这些数据。

复用模式在装载期绑定结果。请求期间不访问计时文件、不试跑候选。记录缺失、损坏或不匹配时走默认实现。绑定诊断的 `selection` 区分校准、缺失和命中，命中时给出 `candidate` 和 `medians_ms`。这些时间仅用于初筛，不能替代输出精度和端到端验收。

## 实际投影绑定与耗时

诊断请求设置 `trace: true`，运行进程设置 `MUXRT_MEASURE_WORKER_STEPS=bindings`。每步 `resources.operators` 的投影记录含节点序号、实际行数、输入输出列数、`projection_kernel`、`packed` 和适用的 `tiles`、`groups`。合批时 `projection_requests` 与 `projection_rows` 表示本次启动服务的请求数和总行数，不能跨请求累加同一次启动。普通运行不创建投影诊断记录。

`bindings` 保留生产用的末行投影。需要所有提示行 logits 时使用独立进程设置 `MUXRT_MEASURE_WORKER_STEPS=1` 和输入字段 `trace_logits: true`，此时末层会计算全部行，不能直接用于解释生产模式的内核耗时。

在下文的单请求配对计划和 CUPTI 采集器上执行，使用 AxonMill 067e081 或兼容版本。

```sh
for n in 16 128 512; do
    python -I "$AXONMILL/axonmill/compilers/graph_profile.py" target/release/muxrt \
        "$work/paired" "$COLLECTOR" --prompt-tokens "$n" --decode-steps 15 \
        --verify-projections > "$work/bindings-$n.json"
done
```

## 原生投影布局能力

构建端的 `mapping.json` 在图、权重摘要旁记录 `projection_layouts`。版本 1 按逻辑常量 ID 列出所有线性投影的右操作数。下面示例中只有 w0 能作为门控配对权重。

```json
{
  "version": 1,
  "weights": {
    "w0": {"layout": "packed", "paired_gate": true},
    "w1": {"layout": "row_major", "paired_gate": false, "reason": "canonical_reader"}
  }
}
```

拒绝原因按优先级依次为其他读取方要求行主序 `canonical_reader`、通道维度未对齐 `channel_alignment`、起始地址未对齐 `address_alignment`。这些条件由原生后端维护。离线检查不需要 GPU，描述的是此版本 worker 可用的布局，不能证明实机耗时或某个执行方案更快。

生成器核对图与权重摘要，读取两份权重的 `paired_gate` 后再判断数据依赖。旧基础目录缺少能力信息时仍可生成普通增量计划。要启用配对，请用当前版本重新导入原始图。已生成的部署目录无需迁移。重新打包和运行时装载都独立检查原始算子与布局，执行器不会读取 `mapping.json`。

## 共享输入的门控投影

沿用 528 行容量的 BF16 单流对照，固定同一个工作进程。使用 AxonMill 86d6bae 或兼容的计划生成器。在已有基础包和双格式导出目录上运行以下命令。

```sh
for mode in plain paired; do
    set --
    if [ "$mode" = paired ]; then set -- --pair-projections; fi
    python -I "$AXONMILL/axonmill/compilers/prefix.py" "$work/base" "$work/$mode.json" \
        --greedy --prefill-rows 512 "$@"
    python -m builders.graph "$work/decoder.onnx" "$work/$mode" --worker "$tmp/worker" --plan "$work/$mode.json"
    python -I "$AXONMILL/axonmill/compilers/check_weights.py" "$CHECKPOINT" "$work/$mode" > "$work/$mode-audit.json"
    python -m replays.benchmarks.graph_baseline target/release/muxrt "$work/$mode" "$CHECKPOINT" \
        "$work/$mode-audit.json" --capture-lengths > "$work/$mode-abba.json"
    for length in 16 128 512; do
        python -I "$AXONMILL/axonmill/compilers/graph_profile.py" target/release/muxrt \
            "$work/$mode" "$COLLECTOR" --prompt-tokens "$length" --decode-steps 15 > "$work/$mode-$length.json"
    done
done
python -m builders.graph.check_generation target/release/muxrt "$tmp/worker" \
    --optimizer "$AXONMILL/axonmill/compilers/prefix.py"
python -m unittest replays.benchmarks.test_graph_baseline
```

前缀计划 v1 可选字段 paired_gates 是乘法节点 ID 的非空列表。每个节点都必须在 silu_mul 中声明激活分支。仅允许增量追加图，两次线性投影必须读取同一输入、形状相同、权重均支持原生面板布局，各投影均只有一个读取方且不写历史。检查器和加载器分别核验原始边。无法应用的声明会被拒绝，保留不带该字段的控制计划可独立部署。

物理计划用一个 gated 节点取代两个 linear 和一个 silu_mul。内核在寄存器中保留两个独立的 FP32 累加器，沿用投影及激活输出处的 BF16 舍入。单请求与跨请求合批使用相同计算顺序。见测试记录（见 MuxRT）。

### 固定并发的扩散合批

单样本图可以共享矩阵乘法、隐式卷积、分组归一化、空间注意力、展开与最近邻上采样。MuxRT 按当前阶段和节点分组，每个请求单独保留时间步、随机输入、残差和迭代状态。DDPM 插件允许 1 至 8 的合批宽度，默认 1。会话上限默认为 2 或更大的指定宽度，显式值需在合批宽度至 64 之间。以下实验使用同一份去噪算子计划和固定的 4 个会话。宽度 1 省略参数。

```bash
for w in 1 2 4; do
  flags=()
  if [ "$w" != 1 ]; then flags=(--batch-size "$w"); fi
  "$HOST" import "$CHECKPOINT" "$WORK/w$w" --graph "$EXPORTS/denoiser.onnx" \
    --plan "$PLAN" --max-sessions 4 "${flags[@]}"
done
python -m replays.benchmarks.native_stock.denoise_batch "$HOST" "$WORK"/w{1,2,4} > "$WORK/report.json"
(cd "$AXONMILL" && python -m axonmill.compilers.select_batch "$WORK/report.json" --max-session-mib 36) > "$WORK/policy.json"
python -m builders.graph.batch "$WORK/policy.json" "$HOST" "$WORK"/w{1,2,4} --max-session-mib 36
```

使用绝对路径。36 MiB 仅为本次每会话 9 MiB 的计划预留，不含权重和常驻开销。最后一条命令核对本机硬件、宿主、插件、图、权重、调度器配置和预算后打印部署路径。测量采用 MUXRT_POLICY=round-robin。部署时保持相同调度配置。更换负载或运行环境后重新测量。

### 最近邻上采样视图

可选实现 nearest_view 将逻辑 CHW 图像的高宽扩大两倍，保留原始输入地址。只允许步幅 1 的 3×3 卷积从第一个输入读取。显式展开和隐式卷积先按放大后的坐标检查填充，再将有效坐标移位读取原始输入。每个请求保留独立指针。物理依赖直接连到原始输入，需重新计算临时槽。原有 nearest 仍是默认方案。

沿用[安装版导入](#安装版去噪图导入)的 onnx、trace.json、check 和环境变量。先不带 --nearest-views 生成对照，再带该参数生成候选。两者独立重算槽位。以下命令使用 Bash。

```bash
for variant in control new; do
  flags=()
  if [ "$variant" = new ]; then flags=(--nearest-views); fi
  PYTHONPATH="$AXONMILL" python3 -m axonmill.compilers.denoiser_plan onnx "$variant.json" \
    --channel-views --observations trace.json --minimum-bytes 4194304 "${flags[@]}"
  "$HOST" import "$CHECKPOINT" "$variant-probe" --graph "$EXPORTS/denoiser.onnx" --plan "$variant.json"
  python3 "$check" "$HOST" "$variant-probe" --observations "$variant-trace.json"
  PYTHONPATH="$AXONMILL" python3 -m axonmill.compilers.denoiser_plan "$variant-probe" \
    "$variant-slots.json" --scratch --observations "$variant-trace.json"
  "$HOST" import "$CHECKPOINT" "${variant}1" --graph "$EXPORTS/denoiser.onnx" --max-sessions 4 --plan "$variant-slots.json"
  "$HOST" import "$CHECKPOINT" "${variant}4" --graph "$EXPORTS/denoiser.pt2" --max-sessions 4 --batch-size 4 --plan "$variant-slots.json"
done
for w in 1 4; do
  python3 -m replays.benchmarks.native_stock.check_nearest_view "control$w" "new$w"
  python3 -m replays.benchmarks.native_stock.denoise_batch --compare-plans "$HOST" "control$w" "new$w"
done
python3 -m replays.benchmarks.native_stock.denoise_batch_latents "$HOST" \
  --pair "$PWD" control1 --pair "$PWD" control4 --pair "$PWD" new1 --pair "$PWD" new4
```

--compare-plans 校验相同权重、工作进程、逻辑图、调度器配置、会话上限和批宽，允许实现选择、临时槽、物理节点和设备会话预留不同。这类报告只对比执行计划，不能用于筛选批宽。

### 同批宽下筛选去噪计划

沿用[最近邻上采样视图](#最近邻上采样视图)的四个部署包和环境。再导入同样会话数和批宽的基础图。这里 control 是通道视图、隐式卷积和临时槽联合优化计划，在第一轮作为候选，在第二轮作为对照。使用同一份插件源码、工作进程和硬件。

```bash
"$HOST" import "$CHECKPOINT" base1 --graph "$EXPORTS/denoiser.onnx" --max-sessions 4
"$HOST" import "$CHECKPOINT" base4 --graph "$EXPORTS/denoiser.pt2" --max-sessions 4 --batch-size 4
python3 -m replays.benchmarks.native_stock.denoise_batch_latents "$HOST" \
  --pair "$PWD" base1 --pair "$PWD" base4 --pair "$PWD" control1 --pair "$PWD" control4 \
  --pair "$PWD" new1 --pair "$PWD" new4 > states.json
for w in 1 4; do
  for pair in "base control 124" "control new 32"; do
    read -r left right budget <<< "$pair"
    python3 -m replays.benchmarks.native_stock.denoise_batch --compare-plans \
      "$HOST" "$left$w" "$right$w" > "$left$w.json"
    PYTHONPATH="$AXONMILL" python3 -m axonmill.compilers.select_denoiser \
      "$left$w.json" states.json --max-session-mib "$budget" > "$left$w-policy.json"
    python3 -m builders.graph.batch "$left$w-policy.json" "$HOST" "$left$w" "$right$w" \
      --max-session-mib "$budget"
  done
done
```

诊断程序用临时编译的工作进程采集中间状态，并在原部署上用相同输入复核最终图像。旧状态报告缺少制品标识，须重跑。denoiser-plan-v1 复用批宽建议的身份与预算字段，允许多个同宽候选，按 graph_sha256 选出唯一匹配包，再核验工作进程、权重、宿主、硬件、会话数和总预留。selected 表示报告中的相对角色，选包不依赖目录顺序或名称。只使用可信的测量报告和制品。筛选和本地检查均在部署前执行。

### 空间算子的覆盖与复测

使用上节流程，改用包含 scratch_slots 的联合计划，每会话 8 MiB，四个会话合计 32 MiB。对照版本为 38088f57。用同一宿主、同一计划和权重分别搭配旧、新 worker 导入 OLD 和 NEW 下的 w1、w2、w4。计时数据来自 ONNX。在 NEW 下另取同一模型的 Torch 图，以 8 个会话和宽度 8 创建 w8。以下 SOURCE_OLD 和 SOURCE_NEW 分别指向两份源码根目录。

```bash
for w in 1 2 4; do
    python -m replays.benchmarks.native_stock.denoise_batch --compare-workers         "$HOST" "$OLD/w$w" "$NEW/w$w" > "$WORK/pair$w.json"
done
python -m replays.benchmarks.native_stock.denoise_batch "$HOST" "$NEW"/w{1,2,4} > "$WORK/widths.json"
(cd "$AXONMILL" && python -m axonmill.compilers.select_batch "$WORK/widths.json"     --max-session-mib 32 --require-shared gemm group_norm attention nearest unfold conv3x3) > "$WORK/policy.json"
python -m builders.graph.batch "$WORK/policy.json" "$HOST" "$NEW"/w{1,2,4} --max-session-mib 32
python -m replays.benchmarks.native_stock.denoise_batch_latents "$HOST"     --pair "$SOURCE_OLD" "$OLD/w1" --pair "$SOURCE_OLD" "$OLD/w4"     --pair "$SOURCE_NEW" "$NEW/w2" --pair "$SOURCE_NEW" "$NEW/w4" --pair "$SOURCE_NEW" "$NEW/w8"
```

operator_widths 先取每个物理节点在诊断中达到的最大合批宽度，再取同类节点中的最小值，零表示没有合并启动。--require-shared 要求所列算子的所有节点都曾达到候选宽度。实际运行中剩余请求较少时可以缩小批次。跨版本计时与宽度筛选使用两种独立报告。最后的命令用临时编译的诊断程序，按种子和步号对齐状态，输出去噪状态和图像摘要。诊断程序不用于计时。

### 诊断投影的空间预算

AxonMill 生成末行投影计划时可选用 `--diagnostic-logits-bytes 5242880`。
优化器按词表宽度换算成 `diagnostic_rows`，引擎只接受带有合法
`last_logits` 且行数在 1 到 `prefill_rows` 之间的整数配置。
省略该字段时沿用原来的诊断上限。该预算只约束末层 BF16 logits，
实际会话预留还包含状态页、其他临时值与分配对齐。

生产模式及 `bindings` 继续使用原提示块，完整诊断模式按较小上限分块。
请求指定的 `prefill_rows` 仍需通过生产上限检查。诊断块可能改变内核选择，
逐节点比较时应固定诊断行数。完成打包和权重审计后可运行以下回放。

```sh
python -m replays.benchmarks.graph_workspace "$host" "$checkpoint" \
  "$control" "$control_audit" "$candidate" "$candidate_audit" --trace-length 19
```

示例中诊断上限为 17 行。可选的 `--trace-length` 要求输入超过诊断上限且不超过生产块，使用从 3 开始的连续 ID，需确保输入在词表内并留出一个解码位置。完整 logits 会回传至 CPU，建议仅用于短输入。

### RMSNorm 与旋转位置编码融合

对同一份 Torch 或 ONNX 导入的基础包，使用同一份 CUDA worker。
以下命令假定模型容量至少为 528，词表可覆盖测试 ID，且有末端线性投影。

```sh
for mode in control fused; do
  extra=""
  if [ "$mode" = fused ]; then extra="--fuse-rms-rotary"; fi
  python3 -I "$AXONMILL/axonmill/compilers/prefix.py" "$BASE" "$mode.json" \
    --greedy --pair-projections --prefill-rows 512 --diagnostic-logits-bytes 5242880 $extra
  python3 -m builders.graph "$BASE" "$mode" --worker "$WORKER" --plan "$mode.json"
done
python3 -m replays.benchmarks.graph_layouts "$HOST" control fused --rms-rotary
```

AxonMill 提议的 `rms_rotary` 从旋转节点指向 RMS 节点。引擎复核唯一使用者、
历史状态、追加模式以及 64 或 128 通道分组，仍按原图进行 BF16 舍入。
打包时检查各阶段是否实际执行融合，旧 worker 静默忽略提议时拒绝打包。
省略该选项即可保留原来的两步执行。测试先比较 20 个位置的完整 logits，
随后对每档提示交替测量 24 对请求。外部引擎比较另行运行 graph_baseline。

### 残差加法与 RMSNorm 的双输出融合

AxonMill 的可选参数 `--greedy --fuse-residual-rms` 生成 `residual_rms` 映射，
键为 RMS 节点 ID，值为紧邻的前一个加法节点 ID。两者都必须是临时行张量。
加法的两个输入都是行张量，除 RMS 外的读取者只能是后续加法，且至少有一个。
追加计划支持多会话，要求 RMS 无分组且宽度为 4 的倍数并且不超过 1024。
历史状态、末行裁剪区域和已交给旋转融合的 RMS 不能参与。

worker 按原图逐节点验证，在一个临时分配中依次保存归一化矩阵和 BF16 残差矩阵。
第二个矩阵的起始位置取决于本次实际行数。后续加法引用同一个物理节点，
由执行器跟踪最后一次读取。计划中的状态、采样和调度安全点保持不变。
打包器检查每个阶段中加法已消除且 RMS 已改为双输出算子。

使用同一 worker 和权重分别生成对照包和候选包，只切换上述融合参数。
正反各运行一次，AxonMill 在离线阶段核对两个报告。该选项默认关闭。

```sh
python3 -m replays.benchmarks.graph_layouts "$HOST" control fused --compare-plans 16 128 512 --token-start 1024 > forward.json
python3 -m replays.benchmarks.graph_layouts "$HOST" fused control --compare-plans 16 128 512 --token-start 1024 > reverse.json
python3 -m axonmill.compilers.compare_workers forward.json reverse.json
```

### 首次生成分歧回放

使用同机 graph_baseline 的 `--capture-lengths` 报告作为 REFERENCE。FOLDER 使用
支持 `trace_top_scores` 的 graph-cuda worker，图、权重和生成策略须与原报告相同。
AUDIT 是 check_weights.py 的结果，SOURCE 是已核对的本地检查点。支持单个 model.safetensors 或 model.safetensors.index.json 指向的同目录分片。核验时仅保留一种布局，避免两个引擎选择不同文件。单文件摘要沿用文件 SHA-256。分片摘要覆盖索引文件和全部引用文件，按文件名到 SHA-256 十六进制字符串的映射排序，使用 Python 默认分隔符的 json.dumps(files, sort_keys=True) 编码为 UTF-8 后再次计算 SHA-256。更换索引或分片后应重新核验。

```sh
python3 -m replays.benchmarks.graph_scores "$HOST" "$FOLDER" "$SOURCE" "$AUDIT" "$REFERENCE" > scores.json
python3 -I "$AXONMILL/axonmill/compilers/score_differences.py" "$REFERENCE" scores.json --source "$SOURCE"
```

仅重放有差异的样本。引擎以 bindings 模式保留正常预填充分块和末行投影，
每块回传末行最高的 8 个原始分数。vLLM 使用 raw_logits。逐条核对两端
生成的全部 ID，报告只保留共享前缀后首次分歧的候选。该诊断包含设备同步和
主机排序，耗时不得作为性能数据。完整 logits 仍使用原来的 trace_logits 模式。

### 融合图增量执行逐节点回放

使用前述 ABBA 基准的原始报告、权重审计、部署时的计划和对应 Torch 导出。
如果部署包来自 ONNX，需提供生成相同图和权重的配套 Torch 导出供独立算子重算。
以下路径均为绝对路径，CAPTURE 必须为尚未创建的本地私有目录。

```sh
MUXRT_GRAPH_ARCH=sm_120 python3 -m replays.benchmarks.graph_prefix_capture \
  "$HOST" "$EXPORT/decoder.pt2" "$PLAN" "$SOURCE" "$AUDIT" "$REFERENCE" "$CAPTURE"
(cd "$AXONMILL" && python3 -m axonmill.compilers.append_error "$EXPORT/decoder.pt2" "$CAPTURE")
```

按本机 GPU 修改编译架构。临时编译的测试 worker 在释放前复制设备输出，
正式 worker 无文件抓取入口。保留原融合、预填充分块、KV 缓存、单步解码和末行投影。
抓取到首个分歧为止，核对每一个输出 ID。每条记录按小端 64 位无符号整数依次
存储起始位置、逻辑节点编号、行数和列数，随后为 BF16 行主序数据。
本机 7 条样本约占 1.8 GiB。目录包含输入与激活，禁止上传，分析后可删除。

### BF16 有标签选择题对照

#### 交付单会话直接流配置

部署文件和解析后的目录可包含顶层字段 `"direct_stream": {"turns": 16, "cpu_placement": "pair"}`。
步数范围为 1 至 16，放置方式支持 inherit、compact、pair。未配置时默认单步并继承 CPU 亲和性。
`muxrt stream` 在加载执行器之前应用配置，显式 `--turns` 和 `MUXRT_CPU_PLACEMENT` 分别覆盖对应默认值。
Rust SDK 可用 `with_stream_placement` 包住执行器创建与整个会话，`stream_jsonl` 从执行器读取步数。
共享服务继续按调度器和预算运行。详见[安装包测量与离线复算](https://github.com/WarpFoundry/MuxRT/blob/main/replays/evidence/graph-checkpoint/stream-profiles/README.md)。

AxonMill 的 `compete-streams-v1` 比较同一单会话包的多个设置。部署文件与策略共同记录选中的配置。
`axonmill-graph --muxrt "$HOST" --select` 复核配置，外部验收工具拒绝覆盖已选择的参数。
命令行临时修改参数后，旧的实测结果不再代表该次运行。
内部测量、外部性能和质量对照共用 CPU 检查。每次测量记录父进程和宿主可用的逻辑 CPU 编号。
pair 还按生效的 CPU 顺序记录 Linux 的物理插槽和核心编号。无法确认同插槽的两个不同物理核时，
测量失败。正常推理在找不到核心对时仍可继承原有 CPU 范围。

#### 单会话直接流的连续步数

`muxrt stream deploy.json --reuse --turns 16` 允许支持该能力的工作进程在一次通信中
连续执行最多 16 步。默认值 1，可设 1 至 16。工作进程通过 hello 的 `stream_turns`
声明上限。每步独立提交，遇到输出、等待输入、增量或遥测即返回。
追踪请求、记录日志的执行路径、带调度预算或未声明能力时使用单步。
单会话贪心解码可将连续步内的预测 ID 合并回读，每次向客户端返回前检查。按长度路由的两份计划和常驻组中的任务也遵循同一规则。
无效 ID 不会越界访问词表。检查失败时丢弃本次命令的结果并释放会话。
迭代矩阵图和逐行输出图在同一 CUDA 流中按序使用临时区和状态，连续步内省去中间同步。
最后一次结果回读会等待之前的工作。未完成的窗口在命令返回前同步。自定义算子必须使用传入的流。
逐步调试和多请求调度继续逐步检查。见[双入口与自定义算子对照](https://github.com/WarpFoundry/MuxRT/blob/main/replays/evidence/graph-checkpoint/command-fence/README.md)。
用 `graph_baseline --screen-worker CONTROL --turns 16` 固定连续步数，只替换工作进程。
参见[等配置对照和异常回放](https://github.com/WarpFoundry/MuxRT/blob/main/replays/evidence/graph-checkpoint/prediction-window/README.md)。

用 `graph_baseline --screen-turns 16` 在同一部署按 1、16、16、1 比较。
未配置直接流的部署可在性能与质量命令中同时传 `--turns 16`。参见[回放](https://github.com/WarpFoundry/MuxRT/blob/main/replays/evidence/graph-checkpoint/stream-turns/README.md)。

#### 同一部署分别对照 vLLM 和 SGLang

使用相同检查点、导出文件、AxonMill 计划和 MuxRT 运行包。两个参考引擎的 Python
环境独立。分别运行 `graph_quality --frontends` 和 `graph_baseline`，
用 `--reference vllm` 或 `--reference sglang` 选择参考引擎。前者的计时命令
加 `--capture-lengths`，后者保留 SGLang 自己的图捕获策略。两边都按单请求、
BF16 权重及缓存、16 token 页、贪心解码、关闭前缀复用和推测解码验收。

质量面板要求每题实际返回一个 token，按正序和逆序复验。计时面板比较收到首个
token 和收到剩余 15 个 token 的耗时，分别核算两种进程启动顺序。AxonMill
的 `promote-decoder-v2` 要求两套报告对应相同的 MuxRT 产物、输入、运行设置和输出。
任一对照存在退化时，该方案不能入选。详见[双对照复验步骤](https://github.com/WarpFoundry/MuxRT/blob/main/replays/evidence/graph-checkpoint/dual-reference/README.md)。

新报告同时记录物理 GPU 的队列摘要 `device_sha256` 和执行计划摘要 `plan_sha256`。
同型号显卡也要分别实测。AxonMill d466549 及后续版本允许复算没有这两个字段的历史报告。
生成新部署需提供带绑定信息的报告。仅当候选通过发布条件后，才会写出部署目录及
`policy.json`。在目标设备上执行以下命令核对部署路径。

```sh
"$(dirname "$HOST")/axonmill-graph" --muxrt "$HOST" --select "$RELEASE/policy.json" "$RELEASE" --max-session-mib "$BUDGET"
```

选择命令检查设备、宿主、制品和预算。部署已带 `direct_stream` 时，性能和质量脚本均使用
`muxrt stream deploy.json --reuse`，清除子进程的 CPU 放置覆盖，并且不追加步数参数。
这让两套测试直接执行交付给用户的配置。脚本仍会核对实际 CPU 范围，报告中的步数表示配置上限。
只有缺少配置的旧部署需要调用方按 `measured_runtime` 传参。

AxonMill 979aa68 起，独立程序可直接读取四份压缩报告。
`promote-decoder-v2 --details` 在每个候选的 `checks` 中给出分引擎、分长度、分启动顺序的
计时、显存、准确率及失败项。省略 `--deployment` 和 `--output` 可离线复算。
[历史命令行对照](https://github.com/WarpFoundry/MuxRT/blob/main/replays/evidence/graph-checkpoint/device-bound/README.md)保留原有调用方式。

#### 对照单个引擎的融合实验

复用[原始面板构造流程](https://github.com/WarpFoundry/MuxRT/blob/main/replays/evidence/agent-mix/channel/README.md#quality)
的 prefix.json。该文件与已归档标签通过 SHA-256 绑定，题目与分词器都不能替换。
使用 Qwen3-0.6B 原始权重。容量 640，单请求，512 行预填充，贪心生成一个 ID。

```sh
planner="$AXONMILL/axonmill/compilers/prefix.py"
python3 "$AXONMILL/axonmill/compilers/export_decoder.py" "$SOURCE" exports --capacity 640
python3 -m builders.graph exports/decoder.onnx base --worker "$WORKER"
for kind in plain fused; do
  src=exports/decoder.pt2
  opts=--no-fusion
  if [ "$kind" = fused ]; then
    src=base
    opts="--pair-projections --fuse-rms-rotary"
  fi
  python3 -I "$planner" base "$kind.json" --greedy --prefill-rows 512 \
    --diagnostic-logits-bytes 5242880 $opts
  python3 -m builders.graph "$src" "$kind" --plan "$kind.json" --worker "$WORKER"
  python3 -I "$AXONMILL/axonmill/compilers/check_weights.py" "$SOURCE" "$kind" > "$kind-audit.json"
done
python3 -m replays.benchmarks.graph_quality "$HOST" "$SOURCE" "$PANEL" \
  plain plain-audit.json fused fused-audit.json > answers.json
python3 -I "$AXONMILL/axonmill/compilers/choice_quality.py" \
  replays/evidence/agent-mix/channel/labels.json.gz answers.json --require-parity
```

两份包除融合提议外必须具有相同逻辑图、权重和 worker。vLLM 使用同一检查点。
三个配置都按正序和逆序各答一轮，生成不稳定时停止。只保留一份已核对的输出。
无效选项计错。最后一条命令在融合改变输出 ID 或总分低于 vLLM 时返回 1。
这是选择题准确率的单独检查，不能替代生成、性能或显存验收。

### 张量阶段缓存与状态计费

从 MuxRT 根目录编译 CPU 探针，使用相同编译器和 nlohmann/json 依赖。
OUT 为已有的临时绝对目录，CPU 为当前进程可用的逻辑核编号。

```sh
git archive bc69c178 src/platform/native/include | tar -x -C "$OUT"
for v in old new; do
  inc=src/platform/native/include
  if [ "$v" = old ]; then inc="$OUT/$inc"; fi
  c++ -std=c++17 -O3 -I"$inc" replays/benchmarks/phase_lookup.cpp -o "$OUT/$v-lookup"
done
for v in old new new old old new new old; do
  echo "$v"
  taskset -c "$CPU" "$OUT/$v-lookup"
done
```

对两份容量 528、预填充块 128 的 SmolLM2 BF16 部署，分别以旧版与新版 worker
运行 graph_layouts 的 --compare-workers 16 128 512 --token-start 1024，交换顺序重跑。
保留同一份包内的清单和权重。也可直接复算下列归档。

```sh
r=$PWD/replays/evidence/graph-checkpoint/phase-lookup
(cd "$AXONMILL" && python3 -S -m axonmill.compilers.compare_workers \
  "$r/onnx-forward.json" "$r/onnx-reverse.json" --peer-graph \
  "$r/pt2-forward.json" "$r/pt2-reverse.json")
```

### 同一执行包的联合验收

保留上节的 answers.json 和 fused 目录，即使单项分数未通过也可以继续测量。
在 MuxRT 根目录运行，AXONMILL 指向优化器源码绝对路径。

```sh
python3 -m replays.benchmarks.graph_baseline "$HOST" fused "$SOURCE" fused-audit.json \
  --capacity 640 --capture-lengths > abba.json
root=$PWD
(cd "$AXONMILL" && python3 -S -m axonmill.compilers.qualify_decoder \
  "$root/replays/evidence/agent-mix/channel/labels.json.gz" \
  "$root/answers.json" "$root/abba.json" --require-pass) > result.json
```

性能测试默认容量仍为 528，最小值由 512 个输入和 16 个输出决定。
联合检查要求两次采集的容量相同，且融合包清单、worker、权重、宿主、SDK、
分词器及设备信息相同。参考配置只允许生成长度从 1 变成 16。
返回 1 表示至少一项未达标，2 表示报告不匹配或无效。
本机记录（见 MuxRT）包含未通过的样例。

### 投影遍历顺序复验

按下一节生成 width512。用 `2fd3bdf3` 和当前源码分别构建控制组和候选 CUDA worker。
将同一份 width512 部署复制到两个新目录，分别替换 package/worker。保留相同的权重和清单，
使用干净的缓存。下列命令中 HOST 和 ACTIVITY 均为绝对路径。在 MuxRT 根目录执行。

```bash
root=$PWD
for order in ab ba; do
  pair=(before after)
  if [ "$order" = ba ]; then pair=(after before); fi
  taskset -c 3 python3 -S -m replays.benchmarks.graph_layouts "$HOST" "${pair[@]}" \
    --compare-workers 16 256 480 481 511 512 --token-start 1024 > "$order.json"
done
for n in 512 481 511; do
  for pkg in before after; do
    taskset -c 3 python3 -I "$AXONMILL/axonmill/compilers/graph_profile.py" "$HOST" "$pkg" \
      "$ACTIVITY" --prompt-tokens "$n" --decode-steps 16 --verify-projections > "$pkg-$n.json"
  done
  (cd "$AXONMILL" && python3 -S -m axonmill.compilers.compare_workers "$root/ab.json" "$root/ba.json" \
    --activity "$root/before-$n.json" "$root/after-$n.json") > "result-$n.json"
done
```

`--compare-workers` 已启用短输入完整 logits 和各长度前八项检查。两轮 SDK 计时与独立 CUPTI
记录通过部署摘要关联。仅在对应矩阵形状和阶段比较算子耗时，见验收记录（见 MuxRT）。

### 预填充分块复验

沿用下节的 base、检查点和环境变量。ACTIVITY 指向 CUPTI 采集库。分别部署两个上限，
再在较大部署内只改变请求参数。两次进程启动交换测量顺序。

```bash
root=$PWD
for rows in 64 512; do
  pkg=width$rows
  python3 -I "$AXONMILL/axonmill/compilers/prefix.py" base "$pkg.json" --greedy \
    --prefill-rows "$rows" --diagnostic-logits-bytes 5242880 --fuse-rms-rotary --parallel-linear
  python3 -m builders.graph base "$pkg" --plan "$pkg.json" --worker "$WORKER"
  python3 -I "$AXONMILL/axonmill/compilers/check_weights.py" "$SOURCE" "$pkg" > "$pkg-audit.json"
  python3 -m replays.benchmarks.graph_baseline "$HOST" "$pkg" "$SOURCE" "$pkg-audit.json" \
    --capacity 640 --capture-lengths > "abba-$rows.json"
  taskset -c 3 python3 -I "$AXONMILL/axonmill/compilers/graph_profile.py" "$HOST" "$pkg" "$ACTIVITY" \
    --prompt-tokens 512 --decode-steps 16 --verify-projections > "activity-$rows.json"
done
for order in ab ba; do
  pair=(64 512)
  if [ "$order" = ba ]; then pair=(512 64); fi
  taskset -c 3 python3 -S -m replays.benchmarks.graph_prefill "$HOST" width512 \
    --compare-rows "${pair[@]}" --lengths 16 65 128 257 512 --token-start 1024 > "$order.json"
done
(cd "$AXONMILL" && python3 -S -m axonmill.compilers.compare_workers "$root/ab.json" "$root/ba.json" \
  --prefill-evidence "$root"/abba-{64,512}.json "$root"/activity-{64,512}.json) > summary.json
```

质量复验按下节将两份计划的行数改为 512，使用 width512 和对应审计文件作为 fused 一侧，
判定时传入 abba-512.json。仅有分块加速不足以通过发布验收（见 MuxRT）。

### 联合投影的外部复验

沿用上面有标签对照的检查点、容量 640 的 ONNX 基础包和标签。两份部署均读取同一个 base。
在 MuxRT 根目录执行，使用新输出目录。诊断与性能采集分开运行。

```bash
root=$PWD
labels="$root/replays/evidence/agent-mix/channel/labels.json.gz"
for kind in plain fused; do
  opts=(--no-fusion)
  if [ "$kind" = fused ]; then opts=(--fuse-rms-rotary --parallel-linear); fi
  python3 -I "$AXONMILL/axonmill/compilers/prefix.py" base "$kind.json" --greedy \
    --prefill-rows 64 --diagnostic-logits-bytes 5242880 "${opts[@]}"
  python3 -m builders.graph base "$kind" --plan "$kind.json" --worker "$WORKER"
  python3 -I "$AXONMILL/axonmill/compilers/check_weights.py" "$SOURCE" "$kind" > "$kind-audit.json"
done
quality=("$HOST" "$SOURCE" "$PANEL" plain plain-audit.json fused fused-audit.json --projection-fusion parallel_linear)
python3 -m replays.benchmarks.graph_quality "${quality[@]}" > answers.json
python3 -m replays.benchmarks.graph_baseline "$HOST" fused "$SOURCE" fused-audit.json \
  --capacity 640 --capture-lengths > abba.json
python3 -m replays.benchmarks.graph_quality "${quality[@]}" --diagnose answers.json > scores.json
(cd "$AXONMILL" && python3 -m axonmill.compilers.choice_differences "$labels" \
  "$root/answers.json" "$root/scores.json" --control "$SOURCE" "$PANEL") > control.json
(cd "$AXONMILL" && python3 -S -m axonmill.compilers.qualify_decoder "$labels" \
  "$root/answers.json" "$root/abba.json" --require-pass) > result.json
```

分歧采集使用同一部署重跑三个配置，正反各一次。若改动执行器、模型、运行参数或赢家，拒绝记录。
保留原始 answers.json 字节以复核绑定。独立复算仅覆盖分歧输入，所有题目的计分仍按冻结标签执行。
参见外部判定（见 MuxRT）。

### 短上下文直接注意力

按下节编译 attention.cu，覆盖非连续 KV 页、128 边界和分组尾行。
沿用[张量阶段缓存与状态计费](#张量阶段缓存与状态计费)两份部署。
每份包复制为 OLD 和 NEW，保留 mapping.json，仅替换 worker。
旧版使用 92d7b6f2。先设 FRONT 为 onnx，再用 pt2 重跑。
OUT 为同一绝对目录，ACTIVITY 为 AxonMill 的 CUPTI 采集库。

```sh
mkdir -p "$OUT/hold"
for order in forward reverse; do
  a=$OLD
  b=$NEW
  if [ "$order" = reverse ]; then a=$NEW; b=$OLD; fi
  python3 -m replays.benchmarks.graph_layouts "$HOST" "$a" "$b" \
    --compare-workers 16 64 112 128 --token-start 1024 > "$OUT/$FRONT-$order.json"
  python3 -m replays.benchmarks.graph_layouts "$HOST" "$a" "$b" \
    --compare-workers 32 80 104 --token-start 2304 > "$OUT/hold/$FRONT-$order.json"
done
```

两组 SDK 结果分别用 compare_workers --peer-graph 复算。独立采集 ONNX GPU 活动时，
OLD 和 NEW 指向 ONNX 部署。重叠或丢失事件的记录作废。每条命令使用独立进程。

```sh
for n in 16 63 64 112 128; do
  for w in old new; do
    folder=$OLD
    if [ "$w" = new ]; then folder=$NEW; fi
    python3 -I "$AXONMILL/axonmill/compilers/graph_profile.py" "$HOST" "$folder" "$ACTIVITY" \
      --prompt-tokens "$n" --decode-steps 16 --verify-projections > "$OUT/$w-$n.json"
  done
done
```

### 分组预填充注意力

使用同一容量 528 的 BF16 融合计划，分别以 126cc777 和当前 graph-cuda worker
打包到 BASELINE 与 CANDIDATE，验证清单和权重相同。使用前述 CUPTI 活动库。

```sh
nvcc -std=c++17 --default-stream per-thread -O3 -arch=sm_120 \
  -Isrc/platform/native/include -Isrc/plugins/devices/cuda/native/include \
  replays/benchmarks/graph_cuda/attention.cu -ldl -o /tmp/muxrt-attention-check
/tmp/muxrt-attention-check
for folder in "$BASELINE" "$CANDIDATE"; do
  for n in 129 512; do
    steps=3
    if [ "$n" = 512 ]; then steps=15; fi
    python3 -I "$AXONMILL/axonmill/compilers/graph_profile.py" "$HOST" "$folder" "$ACTIVITY" \
      --prompt-tokens "$n" --decode-steps "$steps" --verify-projections
  done
done
python3 -m replays.benchmarks.graph_layouts "$HOST" "$BASELINE" "$CANDIDATE" --panel
```

在 64 和 128 通道上，8 个查询一组的预填充路径使用固定头宽。其余宽度继续使用
通用内核。遇到末块中含有非有限值的片段时，按每个查询可见的值逐列计算，
避免未来位置的异常值影响较早输出。129 个输入的回放也检查额外的单行尾部。

### 前缀计划交接复验

prefix v1 的 graph_sha256 标识基础逻辑图，部署 mapping.json 的 graph_sha256
标识加入执行策略的图。两份图使用同一份 weights_sha256。旧基础映射可只保留 sources。
一旦声明投影能力或任一摘要，两个摘要都必须存在并匹配。未知计划字段会导致检查与发布失败。
page_rows 由运行时决定，不能作为外部策略传入。

以下命令使用 AxonMill 源码根目录和装有当前导入器的 MuxRT 命令。OUT 指向新的工作目录。

```sh
(cd "$AXONMILL" && python -m axonmill.compilers.export_decoder "$MODEL" "$OUT/export" --capacity 528 --external-data)
for kind in pt2 onnx; do
  python -I "$AXONMILL/axonmill/compilers/prefix.py" "$OUT/export/decoder.$kind" "$OUT/$kind" \
    --muxrt "$HOST" --greedy --pair-projections --pack-scratch --compact-diagnostics
  python -I "$AXONMILL/axonmill/compilers/check_weights.py" "$MODEL" "$OUT/$kind"
  python -c 'import json; print(json.dumps(dict(id="long", model="graph", task="forward", input=dict(token_ids=list(range(1024,1536)), max_new_tokens=16))))' | \
    "$HOST" run "$OUT/$kind/deploy.json"
done
for file in prefix-plan.json deploy.json package/{muxrt_model.json,weights.bin,worker}; do
  cmp "$OUT/pt2/$file" "$OUT/onnx/$file"
done
```

### 双图部署

A 和 B 是本地受信任的单流 BF16 增量贪心部署目录，可来自 Torch 或 ONNX。
不支持已绑定批处理或长度路由的图。以下路径均使用绝对路径，GROUP 应尚不存在。

```sh
axonmill-graph --muxrt "$HOST" --group "$A" "$B" "$GROUP" --tasks small large
echo '{"id":"a","model":"graph-group","task":"small","input":{"token_ids":[1024,1025],"max_new_tokens":2}}' |
  muxrt run "$GROUP/deploy.json"
```

导入时安装包里的 worker 重新检查每张图及工作区。宿主统一管理两个槽位，任一任务
可以同时使用两个槽位，因此每个槽位预留较大模型所需的空间。两个图独立维护历史，
串行执行，共用一个固定池和进程，整组装卸。进程异常可能影响两个模型。

带 `direct_stream` 的单流源包先验证执行配置，组包只将其保存在成员映射中。单会话
`decode_graph` 和 `reserved_session` 依赖独占的工作区。构建器要求执行器先确认原有
回放和预留标志，再从组包副本中移除它们。执行器重新核对双槽位执行计划和历史布局，
要求每会话工作区字节数相同。组包按两个动态槽位重新预留。映射中的
`source_decode_graph` 与 `source_reserved_session` 用于还原源计划身份。源包和优化计划
保持原样。组包不继承单流时延或预留节省的显存。

以下命令从 MuxRT 源码目录发起服务验证，要求两图支持从 1024 起的连续 64 个输入 ID
和 17 个生成 ID。PLAIN 和 REDUCED 对应下节相同顺序和相同源包的两份原生回放。
核验历史输出时使用 32 或 64 个输入 ID。

```sh
python -m replays.benchmarks.graph_group "$(command -v muxrt)" "$GROUP" "$A" "$B" > "$SERVICE"
(cd "$AXONMILL" && python -S -m axonmill.compilers.check_resident \
  "$PLAIN" "$REDUCED" "$GROUP" "$SERVICE" --require-slots)
```

### 双图故障回放

沿用双图服务对照的输入和同一份部署包。此命令会强制终止它自己启动的测试服务的
一个 worker。Linux 需支持 pidfd、读取本进程的子进程信息及通过随包探测器和 NVML 查询进程显存。
仅在隔离测试中运行。中断前核对进程组、父进程和可执行文件摘要。两个任务的图都须容纳
LENGTH 个输入和最多 128 个生成 ID。退避结束后重新提交短请求，验证新进程的结果。

```sh
python -m replays.benchmarks.graph_recovery "$(command -v muxrt)" "$GROUP" \
  --length "$LENGTH" > "$OUT/record.json"
(cd "$AXONMILL" && python -S -m axonmill.compilers.check_recovery \
  "$PLAIN" "$REDUCED" "$GROUP" "$OUT/record.json")
```

### 双图服务对照

使用上节的部署目录、两个不同权重的源包和同顺序的原生回放。
LENGTH 与原生回放相同，取 32 或 64。单卡 Linux 主机需能通过随包探测器和 NVML 读取进程显存。
每轮启动四次服务。独立布局只改源包的模型名并使用组内同一份 worker，
保留各自的单会话上限。共驻布局的两个槽共享一个进程。每对各任务一个请求。

```sh
for run in first live; do
  python -m replays.benchmarks.graph_service "$(command -v muxrt)" "$GROUP" "$A" "$B" \
    --length "$LENGTH" --pairs 32 > "$OUT/$run.json" || exit 1
done
(cd "$AXONMILL" && python -S -m axonmill.compilers.service_pair \
  "$PLAIN" "$REDUCED" "$OUT/live.json" --first "$OUT/first.json")
```

OUT 为已存在的绝对目录。计时包含本地套接字传输和服务调度。
验收记录（见 MuxRT）给出分阶段口径和限制。

### 两个独立解码器共驻实验

[SerialModels](https://github.com/WarpFoundry/MuxRT/blob/main/src/platform/native/include/muxrt/serial_models.hpp) 在串行命令循环中将任务名映射到独立模型。
本实验每个模型使用默认的单会话上限。租用期间保留子模型及其缓冲区的所有权，转发预算和追加输入，
会话结束、取消或异常销毁后释放该槽位。该接口不合并权重、KV 页或执行图，不提供跨模型合批。
默认 graph worker 仍按一个部署包运行。下列实验绕过正式服务，独立控制两个实例。

A 和 B 指向不同权重的单流 BF16 增量贪心图包。两个包都应由受信任的本地构建产生。
要求同一设备，输入长度不超过任一包的预填充块和词表范围。复验时使用 CUDA 13、
支持 BF16 的单卡与 nlohmann/json 开发头文件。OUT 使用绝对路径，CPU 为允许的逻辑核。

```sh
mkdir -p "$OUT"
nvcc -O3 -std=c++17 --default-stream per-thread -arch=sm_120 \
  -Isrc/platform/native/include -Isrc/plugins/devices/cuda/native/include \
  replays/benchmarks/graph_cuda/resident.cu -ldl -o "$OUT/resident"
for trial in plain reduced; do
  flag=
  if [ "$trial" = reduced ]; then flag=--share-context; fi
  taskset -c "$CPU" python -m replays.benchmarks.graph_resident \
    "$HOST" "$OUT/resident" "$A" "$B" --length 64 --decode 16 --pairs 32 $flag > "$OUT/$trial.json"
done
(cd "$AXONMILL" && python -S -m axonmill.compilers.resident_graphs \
  "$OUT/plain.json" "$OUT/reduced.json") > "$OUT/summary.json"
```

每个图先用安装版宿主独立生成参考 ID。实验程序使用相同原生加载器和命令循环，
通过两个独立进程或一个共用进程交替执行。对照组相加两份完整固定额度。只有 reduced
的共用进程按构建器的 448 MiB 预留规则扣除一次 192 MiB 上下文预算。每个模型的会话、
工作区与池外余量仍然分别计费。该策略仅为当前设备上的实验，其他设备需重新验证。
以输入长度 32 和另一入口的 A 包重跑一轮。见实测数据和限制（见 MuxRT）。

### SDK 进程切换对照

使用下节的同一对工作进程和固定的图包。保留原有 ABBA 面板，在第二轮将每个完整的
17 ID 请求立即重复一次。两次均从头生成，检查预热和测量输出。OLD 和 NEW 指向 ONNX
部署，PT_OLD 和 PT_NEW 指向 Torch 部署。同一图的两个目录只允许工作进程不同。
CPU 取当前任务可用的逻辑核。OUT 使用绝对路径。

```sh
mkdir -p "$OUT"
run_panel() {
  taskset -c "$CPU" python -m replays.benchmarks.graph_layouts "$HOST" "$1" "$2" \
    --compare-workers 96 128 512 --token-start 1024 --isolate-switches > "$OUT/$3.json"
}
run_panel "$OLD" "$NEW" base-forward
run_panel "$NEW" "$OLD" base-reverse
run_panel "$PT_OLD" "$PT_NEW" pt-forward
run_panel "$PT_NEW" "$PT_OLD" pt-reverse
taskset -c "$CPU" python -m replays.benchmarks.graph_switches "$HOST" "$NEW" \
  96 128 512 --token-start 1024 > "$OUT/control.json"
(cd "$AXONMILL" && python -S -m axonmill.compilers.compare_workers \
  "$OUT/base-forward.json" "$OUT/base-reverse.json" \
  --peer-graph "$OUT/pt-forward.json" "$OUT/pt-reverse.json" \
  --switch-control "$OUT/control.json") > "$OUT/both.json"
```

graph_switches 对同一部署启动两个常驻 SDK 进程。single 条件下两个槽位都调用左侧进程，
dual 条件下分别调用两个进程。按输入长度交替两种条件的执行顺序。两者都先算每个请求与
紧接着的重复请求的耗时差，再按是否切换槽位分组，计算两组中位数之差。
AxonMill 记录两种条件的差额，不修改原始样本或严格胜率判定。
见实测结果（见 MuxRT）。

### 长提示的加载深度复验

八输出权重的 paired_prompt 在至少 96 行时使用两个 warp。每个线程块处理 8 行、32 列。
当 K 同时是 192 和 256 的倍数，且网格块数不超过 SM 数的 8 倍时，默认每次加载 12 个
MMA 分块，其余可用 16 的形状保留 16。校准时可比较另一种深度和原有 narrow_block。
K 是 256 的倍数、至少 1024 且无法按 192 分组时，新增的 8 分块深度只参与实测选择。
权重布局和 K 累加顺序不变。按下节复验，将长度改为 96、128、512。
对 CUDA projection.cu 测试程序另传 `--measure-depth`，以 192 MiB 轮转权重比较两种深度，
按 ABBA 顺序各测两次。见[原始计时](https://github.com/WarpFoundry/MuxRT/blob/main/replays/evidence/graph-checkpoint/paired-depth/depth.txt)。

在 AxonMill 的 graph_profile.py 中以 `--prompt-tokens 128 --decode-steps 4 --verify-projections`
加 `--calibrate-projections "$CACHE" --filter-regressions` 复测筛选。CACHE 指向新目录。
检查 compare_workers 的 order_effects 识别请求位置偏差，仍按 repeated_improvement 判定。

### 长提示的双 warp 投影复验

八输出布局下，原先选择 narrow_prompt 且实际行数至少 96 时改用 paired_prompt。
每个线程块的两个 warp 读取相同的八行输入，各自写相邻的 16 列，K 方向顺序不变。
短尾、单行和 narrow_block 保持原有执行方式。无需重打包权重。
用下文短归约投影的编译命令检查 95、96、97 行边界。对 ONNX 和 Torch 分别执行两次，
第二次交换 OLD 与 NEW，CPU 为本机允许使用的一个逻辑 CPU。

```sh
taskset -c "$CPU" python -m replays.benchmarks.graph_layouts "$HOST" "$OLD" "$NEW" \
  --compare-workers 16 96 128 512 --token-start 1024
```

在 AxonMill 以 compare_workers 的 --peer-graph 检查两组正逆序记录。
另用 graph_profile.py --prompt-tokens 512 --decode-steps 4 --verify-projections
分别采集新旧 ONNX 包，再用 compare_workers --activity 对齐。
额外的全词表诊断使用 graph_workspace.trace(host, folder, 97, prompt=list(range(1024,1121)))。

### 解码步间复验

Linux SDK 在加载执行器前进入 `with_cpu_placement`，在作用域内关闭子进程。
`MUXRT_CPU_PLACEMENT` 默认为 `inherit`，可显式选 `compact`（一个逻辑 CPU）
或 `pair`（同插槽两个物理核各一个逻辑 CPU）。退出恢复调用线程原掩码。

在 MuxRT 根目录运行下列命令。HOST 指向发行包内的 muxrt。
对两个来源分别提供各自的部署包和审计目录，随后在 AxonMill 根目录离线筛选。

```sh
python -m replays.benchmarks.graph_baseline "$HOST" "$PKG" "$MODEL" "$AUDIT" --screen-placement > "$SCREEN"
(cd "$AXONMILL" && python -m axonmill.compilers.select_placement "$SCREEN")
```

SCREEN 用绝对路径。基线和质量回放都用同一 `--cpu-placement` 和启动掩码。
独立诊断时用 `python -m replays.benchmarks.graph_turns "$CUPTI_LIB" "$PROBE"`
编译临时副本，仅在诊断包副本替换 worker，配合 AxonMill 的
`graph_profile.py --worker-turns` 查看分段。正式回放恢复原包。

### 多会话双输出计划

同源投影与残差归一化可参与固定会话数的批量选型。每个请求独立保存两个输出，
第二个输出的偏移按该请求的实际行数计算。符合批处理条件的投影按输出分别合批，
残差归一化按请求独立寻址并合批执行。超过批处理行数上限时使用原来的独立执行路径。
参见[两种拓扑的同宽对照](https://github.com/WarpFoundry/MuxRT/tree/main/replays/evidence/graph-checkpoint/batched-plans)。

### 同源投影合并复验

用同一份单流 BF16 基础包分别生成两份新计划。在 AxonMill 根目录运行前两条命令，
用配套的 MuxRT 导入。最后两条在 MuxRT 根目录执行，`HOST` 指向带回放 SDK 的宿主程序。
所有路径使用绝对路径，分别对 ONNX 和 Torch 导出图重复。

```sh
python -S -m axonmill.compilers.prefix "$BASE" "$OUT/a.json" --greedy
python -S -m axonmill.compilers.prefix "$BASE" "$OUT/b.json" --greedy --parallel-linear
axonmill-graph --muxrt "$HOST" "$BASE" "$OUT/a" --plan "$OUT/a.json"
axonmill-graph --muxrt "$HOST" "$BASE" "$OUT/b" --plan "$OUT/b.json"
taskset -c 3 python -m replays.benchmarks.graph_layouts "$HOST" "$OUT/a" "$OUT/b" --compare-plans 16 64 128 --token-start 1024 > "$OUT/ab.json"
taskset -c 3 python -m replays.benchmarks.graph_layouts "$HOST" "$OUT/b" "$OUT/a" --compare-plans 16 64 128 --token-start 1024 > "$OUT/ba.json"
```

在 AxonMill 中用 `python -S -m axonmill.compilers.compare_workers "$OUT/ab.json" "$OUT/ba.json"` 汇总。
另用 `graph_profile.py` 加 `--prompt-tokens 128 --decode-steps 16 --verify-projections` 核对启动顺序。
两路结果在一个缓冲区内分区存放，保留各自的行宽。两路都使用八输出布局且归约深度一致时，
单行可合并启动，多行还需两路都适合八行分块。少于 96 行时每块一个 warp，达到 96 行时每块两个 warp。
若有一路需要更大分块，或归约深度不兼容，仍各自执行。

单独复验多行执行器时，复制合并计划包，分别装入 `d6bba971` 和新版 worker，保持清单与权重逐字节相同。
将上述回放命令的目录换成这两个包，使用 `--compare-workers` 替换 `--compare-plans`。
在两侧用同一版 AxonMill 分别采集 16、64、128 token 的投影记录。每个长度向
`compare_workers` 追加 `--activity OLD.json NEW.json`，核对两路列宽、节点编号、启动次数及耗时。
参见双入口数据（见 MuxRT）。

### 双向留出验证

沿用上节的 `a`、`b` 两个包和宿主。设 `AX` 为独立 AxonMill 仓库的绝对路径，
在 MuxRT 根目录运行以下命令。每个入口使用独立的输出目录。初筛与留出集的长度及输入 ID 区间都不能重叠。

```bash
replay_plan_panel() {
    local panel=$1 start=$2 order left right
    shift 2
    for order in ab ba; do
        left=${order:0:1}
        right=${order:1:1}
        taskset -c 3 python -m replays.benchmarks.graph_layouts "$HOST" "$OUT/$left" "$OUT/$right" \
            --compare-plans "$@" --token-start "$start" > "$OUT/$panel-$order.json" || return 1
    done
}
replay_plan_panel screen 1024 16 64 128 &&
replay_plan_panel holdout 4096 17 95 96 129 &&
(cd "$AX" && python -S -m axonmill.compilers.compare_workers "$OUT/screen-ab.json" "$OUT/screen-ba.json" \
    --plan-holdout "$OUT/holdout-ab.json" "$OUT/holdout-ba.json" --max-session-mib 25) > "$OUT/policy.json" &&
python -m builders.graph.batch "$OUT/policy.json" "$HOST" "$OUT/a" "$OUT/b" --max-session-mib 25
```

全词表诊断在每组输入上取最多 16 个 token，报告在 `diagnostic.prompt_ids` 记录实际输入。
历史固定输入回放需要重采。AxonMill 复核两组报告、两个执行顺序、两阶段的逐对胜数与分组计时。
若性能未过关且对照包符合预算，则选择对照包。MuxRT 复核设备、宿主、计划、权重、执行器和本机预算后，
输出所选包的 `deploy.json` 路径。参见实测记录（见 MuxRT）。

### 跨布局联合投影复验

在上面的双向验证流程中换用 Qwen3-0.6B 容量 528 的基础包。两次生成计划都加
`--prefill-rows 64 --fuse-rms-rotary`，仅候选加 `--parallel-linear`。初筛参数保持不变，
留出命令改为 `replay_plan_panel holdout 4096 17 63 65 129`，两处预算都改为 78 MiB。
另采集 64 token、解码 16 步的两份 CUPTI 记录，使用 `--verify-projections` 核对实际派发。
[原始数据](https://github.com/WarpFoundry/MuxRT/tree/main/replays/evidence/graph-checkpoint/mixed-projection)中 `qwen-ab/ba` 为初筛，`hold-ab/ba` 为留出。

标准打包和八输出打包混用时，输入宽度至少 768 且为 256 的倍数，两路输出宽度均为 32 的倍数。
按每 16 输出列一组计，较小分支至多每 SM 两组，较大分支超过两组且至多四组。
行数小于 96 且两路都适合八行分块时，各块只读取一种布局。单行采用 `mixed_projection<true>`，
多行采用 `mixed_projection<false>`。不合适的网格继续分别启动。无需转换权重或改变离线计划格式。

### 单行投影完整归约复验

沿用下节的编译与双向 SDK 回放方法，使用 `53bbe99b` 为旧版。
运行 `"$OUT/projection" --measure-decode` 对比单行 4 片段与完整归约。
固定同一权重布局，按旧、新、新、旧的顺序独立计时。每次捕获 1024 次内核启动，
从 192 MiB 缓冲区中轮换读取完整矩阵，预热一次后计量两次图回放，报告单次内核平均微秒数。
最小测试形状也会轮换 128 MiB 权重。此处 CUDA Graph 仅用于隔离单内核测量时的提交开销。

用下节的独立 CUPTI 采集检查每个投影的真实内核与耗时。
双入口验收（见 MuxRT）记录保留旧路径的形状和原因。

### 短归约投影复验

按下节准备同一份单流部署，分别使用 40be3be4 和本版执行器，保留 mapping.json。
用 graph_layouts --compare-workers 16 128 512 --token-start 1024 双向测量两份导入图。
以下命令在 MuxRT 根目录运行，OUT 指向已有绝对目录，HOST 为原生宿主，
ACTIVITY 为 CUPTI 采集库。保留同一 ONNX 部署上的独立分析，不与 SDK 计时混跑。

```sh
nvcc -std=c++17 --default-stream per-thread -O3 -arch=sm_120 \
  -Isrc/plugins/devices/cuda/native/include replays/benchmarks/graph_cuda/projection.cu -o "$OUT/projection"
"$OUT/projection"
"$OUT/projection" --measure-panels
for n in 16 128 512; do
  for w in old new; do
    python3 -I "$AXONMILL/axonmill/compilers/graph_profile.py" "$HOST" "$OUT/onnx-$w" "$ACTIVITY" \
      --prompt-tokens "$n" --decode-steps 16 --verify-projections > "$OUT/$w-$n.json"
  done
  (cd "$AXONMILL" && python3 -S -m axonmill.compilers.compare_workers \
    "$OUT/onnx-forward.json" "$OUT/onnx-reverse.json" --activity "$OUT/old-$n.json" "$OUT/new-$n.json")
done
```

独立微基准按 16、8、8、16 输出顺序计时，轮换读取 192 MiB 等值权重。
每轮先预热 512 次，再以 CUDA 事件测 2048 次的平均微秒数。该测试不参与运行时选择。

### 单流 BF16 投影的八输出布局

装载时从 GPU 多处理器数量与权重形状选择布局。输入宽度至少 512 且为 192 或 256 的倍数，
输出宽度为 32 的倍数。用输出宽度除以 16 得到原网格块数。
输入宽度小于 768 时上限为多处理器数的三倍，其他宽度上限为两倍。
限于单流增量图的可打包投影。与词嵌入共享、已配对的门控权重以及合批请求
保留原路径。模型文件仍是标准 BF16，布局转换不额外保留一份权重。

解码将 MMA 的权重和激活互换位置，每个 warp 产生 8 个输出。
单行通常每组读取 4 个 K 方向片段，每片 16 个输入通道。
输入宽度为 576 且输出宽度除以 8 不超过 SM 数量四倍时，默认展开完整的 36 个片段。
其他 576 宽度的网格保留 4 片段默认值。512 宽度仅在校准后可用完整的 32 片段。
两种宽度均有三个校准候选。第二项按宽度能否被 256 整除取 16 或 12，
第一项和第三项分别为默认和另一种单行实现。其余宽度仍只有默认和第二项。
短提示从两个相邻的 8 输出面板重建 16 输出片段。长提示复用原分块算法。

校准开启时，实际行数为 2 到 31 的提示或尾块可额外比较加载深度。
网格按每块 8 行、16 列计算，块数不超过 SM 数的四倍才参与。
输入宽度能被 384 整除时尝试 24，否则能被 512 整除时尝试 32。每组均覆盖完整的 K 片段。
仅按实际形状恢复缓存。未提供缓存、未命中、仅校准门控或合批时保留原行为。
使用 AxonMill f016164 或更新版本独立检查 GPU 时间线与实际绑定。以下命令需要全新的缓存目录。
只有筛选通过才会发布目录。回放读取验收记录中的实际提示长度。

```sh
python3 -I "$AXONMILL/axonmill/compilers/graph_profile.py" "$HOST" "$CANDIDATE" "$ACTIVITY" \
  --prompt-tokens 144 --decode-steps 3 --verify-projections \
  --calibrate-projections "$OUT/qualified" --filter-regressions > "$OUT/profile.json"
if test -d "$OUT/qualified"; then
  python3 -m replays.benchmarks.graph_tuning "$HOST" "$CANDIDATE" "$OUT/qualified" \
    --qualification "$OUT/profile.json"
fi
```

布局选择与校准缓存键绑定。硬件相关的实际选择以运行时绑定和 CUPTI 记录为准。

```sh
nvcc -std=c++17 --default-stream per-thread -O3 -arch=sm_120 \
  -Isrc/plugins/devices/cuda/native/include replays/benchmarks/graph_cuda/projection.cu \
  -o /tmp/muxrt-projection-check
/tmp/muxrt-projection-check
for folder in "$BASELINE" "$CANDIDATE"; do
  for n in 128 512; do
    steps=3
    if [ "$n" = 512 ]; then steps=15; fi
    python3 -I "$AXONMILL/axonmill/compilers/graph_profile.py" "$HOST" "$folder" "$ACTIVITY" \
      --prompt-tokens "$n" --decode-steps "$steps" --verify-projections
  done
done
python3 -m replays.benchmarks.graph_layouts "$HOST" "$BASELINE" "$CANDIDATE" --panel
```

新版对照记录（见 MuxRT）使用 a234c4d8 作为对照。
仅替换两份部署里的 worker，保持清单、权重、宿主、SDK 和设备一致。
每个方向重新启动进程，预热四对，再交替计时 24 对。在 MuxRT 根目录运行前两条，
随后切换到 AxonMill 根目录复算。使用绝对路径指定结果目录。

```sh
python3 -m replays.benchmarks.graph_layouts "$HOST" "$BASELINE" "$CANDIDATE" \
  --compare-workers 16 128 512 --token-start 1024 > "$OUT/forward.json"
python3 -m replays.benchmarks.graph_layouts "$HOST" "$CANDIDATE" "$BASELINE" \
  --compare-workers 16 128 512 --token-start 1024 > "$OUT/reverse.json"
cd "$AXONMILL"
python3 -m axonmill.compilers.compare_workers "$OUT/forward.json" "$OUT/reverse.json"
```

历史回放与分组预填充测试共用容量 528 的融合计划，BASELINE 为 4dab2332。
复用有标签测试时，以候选 worker 重新打包容量 640 的两个计划。

## 窗口计划选择

同一图的 `score_windows` 只改变临时张量布局。对照时允许此字段不同，
仍按物理计划分别绑定摘要。历史窗口、环形页数和状态规格必须相同。
`--token-period P` 让第 i 个提示词元取 `token_start + i % P`，可用小词表测试
长上下文。输入长度仍受模型容量约束。未设置时使用原来的连续词元对照。
混合请求使用从 20 加请求序号起、按词表大小循环的输入，诊断和计时保持一致。

在 MuxRT 仓库根目录使用绝对路径设置 HOST、WORKER、AXONMILL 和已存在的空目录 OUT。
HOST 需支持 muxrt stream。首先生成双入口部署及 SDK 对照。

```sh
python3 -m replays.benchmarks.graph_score_window "$HOST" "$WORKER" \
  "$AXONMILL/axonmill/compilers/prefix.py" --keep-packages "$OUT/cases" > "$OUT/window.json"
base="$OUT/cases/torch-ring"
candidate="$OUT/cases/torch-compact"
for n in 0 32
do
  python3 -m replays.benchmarks.graph_layouts "$HOST" "$base" "$candidate" \
    --compare-plans 32 511 1009 --token-start "$n" --token-period 32 > "$OUT/panel$n.json"
done
PYTHONPATH="$AXONMILL" python3 -S -m axonmill.compilers.select_decoder \
  "$OUT/panel0.json" "$OUT/panel32.json" --route-lengths --shared-worker \
  --max-session-mib 1 --fallback-control > "$OUT/screened.json"
```

正式 `--route` 入口要求 AxonMill 输出 `decoder-screen-v1` 筛选记录。旧推荐须用原始面板重新筛选。构建器核对设备、宿主、计划、批宽、两个阶段的节点数和精确长度。每个阶段的总体与两种执行顺序均需中位加速比大于 1，且配对胜数超过一半。缺记录、改动长度、拒绝原因与指标不符均停止打包。筛选只在构建时运行，服务无需读取测量数据。内部流窗口正确性测试使用固定路由，不能用于性能推荐。

如果 screened.json 中 selected 为 control，直接将其用于 `builders.graph.batch` 选择原包。
只有输出长度策略时才执行路由复验。下例对应仅 1009 通过的情况。
其他筛选结果需调整组合，每组覆盖所有入选长度和至少一个未入选长度。

```sh
python3 -S -m builders.graph.routes "$OUT/screened.json" "$HOST" "$base" "$candidate" \
  "$OUT/shared" --max-session-mib 1
for n in 1 2
do
  python3 -m replays.benchmarks.graph_route_trials "$HOST" "$base" "$candidate" \
    "$OUT/shared" "$OUT/screened.json" --mix 1009 32 --mix 511 1009 1009 \
    --mix 1009 1009 32 511 > "$OUT/trial$n.json"
done
PYTHONPATH="$AXONMILL" python3 -S -m axonmill.compilers.select_decoder \
  "$OUT/panel0.json" "$OUT/panel32.json" --route-lengths --shared-worker --max-session-mib 1 \
  --qualify "$OUT/trial1.json" --qualify "$OUT/trial2.json" > "$OUT/final.json"
python3 -S -m builders.graph.batch "$OUT/final.json" "$HOST" "$base" "$OUT/shared" --max-session-mib 1
```

本机复验（见 MuxRT）保留原计划。
部署选择只接收与测量时硬件、宿主、worker、权重及计划匹配的制品。

## 去噪图临时内存计划

沿用[安装版导入](#安装版去噪图导入)的环境和基础部署。用同一次导入产生的描述、worker 和测量记录生成计划。算子改写改变物理节点时需要重新采集。以下分别测量基础图和已改写的图。

```sh
for pair in "onnx pt2" "joint-onnx joint-pt2"
do
    set -- $pair
    python3 "$check" "$HOST" "$1" "$2" --observations "$1-trace.json"
    PYTHONPATH="$AXONMILL" python3 -m axonmill.compilers.denoiser_plan "$1" "$1-slots.json" \
        --scratch --observations "$1-trace.json"
    for fmt in pt2 onnx
    do
        "$HOST" import "$CHECKPOINT" "$1-packed-$fmt" --graph "$EXPORTS/denoiser.$fmt" --plan "$1-slots.json"
    done
    python3 "$check" "$HOST" "$1" "$2" "$1-packed-pt2" "$1-packed-onnx"
done
```

`denoiser-scratch-v1` 保留原始图与权重摘要、已测量的 choices 和 scratch_slots。数组按物理图的临时输出顺序排列，编号从零开始，首次出现的新编号必须连续。每个槽容量由执行器根据分配给它的最大张量按 256 字节向上取整。输入到最后一次读取完成才释放。检查失败即拒绝导入。省略计划时仍可独立构建。可用 `replays/benchmarks/native_stock/denoise_plan.py` 对比基础包和优化包，验证 SDK、服务和错误计划处理。

## 单会话解码器计划筛选

准备下节的 HOST、WORKER、AXONMILL、OUT 和 SOURCE。示例以容量 32 的 SmolLM2 BF16 导出图构建，SOURCE 可以是 Torch 或标准 ONNX。对比时使用同一宿主、SDK、工作进程、权重、逻辑图和状态约定。仅允许调整前缀计划中的实现选择、提示块、诊断块、末行投影和临时槽，以及相应的物理节点和会话预留。采集使用本机单卡。回放现成制品时可禁用 Python 的 site 模块。

```bash
python3 -m builders.graph "$SOURCE" "$OUT/base" --worker "$WORKER"
for mode in plain fused paired; do
  flags=()
  if [ "$mode" = plain ]; then flags=(--no-fusion); fi
  if [ "$mode" = paired ]; then flags=(--pair-projections); fi
  python3 -I "$AXONMILL/axonmill/compilers/prefix.py" "$OUT/base" "$OUT/$mode-plan.json" \
    --greedy --prefill-rows 32 "${flags[@]}"
  python3 -m builders.graph "$OUT/base" "$OUT/$mode" --worker "$WORKER" --plan "$OUT/$mode-plan.json"
done
PYTHONPATH="$AXONMILL" python3 -m axonmill.compilers.prefix_memory \
  "$OUT/paired" "$OUT/paired-plan.json" "$OUT/compact-plan.json" --compact-diagnostics
python3 -m builders.graph "$OUT/base" "$OUT/compact" --worker "$WORKER" --plan "$OUT/compact-plan.json"
for mode in fused paired compact; do
  python3 -S -m replays.benchmarks.graph_layouts "$HOST" "$OUT/plain" "$OUT/$mode" \
    --compare-plans 4 16 > "$OUT/$mode.json"
  python3 -S -m replays.benchmarks.graph_layouts "$HOST" "$OUT/plain" "$OUT/$mode" \
    --compare-plans 8 12 > "$OUT/$mode-hold.json"
done
python3 -S -m replays.benchmarks.graph_layouts "$HOST" "$OUT/plain" "$OUT/compact" \
  --compare-plans 5 10 > "$OUT/extra.json"
PYTHONPATH="$AXONMILL" python3 -S -m axonmill.compilers.select_decoder \
  "$OUT/compact.json" "$OUT/compact-hold.json" "$OUT/extra.json" --max-session-mib 4 > "$OUT/policy.json"
python3 -S -m builders.graph.batch "$OUT/policy.json" "$HOST" "$OUT"/{plain,fused,paired,compact} --max-session-mib 4
```

每份报告含至少两个长度。先在短输入上比较逐位置全词表分数，再交替测量首个 ID 和随后 16 个 ID 的 SDK 往返耗时，另用生产形状逐步核对前八个分数及生成 ID。AxonMill 按长度重算两个阶段的中位数比和配对胜数。每个阶段在每个长度都必须更快且赢得超过一半的配对。不同报告间长度须互斥。复测相同长度时单独筛选，不混作额外长度。graph-plan-v1 只用于单会话部署，按物理图摘要选包，沿用本地硬件、宿主、工作进程、权重和预算复核。完整诊断取本组计时输入的前缀，结果仅适用于已测样本。

### 按初始输入长度选择解码器计划

沿用上节 plain 和 compact，宿主同目录需有 muxrt-cuda-probe。两轮输入的词元 ID 分别从 0、257 开始。与单计划筛选不同，这里每轮测试相同长度，词元范围不重叠。每轮各长度的首词和后续解码都达标才会列入候选集合，其余长度走基础计划。没有合格长度时继续使用原部署。

```bash
for start in 0 257; do
  python3 -S -m replays.benchmarks.graph_layouts "$HOST" "$OUT/plain" "$OUT/compact" \
    --compare-plans 4 5 8 10 12 16 --token-start "$start" > "$OUT/panel$start.json"
done
PYTHONPATH="$AXONMILL" python3 -S -m axonmill.compilers.select_decoder \
  "$OUT/panel0.json" "$OUT/panel257.json" --route-lengths --max-session-mib 5 > "$OUT/routes.json"
python3 -S -m builders.graph.routes "$OUT/routes.json" "$HOST" "$OUT/plain" "$OUT/compact" \
  "$OUT/routed" --max-session-mib 5
python3 -S -m replays.benchmarks.graph_routes "$HOST" "$OUT/plain/deploy.json" \
  "$OUT/routed/deploy.json" "$OUT/routes.json" {1..16}
```

只使用可信报告。打包器核验本机硬件、宿主、逻辑图、两份物理图、工作进程、权重和会话额度。生成的目录只有一个 worker 文件和一份权重，部署清单用两个命名目标和互补的 input_max_items 条件（见 MuxRT） 准入。每个目标可独立装载一个工作进程。5 MiB 只包含两个会话的预留，还需为两个实例考虑常驻和工作显存。路由只依据初始数组长度，不随生成步数切换计划。仅在确认内存和请求分布合适时启用。

#### 单进程共享解码器权重

用同一版本的工作进程重建 plain、compact 并完成上面两轮测量和双实例打包。AxonMill 输出长度集合和预算。MuxRT 打包时检查两份执行计划、状态及投影权重布局，旧工作进程缺少共享路由回执时拒绝打包。graph-cuda 只上传、重排一次权重，在打开会话时选择图，续写沿用该图。本例使用单会话增量贪心生成，会话预算取两图的较大值。

```bash
PYTHONPATH="$AXONMILL" python3 -S -m axonmill.compilers.select_decoder \
  "$OUT/panel0.json" "$OUT/panel257.json" --route-lengths --shared-worker \
  --max-session-mib 4 > "$OUT/shared.json"
python3 -S -m builders.graph.routes "$OUT/shared.json" "$HOST" "$OUT/plain" "$OUT/compact" \
  "$OUT/shared" --max-session-mib 4
python3 -S -m replays.benchmarks.graph_routes "$HOST" "$OUT/plain/deploy.json" \
  "$OUT/shared/deploy.json" "$OUT/shared.json" {1..16} --compare-separate "$OUT/routed/deploy.json"
```

可省略 `--compare-separate` 只验证结果及每一步选图。开启对比需要 Linux 单卡和 NVML，按基础、双实例、共享及相反顺序分别启动进程，每次预热两批、测量六批。计时从写入一批请求到读完响应，计时结束后查询进程组常驻显存。双实例允许两路并发，共享实例只有一路。以实际流量回放决定是否采用。

#### 混合请求下选择部署

在上节打包后执行。基础图和共享图各使用一个常驻单会话工作进程。两者依次运行，先预热两对，再交替测量十对。每个请求生成 17 个词元。至少提供两组不同的长度分布，每组都覆盖所有候选长度和至少一个回退长度。以下第二组针对候选长度 5、8、16，实际使用时按本机筛选结果和业务分布调整。

```bash
python3 -S -m replays.benchmarks.graph_route_trials "$HOST" "$OUT/plain" "$OUT/compact" \
  "$OUT/shared" "$OUT/shared.json" --mix {1..16} \
  --mix 5 8 16 4 5 8 16 6 5 8 16 10 5 8 16 12 > "$OUT/trials.json"
PYTHONPATH="$AXONMILL" python3 -S -m axonmill.compilers.select_decoder \
  "$OUT/panel0.json" "$OUT/panel257.json" --route-lengths --shared-worker \
  --max-session-mib 4 --qualify "$OUT/trials.json" > "$OUT/decision.json"
python3 -S -m builders.graph.batch "$OUT/decision.json" "$HOST" \
  "$OUT/plain" "$OUT/shared" --max-session-mib 4
```

最后一条命令核对本地制品并输出选中的部署路径。每组都满足耗时中位数下降且胜场过半才选择共享图。任一组打平或退化就选基础图。选图、输出或制品不一致时终止验证。

#### 共享权重与多会话合批

构造 plain 和 compact 时都向 `python3 -m builders.graph` 传入 `--batch-size 4`。批宽可选 2 至 8，两包必须一致。重新测量两个阶段报告，沿用单进程打包和筛选命令，将三处预算及最后选包预算都改为 16 MiB。每会话按两图的较大值预留，因为全部请求都可能命中同一图。多会话只使用共享模式，跳过双实例打包和 `--compare-separate`。下面的回放示例适用于筛选出长度 4、8、10 的情况。

```bash
python3 -S -m replays.benchmarks.graph_route_trials "$HOST" "$OUT/plain" "$OUT/compact" \
  "$OUT/shared" "$OUT/shared.json" --mix {1..16} \
  --mix 4 8 10 4 1 2 3 5 8 10 4 8 6 7 9 11 \
  --mix 4 1 8 2 10 3 4 5 8 6 10 7 4 9 8 11 > "$OUT/trials.json"
PYTHONPATH="$AXONMILL" python3 -S -m axonmill.compilers.select_decoder \
  "$OUT/panel0.json" "$OUT/panel257.json" --route-lengths --shared-worker \
  --max-session-mib 16 --qualify "$OUT/trials.json" > "$OUT/decision.json"
python3 -S -m builders.graph.batch "$OUT/decision.json" "$HOST" \
  "$OUT/plain" "$OUT/shared" --max-session-mib 16
```

graph-cuda 将两个程序交给同一次合批操作。执行器检查每个游标归属，按程序内的阶段对象分组，分别执行绑定。不同图不会共用节点、KV 页和临时槽。全批共用调度时间预算，结果按原始请求顺序返回。回放额外逐条执行基础请求，对照每个请求的输出。projection_peaks 表示一次投影合并的最大请求数，零表示未观察到合批。两张图都至少在一组中实际合批且所有负载通过性能筛选才推荐共享方案。

#### 按开批请求统一选图

在上一节的多会话筛选和最终复验中同时加上 `--unanimous`。AxonMill 输出 `decoder-unanimous-v1`。MuxRT 在一次开批的全部输入长度都通过筛选时使用候选图，其他情况整批走基础图。独立打开的请求仍按自身长度选图。工作进程只在创建会话时做一次决定，不会改写已有会话的状态或要求宿主重新排序。该策略不等待未来请求。

以下命令沿用宽度 4 和两轮阶段报告。示例筛选长度为 5 和 10，复现时应按自身报告调整输入。去掉两处 `--unanimous` 并改用新的输出路径，即可对照逐条路由。

```bash
select_route() {
  PYTHONPATH="$AXONMILL" python3 -S -m axonmill.compilers.select_decoder \
    "$OUT/panel0.json" "$OUT/panel257.json" --route-lengths --shared-worker \
    --max-session-mib 16 "$@"
}
select_route --unanimous > "$OUT/together.json"
python3 -S -m builders.graph.routes "$OUT/together.json" "$HOST" "$OUT/plain" "$OUT/compact" \
  "$OUT/together" --max-session-mib 16
python3 -S -m replays.benchmarks.graph_route_trials "$HOST" "$OUT/plain" "$OUT/compact" \
  "$OUT/together" "$OUT/together.json" --mix {1..16} \
  --mix 5 10 5 10 1 2 3 4 5 10 5 10 6 7 8 9 \
  --mix 5 1 10 2 5 3 10 4 5 6 10 7 5 8 10 9 > "$OUT/together-trials.json"
select_route --unanimous --qualify "$OUT/together-trials.json" > "$OUT/together-decision.json"
python3 -S -m builders.graph.batch "$OUT/together-decision.json" "$HOST" \
  "$OUT/plain" "$OUT/together" --max-session-mib 16
```

诊断回放按首步的调度轮次和派发时间还原开批成员，核对批宽、整批选图和每个请求的后续步骤。报告只记录批内的请求下标。AxonMill 校验每个下标恰好出现一次，并按这些批次重算预期选图。独立计时回放关闭跟踪，另与串行输出摘要核对。

## 动态解码临时槽

在 MuxRT 根目录执行。SOURCE 指向 BF16 解码器的 .pt2 或标准 .onnx 文件，AXONMILL 指向优化器源码目录，HOST 指向提供 muxrt stream 的宿主，WORKER 指向同版本 graph-cuda worker。每种来源使用新的输出目录。以下示例适用于验收中的 32 行与 528 行容量。

```sh
python3 -m builders.graph "$SOURCE" "$OUT/base" --worker "$WORKER"
python3 -I "$AXONMILL/axonmill/compilers/prefix.py" "$OUT/base" "$OUT/default.json" \
  --greedy --prefill-rows 64 --pair-projections --fuse-rms-rotary
python3 -m builders.graph "$OUT/base" "$OUT/default" --worker "$WORKER" --plan "$OUT/default.json"
for mode in packed compact
do
    set --
    if [ "$mode" = compact ]; then set -- --compact-diagnostics; fi
    PYTHONPATH="$AXONMILL" python3 -m axonmill.compilers.prefix_memory \
      "$OUT/default" "$OUT/default.json" "$OUT/$mode.json" "$@"
    python3 -m builders.graph "$OUT/base" "$OUT/$mode" --worker "$WORKER" --plan "$OUT/$mode.json"
done
python3 -m builders.graph.check_slots "$HOST" "$OUT/default" "$OUT/packed" "$OUT/compact"
```

在 mapping.json 中，scratch_bounds 按物理输出 ID 记录字节上界，scratch_slots 是各槽容量。外部 prefix 计划的 scratch_slots 是按物理临时输出顺序排列的槽号，排除写入 KV 页和采样历史的节点。检查和加载都从实际图重新计算容量并验证最后一次读取。导入器要求 worker 回传已接受的槽号，以防旧版本静默忽略。未提供该字段时继续使用引擎自身的分配策略。

compact 可以增加全量诊断的调度次数。生产请求仍按 prefill_rows 分块。验收脚本比较同一模型和二进制，五组输入覆盖分页边界及接近最大容量的提示，另用 17 个提示 ID 和 3 个新 ID 检查全部 19 行 logits。每个 cases 数组依次记录提示长度、新 ID 数量和请求的预填充块上限。

## 门控投影的预填充分块

连续单流的配对门控在输入宽度可被 64 整除、提示至少 32 行时，按每 8 行、16 列一个线程束估计网格。每个 SM 平均不超过 22 个这样的块时每组处理 8 行，不超过 44 个时处理 16 行，更大时处理 32 行。这两个阈值来自 RTX 5060 Ti 上的候选测量。其他 GPU 尚未验证。不同矩阵共享同一分派逻辑。

开启校准时，完整提示块在输出宽度为 32 的倍数时可比较三种分块。单行解码仍比较原有两个候选。未满块按实际行数走默认选择。AxonMill 64df367 检查候选的分组与 K 方向展开数是否匹配。缓存发布仍需通过独立的 CUPTI 复验。

使用相同模型包和权重，仅替换 worker。Qwen3 使用容量 528、预填充上限 64 的配对门控与 RMS 旋转融合计划。SmolLM2 使用容量 528、预填充上限 448 的配对计划。以下命令对比已预热的 SDK 进程，另行采集实际绑定和 GPU 耗时。

```sh
python3 -m replays.benchmarks.graph_layouts "$HOST" "$OLD" "$NEW" --lengths 32 64 48 16
# SmolLM2 使用 --lengths 32 64 128 16
for folder in "$OLD" "$NEW"; do
    python3 -I "$PROFILER" "$HOST" "$folder" "$ACTIVITY" --prompt-tokens 64 --decode-steps 3 --verify-projections
done
python3 -I "$PROFILER" "$HOST" "$NEW" "$ACTIVITY" --prompt-tokens 64 --decode-steps 3 \
    --gates-only --calibrate-projections "$FRESH_CACHE"
python3 -m builders.graph.check_tuning "$HOST" "$WORKER" "$AXONMILL/axonmill/compilers/prefix.py"
```

## 单查询注意力的并行归一化

长度至少 192 且共享内存允许暂存 V 时，512 个线程分担指数与归一化，最大值与求和沿用原线程束内顺序。完整 16 行块使用共享内存转置载入，尾块使用可见性检查。暂存 64 列的块最多处理 1024 行，实际还受 GPU 共享内存限制。页目录在绑定时检查每页 16 行，内核直接使用这个常量寻址。分组预填充及未暂存 V 的单行内核继续使用原归一化方式。

按[分组预填充注意力](#分组预填充注意力)编译独立 CUDA 检查。对照 worker 使用 007c1ac8，候选与对照使用相同 BF16 清单和权重。容量 528，Qwen3-0.6B 使用 64 行提示块，SmolLM2-135M-Instruct 使用 448 行。均开启配对门控。PROFILER 使用 AxonMill 6211a97 的 graph_profile.py。

```sh
for folder in "$OLD" "$NEW"; do
    python3 -I "$PROFILER" "$HOST" "$folder" "$ACTIVITY" \
        --prompt-tokens 512 --decode-steps 15 --verify-projections
done
python3 -m replays.benchmarks.graph_layouts "$HOST" "$OLD" "$NEW" --lengths 512 256 128
python3 -m replays.benchmarks.graph_layouts "$HOST" "$OLD" "$NEW" --lengths 192 384 512 --verify-scores
```

复测命令在计时结束后重新执行生产形状的推理，核对首个与后续 16 个生成位置的前 8 个候选及其得分，并记录摘要。外部引擎对照另用 512 行提示块，按八输出布局相同制品参数和 `graph_baseline --capture-lengths` 执行。

## 张量描述共享与解码间隔

沿用上节的两组 BF16 包。对照 worker 取自 b9c5a78e，候选重新编译相同 CUDA 架构的 worker。原生 TensorSpec 的对象布局已改变，引用该头文件的插件需同步重编。磁盘格式不变。PROFILER 使用 AxonMill 7628175 的 graph_profile.py。

```sh
for folder in "$OLD" "$NEW"; do
    python3 -I "$PROFILER" "$HOST" "$folder" "$ACTIVITY" \
        --prompt-tokens 121 --decode-steps 16 --verify-projections
done
python3 -m replays.benchmarks.graph_layouts "$HOST" "$OLD" "$NEW" --lengths 16 128 512 --verify-scores
```

从 121 行开始可在解码阶段跨过 128 行边界。step_gaps 按下一步是否调用 map_pages 分组，同一步多次调用只计一次。时间从上一步 argmax_token 结束量到下一步 feedback 开始，包含服务调度与设备等待，不含页表内核自身耗时。四次有效请求各有 15 个解码间隔，排除预热与阶段切换。采样区间重叠时整次采集作废，重新运行。SDK 计时单独执行。

## ONNX 外部权重

解码器和 DDPM 去噪器共享 [ONNX 源文件校验](onnx_source.py)。构建时把图及其引用的外部初始化器文件一起放在同一目录树下。使用相对路径，禁止父目录跳转。AxonMill 461e879 按导出状态张量大小估算，达到 1 GiB 时默认将权重写到独立文件。两个导出命令都可用 `--external-data` 强制分离。小模型也可以用 `--no-external-data` 生成内嵌对照。对于按 64 位小写十六进制 SHA-256 命名的 .data 文件，导入时逐文件核对摘要。普通文件名没有这项内容保证。

导入命令仍然指向 .onnx。工具先校验图，再逐个读取初始化器，避免把外部数据重新合并进同一个 protobuf。命令行导入解码器时，每个活跃初始化器转换后直接写入临时部署目录。去噪器仍需提供原始检查点。部署只依赖生成的原生模型包。

```sh
python3 -m unittest builders.graph.test_standard_onnx builders.graph.test_denoiser_plan builders.graph.test_batch
python3 -m builders.graph.check "$HOST" "$WORKER"
```

独立回归在禁止加载 Torch 的进程中导入外部 BF16 初始化器。构建完成后删除测试用的外部权重文件，经共享服务和 SDK 核对乘法输出。测试同时保留原有的无权重图和不支持算子的拒绝路径。

## 按首个消费者装入权重

Torch 和 ONNX 解码器前端通过 SourceGraph.bind_chunks 登记名称、形状与读取方法。先从输出沿依赖筛选节点，再确定常量偏移。共享参数只转换一次，无关分支不转换。外部文件摘要校验仍会读取整个文件。ONNX 通过路径执行模型检查，避免在 Python 中再次序列化整张图。读取外部参数前后核对文件标识、长度和时间戳。导入期间请保持源文件不变。

默认按首次使用顺序放置。若某个线性投影权重的起始偏移不是 16 字节的倍数，且其长度是 16 字节的倍数，则将它提前至权重区开头。提前的权重彼此保持首次使用顺序，其他权重相对顺序也不变。该规则不插入填充、不改变共享关系，实际可用布局仍由 CUDA worker 核验。

从旧基础包应用计划时保留原偏移。直接重新导入受影响的源文件会改变常量编号、图摘要和权重摘要，请从新的基础包重新生成计划。旧计划与新图混用时导入器会拒绝发布。

直接调用 `torch_graph`、`onnx_graph` 和命令行打包共用一套权重读取流程。确定输出依赖和布局后，图只保留活跃权重的读取器。打包时逐块校验长度、计算摘要、写入临时目录，通过计划校验与原生检查后才发布。框架加载的图、源参数和单块转换仍占内存。ONNX 外置文件在导入时检查范围，在读取时复核文件版本。

Python 构建器内部接口已移除 `stream` 参数和可变的 `graph.weights`。读取预期字节数用 `graph.size`，检查图和实际权重摘要用 `graph.identity()`。每次求摘要都会重新读取活跃权重，外置文件需保持可用且不变。需要脱离源文件时先调用 `graph.package(...)`，后续使用部署目录。手工构图的 `graph.weight(...)` 保留传入字节的不可变快照。命令行和部署格式保持不变。

[统一读取路径实测](https://github.com/WarpFoundry/MuxRT/blob/main/replays/evidence/graph-checkpoint/weight-readers/README.md)同时复核 Python 直接调用与命令行包的摘要。

导入峰值回归（见 MuxRT）在 Linux 上以相同 worker、相同源文件对比两版构建器。以下命令在当前仓库运行，EXPORTS 指向同一份容量 528 的双格式导出。把 ONNX 外置权重合并为内嵌对照的步骤只适合能放入单个 protobuf 的样例。

```sh
old=$(mktemp -d)
git archive cd181bab builders/graph | tar -x -C "$old"
python3 -c 'import onnx,sys; onnx.save(onnx.load(sys.argv[1]),sys.argv[2])' \
  "$EXPORTS/decoder.onnx" "$old/inline.onnx"
for source in "$EXPORTS/decoder.pt2" "$EXPORTS/decoder.onnx" "$old/inline.onnx"; do
  python3 -m replays.benchmarks.graph_import "$old" "$PWD" "$WORKER" "$source"
done
python3 -m unittest builders.graph.test_import_stream builders.graph.test_standard_onnx
```

历史测试使用内存 Graph，在 Linux 上对同一份输入使用独立进程测量峰值常驻内存。对照使用 cf6f2da7。使用 AxonMill cd4540a 的 export_decoder 导出容量 64 的 SmolLM2-1.7B-Instruct。只需 ONNX 时，给导出器加 `--onnx-only` 可省去写入 .pt2。

```sh
for src in "$EXPORTS/decoder.pt2" "$EXPORTS/decoder.onnx"; do
    python3 - "$src" <<'PY'
import resource, sys
from builders.graph.frontends import torch_graph, onnx_graph
source = sys.argv[1]
graph = (torch_graph if source.endswith(".pt2") else onnx_graph)(source)
print(graph.identity(), len(graph.nodes), graph.size, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
PY
done
python3 -m builders.graph "$EXPORTS/decoder.onnx" "$BASE" --worker "$WORKER"
python3 -I "$AXONMILL/axonmill/compilers/prefix.py" "$BASE" "$PLAN" --greedy --pair-projections --prefill-rows 32
python3 -m builders.graph "$BASE" "$NATIVE" --worker "$WORKER" --plan "$PLAN"
```

使用不同的计划和部署目录，给 prefix.py 加 `--replay` 生成完整重算对照。按[验证记录](https://github.com/WarpFoundry/MuxRT/blob/main/replays/evidence/graph-checkpoint/smollm17-import.json)中的 requests 逐条提交 input，分别经服务和 muxrt stream 运行。PyTorch 参考在 CPU 用 eager 注意力，每次对完整前缀执行 BF16 前向，关闭缓存，取最后一行最大值的下标，固定追加 8 次，不在特殊 ID 处中断。

## 配对轨迹逐节点诊断

在没有 ABBA 性能报告时，可用两条已知轨迹复现首个分歧。此模式只用于数值分析，不验收跨引擎基准。保留完整原始计划文件，按文件字节计算 plan_sha256。identity 只包含 graph_sha256 和 weights_sha256，取自 Graph.identity()。cases 中每项包含 prompt、native 和 baseline 三个非空整数数组，两个输出必须等长。工具只重放分歧之前的共同前缀及首次不同的决策。临时 worker 必须复现原生路径截至分歧点的全部 ID。

下面用[1.7B 导入记录](https://github.com/WarpFoundry/MuxRT/blob/main/replays/evidence/graph-checkpoint/smollm17-import.json)生成私有输入。沿用上节容量 64、配对投影、32 行预填充的计划和对应 Torch 程序。HOST、PROGRAM、PLAN、PAIR、CAPTURE 均使用绝对路径，CAPTURE 是尚不存在的私有目录，临时目录需要足够空间存放测试包和缓存。

```sh
python3 - "$PLAN" "$PAIR" <<'PY'
import hashlib, json, sys
from pathlib import Path
r = json.loads(Path("replays/evidence/graph-checkpoint/smollm17-import.json").read_bytes())
identity = {k: r["import_profiles"]["torch_after"][k] for k in ("graph_sha256", "weights_sha256")}
cases = [dict(prompt=row["input"]["token_ids"], native=row["sdk"], baseline=row["torch"])
         for row in r["requests"]]
with Path(sys.argv[2]).open("x") as f:
    json.dump(dict(identity=identity, cases=cases,
                   plan_sha256=hashlib.sha256(Path(sys.argv[1]).read_bytes()).hexdigest()), f)
PY
MUXRT_GRAPH_ARCH=sm_120 python3 -m replays.benchmarks.graph_prefix_capture --paired \
    "$HOST" "$PROGRAM" "$PLAN" "$PAIR" "$CAPTURE"
(cd "$AXONMILL" && OMP_NUM_THREADS=4 python3 -m axonmill.compilers.append_error \
    "$PROGRAM" "$CAPTURE" --reference cpu --cuda-linear)
for mode in cuda-default cuda; do
    (cd "$AXONMILL" && python3 -m axonmill.compilers.append_error \
        "$PROGRAM" "$CAPTURE" --reference "$mode")
done
```

按实际 GPU 调整架构。AxonMill 842971a 的 CPU 模式可省略 --cuda-linear 独立运行。first 是从头重算时首次不同的位置。first_local 以抓取的原生输入回放该操作，融合内部只有整组的输出可验证。先确认 reproduces_baseline，再解释分歧。不要公开私有输入和激活文件。

### 双入口权重绑定

解码器与 DDPM 去噪器共用 [Torch 导出图读取器](torch_source.py) 和 [ONNX 读取器](onnx_source.py)。Torch 读取器按导出签名区分请求输入、参数、持久缓冲区、非持久缓冲区和张量常量。后两者来自导出程序的 constants。仅接收单个不可变输出。去噪器还会核对检查点中的对应权重。两种框架均在读取对应文件时导入。原生执行不依赖这两个 Python 包。

以下命令在 MuxRT 根目录运行，使用带有 Torch、ONNX、NumPy 和 safetensors 的构建环境。最后一项是跨项目回归，AXONMILL 指向独立优化器源码目录。HOST 指向提供 muxrt stream 的发行版宿主，WORKER 指向安装包中的 CUDA 工作进程。

```bash
python3 -m unittest builders.graph.test_torch_source builders.graph.test_standard_onnx builders.graph.test_denoiser_plan
python3 -m builders.graph.check "$HOST" "$WORKER"
PYTHONPATH="$AXONMILL" python3 - <<'PY'
import tempfile
from pathlib import Path
import torch
from builders.graph.test_torch_source import Frozen
from builders.graph.frontends import torch_graph, onnx_graph
from axonmill.compilers.standard_onnx import Writer

x = torch.ones(4, 8, dtype=torch.bfloat16)
program = torch.export.export(Frozen(), (x,))
with tempfile.TemporaryDirectory() as root:
    pt, on = Path(root)/"source.pt2", Path(root)/"source.onnx"
    torch.export.save(program, pt)
    writer = Writer(program)
    for external in (False, True):
        writer.save(on, external=external)
        assert torch_graph(pt).identity() == onnx_graph(on).identity()
PY
```

## 外置矩阵分块导入

Torch 解码器和空间模型共用 `torch_source.weight_chunks`。先在原设备按完整行分块，再转换到连续的 CPU 字节序列。对于转置存储的 CPU 矩阵，先按物理连续方向取出当前块，再做稠密转置。解码器每块最多 4 MiB，空间模型至少读取一行。参见转置权重对照（见 MuxRT）。

可直接写入的外部 BF16 矩阵与向量通过 SourceGraph.bind_chunks 登记，按最大 4 MiB 每块读入。读取前后检查文件版本和声明范围，写入时逐个核对常量字节数。大文件仍需通过摘要检查。旋转位置编码半表按行复制原始位模式，每个展开块最多 4 MiB。内嵌参数仍由 ONNX 整体解码。单块大小不限制进程总内存，源图、框架对象、输入块和转置暂存可能同时存在。

以下命令在 MuxRT 根目录执行，需预先设置 AXONMILL、MODELS、WORKER，分别指向 AxonMill 根目录、本地检查点父目录和固定的原生图 worker，均用绝对路径。使用含两边构建依赖的 Python 环境。

```sh
work=$(mktemp -d)
mkdir "$work/before"
git archive be56763a builders/graph | tar -x -C "$work/before"
for model in SmolLM2-135M-Instruct Qwen3-0.6B; do
  (cd "$AXONMILL" && python3 -m axonmill.compilers.export_decoder \
    "$MODELS/$model" "$work/$model" --capacity 528 --external-data --onnx-only)
  source="$work/$model/decoder.onnx"
  (cd "$AXONMILL" && python3 -c 'from axonmill.compilers.check_standard_onnx import audit; from pathlib import Path; import sys; print(audit(Path(sys.argv[1])))' "$source")
  python3 -m replays.benchmarks.graph_import "$work/before" "$PWD" "$WORKER" "$source"
  python3 -m builders.graph "$source" "$work/$model-pkg" --worker "$WORKER"
  (cd "$AXONMILL" && python3 -m axonmill.compilers.check_weights "$MODELS/$model" "$work/$model-pkg")
done
```

## 首段历史直接寻址

CUDA 图 worker 在首段历史仍连续时直接传入基地址。使用相同部署分别装载 7df52f69 和当前 worker，保持模型清单、权重、主程序和 SDK 不变。AxonMill f2cec25 起可逐步核对建表次数。沿用上文的 HOST、ACTIVITY、BASELINE 和 CANDIDATE 路径，在 MuxRT 根目录执行以下命令。计时与 GPU 跟踪分开运行。

```sh
for n in 8 144; do
  for mode in eager deferred; do
    folder="$BASELINE"
    if test "$mode" = deferred; then folder="$CANDIDATE"; fi
    python3 -I "$AXONMILL/axonmill/compilers/graph_profile.py" "$HOST" "$folder" "$ACTIVITY" \
      --prompt-tokens "$n" --decode-steps 12 --verify-page-maps "$mode" --verify-projections
  done
done
python3 -m replays.benchmarks.graph_layouts "$HOST" "$BASELINE" "$CANDIDATE" \
  --compare-workers 8 16 128 512 --token-start 1024 > "$OUT/forward.json"
python3 -m replays.benchmarks.graph_layouts "$HOST" "$CANDIDATE" "$BASELINE" \
  --compare-workers 8 16 128 512 --token-start 1024 > "$OUT/reverse.json"
(cd "$AXONMILL" && python3 -m axonmill.compilers.compare_workers "$OUT/forward.json" "$OUT/reverse.json")
```

## SD1.5 VAE 解码图导入

安装同版本的主程序、SD1.5 CUDA 插件和图导入器。使用原始 Diffusers FP16 检查点。
构建机需要 NumPy、safetensors 和对应源框架。以下两条导入命令任选其一。
ONNX 的外部权重文件需与模型同目录。

```sh
bin/muxrt import "$SD15" from-torch --graph "$EXPORTS/vae.pt2"
bin/muxrt import "$SD15" from-onnx --graph "$EXPORTS/vae.onnx"
```

两种输入都从已缩放的 1×4×64×64 潜变量开始，输出裁剪前的 1×3×512×512 张量。
导入器逐个检查权重、投影和残差连接，从输出回溯得到有序块，替换暂存描述的
`vae` 字段。当前不支持外部 VAE 实现计划。省略 `--graph` 时使用插件内置的
相同描述，无需 Python。完整验证见插件说明（见 MuxRT）。

## 空间图权重分块核对

[共用空间图前端](spatial.py)将 Torch 和 ONNX 算子转换成相同的空间节点，
再交给 DDPM 或 VAE 的匹配器。按权重名、形状、精度和原始字节匹配已有
safetensors 检查点。每批约 4 MiB，至少读取一整行。支持 pread 的 safetensors
按需读取，旧接口沿用内存映射。外部 ONNX 文件直接按偏移读取。
内联 ONNX 仍需解析 protobuf，Torch 仍需加载导出程序。

使用包含 torch、onnx、numpy、safetensors 的 Python 环境，在 Linux 上运行。
两个目录参数分别指向对照和候选安装包的 libexec/axonmill/graph。
导出目录包含 denoiser.pt2、vae.pt2 及对应的 ONNX 文件和外部权重。

```sh
# AxonMill 仓库
python3 -m axonmill.compilers.export_denoiser "$DDPM" "$EXPORTS" --external-data
python3 -m axonmill.compilers.export_vae "$SD15" "$EXPORTS"
# MuxRT 仓库
python3 -I -B replays/benchmarks/native_stock/spatial_import.py \
  "$CONTROL" "$CANDIDATE" "$EXPORTS" "$DDPM" "$SD15"
```

回放使用独立进程执行安装版 Python 入口，每个组合测三次，交替执行顺序。
每次生成的描述都必须与仓库默认描述逐字节相同。记录导入子进程的峰值常驻
内存，不包含主程序的部署目录复制、CUDA 加载和推理。

## 安装版计划路由和选择

将同版本主程序和图构建器解压到同一安装根目录。以下命令只需 Python 标准库和
单卡 NVIDIA 环境中的 NVML。选包和服务回放使用宿主真实路径旁的 `muxrt-cuda-probe`，
按设备 UUID 读取指纹和进程显存。进程显存是采样时的用量，不能作为峰值。
探测失败或发现多卡时停止选包。输入目录必须是可信制品，构建时可能运行其中的
原生 worker。入口自动使用安装目录的 bin/muxrt 核对测量宿主。升级或重新编译宿主后
需要重新测量。路由和选包都在部署前执行，在线运行无需 Python 或 AxonMill。

```sh
bin/axonmill-graph --muxrt bin/muxrt --route proposal.json plain compact shared --max-session-mib 16
bin/axonmill-graph --muxrt bin/muxrt --select decision.json plain shared --max-session-mib 16
```

第一条命令将两份执行计划和离线路由策略组装到新目录。第二条核对最终决策的
宿主、设备、批宽、权重、worker、计划、会话额度，输出已有 deploy.json 路径。
预算单位为 MiB，只覆盖会话预留。选中的计划必须在候选目录中唯一存在。
选择器也接受已有图及 DDPM 批宽策略。源码调用方式仍可使用。

若 AxonMill 在初筛阶段已返回 graph-plan-v1 或 graph-routed-plan-v1 基础计划，
跳过路由打包，直接运行选择命令并提供 plain 目录。仅 decoder 系列路由提案
可交给第一条命令。初筛通过后还要按实际混合负载复核。
安装版对照（见 MuxRT）记录两种执行策略的复测结果。

## 两份物理计划之间的合批

同一逻辑图可有不同的融合和临时槽位布局。装载时，graph-cuda 对比同一逻辑
节点的操作、设备权重地址、打包方式、输入索引、形状、行访问方式和内核参数。
满足条件的投影和逐词元算子使用同一个 TensorBatch 对象并设置非零逻辑顺序。
平台只在相同任务、相同阶段且对象相同的情况下合批。每个请求仍用自己的物理
节点序号、页目录、临时槽位和状态事务。注意力的归约方式受批内最大可见长度
影响，默认按计划分开发射。TensorBatch 原生头文件布局有变化，相关插件需重编。

固定路由测量可以隔离 worker 的影响。使用同一份可信四会话共享路由包建立两个
测试副本，保持图、会话额度和权重不变，只换入同一架构编译的两个 worker。
下面的固定样例选择长度 5 和 10。REFERENCE 是对应的未路由基础部署目录。
测试不产生部署许可，正式选包需要用新 worker 重新筛选。

```sh
python3 -S -m replays.benchmarks.graph_peer "$HOST" "$REFERENCE" "$BEFORE" "$AFTER" \
  --mix 5 1 10 2 5 1 10 2 --mix 5 10 5 1 5 10 5 1 --mix 1 2 3 4 1 2 3 4
```

回放核对全词表诊断、非法词元隔离和逐请求输出。混合组需要覆盖所有候选
长度和至少一个回退长度。测量前按阶段、节点和两种请求数量核对投影记录，
将双方记录还原成一次联合发射。单计划峰值和联合发射次数分开报告。
参见两类性能对照（见 MuxRT）。

比较两个都已支持跨计划投影的执行器时，使用 `--executor`。每组都必须混合两种
计划。因此只用上例前两组 `--mix`。交换 BEFORE 和 AFTER 各测一轮，另用
`graph_batch --compare-workers` 在固定单计划下同样测两轮，再交给 AxonMill
的 `compare_workers --routed` 联合验收（见 MuxRT）。

## 可选的跨计划注意力合批

同一 BF16 逻辑图、两份物理计划、单个多会话 worker 可以试用
`decoder-attention-v1`。请求仍按初始提示长度独立选图。只有已验证兼容的
分页注意力节点才共享发射。每个请求分别绑定查询起点、输出地址、KV 页目录
和可见长度。整块查询与尾部查询分别组装。尾部所需的 warp 数不同或单请求
应使用专用暂存内核时，保留原分组。这个选项和整批一致选图互斥。

使用同一新版 worker 重建 plain 和 compact，分别生成两组独立提示的阶段报告。
沿用前文按长度筛选流程，批宽 4，会话预算 16 MiB。先在 AxonMill 仓库运行。

```sh
python3 -S -m axonmill.compilers.select_decoder "$OUT/panel0.json" "$OUT/panel257.json" \
  --route-lengths --shared-worker --shared-attention --max-session-mib 16 > "$OUT/attention.json"
```

去掉 `--shared-attention` 生成 regular.json。使用参与测量的宿主分别打包到
enabled 和 regular。以下从 MuxRT 仓库运行，示例的候选长度为 4、8。

```sh
python3 -S -m builders.graph.routes "$OUT/attention.json" "$HOST" "$OUT/plain" "$OUT/compact" \
  "$OUT/enabled" --max-session-mib 16
python3 -S -m builders.graph.routes "$OUT/regular.json" "$HOST" "$OUT/plain" "$OUT/compact" \
  "$OUT/regular" --max-session-mib 16
python3 -S -m replays.benchmarks.graph_peer "$HOST" "$OUT/plain" "$OUT/regular" "$OUT/enabled" \
  --attention --mix 4 1 8 2 4 1 8 2 --mix 4 8 4 1 4 8 4 1 \
  --mix 8 9 4 16 8 9 4 16 --mix 1 2 3 5 1 2 3 5
python3 -S -m replays.benchmarks.graph_route_trials "$HOST" "$OUT/plain" "$OUT/compact" \
  "$OUT/enabled" "$OUT/attention.json" --mix 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 \
  --mix 4 1 8 2 4 1 8 2 --mix 8 9 4 16 8 9 4 16 > "$OUT/trials.json"
```

第一项回放只允许 batch_rule 不同。第二项对照基础单计划。将第二项报告通过
`--qualify "$OUT/trials.json"` 传给前面的 AxonMill 选图命令，另存 decision.json。
若使用安装包，同一宿主的 `axonmill-graph --muxrt "$HOST" --route` 入口也支持此提案。
正式选择遵循混合流量验收（见 MuxRT）。

## 替换离线策略

在同一优化器内替换策略时，联合脚本接受 `--strategy EXECUTABLE`，与 `--feedback` 互斥。
它将同一个可信程序通过 `--propose-with`、`--search-with`、`--select-with` 传给两种部署命令。
该程序只参与离线规划，报告保留可执行文件摘要。复验时显式提供同一程序，验证器只读取其摘要。
策略可自行决定候选名称和排序目标。联合对照要求至少两个不同计划，并按摘要确认固定方案参加比较。
单独生成制品不受此对照数量要求约束。

```sh
suite=.github/scripts/smoke-graph-suite.sh
"$suite" "$VERSION" "$DIST" "$OPTIMIZER" "$EXPORTS" "$CHECKPOINT" > fixed.json
"$suite" "$VERSION" "$DIST" "$OPTIMIZER" "$EXPORTS" "$CHECKPOINT" --strategy "$STRATEGY" > external.json
"$OPTIMIZER" verify-v1 external.json --strategy "$STRATEGY" --control fixed.json
```

联合脚本也接受 `--pipeline 可执行文件1 可执行文件2 ...`。它向两类部署命令传入同一组有序转换，
分别与原始计划比较。复验时提供相同顺序的文件和固定报告。参见[命令与记录](https://github.com/WarpFoundry/MuxRT/blob/main/replays/evidence/pipeline-mixed/README.md)。

## 外部策略的双入口性能与质量对照

图回放使用安装包内的 `muxrt stream 部署文件 --reuse`。多计划目录仍须显式选择计划，
本组对照只接受单计划。旧版报告字段 `sdk_sha256` 记录运行流式会话的程序摘要，
因此本组新记录中它等于 `host_sha256`。历史记录保留原值。

以下命令从 MuxRT 根目录运行。使用绝对路径，设定已安装宿主 HOST、优化器 OPTIMIZER、
可信策略 STRATEGY、AxonMill 源码目录 AXONMILL、原始检查点 MODEL、图目录 EXPORTS、
已冻结的题目文件 PANEL 和空目录 OUT。两个导出图的容量都是 640，使用同一份 BF16 权重。
图构建环境需提供两个前端的依赖，BENCH_PY 指向含 vLLM 的 Python。

```sh
set -eu
for fmt in onnx pt2
do
  "$OPTIMIZER" decoder-v1 --muxrt "$HOST" --graph "$EXPORTS/decoder.$fmt" --output "$OUT/$fmt" \
    --propose-with "$STRATEGY" --search-with "$STRATEGY" --select-with "$STRATEGY"
  (cd "$AXONMILL" && python3 -B -m axonmill.compilers.check_weights "$MODEL" "$OUT/$fmt") > "$OUT/$fmt.audit"
done
cmp "$OUT/onnx.audit" "$OUT/pt2.audit"
cmp "$OUT/onnx/package/muxrt_model.json" "$OUT/pt2/package/muxrt_model.json"
cmp "$OUT/onnx/package/worker" "$OUT/pt2/package/worker"
"$BENCH_PY" -B -m replays.benchmarks.graph_baseline "$HOST" "$OUT/onnx" "$MODEL" "$OUT/onnx.audit" \
  --capacity 640 --capture-lengths > "$OUT/perf.json"
"$BENCH_PY" -B -m replays.benchmarks.graph_quality "$HOST" "$MODEL" "$PANEL" \
  "$OUT/onnx" "$OUT/onnx.audit" "$OUT/pt2" "$OUT/pt2.audit" \
  --frontends "$EXPORTS/decoder.onnx" "$EXPORTS/decoder.pt2" > "$OUT/answers.json"
labels="$PWD/replays/evidence/agent-mix/channel/labels.json.gz"
(cd "$AXONMILL" && python3 -B -S -m axonmill.compilers.qualify_decoder \
  "$labels" "$OUT/answers.json" "$OUT/perf.json" --require-pass) > "$OUT/parity.json"
```

两份导入目录的来源映射必须可区分，且检查点、配置、原生工作进程、清单、逻辑图和权重摘要须一致。
此时只对 ONNX 部署测一次双向启动顺序的性能，对两个部署分别测正序和逆序答题。
若生成不同制品，不能共用这一组计时记录。原始图摘要来自调用者提供的导出文件，
复验时从这些文件重新构建，不能仅凭摘要证明任意存量部署的来源。

## 批量构建离线候选

```sh
axonmill-graph --muxrt "$HOST" BASE TRIALS --plan plans.json --stage-plans
axonmill-graph --muxrt "$HOST" model.pt2 TORCH_TRIALS --plan plans.json --stage-plans
axonmill-graph --muxrt "$HOST" model.onnx ONNX_TRIALS --plan plans.json --stage-plans
```

基础包的 mapping.json 中 `stage_exports: true` 表明构建器也能直接从导出文件构建候选。
输入可以是未优化的基础目录、Torch Export 或 ONNX，计划必须是同一张图的非空计划数组。
直接读取导出文件时只将有效权重写入首个私有候选一次，校验图和权重摘要后由同一工作进程检查全部计划。
使用已有基础目录时保留文件版本检查。构建器按输入顺序生成
`TRIALS/0`、`TRIALS/1` 等目录。整组检查通过后才发布。构建器打开一次基础权重，在写入私有副本时同步计算摘要，
并在设备检查结束后核对源文件版本。组内通过硬链接共享，不支持硬链接时回退到复制。候选权重不得就地修改。
选择完成后移出获选目录并清理其余候选。普通单计划导入和仅检查计划的接口保持不变。

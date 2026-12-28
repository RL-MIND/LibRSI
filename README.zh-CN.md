<p align="right">
  <a href="https://www.nju.edu.cn/"><img src="docs/assets/nanjing-university.png" width="156" alt="南京大学 · Nanjing University"></a>&nbsp;&nbsp;&nbsp;
  <a href="https://www.antgroup.com/"><img src="docs/assets/ant-group.png" width="144" alt="蚂蚁集团 · Ant Group"></a>
</p>

![LibRSI — 智能体递归自我改进的统一实验框架](docs/assets/librsi.svg)

<p align="center">
  <a href="README.md">English</a> · <b>简体中文</b>　 |　 <a href="#系统架构">系统架构</a> · <a href="#支持的方法">方法目录</a> · <a href="#实验发现">实验发现</a> · <a href="#快速上手">快速上手</a> · <a href="#后续计划">后续计划</a> · <a href="#致谢">致谢</a>
</p>

<table role="presentation">
<tr><td width="100%" align="center">
<h3>LibRSI 如何追踪智能体的递归自我改进？</h3>
<p>在相同的评测规则下，比较<strong>训练数据、超参数和执行框架</strong>三类更新。逐轮查看智能体采纳了哪些改动，再用独立测试集检验收益能否延续。</p>
</td></tr>
</table>

## 为什么需要统一的比较条件？

在递归自我改进（RSI）中，这一轮保留的智能体会产生下一轮学习所用的经验。**驱动模型**影响智能体会遇到哪些失败、能提出哪些修正。**采纳规则**决定哪些修正会进入下一轮。两者中任何一项发生变化，都可能改变后续的演化过程。

![LibRSI 如何在相同的驱动模型和评测规则下比较不同方法](docs/assets/comparison.png)

因此，在同一模型和基准上比较方法时，LibRSI 统一起始模型、任务划分和采纳规则。对于同一类更新，框架还统一每轮可用的资源预算。

## 系统架构

### 每一轮可以改变什么？

智能体由模型和执行框架组成。执行框架管理指令、工具调用、工作流和记忆。模型侧更新时固定执行框架，Harness 侧更新时固定模型权重。

![三类更新各自改变的组件、保持不变的组件及每轮预算](docs/assets/pathway-interface.png)

- **训练数据** · 在固定训练配置下，每轮加入 128 条通过验证且不重复的新样本。
- **超参数** · 在同一训练池上最多尝试 6 种训练配置，每次都从本轮起始权重出发。
- **Harness** · 每轮最多在改进集上执行 256 次任务，利用反馈调整智能体的行为。

### 一次更新如何进入下一轮？

![方法接口、运行控制器与共享服务如何协作](docs/assets/recursive-controller.png)

1. **方法接口**　各方法利用改进集（Improvement）和已有经验搜索方案，可以提名一个完整的候选智能体，也可以放弃提名。
2. **运行控制器**　候选与原智能体执行相同的验证集（Validation）任务。只有修复的失败多于新增的失败时，控制器才采纳候选。打平、未通过验证或没有提名时，均保留原智能体。
3. **共享服务**　各方法共用训练工具和基准适配器。运行记录把每次决策与对应的模型检查点、执行框架和逐题结果关联起来。

保留的智能体进入下一轮。**测试集（Test）** 独立评估初始智能体和每轮保留的版本，测试结果不参与搜索或采纳决策。

## 支持的方法

点击发表信息可阅读对应论文。

### 模型侧 · 训练数据

- **Re-ReST** [(EMNLP 2024)](https://aclanthology.org/2024.emnlp-main.861/) · 通过反思修正失败尝试，生成自训练样本。
- **ToolGrad** [(Findings of ACL 2026)](https://aclanthology.org/2026.findings-acl.950/) · 从目标答案出发，用文本反馈构造工具调用样本。

### 模型侧 · 超参数

- **LLAMBO** [(ICLR 2024)](https://proceedings.iclr.cc/paper_files/paper/2024/hash/84b8d9fcb4e262fcd429544697e1e720-Abstract-Conference.html) · 用语言模型辅助贝叶斯优化，为候选训练配置排序。
- **DynMeanBO** [(ICLR 2026)](https://proceedings.iclr.cc/paper_files/paper/2026/hash/020e313d40a7c060ed07a10cef287750-Abstract-Conference.html) · 引入专家先验，并随搜索进程逐步减弱其影响。

### Harness 侧 · 智能体行为

- **GEPA** [(ICLR 2026)](https://proceedings.iclr.cc/paper_files/paper/2026/hash/0e9e708b6f48e14fd0ac29e167413f76-Abstract-Conference.html) · 分析执行轨迹，迭代修改提示词。
- **Meta-Harness** [(arXiv 2026)](https://arxiv.org/abs/2609.06396) · 基于 MetaRSI 的 Harness-RSI 算子，测试并合并对执行框架的修改。
- **ACE** [(ICLR 2026)](https://openreview.net/pdf?id=eC4ygDs02R) · 从执行经验中提炼并持续维护行动指南。
- **ReasoningBank** [(ICLR 2026)](https://openreview.net/pdf?id=jL7fwchScm) · 从成功与失败的经历中提取并检索推理经验。

## 实验发现

八种方法在 BFCL、ALFWorld 和 WebShop 上各使用两个模型、两个随机种子，共 **96 次运行、576 轮决策**。

### 六轮后的最终表现

![两个模型在三个基准上的最终 Test 成绩](docs/figures/Fig4-final-accuracy.png)

在 Qwen3-4B 上，Re-ReST 在三个基准上均领先。换成 Qwen3.5-35B-A3B 后，GEPA 在 ALFWorld 和 WebShop 上领先。这些收益是在什么时候出现的？

### 收益如何逐轮积累

![合并两个模型后，模型侧与 Harness 侧相对初始状态的逐轮收益](docs/figures/Fig5-round-gains.png)

浅线表示单次运行相对初始分数的变化，每条粗线是两个模型共 48 次运行的平均值。模型侧平均收益在第三轮达到 **+5.30** 个百分点，第六轮达到 **+6.02**。Harness 侧分别为 +1.29 和 +1.86。两侧的差距主要来自 Qwen3-4B。

### 哪些更新进入了下一轮？

![每次运行的采纳次数与保留原智能体的原因](docs/figures/Fig6-update-history.png)

模型侧有 **31/48** 次运行至少采纳了两次更新，Harness 侧只有 **7/48** 次。保留原智能体时，模型侧更常见的原因是候选未通过验证，Harness 侧则是没有提交候选。

> **核心发现** · 到第三轮，模型侧已达到最终平均收益的 88%，同一次运行中也更常出现多次采纳。LibRSI 分别记录成绩和决策，让研究者能核实分数变化时，智能体是否真的更新了。

[完整结果与图表数据](docs/results.zh-CN.md) · [决策数据说明](docs/results.zh-CN.md#决策记录)

## 谁适合使用 LibRSI？

- **RSI 研究者**可以在统一的评测规则下，对比模型侧和 Harness 侧的更新效果。
- **智能体开发者**可以接入自己的算子，与现有方法做对照实验。
- **评测团队**可以查看逐轮记录，区分候选未通过验证和算子未提交候选两种情况。

**和我们一起建设 RSI 社区。** 如果你有新算子、新基准，或发现某次更新通过了验证却在测试中退步，欢迎[贡献可复现的案例](CONTRIBUTING.md)，让更多人能在相同条件下检验和改进方法。

## 快速上手

LibRSI 支持 **Qwen3-4B** 和 **Qwen3.5-35B-A3B** 两种模型，覆盖 **BFCL、ALFWorld 和 WebShop** 三个基准。下面以 BFCL 为例，使用 GEPA 对 Qwen3-4B 的提示词进行六轮优化。

### 1. 搭建运行环境

使用 Linux 和支持 BF16 的 CUDA GPU。在仓库根目录创建 Python 3.12 环境，安装 LibRSI、GEPA 和 vLLM。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e . -r requirements-gepa.txt "vllm==0.17.1"
```

### 2. 配置实验

选择模型、基准、方法和随机种子，自行准备[模型权重和任务划分](docs/native.md#external-inputs)。各基准均使用三个 JSONL 文件，任务数量如下。

| 基准 | 改进集 (`improve.jsonl`) | 验证集 (`selection.jsonl`) | 测试集 (`audit.jsonl`) |
| --- | ---: | ---: | ---: |
| BFCL | 437 | 161 | 161 |
| ALFWorld | 500 | 180 | 140 |
| WebShop | 723 | 176 | 500 |

本例将 `MODEL` 指向 [Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B) 权重目录，`SPLITS` 指向 BFCL 任务目录。每次实验使用新的 `RUN` 目录。

```bash
MODEL=/models/Qwen3-4B
SPLITS=/data/bfcl/v1
RUN="$PWD/.runtime/bfcl-gepa-4b-42"

python -m librsi.operator_v1.configure \
  --model Qwen3-4B --model-dir "$MODEL" \
  --benchmark bfcl --method gepa --seed 42 \
  --partitions "$SPLITS" --data-root "$SPLITS" \
  --env-python "$(command -v python)" --train-python "$(command -v python)" \
  --run-dir "$RUN" --gpu 0

python q4_harness_runner.py --config "$RUN/config.json" \
  --output "$RUN/check" --check
```

### 3. 运行与评估

看到 `CHECK_OK` 后，在另外两个终端分别[启动推理服务和请求代理](docs/native.md#start-the-quickstart-services)，再回到当前终端用真实任务验证推理。

```bash
python q4_harness_runner.py --config "$RUN/config.json" \
  --output "$RUN/smoke" --smoke
```

确认输出 `SMOKE_OK`，并取得部署方签发的 [`$RUN/readiness.json`](docs/native.md#gpu-execution) 后，启动六轮实验。

```bash
python q4_harness_runner.py --config "$RUN/config.json" --output "$RUN/native"
python -m librsi.operator_v1.trace "$RUN/config.json" "$RUN/native"
cat "$RUN/native/STATUS.json"
```

终端输出 `COMPLETE` 表示实验完成。在 `$RUN/native/` 下，`round-*/decision.json` 记录各轮采纳决策和测试成绩，`usage-summary.json` 汇总资源用量。

## 后续计划

- [x] **LibRSI v1** · [查看实验结果](docs/results.zh-CN.md)
- [ ] **技术报告**即将发布
- [ ] **LibRSI v2** · 研发中
- ……

## 致谢

感谢 **LingDT Team, Ant Digital Technologies, Ant Group** 为 LibRSI 项目提供技术指导和实验所需的算力支持。

---

[Apache 2.0](LICENSE) · [第三方声明](NOTICE)

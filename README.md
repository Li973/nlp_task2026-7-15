# 个人模块 README：B5 Memory (记忆管理模块)

> 说明：本文档为 B5 记忆管理模块的个人说明。重点阐述模块的基础功能、检索策略（从静态双图到动态纯向量图）、运行方式以及与团队系统的集成对接。

---

## 1. 模块概述

### 1.1 模块名称

`B5 Memory (记忆管理模块)`

### 1.2 模块说明

本模块是智能体（Agent）系统的长期记忆中枢，负责对话记忆（Conversation Memory）与全局记忆（Global Memory）的持久化存储、多模式检索以及质量自检。
在完整系统中，它解决了 Agent 跨轮次、跨会话的上下文遗忘问题。通过提供基于 ID、语义向量、拓扑图等多种检索模式，本模块能够根据当前查询动态召回最相关的历史经验，为下游的推理和生成提供事实依据。

### 1.3 完成情况概览

| 类型 | 完成情况 |
|---|---|
| 基础要求 | 100% 完成。支持记忆的持久化保存（Save）与基于 ID/全局标志的精确加载（Load）。 |
| 进阶要求 | 90% 完成。实现了向量语义检索、动态向量图拓扑检索，以及基于 LLM 的记忆质量自检。 |
| 可独立运行的演示 | 支持通过 CLI 独立执行 Load、Save、Self-check 操作，详见第 4、5 节。 |
| 与团队系统集成情况 | 已无缝集成。通过标准化的 CLI 接口与 JSON 文件与主调度模块（B1/B2）及推理模块（B4）进行数据交互。 |

---

## 2. 环境、模型与数据依赖

### 2.1 运行环境

| 项目 | 要求 |
|---|---|
| Python 版本 | `>= 3.10` |
| 必要依赖 | `torch`, `transformers`, `numpy`, `pyyaml` |
| 是否需要模型 | 需要（本地 LLM，用于提取 Embedding 和自检推理） |
| 是否需要 GPU | 需要（推理和 Embedding 提取依赖 GPU 加速） |
| 是否需要外部数据集 | 不需要（依赖系统运行时产生的记忆文件） |

### 2.2 模型依赖

本模块依赖一个本地部署的因果语言模型（如 Qwen3.5-4B），用于生成文本的 Embedding 向量以及执行自检 Prompt。

| 模型 | 来源 | 项目内相对路径 | 用途 |
|---|---|---|---|
| `Qwen3.5-4B` | HuggingFace / 本地服务器 | `/root/siton-tmp/PT2/models/Qwen3.5-4B` | 提取记忆与 Query 的 Embedding，执行 Self-check |

### 2.3 数据集或样例数据依赖

无需外部数据集。模块运行依赖 `memory.yaml` 中配置的记忆根目录（包含 `global/`, `conversations/`, `memory_index.json`）。

### 2.4 安装步骤

```bash
# 创建并激活虚拟环境
conda create -n agent_memory python=3.10 -y
conda activate agent_memory

# 安装核心依赖
pip install torch transformers numpy pyyaml
```

---

## 3. 文件结构与接口边界

### 3.1 文件结构

```text
b5_memory/
├── memory.py             # 核心代码：包含 LocalLLMEngine, MemoryStore 及 CLI 入口
├── memory.yaml           # 配置文件：定义路径、模型路径、最大字符限制等
├── memory_index.json     # 索引文件：记录所有记忆的元数据与 Embedding
└── README.md             # 本说明文档
```

### 3.2 接口边界

| 类型 | 来源 / 去向 | 数据格式 | 说明 |
|---|---|---|---|
| 输入 (Save) | 团队主系统 / B4 推理模块 | JSON (包含 messages, trace, answer 路径) | 传入对话上下文与最终回答，用于持久化 |
| 输入 (Load) | 团队主系统 / B4 推理模块 | CLI 参数 (query, mode, ids) | 传入查询意图或指定 ID，用于召回记忆 |
| 输出 (Save) | 输出至磁盘 | Markdown 文件 + `saved_memory.json` | 生成结构化的记忆文档并更新索引 |
| 输出 (Load) | 输出至磁盘 / 返回主系统 | `selected_memory.json` | 返回召回的记忆内容、状态及截断信息 |

---

## 4. 基础要求实现与演示

### 4.1 基础功能说明

基础版本实现了记忆的**持久化保存**与**基于 ID 的精确加载**：
1. **Save**：将单轮对话的 messages、trace 和 answer 整合为 Markdown 格式，存入对应目录，并更新 `memory_index.json`。
2. **Load (ID 模式)**：根据传入的 `memory_id` 列表或 `use_global_memory` 标志，直接读取对应的记忆文件，并按 `max_memory_chars` 限制进行截断。

### 4.2 基础功能实现路径

| 文件 / 函数 | 作用 |
|---|---|
| `memory.py -> save_memory()` | 读取输入文件，生成 Markdown，更新索引字典并序列化。 |
| `memory.py -> load_memory()` | 解析配置，校验 ID 合法性，读取文件内容并处理字符截断。 |

```text
[Save 流程]: 读取 messages/trace/answer -> 组装 Markdown -> 写入文件 -> 更新 Index -> 返回状态
[Load 流程]: 解析 ID/Global 标志 -> 校验文件存在性 -> 读取文本 -> 按 max_chars 截断 -> 返回 JSON
```

### 4.3 基础功能输入格式与样例

**Save 输入样例 (`memory_save_input.json`)**:
```json
{
  "save_type": "conversation",
  "conversation_id": "conv_001",
  "messages_path": "messages.json",
  "trace_path": "trace.json",
  "answer_path": "answer.txt"
}
```

### 4.4 基础功能演示命令

**部分要求：**
需要下载基础模型（模型无限制）并配置到 memory.yaml 中，同时构建outputs/B5_memory文件夹接受输出

**保存记忆：**
```bash
python memory.py --config memory.yaml --outdir ./output \
  --save_type conversation --save_input_path ./input/memory_save_input.json
```
*观察点：`./output/saved_memory.json` 生成，`conversations/conv_001.md` 被创建，`memory_index.json` 新增条目。*

**加载记忆 (ID 模式)：**
```bash
python memory.py --config memory.yaml --outdir ./output \
  --retrieval_mode id --select_memory_ids mem_conversation_conv_001
```
*观察点：`./output/selected_memory.json` 生成，包含 `status: success` 及对应的记忆内容。*

---

## 5. 进阶要求实现与演示

### 5.1 选择的进阶要求

| 进阶要求 | 是否完成 | 对应文件 / 函数 | 简要说明 |
|---|---|---|---|
| 向量语义检索 | 是 | `search_vector()` | 利用 LLM 提取 Query 和记忆的 Embedding，计算余弦相似度。 |
| 动态向量图检索 | 是 | `search_graph_by_vector()` | **核心优化**：摒弃旧版静态双图，采用运行时动态向量扩展。 |
| 记忆质量自检 | 是 | `self_check_memory()` | 调用 LLM 评估记忆准确性与完整性，输出置信度。 |

### 5.2 进阶功能 1 & 2：向量检索与动态向量图检索

#### 功能说明与设计演进

**向量检索 (Vector Retrieval)**：将 Query 和记忆文本通过本地 LLM 的最后一层 Hidden States 提取为归一化向量，通过矩阵点积计算余弦相似度，返回 Top-K。

**动态向量图检索 (Dynamic Vector Graph Retrieval)**：
- **旧版痛点**：旧版代码采用了“静态双图”策略（向量图 + LLM 打分图）。在 Save 时调用 LLM 对新旧记忆进行 5 维度打分建图。这导致每次保存记忆都需要大量 LLM 推理，耗时极长，且图结构固化后难以适应动态变化的语义空间。
- **最终版优化**：彻底移除了 LLM 打分建图逻辑和 `graph_path` 持久化依赖。改为**纯向量动态图检索**。在检索时，先通过向量检索找到最相关的“种子节点 (Seed)”，然后以 Seed 为中心，在 K-hop 内通过计算向量相似度动态寻找邻居节点（`search_graph_by_vector`）。
- **收益**：实现了 Ultra-fast 的图检索，Save 操作耗时大幅降低，同时保留了图检索的拓扑发散能力。

#### 实现路径

| 文件 / 函数 | 作用 |
|---|---|
| `LocalLLMEngine.get_embeddings()` | 批量提取文本的归一化 Embedding 向量。 |
| `MemoryStore.search_vector()` | 计算 Query 向量与全库向量的余弦相似度，返回 Top-K ID。 |
| `MemoryStore.search_graph_by_vector()` | 从 Seed 节点出发，每跳通过向量相似度动态扩展邻居，实现 K-hop 遍历。 |

```text
[Graph 检索流程]: Query -> LLM 提取 Embedding -> 向量检索找 Seed -> 动态 K-hop 向量扩展 -> 去重返回 ID 列表
```

#### 演示命令

**向量检索：**
```bash
python memory.py --config memory.yaml --outdir ./output \
  --retrieval_mode vector --query "如何配置本地大模型？" --top_k 3
```

**图检索：**
```bash
python memory.py --config memory.yaml --outdir ./output \
  --retrieval_mode graph --query "如何配置本地大模型？" --k_hops 2
```
*观察点：图检索返回的 ID 数量通常大于向量检索，且包含了与 Seed 语义相关的扩展记忆。*

### 5.3 进阶功能 3：记忆质量自检 (Self-Check)

#### 功能说明
调用本地 LLM 对指定 `memory_id` 的内容进行质量评估（准确性、完整性、相关性），要求 LLM 输出 0-100 的置信度分数及理由。用于下游模块过滤低质量记忆。

#### 演示命令
```bash
python memory.py --config memory.yaml --outdir ./output \
  --self_check_id mem_conversation_conv_001
```
*观察点：生成 `self_check_result.json`，包含 `confidence` 分数和 `llm_reasoning`。*

---

## 6. 与团队系统的集成说明

本模块作为独立进程/脚本被团队主系统调用，完全通过 CLI 和文件系统解耦：

1. **调用入口**：主系统通过 `subprocess` 或 `os.system` 调用 `python memory.py`。
2. **参数传递**：
   - 必须传入 `--config` (指向 `memory.yaml`) 和 `--outdir` (输出目录)。
   - 保存时，主系统需先准备好 `messages.json`, `trace.json`, `answer.txt`，并将其路径写入 `save_input_path` 指定的 JSON 中。
3. **结果获取**：
   - 模块执行成功后，会在 `outdir` 下生成 `selected_memory.json` 或 `saved_memory.json`。
   - 主系统通过解析这些 JSON 文件获取 `status`、`selected_memory_docs` 或 `memory_id`。
4. **联调经验**：
   - 早期联调时，发现旧版 LLM 建图导致 Save 接口超时。通过重构为动态向量图，将 Save 接口的平均耗时从 15s+ 降低至 0.5s 以内，彻底解决了主系统的阻塞问题。
   - 统一了路径解析逻辑（`resolve_cli_path`），避免了主系统传入相对路径时导致的文件找不到问题。

---

## 7. 已知问题与后续改进

| 问题 | 当前原因 | 后续改进 |
|---|---|---|
| 记忆内容截断策略较简单 | 为了追求极致的 Load 速度，去掉了旧版的 `llm_compress`，直接按字符硬截断。 | 在 Load 时引入轻量级的摘要模型，或采用基于句子边界的智能截断策略。 |
| Embedding 提取未使用专用模型 | 复用生成式 LLM 的 Hidden States 作为 Embedding，语义表征能力非最优。 | 后续可接入专用的 Embedding 模型（如 BGE-M3）以提升检索准确率。 |

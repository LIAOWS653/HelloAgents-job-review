# HelloAgents
# ※※※※※※※※※※  agent说明在111行开始  ※※※※※※※※※※
> 🤖 从零开始构建的多智能体框架 - 轻量级、原生、教学友好

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: CC BY-NC-SA 4.0](https://img.shields.io/badge/License-CC%20BY--NC--SA%204.0-lightgrey.svg)](https://creativecommons.org/licenses/by-nc-sa/4.0/)
[![OpenAI Compatible](https://img.shields.io/badge/OpenAI-Compatible-green.svg)](https://platform.openai.com/docs/api-reference)

HelloAgents是一个专为学习和教学设计的多智能体框架，基于OpenAI原生API构建，提供了从简单对话到复杂推理的完整Agent范式实现。

为了彻底贯彻轻量级与教学友好的理念，HelloAgents在架构上做出了一个关键的简化：除了核心的Agent类，一切皆为Tools。在许多其他框架中需要独立学习的Memory（记忆）、RAG（检索增强生成）、RL（强化学习）、MCP（协议）等模块，在HelloAgents中都被统一抽象为一种“工具”。这种设计的初衷是消除不必要的抽象层，让学习者可以回归到最直观的“智能体调用工具”这一核心逻辑上，从而真正实现快速上手和深入理解的统一。

## 🚀 快速开始

### 系统要求

- **Python 3.10+** （必需）
- 支持的操作系统：Windows、macOS、Linux

### 安装

####  标准安装方式

**基础功能（核心Agent）**
```bash
pip install hello-agents
```

**按需选择功能模块**
```bash
# 搜索功能
pip install hello-agents[search]

# 记忆系统
pip install hello-agents[memory]

# RAG文档问答
pip install hello-agents[rag]

# 记忆+RAG完整功能
pip install hello-agents[memory-rag]

# 协议系统
pip install hello-agents[protocols]

# 智能体性能评估
pip install hello-agents[evaluation]

# 强化学习训练
pip install hello-agents[rl]

# 全部功能（推荐）
pip install hello-agents[all]
```

**从源码安装**
```bash
git clone https://github.com/your-repo/hello-agents.git
cd hello-agents
pip install -e .[all]
```

#### 🔧 环境配置

创建 `.env` 文件：
```bash
# 模型名称
LLM_MODEL_ID=your-model-name

# API密钥
LLM_API_KEY=your-api-key-here

# 服务地址
LLM_BASE_URL=your-api-base-url
```

> 📖 详细安装指南请参考 [CONFIGURATION.md](https://github.com/jjyaoao/HelloAgents/blob/main/docs/tutorials/CONFIGURATION.md)

### 基本使用

```python
from hello_agents import SimpleAgent, HelloAgentsLLM

# 创建LLM实例 - 框架自动检测provider
llm = HelloAgentsLLM()

# 或手动指定provider（可选）
# llm = HelloAgentsLLM(provider="modelscope")

# 创建SimpleAgent
agent = SimpleAgent(
    name="AI助手",
    llm=llm,
    system_prompt="你是一个有用的AI助手"
)

# 开始对话
response = agent.run("你好！请介绍一下自己")
print(response)

# 流式对话
print("助手: ", end="", flush=True)
for chunk in agent.stream_run("什么是人工智能？"):
    print(chunk, end="", flush=True)
print()

# 检查自动检测结果
print(f"自动检测的provider: {llm.provider}")
```

### 🌐 浏览器界面（本地工作台）

项目提供基于 Gradio 的本地浏览器工作台 `app.py`，支持基础对话、计算助手、ReAct、规划求解和反思优化五种模式。智能体构建与会话管理位于 `agent_service.py`，`app.py` 仅负责前端展示；等待模型响应时会实时显示已等待秒数，最终回复末尾也会标注本次思考总耗时。

```bash
# 确保 .env 中已配置 LLM_MODEL_ID、LLM_API_KEY、LLM_BASE_URL
uv run --extra evaluation python -X utf8 app.py
```

启动后在浏览器中打开 <http://127.0.0.1:7860>。如需修改监听地址或端口，可设置 `HELLOAGENTS_WEB_HOST` 与 `HELLOAGENTS_WEB_PORT`。

#### 🧭 求职复盘模块

原有 Agent 对话工作台保持不变；从同一个入口启动后，在页面顶部的 **“求职复盘”** 标签页进入即可使用，无需另建项目或修改默认端口。

```bash
# 与原有 Agent 对话共用同一个入口和 .env
uv run --extra evaluation python -X utf8 app.py
# 或使用当前虚拟环境
python -X utf8 app.py
```

求职复盘包含 8 个二级页签：**新增投递、抽取确认、投递列表、需求解读与自评、归类分析、面试复盘、简历版本与漏斗、设置**。典型流程：

1. 在“新增投递”粘贴原始 JD 原文，填写公司、岗位、投递日期、渠道、HR 反应与匿名简历版本；可选择“保存并解析 JD（模型）”或“仅保存投递”。
2. 在“抽取确认”核对每个原文片段的去向、身份条件、四类能力项、要求组、岗位信号和噪音；可展开 JSON 编辑区拆分/合并/修改/删除/补充，保存时由 Python 重新校验原文连续子串与偏移，并重算必选/加分、权重和任选关系。确认岗位大类后才会进入跨 JD 统计。
3. 在“需求解读与自评”由你亲自逐组标记“有证据 / 不确定 / 暂不具备 / 未检查”。系统不读取简历，也不根据简历判断匹配度；未检查不会当作暂不具备。
4. 在“投递列表”追加 HR 反应事件和备注（保留完整时间线）、维护中断/暂停原因；删除投递前会显示会影响的事件、要求组、能力项和面试记录数量。
5. 同一岗位大类至少 20 条“抽取已确认 + 大类已确认且非未分类”的有效记录后，“归类分析”才展示能力簇需求/缺口排名和“反复缺”结论；默认“反复缺”指至少 3 份不同 JD 标为暂不具备（可在“设置”中修改阈值）。不足 20 条时只显示样本进度，不生成排名或跨 JD 结论。
6. 在“面试复盘”记录多轮面试、粘贴文字笔记并调用模型抽取，或手工编辑结构化 JSON；“设置”可维护引擎别名表、岗位大类、HR 状态选项和能力簇确认快照版本。

**模型配置**：完全复用项目根目录 `.env` 和现有 `HelloAgentsLLM` 配置，包括 `LLM_MODEL_ID`、`LLM_API_KEY`、`LLM_BASE_URL`、`LLM_TIMEOUT`。求职复盘通过共享的 `model_adapter` 调用模型，前端不直接调用模型；模型未配置、超时或输出校验失败时会保留已保存数据并显示中文错误，仍可手工录入和修改。认证密钥不会显示在界面、日志或数据库中。结构化 JSON 调用（JD 抽取、面试笔记抽取、聚类解释等）沿用同一 Provider、Model、Base URL 与认证配置，但单次请求保底超时为 300 秒（若 `.env` 中 `LLM_TIMEOUT` 更大则采用较大值）并关闭 SDK 自动重试，避免长推理请求在 60 秒被截断后重复等待；普通 Agent 对话仍按 `LLM_TIMEOUT` 生效。

**数据保存与清理**：

- 默认 SQLite 数据库位于项目根目录的 `data/helloagents_jobs.db`，首次启动自动建表、迁移并写入字典种子；WAL/SHM 文件位于同目录。
- 可通过环境变量 `HELLOAGENTS_JOBS_DB` 指定其他数据库文件路径。
- 所有日期与时间使用 `Asia/Shanghai`；每次操作使用独立连接和事务，支持 WAL，避免 Gradio 并发回调锁冲突。
- 如需清空本地数据：先停止 `app.py` 服务，再删除 `data/helloagents_jobs.db` 及同目录的 `helloagents_jobs.db-wal`、`helloagents_jobs.db-shm` 文件（或 `HELLOAGENTS_JOBS_DB` 指向的文件）。`data/`、`*.db`、`*.db-wal`、`*.db-shm` 与 `.env` 已在 `.gitignore` 中忽略，不要将本地数据库或密钥提交到 Git。

**隐私与部署边界**：

- 本模块不提供简历上传、解析或正文存储；`resume_versions` 只保存匿名版本标签、目标大类、声明的重点能力和备注，不包含简历正文、附件或截图。面试复盘只处理用户输入的文字笔记，不保存录音、视频或完整转写。
- 不自动抓取招聘平台、不自动投递、不联系 HR；输入仅来自用户粘贴的 JD 原文和手工记录。
- 这是单用户本地工具：SQLite 数据库本身没有账号和访问控制。若公开部署或多人共享，必须放在带身份验证的反向代理/访问控制之后，并自行评估个人求职数据的隐私与合规要求；不要直接暴露端口到公网。
- 归因统计仅基于匿名版本标签、声明主题与投递计数做描述性关联；样本不足时会显示分母并提示“样本不足，仅展示描述性关联”，不代表读过简历或存在因果关系。

**测试**：

```bash
python -m unittest discover -s tests -v
```

自动化测试基于 `unittest`，求职复盘用例使用内存 SQLite；模型调用均以 mock 替代，不依赖网络或真实密钥。

## 🤖 Agent范式详解

### 1. ReActAgent - 推理与行动结合

适用场景：需要外部信息、工具调用的任务

```python
from hello_agents import ReActAgent, ToolRegistry, search, calculate

# 创建工具注册表
tool_registry = ToolRegistry()
tool_registry.register_function("search", "网页搜索工具", search)
tool_registry.register_function("calculate", "数学计算工具", calculate)

# 创建ReAct Agent
react_agent = ReActAgent(
    name="研究助手",
    llm=llm,
    tool_registry=tool_registry,
    max_steps=5
)

# 执行需要工具的任务
result = react_agent.run("搜索最新的GPT-4发展情况，并计算其参数量相比GPT-3的增长倍数")
```

### 2. ReflectionAgent - 自我反思与迭代优化

适用场景：代码生成、文档写作等需要迭代优化的任务

```python
from hello_agents import ReflectionAgent

# 创建Reflection Agent
reflection_agent = ReflectionAgent(
    name="代码专家",
    llm=llm,
    max_iterations=3
)

# 生成并优化代码
code = reflection_agent.run("编写一个高效的素数筛选算法，要求时间复杂度尽可能低")
print(f"最终代码:\n{code}")
```

### 3. PlanAndSolveAgent - 分解规划与逐步执行

适用场景：复杂多步骤问题、数学应用题、逻辑推理

```python
from hello_agents import PlanAndSolveAgent

# 创建Plan and Solve Agent
plan_agent = PlanAndSolveAgent(name="问题解决专家", llm=llm)

# 解决复杂问题
problem = """
一家公司第一年营收100万，第二年增长20%，第三年增长15%。
如果每年的成本是营收的70%，请计算三年的总利润。
"""
answer = plan_agent.run(problem)
```

## 🛠️ 工具系统

HelloAgents提供了完整的工具生态系统：

### 内置工具

```python
from hello_agents import ToolRegistry, SearchTool, CalculatorTool

# 方式1：使用Tool对象（推荐）
registry = ToolRegistry()
registry.register_tool(SearchTool())
registry.register_tool(CalculatorTool())

# 方式2：直接注册函数（简便）
def my_tool(input_text: str) -> str:
    return f"处理结果: {input_text}"

registry.register_function("my_tool", "自定义工具描述", my_tool)
```

### 目前支持的工具

- **🔍 SearchTool**: 网页搜索（支持Tavily、SerpApi、模拟搜索）
- **🧮 CalculatorTool**: 数学计算（支持复杂表达式和数学函数）
- **🔧 自定义工具**: 支持任意Python函数注册为工具

## ⚙️ 配置详解

HelloAgents支持灵活的配置方式，**参数优先，环境变量兜底**：

### 🎯 统一配置格式（推荐）

编辑 `.env` 文件，配置你的API密钥。

只需配置4个环境变量，框架自动检测provider：

```env
LLM_MODEL_ID=your-model-id
LLM_API_KEY=ms-your_api_key_here
LLM_BASE_URL=your-api-base-url
LLM_TIMEOUT=60
```

```python
# 自动检测provider
llm = HelloAgentsLLM()  # 框架自动检测为modelscope
print(f"检测到的provider: {llm.provider}")
```

> 💡 **智能检测**: 框架会根据API密钥格式和Base URL自动选择合适的provider

### 支持的LLM提供商

| 提供商 | 自动检测 | 专用环境变量 | 统一配置示例 |
|--------|----------|-------------|-------------|
| **ModelScope** | ✅ | `MODELSCOPE_API_KEY` | `LLM_API_KEY=ms-xxx...` |
| **OpenAI** | ✅ | `OPENAI_API_KEY` | `LLM_API_KEY=sk-xxx...` |
| **DeepSeek** | ✅ | `DEEPSEEK_API_KEY` | `LLM_BASE_URL=api.deepseek.com` |
| **通义千问** | ✅ | `DASHSCOPE_API_KEY` | `LLM_BASE_URL=dashscope.aliyuncs.com` |
| **月之暗面 Kimi** | ✅ | `KIMI_API_KEY` | `LLM_BASE_URL=api.moonshot.cn` |
| **智谱AI GLM** | ✅ | `ZHIPU_API_KEY` | `LLM_BASE_URL=open.bigmodel.cn` |
| **Ollama** | ✅ | `OLLAMA_API_KEY` | `LLM_BASE_URL=localhost:11434` |
| **vLLM** | ✅ | `VLLM_API_KEY` | `LLM_BASE_URL=localhost:8000` |
| **其他本地部署** | ✅ | - | `LLM_BASE_URL=localhost:PORT` |


## 🎮 完整示例

运行完整的交互式演示：

```bash
python examples/chapter07_basic_setup.py
```

这个示例包含：
- ✅ 四种Agent范式的演示
- ✅ 工具系统的使用
- ✅ 交互式Agent选择
- ✅ 流式响应体验

## 🏗️ 项目结构

```
hello-agents/
├── hello_agents/           # 主包
│   ├── core/              # 核心组件
│   │   ├── llm.py         # LLM抽象层
│   │   ├── agent.py       # Agent基类
│   │   └── ...
│   ├── agents/            # Agent实现
│   │   ├── simple.py      # SimpleAgent
│   │   ├── react_agent.py # ReActAgent
│   │   └── ...
│   └── tools/             # 工具系统
│       ├── registry.py    # 工具注册表
│       └── builtin/       # 内置工具
├── examples/              # 示例代码
└── tests/                 # 测试用例
```

## 🤝 贡献

欢迎贡献代码！请遵循以下步骤：

1. Fork 本仓库
2. 创建特性分支 (`git checkout -b feature/AmazingFeature`)
3. 提交更改 (`git commit -m 'Add some AmazingFeature'`)
4. 推送到分支 (`git push origin feature/AmazingFeature`)
5. 开启 Pull Request

## 📄 许可证

本项目采用 [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) 许可证 - 查看 [LICENSE](LICENSE) 文件了解详情。

**许可证要点**：
- ✅ **署名** (Attribution): 使用时需要注明原作者
- ✅ **相同方式共享** (ShareAlike): 修改后的作品需使用相同许可证
- ⚠️ **非商业性使用** (NonCommercial): 不得用于商业目的

如需商业使用，请联系项目维护者获取授权。

## 🙏 致谢

- 感谢 [Datawhale](https://github.com/datawhalechina) 提供的优秀开源教程
- 感谢 [Hello-Agents 教程](https://github.com/datawhalechina/hello-agents) 的所有贡献者
- 感谢所有为智能体技术发展做出贡献的研究者和开发者

## 📚 文档资源

### 📋 API文档
- **[LLM接口](./docs/api/core/llm.md)** - 统一LLM接口
- **[Agent系统](./docs/api/agents/index.md)** - 经典Agent范式
- **[工具系统](./docs/api/tools/index.md)** - 工具注册和自定义开发

### 📖 教程指南
- **[配置指南](./docs/tutorials/CONFIGURATION.md)** - 详细的配置说明
- **[本地部署指南](./docs/tutorials/LOCAL_DEPLOYMENT_GUIDE.md)** - Ollama、vLLM部署
- **[Datawhale Hello-Agents 教程](https://github.com/datawhalechina/hello-agents)** - 原版教程

### 示例代码

- **[快速开始](./examples/chapter07_basic_setup.py)** - 立即体验

---

<div align="center">

**HelloAgents** - 让智能体开发变得简单而强大 🚀
</div>


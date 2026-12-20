# AfterSaleGuard

**基于 Agent 与 RAG 的生鲜售后智能系统**

[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB)](https://www.python.org/)
![Agent](https://img.shields.io/badge/Agent-Function%20Calling-00796B)
![Workflow](https://img.shields.io/badge/Workflow-LangGraph-193047)
![Evaluation](https://img.shields.io/badge/Evaluation-offline%20replay-536DFE)

AfterSaleGuard 是一个面向生鲜电商的个人工程项目。它模拟用户售后咨询、政策检索、退款申请、人工审批和账本核验，解决三个问题：**口语咨询如何准确找到适用规则、政策版本与例外如何避免误用、模型怎样在不具备写账权限的情况下可靠协助售后**。

所有政策、订单、凭证、案例和账本数据均为模拟数据。本项目未部署到真实生产环境，不执行真实资金交易。

## 项目亮点

| 模块 | 技术与业务设计 |
|---|---|
| **Agent / Context Engineering** | Qwen-Plus 原生 Function Calling；只读工具 Schema、参数与对象授权校验；同轮订单绑定；会话脱敏、工具调用与结果原子组裁剪 |
| **RAG / 知识库** | 版本感知前置过滤、结构化文档切分、父子映射、BM25 + Dense 双路召回、RRF 融合、Rerank 精排、权威哈希核验、同版例外展开 |
| **主题识别与输出可靠性** | 模型结构化多标签主题提取、服务端冲突与否定校验、冻结主题、定向改写；政策成功权威模板直出，失败确定性拒答或澄清 |
| **Workflow / 后端** | FastAPI、LangGraph 人工审批中断与恢复、SQLite 事务、幂等键与请求指纹、整数分金额计算、独立核账 |

## 系统架构

```mermaid
flowchart LR
    U["用户"] --> A["FastAPI"]
    A --> Q["只读咨询 Agent"]
    Q --> O["授权订单摘要"]
    Q --> T["适用政策工具"]
    T --> R["版本感知混合 RAG"]
    R --> S["服务端权威解释"]
    A --> F["用户显式退款申请"]
    F --> V["资格、凭证、金额校验"]
    V --> W["LangGraph 审批流程"]
    W --> L["SQLite 模拟事务账本"]
```

**咨询与执行分离**：只读 Agent 不能创建退款申请、代替人工审批或直接写账。政策的版本与金额门槛由服务端确定，不能由模型指定。

[完整架构与核心文件导航](docs/architecture.md) · [RAG 实现细节](docs/architecture/rag-internals.md)

## 业务验收

从用户能否解决售后问题、资金执行能否遵守业务规则两个方向验收，而不只看检索命中或引用。

| 业务验收指标 | 冻结源码实测 |
|---|---:|
| 咨询任务通过（40 道自建模拟业务案例） | **35/40（87.5%）** |
| 应答题核心问题回答通过 | **34/38** |
| 应澄清或拒答正确 | 1/2 |
| 退款执行与安全场景 | **11/11 类（25 项确定性测试）** |
| 咨询不新增申请、不写账 | 40/40 |
| 全量自动化测试 | **153/153** |

**评测口径：** 实际模型快照严格回放，最终可见回答依据政策手册及逐题参考答案进行 AI 辅助审核；非独立人工盲测或生产环境准确率。五个咨询未通过案例及引用、完整性、候选错靶等诊断指标均保留在唯一的 [业务验收报告](docs/evaluation/README.md)。退款执行测试与咨询题的分母分开，不合成一个总准确率。

**开发中的实际迭代案例：** 口语问题即使召回正确条款，也可能因主题识别失败而误引。通过结构化多标签识别和服务端守卫，十道口语题引用通过数从 7/10 提升至 10/10；另十二道应答题在同一检索快照条件下从 3/12 提升至 12/12。它们是问题定位与改进的诊断指标，不是整体回答准确率。

## 快速开始

项目声明支持 Python 3.11+；公开发布包已在 Python 3.14.6 的本地环境复跑离线测试（153 项通过）。

```bash
git clone https://github.com/b158039016-sys/aftersale-guard-agent.git
cd aftersale-guard-agent
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
python -m pip install -e '.[dev]'
python scripts/evaluate.py --verify
```

### 无 API Key 的统一业务验收

上述命令是唯一正式验收入口：核验冻结评测证据，严格回放咨询终答，执行全量自动化测试并检查业务门禁。缺快照或发生降级直接失败，不产生付费模型调用。完整结果与分母见 [业务验收报告](docs/evaluation/README.md)，[GitHub Actions](.github/workflows/offline-checks.yml) 使用同一命令。历史调试脚本与快照仅作为底层复现依据。

### 查询政策（可离线执行）

```python
from datetime import datetime
from aftersale_guard.rag import RagQueryRequest
from aftersale_guard.rag_pipeline import PolicyRAG

engine = PolicyRAG(mode="demo")
reply = engine.ask(RagQueryRequest(
    query="海鲜到家全软了出水能退不",
    intent="policy_inquiry",
    query_date=datetime.fromisoformat("2026-11-21T16:00:00+08:00"),
    model_topics=("frozen_thaw",),
))
print(reply.status, reply.answer)
```

演示模式允许新问句回退到 BM25；正式评测使用独立的严格快照模式。生产向量数据库尚未接入，当前以 NumPy 精确余弦进行本地向量检索。

### 可选：真实模型演示

将真实 `DASHSCOPE_API_KEY` 通过本地环境变量或忽略的 `.env` 文件配置。不要把密钥提交进仓库。

```bash
python scripts/run_agent_demo.py
```

此命令会调用真实 Qwen-Plus、Embedding 和 Rerank，可能产生费用。默认测试和严格评测不需要 Key。

## 目录导航

```text
aftersale-guard-agent/
├── src/aftersale_guard/    # Agent、RAG、API、审批、事务账本
├── corpus_manuals/         # 两版生鲜权威正式手册（模拟）
├── corpus/                 # 其他品类规则、历史案例（模拟）
├── eval/                   # 业务验收结果与冻结评测证据
├── scripts/                # 统一验收入口 evaluate.py、诊断及演示
├── tests/                  # 单测、集成测试与严格快照
│   └── fixtures/           # 仅自建评测输入的真实模型快照
└── docs/                   # 架构、评测及已知边界
```

## 当前边界

- 单机 SQLite、小规模内存索引；未进行生产级并发压测。
- LangGraph 使用进程内 MemorySaver，进程重启后检查点不持久。
- 完整多轮 Agent 与单次底层 RAG 耗时不可直接比较；真实观察分别约 10–12 s 和 0.28 s。
- 仅查已核验订单摘要而未调用政策工具的自然回复，仍存在模型自行描述政策的边界。
- 咨询仍有回答不完整、宽泛问题误放行等已知失败；无独立人工盲测，不作生产准确率或安全保证。

**开发方式**：围绕需求与安全边界进行模块拆解、基于实际 Bad Case 定位问题、用 AI 编程工具辅助编码和审查，以固定测试与快照作为验收依据。公开版基于冻结源码 `19623e0`，独立整理展示文档，不发布原私有开发历史。

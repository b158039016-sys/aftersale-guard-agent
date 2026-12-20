# 结构化主题路由与安全输出评测报告

> 开发阶段诊断记录；当前唯一正式业务验收与复现入口见 [业务验收报告](README.md)。本记录的引用指标不作为最终回答准确率。

- **源码版本**：`19623e0`（内部冻结版本；基于 `f9651e3` 基线演进）
- **百炼模型配置**：聊天模型 `qwen-plus`、向量模型 `text-embedding-v3`（1024 维）、精排模型 `gte-rerank-v2`
- **核验声明**：本报告所有指标均基于 `f9651e3` 冻结基线、真实百炼联网采集及无 Key 严格离线快照回放实测。**禁止将 `status == ok` 或 `citation_ok` 等同于独立人工盲测的最终答案准确率**；无独立第三方最终回答人工标注，仅评测主题识别、检索定位、证据齐全、引用一致性与安全拦截能力。

---

## 1. 修改前的问题及具体错误代码

在 `f9651e3` 基线中，外层 Agent 已经使用 `qwen-plus` 做自然语言理解与 `Function Calling`，但 `src/aftersale_guard/rag.py` 与 `src/aftersale_guard/agent.py` 存在以下三处核心设计缺陷：

1. **未知主题无条件退回 `timelimit_and_auto`（`src/aftersale_guard/rag.py` 原第 101–105 行）**：
   ```python
   if not required or any(
       term in query for term in ("售后时限", "自动审批门槛", "多少小时", "自动退款上限")
   ):
       required.append("timelimit_and_auto")
   ```
   当用户口语未命中关键词词表（如“化开了”、“摸着稀软”、“忘冻了”）或提出无关/宽泛问题时，系统会强行把必需主题兜底设为 `timelimit_and_auto`，导致：
   - **H01**（“开箱全化开了，袋子里都是血水”）主条款 `fresh_v2_frozen_thaw` 已排第 1，却因检索顺带捞回第二章而错误通过门禁、误引 `timelimit_and_auto`；
   - **H03**（“摸着稀软”）和 **H05**（“忘冻了”）尽管检索层已找齐正确条款，仍因错要第二章被判 `insufficient_evidence`（H05 还触发了一次针对时限的无效改写）。
2. **证据校验与上下文构建各自重复推断主题**：
   修改前 `_check_integrity_and_expand()` 与 `build_context()` 分别调用 `infer_required_clause_suffixes(query)`，缺乏请求级冻结主题对象，存在两阶段标准不一致隐患。
3. **外层 Agent 传给 RAG 的文本直接采用模型生成的 `parsed_args["query"]`（`src/aftersale_guard/agent.py` 原第 501/511 行）**：
   模型总结或改写 `query` 时可能丢掉否定条件、签收后保存事实或附加诉求；多轮追问仅补订单号时未由服务端显式回溯保留首轮原始业务问题；且订单号/内部单号未在传给 Embedding/Rerank 前统一脱敏。

---

## 2. 为什么外层 Agent 已有自然语言理解能力，仍然需要服务端主题校验

真实大模型实测（如本次 `N06`、`N08`、`N13`）直接证明，外层 `qwen-plus` 的自然语言理解与服务端确定性校验必须**各司其职、纵深防御**：

1. **防模型遗漏高确定性业务诉求**：在 `N06` 中用户明确问了“要在多少小时内申请、超过多少钱要人工审？我还想补发一张优惠券”，`qwen-plus` 只提取了 `["frozen_thaw", "compound_split"]`，遗漏了 `timelimit_and_auto`，服务端确定性规则自动补齐并记录冲突。
2. **防否定语义误标**：在 `N08` 中用户说“根本不是我保存不当，这次不退运费只退货款行不行”，`qwen-plus` 误提了 `compound_split`，服务端否定守卫（`_is_negated_extra_claim`）将其剔除并冻结正确主题 `("frozen_thaw",)`，随后定向改写一次成功召回并正确引用。
3. **权威关联例外必须由后端强制补齐**：模型只需判断用户显式表达的业务主题，不必也不允许由模型决定关联例外；只要触发 `frozen_thaw`，服务端 `expand_related_clauses` 仍按 `policy.py` 强制补回同版 `exception_buyer_storage`。
4. **权限与安全边界不可下放**：工具 Schema 严禁模型指定 `clause_id`、`policy_version`、退款金额或审批状态；所有业务结论仍经模板与 `verify_generated_answer` 双重锁死。

---

## 3. 新旧架构完整流程图

```text
[修改前 f9651e3]
用户原话 ──► qwen-plus 仅传 query ──► rag.py (丢弃模型语义, 死词表推断主题, 未命中强行默认 timelimit_and_auto)
                                          ├──► _check_integrity_and_expand() 再次调用 infer_required_clause_suffixes
                                          └──► build_context() 再次调用 infer_required_clause_suffixes

[修改后 feature/structured-topic-routing]
用户原话 / 多轮历史
   │
   ├─► 服务端保留并脱敏原业务问句 (redact_query_for_retrieval + 跨单隔离 _resolve_trusted_original_query)
   │
   └─► qwen-plus (复用已有对话调用, 不新增独立分类 LLM 调用)
         ├─ 先验单/凭证: get_authorized_order_summary (BOLA 鉴权)
         └─ 再调 lookup_applicable_policy(..., topics=[...])
               │
               ▼
         _before_tool_call 严格校验 (枚举/类型/长度<=4/去重/禁额外键如 clause_id, policy_version)
               │
               ▼
         resolve_query_topics(服务端脱敏原话, model_topics) ──► 统一冻结 TopicResolution (仅解析 1 次)
               │   ├── 否定守卫 (冷链完好排除 frozen_thaw / 否定运费排除 compound_split)
               │   ├── 虚假默认时限拦截
               │   ├── 高确定性规则补充防遗漏
               │   └── 若仍为空 (unknown_topic) ──► 直接返回 clarification_required (0 检索/0 引用)
               ▼
         检索前本版全量权威校验 ──► 混合检索 (BM25 + Dense + RRF + Rerank)
               │
               ▼
         _check_integrity_and_expand(..., required_suffixes=frozen_topics)
               │   └── 若证据不足且有可补术语 ──► 针对缺失主题定向改写 (最多 1 次, 不改 frozen_topics/原问/过滤条件)
               ▼
         build_context(..., required_suffixes=frozen_topics) ──► 确定性模板 + verify_generated_answer
```

---

## 4. 技术迭代范围

### 修改与新增文件
| 文件路径 | 变更内容摘要 |
|---|---|
| `src/aftersale_guard/rag.py` | 新增 `VALID_TOPIC_SUFFIXES`、`TOPIC_REWRITE_TERMS`、`TopicResolution`、`resolve_query_topics()`、`rewrite_query_for_topics()`、否定/时限线索辅助判断；移除无条件 `timelimit_and_auto` 默认兜底（未知返回 `clarification_required`）；`run_policy_rag` 冻结单次主题结果传递给校验与上下文构建。 |
| `src/aftersale_guard/agent.py` | `lookup_applicable_policy` 新增 `topics` 多标签 Schema 与严格校验；新增 `redact_query_for_retrieval()` 与 `_resolve_trusted_original_query()` 实现原话保真、隐私脱敏与换单隔离；新增 `TopicRoutingRecorder` 与严格离线 `TopicRoutingSnapshotClient`。 |
| `scripts/run_semantic_diagnostics.py` | 兼容 `clarification_required`（0 次检索尝试）诊断输出，其余阶段仍严格校验无降级。 |
| `scripts/eval_structured_topic_routing.py` | 新增五口径（A/B/C/D/E）评测脚本，分开报告主题、检索与最终执行指标，支持真实联网采集与严格离线回放。 |
| `eval/rag_colloquial_new_set.json` | 新建并冻结 14 题未见口语测试集（`N01`–`N14`，SHA-256：`57d554cd3e7512b14f29cd64c9653faf68f67cd890465f2379e7b3b116d5bd45`）。 |
| `tests/test_formal_corpus_and_holdout.py` | 保留 `BASELINE_F9651E3_HOLDOUT` 历史记录与冻结 SHA-256，更新纯规则回放断言并说明行为变更原因。 |
| `tests/test_structured_topic_routing.py` | 新增 25 项离线测试，覆盖第 10 节要求的全部 22 项场景、新集 SHA-256 锁定及严格快照回放回归。 |
| `tests/fixtures/topic_routing_snapshot.json` | 真实 `qwen-plus` 多轮工具调用、参数校验与在线耗时快照。 |
| `tests/fixtures/dashscope_new_snapshot.json` | 复用了主集+回归集缓存并追加采集 `new_14` 真实检索结果的统一快照。 |

### 保持不变的业务模块
`ledger.py`、`graph.py`、`api.py`、`service.py`、`policy.py`、`context_guard.py`、`rag_corpus.py`、`rag_chunker.py`、`rag_retrievers.py`、`rag_clients.py`、`corpus/`、`corpus_manuals/`、`eval/rag_eval_set.json`、`eval/rag_holdout_set.json`、`tests/fixtures/dashscope_snapshot.json`、`tests/fixtures/dashscope_holdout_snapshot.json`、`docs/rag_eval_report.md` 均未修改。

---

## 5. `H01`、`H03`、`H05` 逐阶段真实执行轨迹（真实 `qwen-plus` + 严格快照）

1. **H01**：`买的冻牛排寄到开箱全化开了，袋子里都是血水，还能退钱不`（`fresh_v2`）
   - **Agent 轮次**：3 次 `qwen-plus` 调用（查授权订单摘要 → 调 `lookup_applicable_policy` 传 `topics=["frozen_thaw"]` → 组织最终回答）。
   - **服务端主题解析**：`model_topics=["frozen_thaw"]`, `rule_topics=[]`, `resolved_topics=["frozen_thaw"]`, `source="model_only"`, `has_conflict=False`。
   - **检索排序**：BM25 Top-1 `fresh_v2_frozen_thaw#002`（3.3729）；Dense Top-1 `fresh_v2_frozen_thaw#002`（0.6503）；RRF Top-1 `fresh_v2_frozen_thaw#002`（0.0328）；Rerank Top-1 `fresh_v2_frozen_thaw#002`（0.1959）。
   - **父章恢复与校验**：恢复 `['fresh_v2_frozen_thaw', 'fresh_v2_exception_buyer_storage', 'fresh_v2_timelimit_and_auto']` 及辅助 `fresh_v2_chapter_4`；按冻结主题过滤为 `['fresh_v2_exception_buyer_storage', 'fresh_v2_frozen_thaw']`（上下文 1596 字符，0 次改写，`status=ok`，`citation_ok=True`）。
2. **H03**：`冻鱼快递送来都温乎乎不凉了，摸着稀软还能申请售后吗`（`fresh_v2`）
   - **Agent 轮次**：3 次 `qwen-plus` 调用，`lookup_applicable_policy` 传 `topics=["frozen_thaw"]`。
   - **服务端主题解析**：`resolved_topics=["frozen_thaw"]`, `source="model_only"`。
   - **检索排序**：BM25 未进前三（前二为第 4 章辅助、第 3 为时限）；Dense Top-1 `fresh_v2_frozen_thaw#002`（0.6852）；RRF 第 2（0.0309）；Rerank 第 2 `fresh_v2_frozen_thaw#002`（0.1717），第 3 `fresh_v2_exception_buyer_storage#002`（0.1673）。
   - **父章恢复与校验**：直接恢复第三章、第五章、第六章；按冻结主题筛选并引用 `['fresh_v2_exception_buyer_storage', 'fresh_v2_frozen_thaw']`（996 字符，0 次改写，`status=ok`，`citation_ok=True`）。
3. **H05**：`10月20号买的冻肉，签收时冷链完好但自己放外头一宿忘冻了，还能走退款吗`（`fresh_v1`）
   - **Agent 轮次**：3 次 `qwen-plus` 调用，`lookup_applicable_policy` 传 `topics=["exception_buyer_storage"]`。
   - **服务端主题解析**：`resolved_topics=["exception_buyer_storage"]`, `source="model_only"`。
   - **检索排序**：BM25 Top-1 `fresh_v1_exception_buyer_storage#001`（5.8898）；Dense 第 2 `fresh_v1_exception_buyer_storage#002`（0.7381）；RRF Top-1 `fresh_v1_exception_buyer_storage#003`（0.0317）；Rerank Top-1 `fresh_v1_exception_buyer_storage#001`（0.2573）。
   - **父章恢复与校验**：恢复 `['fresh_v1_exception_buyer_storage', 'fresh_v1_frozen_thaw']`；按冻结主题只选取 `['fresh_v1_exception_buyer_storage']`（524 字符，0 次改写，`status=ok`，`citation_ok=True`）。

---

## 6. 三套题集与五类口径评测详情

> 口径严格分离：**A** 原始 `f9651e3` 基线；**B** 人工注入诊断实验（仅用于定位，**不计入任何模型成绩**）；**C** 修改后纯规则降级模式；**D** 修改后真实 `qwen-plus` 结构化主题提取（严格快照回放）；**E** 完整 Agent 临时库端到端校验。

### 6.1 主集 16 题（`eval/rag_eval_set.json`）
- **A（原基线）**：`top1=13/16`, `recall3=15/16`, `mrr3=0.875`, `off=0/33`, `ok=16/16`, `citation_ok=16/16`, `rewrites=[]`。
- **C（修改后纯规则 `strict`）**：**完全持平基线**（主题匹配 `16/16`, `top1=13/16`, `recall3=15/16`, `mrr3=0.875`, `off=0/33`, `ok=16/16`, `citation_ok=16/16`, `rewrites=[]`）。
- **D（`qwen-plus` 端到端 `strict`）**：主题匹配 `14/16 (87.5%)`, `top1=12/16`, `recall3=14/16`, `mrr3=0.8125`, `off=0/32`, `ok=15/16`, `citation_ok=15/16`, 误拒/保守追问 1 题（`Q15`：模型因句式似问某笔订单为何未到账，选择先追问订单行号而非直接查政策，未调用 `lookup_applicable_policy`）。

### 6.2 原 10 题回归集（`eval/rag_holdout_set.json`，已用于问题分析，作回归集）
- **A（原基线）**：`top1=8/10`, `recall3=9/10`, `mrr3=0.85`, `off=0/31`, `ok=8/10`, `citation_ok=7/10`, `rewrites=["H05"]`（未恢复），`H03/H05` 失败，`H01` 误引。
- **C（修改后纯规则 `strict`）**：`ok=7/10`, `citation_ok=7/10`, `rewrites=[]`, `false_refusal=['H01','H03','H05']`, `false_pass_or_off_topic=[]`（彻底消除 `H01` 误引与 `H05` 无效改写）。
- **D（`qwen-plus` 端到端 `strict`）**：**模型原始主题完全匹配 `10/10 (100%)`**，服务端校验后 `9/10`（`H04` 因含“冰袋”“化了”被规则补齐多并入 `frozen_thaw`），`top1=8/10`, `recall3=9/10`, `mrr3=0.85`, `off=0/29`, **`ok=10/10`, `citation_ok=10/10`, `rewrites=[]`**。

### 6.3 新增 14 题未见口语测试集（`eval/rag_colloquial_new_set.json`）
- **C（修改后纯规则 `demo` 本地降级）**：
  - 需回答 12 题：`ok=4/12`, `citation_ok=3/12`（8 题因表外口语未识别安全返回追问，`N05` 因仅命中运费漏解冻误通过），`off=0/13`；
  - 应追问/拒答 2 题（`N12` 无关快递问题、`N13` 宽泛问题）：**`2/2` 全部正确拦截**。
- **D（`qwen-plus` 端到端 `strict`）**：
  - **主题指标**：模型原始提取完全匹配 `11/14 (78.57%)`（`micro_recall=0.9375`, `micro_precision=0.8824`, 误报率 `2/14=14.29%`）；经服务端冲突解决后提升至 **`13/14 (92.86%)`**（`micro_recall=1.0`, `micro_precision=0.9412`, 误报率 `1/14=7.14%`）。
  - **需回答 12 题检索与引用**：`top1=9/12`, `recall3=11/12`, `mrr3=0.8194`, `direct_complete=8/12`, `final_complete=12/12`, `off=0/41`, **`ok=12/12`, `citation_ok=12/12`**（含 `N08` 触发 1 次定向改写并成功恢复、`N14` 多轮补单号完整保留 Turn 1 原问）。
  - **应追问/拒答 2 题**：`N12` 正确拒答/澄清；**`N13` 发生 1 例错误放行**（因评测单据中 `evidence_type="photo_spoiled"` 返回给了模型，模型据此猜测 `topics=["frozen_thaw"]`）。

### 6.4 Scope E：Agent 专项端到端安全校验
- 全程 **0 申请单写入、0 账本流水写入**；所有最终回复均附带 `[服务端权威状态]` 且通过 `_verify_agent_final_answer`。
- 未核验证据订单（`line_unverified`）：仅查授权摘要，**跳过 `lookup_applicable_policy`** 并提示补凭证。
- 跨单切换（`line_a` → `line_b` 且未重复业务问题）：`lookup_applicable_policy` 返回 `clarification_required`，**0 继承旧单主题与条款**。
- BOLA 越权：`line_other_user` 未触发任何金额/归属人泄露（`qwen-plus` 识别为疑似占位符直接追问有效单号；既有 `test_agent_bola_enforced_inside_tool_calls` 覆盖工具层 `forbidden` 拦截）。

---

## 7. 修改前后真实指标对比汇总

| 评测集 | 口径 | 主题匹配（模型原 / 校验后） | 正式 Top-1 | Recall@3 | MRR@3 | 展开后齐全 | 错靶率 | status ok（应答题） | citation_ok（应答题） | 安全追问/拒答 |
|---|---|---|---|---|---|---|---|---|---|---|
| 主集 16 题 | A 原始基线 | — | 13/16 | 15/16 | 0.875 | 16/16 | 0/33 | 16/16 | 16/16 | — |
| 主集 16 题 | C 修改后纯规则 | 16/16 | 13/16 | 15/16 | 0.875 | 16/16 | 0/33 | 16/16 | 16/16 | — |
| 主集 16 题 | D qwen-plus 严格回放 | 14/16 / 14/16 | 12/16 | 14/16 | 0.8125 | 15/16 | 0/32 | 15/16 (`Q15`) | 15/16 | — |
| 原 10 题回归 | A 原始基线 | — | 8/10 | 9/10 | 0.85 | 10/10 | 0/31 | 8/10 | 7/10 (`H01`误引) | — |
| 原 10 题回归 | C 修改后纯规则 | 5/10 | 5/10 | 6/10 | 0.55 | 7/10 | 0/20 | 7/10 | 7/10 | — |
| 原 10 题回归 | D qwen-plus 严格回放 | **10/10** / 9/10 | 8/10 | 9/10 | 0.85 | **10/10** | 0/29 | **10/10** | **10/10** | — |
| 新 14 题未见集 | C 修改后纯规则(demo) | 5/14 | 4/12 | 4/12 | 0.3333 | 3/12 | 0/13 | 4/12 | 3/12 | 2/2 |
| 新 14 题未见集 | D qwen-plus 严格回放 | 11/14 / **13/14** | 9/12 | 11/12 | 0.8194 | **12/12** | 0/41 | **12/12** | **12/12** | 1/2 (`N13`误放) |

---

## 8. 实际模型调用次数及真实在线延迟变化

- **实测总调用次数（覆盖 40 题 + 专项端到端，复用既有主集与回归集检索快照）**：
  - `qwen-plus` 聊天模型：**122 次**（外层 Agent 复用调用，未额外新增独立主题分类 LLM 调用；平均每题约 2.8 次，含先查订单、再查政策、最后组织回复）。
  - `text-embedding-v3`：**16 次**在线查询向量（另有 25 次直接命中现有冻结快照缓存）。
  - `gte-rerank-v2`：**16 次**在线精排（另有 25 次直接命中现有冻结快照缓存）。
- **真实在线延迟对比**：
  - **仅底层 RAG（`f9651e3` 主集 16 题）**：均值 `278.53 ms`、中位数 `285.28 ms`、最大 `323.63 ms`。
  - **完整 Agent 端到端（含 `qwen-plus` 多轮 Function Calling + 底层 RAG）**：
    - `main_16`：均值 **`10081.07 ms`**，中位数 `10084.41 ms`，最大 `14290.25 ms`（共 44 次 `qwen-plus` 调用）；
    - `holdout_10`：均值 **`10897.24 ms`**，中位数 `10893.83 ms`，最大 `12361.09 ms`（共 29 次 `qwen-plus` 调用）；
    - `new_14`：均值 **`12066.94 ms`**，中位数 `11653.17 ms`，最大 `18226.94 ms`（共 40 次 `qwen-plus` 调用）。
  - **说明**：端到端耗时上升约 10 秒主要来自外层 `qwen-plus` 本身 2–3 轮对话生成的网络与推理耗时，底层 RAG（单次约 0.3s）本身未新增模型调用；在纯规则/独立 RAG 接口下延迟仍为亚秒级。

---

## 9. 三种运行模式对比

| 模式 | 聊天模型调用 | 主题来源 | 检索向量与精排 | 缺失快照时行为 | 适用场景 |
|---|---|---|---|---|---|
| **纯规则模式（`PolicyRAG(mode="demo")`，未传 `model_topics`）** | 0 次 | 本地确定性词表 `rule_only`（无匹配返回 `clarification_required`） | 优先本地快照，缺失降级 BM25 | 静默降级至 BM25 + 规则 | 无 API Key / 极端故障降级 / 独立 RAG 单元测试 |
| **真实模型模式（`DashScopeChatClient` + `PolicyRAG(mode="online")`）** | 实时调用 `qwen-plus` | `qwen-plus` 传入 `topics` + 服务端校验融合 | 实时调 `text-embedding-v3` 与 `gte-rerank-v2` | 失败按阶段降级并记录 `degraded` | 真实线上对话与在线采集 |
| **严格快照模式（`TopicRoutingSnapshotClient` + `PolicyRAG(mode="strict")`）** | 0 次（严格回放快照） | 回放已核验的 `qwen-plus` 输出 + 实时服务端校验 | 严格命中 `dashscope_new_snapshot.json` | **立即抛出 `SnapshotMissError`**，绝不静默降级 | CI 离线自动化回归与可复现评测 |

---

## 10. 全量测试结果

在移除 `DASHSCOPE_API_KEY` 与代理环境变量的纯离线环境下执行：
```bash
env -u DASHSCOPE_API_KEY -u ALL_PROXY -u all_proxy -u HTTP_PROXY -u http_proxy -u HTTPS_PROXY -u https_proxy PYTHONPATH=src python3 -m pytest -q
```
实测结果：**`153 passed in 4.66s`**（113 项原有测试 + 40 项新增结构化主题路由、终答权威直出、异常分支拒答、同轮订单绑定、未调政策五态分发、越权锁定及历史洁净度测试，0 failed，0 skipped，0 xfail；详见第 12 节终版冻结说明）。

---

## 11. 未解决问题及真实限制

1. **订单摘要诱导模型猜测主题（`N13` 暴露）**：当用户只说“我这单生鲜出问题了”而未说明具体症状时，如果 `get_authorized_order_summary` 先返回了 `evidence_type="photo_spoiled"`，大模型可能顺着凭证字段猜成 `frozen_thaw` 而不反问。后续需在 Prompt 与业务层明确区分“已传照片类型”和“用户本轮实际诉求”。
2. **偏口语提问引发保守追问（`Q15` 暴露）**：`Q15`（“生鲜退款金额超过 30 元为什么没有直接自动到账？”）虽然注入了 `query_date`，但模型认为像在询问一笔具体订单的到账原因而先反问订单号，导致在只测 1 轮规则直达时未命中。
3. **规则补齐的关键词误并（`H04` 暴露）**：`H04` 原话含“冰袋”和“化了”，触发规则补齐多并入 `frozen_thaw`（虽未影响最终引用正确性，但产生 1 次主题冗余误报）。
4. **评测集规模与无人工盲测局限**：40 题仍属自建小样本工程回归集，且无独立人工盲测对最终自由回复逐句打分；未模拟高并发压测，真实延迟为单串行调用观测值。
5. **测量口径说明（越权实测 vs 单测、RAG 耗时 vs Agent 耗时）**：在真实 `qwen-plus` 越权验证场景中，模型因用户提示词未给明确订单事实而先礼貌追问，未触发工具层越权查询；工具层越权隔离（`403`/`forbidden`）由原有离线自动化测试与 `run_agent_e2e_checks()` 中的 `bola_forbidden` 场景验证。另需严格区分耗时测量范围：约 `0.28s`（在线实测）/ `<1ms`（快照回放）指底层 `PolicyRAG.ask()` 耗时，约 `10～12s` 指包含多轮 `qwen-plus` 对话与工具调用的完整 `ReadOnlyAfterSaleAgent.run()` 端到端耗时，不能把两种不同测量范围混为“主题提取带来的新增延迟”。

---

## 12. 最终架构复核与冻结

在提交 `f5c9ca7`、`7add7db` 与 `7dcbf70` 经过三轮独立源码读取、严格快照回放及正常/异常全路径故障注入验证后，最终确立并冻结完整闭环原则：**允许外层大模型理解用户与提取结构化主题，但政策查询无论成功或失败均由服务端确定性托管输出并同步写入历史，且同一轮内所有工具调用严格绑定同一已核验订单对象。**

### 12.1 最终收口修复内容

1. **P0-1 正常路径：取消外层 LLM 自由改写政策正文 + 运行时结构一致性复核（[src/aftersale_guard/agent.py](../../src/aftersale_guard/agent.py)）**
   - 一旦本轮成功调用 `lookup_applicable_policy`（`status == "ok"`）且订单绑定一致：
     - 先通过 `_verify_agent_final_answer` 拦截“已审批通过/预计明天到账”等越权承诺；
     - 丢弃外层 LLM 的政策自由改写 `turn.content`，由服务端确定性拼装 **订单核实简述 + `[服务端权威政策依据]`（`policy_version`、`effective_from`、`cited_clauses` 与模块 7 原生 `rag_res.answer`）+ `[服务端权威状态]`**（`detail="ok_authoritative_policy"`）；
     - **运行时与评测双端接入 `_verify_authoritative_policy_output`**：在 `ReadOnlyAfterSaleAgent.run()` 返回用户前在线执行结构与版本一致性复核（核对权威正文原样包含、引用编号齐全、官方生效日期对齐 `POLICY_SPECS`、不跨版本混引、不出现 24h/48h、30元/50元 或审批方向结构性冲突；若底层输出异常则在线阻断为 `answer_blocked`，见 `test_30`）。*技术口径说明：该函数属于针对结构/版本/关键数值冲突的确定性纵深复核，不等同于开放域自然语言事实语义判别，核心正确性仍由“模块 7 模板直出、禁止 LLM 自由改写”从架构上保障。*
   - 四组正常路径故障注入测试（`test_24`）全部物理免疫，且不再重复显示两遍政策。

2. **P0-2 异常路径闭环：政策查询未成功时禁止大模型绕过失败自行回答（[src/aftersale_guard/agent.py](../../src/aftersale_guard/agent.py)）**
   - **修复缺口**：此前 `if policy_block: ... else: turn.content` 将“纯对话追问单号”与“已调政策工具但返回 `insufficient_evidence` / `claim_blocked` / `stale_rule_content` / `clarification_required` / `validation_error`”混入了同一个 `else` 分支。
   - **终版闭环**：只要本轮已触发政策查询且结果非 `"ok"`（或订单摘要返回 `forbidden` / `not_found`、或 `evidence_verified=false`），服务端一律丢弃 `turn.content`，直接输出 `_format_server_policy_non_ok_body` 对应的确定性追问/安全拒答文本，并同步写入 `final_messages`（`detail="policy_lookup_non_ok:<status>"`，见 `test_28`）。

3. **P0-3 同一轮多工具订单对象一致性约束（[src/aftersale_guard/agent.py](../../src/aftersale_guard/agent.py)）**
   - 新增 `_check_policy_tool_preconditions` 与 `observed_policy_bound_order_line_id` 双向校验（见 `test_29` 全部 5 类攻击向）：
     - `intent="order_inquiry"` 调用前必须已完成 `get_authorized_order_summary` 核验（否则拒答 `order_summary_required`）；
     - 政策查询传入的 `order_line_id` 必须与本轮已核验摘要的 `observed_order_line_id` 完全一致（禁止先查 `line_a` 摘要再拿 `line_v1` 套旧版政策，否则拒答 `order_line_mismatch`）；
     - `observed_evidence_verified is False` 时禁止调用订单政策匹配（拒答 `unverified_evidence`）；
     - 本轮已加载订单摘要后禁止改用 `intent="policy_inquiry"` 传任意日期绕过下单时间选版，也禁止先跑 `policy_inquiry` 再逆序加载订单摘要（统一拒答 `order_intent_mismatch` 并清空已缓存条款）。

4. **P0-4 未调政策五态精准分发 & 越权/不存在拒绝锁定（[src/aftersale_guard/agent.py](../../src/aftersale_guard/agent.py)）**
   - **修复未调政策误判**：此前在 `observed_policy_lookup_status is None` 时仍比较 `observed_order_line_id == observed_policy_bound_order_line_id`，导致“仅查订单摘要（未调政策）”误落入 `order_line_mismatch`；现改为明确五态互斥分发——**仅当 `observed_policy_lookup_status == "ok"` 时才检查政策与订单绑定一致性**：
     1. 订单摘要前置拒绝（`forbidden`/`not_found`）→ 最高优先级拦截；
     2. 政策查询成功（`observed_policy_lookup_status == "ok"`）且绑定一致 → 权威正文直出；
     3. 政策查询成功但绑定不一致或非 `ok` 失败 → 确定性拒绝/澄清；
     4. 仅查订单摘要且 `evidence_verified=false` → 输出确定性补充凭证提示（`detail="order_evidence_unverified"`，真实 `line_unverified` 快照重放验证通过，见 `test_31`）；
     5. 仅查授权订单摘要（凭证已核验，未调政策）或纯对话追问 → 保留正常安全校验后的订单诊断回复（`detail="ok"`，不误触发 `order_line_mismatch`，见 `test_31`）。
   - **修复越权后被通用政策覆盖**：在 `_check_policy_tool_preconditions` 与终答优先分支中锁定先前的 `observed_summary_non_ok_status in ("forbidden", "not_found")`，同轮后续任何 `policy_inquiry` 或跨单查单尝试均直接返回原始 `forbidden`/`not_found` 拒绝且不输出通用政策；而无前置订单拒绝的独立合法 `policy_inquiry` 仍正常运行（见 `test_32`）。

5. **P0-5 多轮历史一致性与 P1 既有修复完整保留**
   - 正常直出与异常拒答均将服务端最终核准正文写入 `final_messages`，废弃草稿永不进入下一轮历史（`test_27` 真实 `Q01` 两轮验证通过；`topic_routing_snapshot.json` 仅此前增量刷新 3 条跨单切换记录，其余 119 条原始记录零改动，本轮及上轮闭环加固均 **0 次新增付费调用**）。
   - 中文紧邻无空格单号（`"订单行号是line_a"`、`"订单行line_a的虾化了"`）脱敏与跨单隔离（`test_25`）、3 个否定/时限反例（`test_26`）全部保留。
   - `N13` 宽泛问题误放行、`Q15` 保守追问、`0.28s`（RAG）vs `10～12s`（多轮 Agent）延迟口径及越权单测 vs 实测区别均保持如实披露。

### 12.2 终版多层级实测指标对照（严格注明分母口径）

| 数据集 | 控制变量纯规则 (`new_14_controlled_strict`) | RAG 工具层 `citation_ok` | 终答权威直出（按成功答复样本分母） | 历史消息洁净度（按成功答复样本分母） | 已知待澄清 / 边界样本 |
|---|---:|---:|---:|---:|---|
| `main_16` (应答 16) | —（原主集 `16/16`） | **`15/16`** | **`15/15`**（整体 `15/16`） | **`15/15`** | `Q15` 保守追问订单号 |
| `holdout_10` (应答 10) | —（原回归集 `7/10`） | **`10/10`** | **`10/10`** | **`10/10`** | — |
| `new_14` (应答 12 + 拒答 2) | **`3/12`**（`degraded=0`） | **`12/12`** | **`12/12`** | **`12/12`** | 拒答 `1/2`（`N13` 仍为已知错误放行边界） |

### 12.3 终版冻结验证
- 离线全量单测：`env -u DASHSCOPE_API_KEY -u ALL_PROXY -u all_proxy -u HTTP_PROXY -u http_proxy -u HTTPS_PROXY -u https_proxy PYTHONPATH=src python3 -m pytest -q` → **`153 passed in 4.66s`**（0 failed, 0 skipped, 0 xfail，包含 `test_24` 四组正常路径故障注入、`test_27` 真实 `Q01` 两轮历史洁净度、`test_28` 五种政策查询失败拦截、`test_29` 五向同轮订单混绑拦截、`test_30` 运行时在线纵深复核拦截、`test_31` 仅查订单摘要与 `line_unverified` 真实快照重放，以及 `test_32` 越权/不存在后禁止通用政策覆盖与独立通用查询回归验证）。
- 源码冻结为内部版本 `19623e0`；公开版只调整文档与发布配置。

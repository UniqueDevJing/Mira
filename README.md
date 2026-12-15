<div align="center">

# Mira · 生产级 RAG 多模态智能客服问答系统

**意图路由 Agent 分流（咨询 / 操作 / 投诉 / 闲聊）· 多模态图片理解（qwen-vl）· 混合检索（向量 + BM25 融合 + 重排）· GraphRAG 关系推理 · 四层出口护栏 · 会话与长期记忆 · 4 级降级**

*意图路由 · 混合检索 · GraphRAG · 多模态 · 可溯源回答 · 确定性数值护栏*

[![CI](https://github.com/UniqueDevJing/Mira/actions/workflows/ci.yml/badge.svg)](https://github.com/UniqueDevJing/Mira/actions/workflows/ci.yml)
[![Tests](https://img.shields.io/badge/tests-723%20passed-10b981)](tests/)
[![Python](https://img.shields.io/badge/python-3.12%2B-4f6ef7)](pyproject.toml)
[![License](https://img.shields.io/badge/license-MIT-blue)](LICENSE)
[![Lint](https://img.shields.io/badge/lint-ruff%200.16.2-26b5ce)](.github/workflows/ci.yml)
[![Core coverage](https://img.shields.io/badge/api%2Fcore%20coverage-%E2%89%A5%2080%25-10b981)](Makefile)
[![FastAPI](https://img.shields.io/badge/serving-FastAPI-009688)](https://fastapi.tiangolo.com/)

**在线演示（静态降级版）**：https://uniquedevjing.github.io/Mira/

<img src="docs/assets/architecture.svg" alt="Mira 架构：意图路由分发到四个专职 Agent，汇入出口护栏后输出可溯源响应，底部为检索与数据底座" width="1000">

</div>

一个面向企业客服场景的**生产级 RAG 智能体系统**：用户消息经意图分类后分发至专职 Agent，咨询类问题走混合检索增强生成链路，图片输入由视觉大模型结合知识库综合作答（与文本共用同一套出口护栏），投诉自动建单升级，高危操作强制二次确认。

---

## 目录

- [为什么值得看](#为什么值得看)
- [核心特性](#核心特性)
- [护栏体系：出口校验与安全基线](#护栏体系出口校验与安全基线)
- [出口校验：金融数值校验护栏](#出口校验金融数值校验护栏)
- [质量门禁与评测基线](#质量门禁与评测基线)
- [运行质量与成本工程（M1–M4）](#运行质量与成本工程m1m4)
- [架构](#架构)
- [在线演示](#在线演示)
- [快速开始](#快速开始)
- [API 示例](#api-示例)
- [项目结构](#项目结构)
- [License](#license)

---

## 为什么值得看

RAG 的通用风险是"答非所问"，但**金融客服的典型故障是数字被改写**——`1.2 亿元` 写成 `1.2 万元`、把"营收"说成"利润"、拿去年数当今年报。这类错误词重合度很高，普通的忠实度护栏（统计口径）抓不到。同样危险的还有**编造的引用**：答案里写着 `[来源7]`，但检索结果只有 2 条。

Mira 在 RAG 出口挂一道多层次的检查：引用登记表剥离越界编号，忠实度护栏不可用时 **fail-closed** 降级为原文摘录，再叠加一道**纯规则、确定性、零 LLM 成本**的金融数值对账护栏，把"数字被悄悄改掉"和"编造来源"这两种最危险的故障单独防住。整套系统不是 demo：

| 指标 | 数值 |
|---|---|
| 测试套件（CI 口径：`not slow and not integration`） | **723 passed / 0 failed / 4 skipped** |
| 覆盖率 | 整体 75.76%（门禁 70%）· `api/core` 84%（门禁 80%） |
| 生产对齐召回 Recall@10（n=80，10 知识库） | **1.00** |
| Recall@1 / Recall@3 / MRR | 0.71 / 0.91 / 0.82 |
| 金融数值对抗门禁 | 硬攻击拦截 29/29 = 100% ｜ 严格正常样本误拒 0/6 = 0% ｜ 整体命中 44/51 = 86.27% |
| 意图路由 | 规则分类，零延迟；四路专职 Agent |
| 依赖安全审计 | CI 常驻 `pip-audit` 阻断已知漏洞 |

> **快速复现（无需模型 Key）**：`make test-fast` 与 CI 同口径（报 723 passed / 4 skipped）；`make test-ci` 额外输出覆盖率并执行 70% 门禁；完整评测与质量门禁见 [质量门禁与评测基线](#质量门禁与评测基线)。

## 核心特性

**多 Agent 智能分流** — 规则意图分类（零延迟），四路专职 Agent：

| Agent | 能力 |
|---|---|
| 咨询 | 混合检索 → 融合 → 重排（可选）→ 生成 → 带编号的来源引用 |
| 操作 | 文档查询直执行；高危操作（删除）强制二次确认 |
| 投诉 | 情绪三级判定 → 自动建工单 → 高情绪升级人工 |
| 闲聊 | 跳过检索直达 LLM，秒级轻量回复 |

**多模态输入** — 图片经 qwen-vl 视觉理解，结合知识库片段综合作答（OCR 纯文字提取作为兜底链路）。`/api/v1/qa/ask` 与 `/api/v1/qa/ask/stream` 携带图片时**都走视觉链路**，并复用同一套引用清洗与忠实度护栏（`_vision_guarded`）。输入侧对 base64 长度、解码字节数（默认 10MB）、像素数（默认 40MP，仅读图片头）设限，超限返回 400。

**混合检索** — 向量（LanceDB）+ BM25 关键词召回，默认 `interp` 分数插值融合（可切 RRF）+ 自适应 α，可选 Cross-Encoder 重排（`rerank_enabled`）与分数融合；跨库兜底与选择性扇出。

**可溯源与出口护栏** —
- 来源按 `1..N` 编号（`citation` 字段）；答案中未登记的 `[来源N]` 会被剥离并计入 `rag_citation_invalid_total`；
- 置信度下限拒答 + 生成前低相关前置拦截（带语义下限防误拒），拒答时附候选来源与引导追问，宁可拒答不编造；
- 忠实度护栏**超时或异常时 fail-closed**：返回 `GUARD_UNAVAILABLE`（恒小于阈值），链路降级为原文摘录并附 `low_fidelity` 拒答，不再静默放行模型输出（`rag_guard_unavailable_total`）；
- 数字硬校验默认开启（`fidelity_check_numbers=True`），行首枚举序号（`1. ` / `2)`）不误伤。

**记忆层** — 短期：会话滑动窗口；长期：用户历史向量存储（按用户隔离，答后异步写入，问前召回注入上下文）。
**安全默认**：长期记忆只对已认证主体开放；鉴权关闭时的匿名主体默认**不读不写**长期记忆（防跨用户泄漏），单人 demo 需显式设 `RAG_MEMORY_ALLOW_ANONYMOUS=true` 才恢复。

**可观测与降级** — 分阶段延迟拆解、QA 质量近似指标（faithfulness/confidence）、LLM 熔断器、4 级降级（跳重排 → 仅 BM25 → LLM 兜底 → 原文摘录）；每个请求分配 `trace_id` 并回写响应头 `X-Trace-Id`，全链路日志（含被拒请求）可按 `trace_id` 串联，后端接入 Loki/ELK 即可做链路追踪。

---

## 护栏体系：出口校验与安全基线

```mermaid
flowchart LR
    G["生成答案 + 来源<br/>sources[citation=1..N]"] --> C1["引用清洗<br/>剥离越界 [来源N]<br/>fail-open（自身故障不阻断）"]
    C1 --> C2{"忠实度护栏"}
    C2 -->|"可用且 ≥ 阈值"| C3["金融数值护栏（规则引擎）<br/>仅金融意图 · fail-open on error"]
    C2 -->|"不可用 / 超时<br/>GUARD_UNAVAILABLE"| DEG["fail-closed 降级<br/>原文摘录 + low_fidelity"]
    C3 -->|"pass / warn"| OK["输出答案 + 提示"]
    C3 -->|"fail"| REF["拒答（附原因）"]
```

| # | 安全 / 可信度契约 | 实现位置 | 失败时行为 |
|---|---|---|---|
| 1 | 引用登记表：`[来源N]` 必须命中 `1..len(sources)` | `api/core/citations.py`、`api/core/skills.py` | 越界标记剥离并计数（`rag_citation_invalid_total`）；清洗自身异常 → 原样返回 |
| 2 | 忠实度护栏不可用不得静默放行 | `api/core/guardrails.py`、`api/core/skills.py` | **fail-closed** → 答案降级为原文摘录 + `low_fidelity` |
| 3 | 数字硬校验默认开启，枚举序号不误伤 | `api/core/qa_metrics.py`、`api/config.py` | 答案数字在上下文无依据 → 判低忠实度；可用 `RAG_FIDELITY_CHECK_NUMBERS=false` 回退 |
| 4 | 图片输入上限（长度 / 字节 / 像素） | `api/schemas/qa.py`、`api/routes/qa.py` | 超限 400；像素只读图片头，不整体解码 |
| 5 | 图片产物路由：大写 hex 规范化、8MB 上限、符号链接逃逸 | `api/routes/images.py` | 超限 413；路径逃逸 404 |
| 6 | 匿名主体不得读写长期记忆 | `api/routes/qa.py`（`_memory_allowed`）、`api/config.py` | 默认跳过 recall/remember（`memory_used=[]`）；`RAG_MEMORY_ALLOW_ANONYMOUS=true` 可显式放开 |
| 7 | 视觉链路复用护栏与溯源；`/ask/stream` 不再丢弃图片 | `api/routes/qa.py`（`_vision_answer` / `_vision_guarded`） | 知识库片段定界并中和伪造定界符；低忠实度 → 降级为摘录 |

---

## 出口校验：金融数值校验护栏

RAG 的通用风险是「答非所问」，但**金融场景的典型故障是数字被改写**——`1.2 亿元` 写成 `1.2 万元`、
把「营收」说成「利润」、拿去年数当今年报。这类错误词重合度很高，忠实度护栏（统计口径）抓不到。

所以出口处再挂一道**纯规则、确定性、零 LLM 成本**的数值对账（`engines/finance/`，纯标准库）：

| 能力 | 说明 |
|---|---|
| 数值抽取与归一化 | 量级（万/亿/万亿）、币种与百分比语义区分、中文数字；保留原文位置供溯源 |
| 安全求值 | **AST 白名单**，显式禁用 `eval`/`exec`，只放行算术节点 |
| 三级裁决 | `fail` 拒答（附原因）· `warn` 放行+时效提示 · `pass` 零打扰 |
| 可复算豁免 | 答案数字能由来源数字经和/差/积/商/增长率复算 → 不判臆造（防误拒） |
| 多源互证 | 指标词锚定 + 年份消歧 + 上下文回退，区分「同指标跨源矛盾」与「不同指标」 |
| 意图闸门 | 规则级金融意图检测（微秒级），非金融问答行为完全不变 |

接入点：`api/core/finance_guard.py` 挂进 RAG 出口，与忠实度护栏互补（`RAG_FINANCE_GUARD_ENABLED`）。
**失败语义有区分**：金融数值护栏是纯规则引擎，自身异常时放行（不因规则故障阻断回答）；而忠实度护栏不可用/超时走 **fail-closed** 降级（见上表）。

对抗门禁可一键复跑（51 条确定性样本，纯标准库）：

```bash
python scripts/eval_finance_adversarial.py
# 硬攻击拦截 29/29 = 100% ｜ 严格正常样本误拒 0/6 = 0% ｜ 整体命中 44/51 = 86.27%
# （7 条未命中为 pass→warn 的保守提示，集中在「正确聚合」「分部数据」，非误拒）
```

---

## 质量门禁与评测基线

| 指标 | 数值 |
|---|---|
| 测试套件（CI 口径） | **723 passed / 4 skipped / 0 failed** |
| 覆盖率 | 整体 75.76%（门禁 70%）· `api/core` 84%（门禁 80%） |
| 生产对齐召回 Recall@10（n=80，10 知识库） | **1.00** |
| Recall@1 / Recall@3 / MRR | 0.71 / 0.91 / 0.82 |
| 离线 390 问门禁 | 融合+自适应 α，Recall@1 +4.3pp |
| 知识库就绪 | 10 库全部有语料、可检索、可路由，探针 broken=0 |

```
生产对齐召回（n=80，10 知识库）

Recall@1   ████████████████████████████         0.71
Recall@3   ████████████████████████████████████ 0.91
Recall@10  █████████████████████████████████████ 1.00
MRR        █████████████████████████████████    0.82
```

四层可复跑门禁：`make test-ci`（覆盖率门禁）· `make eval-routing`（黄金路由题）· `make eval-gate`（390 问召回基线比对）· `make eval-kb`（KB 级生产对齐评测）。
CI（`.github/workflows/ci.yml`）包含 4 个 job：`test`（ruff → `make test-ci` → `make coverage-core-gate` → `make eval-routing`）、`Dependency Audit`（`pip-audit`）、`Retrieval Recall Gate`（挂载语料后比对基线，缺失则显式 SKIP）、`frontend`（XSS 安全检查 + 包体积）。

 **完整评测报告**（检索召回 / 路由准确率 / 幻觉率 / 误拒率 / 复现命令）见 [docs/EVALUATION.md](docs/EVALUATION.md)。

---

## 运行质量与成本工程（M1–M4）

门禁回答"现在好不好"，这一层回答"**坏了是哪类坏、为什么、修复动作是什么**"，以及"哪些组件配不上它们的复杂度"。

### M1 · 错误账本与幻觉归因（`api/core/error_ledger.py`）

RAG badcase 不是笼统的"答错了"，而是五类**可确定性分类**的故障模式，每类带归因规则与修复动作：

| 分类 | 含义 | 自动归因 / 修复动作 |
|---|---|---|
| `no_recall` | 检索空转 | 查召回层：知识库缺语料 → 提示入库 |
| `false_refusal` | 有来源却拒答 | 护栏阈值过严 → 建议调 `confidence_floor` |
| `number_rewritten` | 数字被改写 | 数值护栏裁决链复现 → 定位改写环节 |
| `low_rank` | 正确来源没进 top-k | rerank 权重问题 → 建议调融合参数 |
| `context_truncated` | 上下文被裁掉关键段 | 截断标记 + 长度记录 → 建议调 `MIRA_CONTEXT_CHARS` |

接入两条链路（pre-guard 拒答 + 主路径），进程内环形缓冲 + JSONL 账本落盘 +
Prometheus 计数器 `rag_m1_badcase_total{cls}`（可接 Grafana 出趋势）。
报告一键生成：`python scripts/m1_ledger_report.py`。13 个 pytest 用例覆盖五类分类。

### M2 · 成本-质量帕累托（`scripts/pareto_sweep.py`）

回答"**这个配置为什么值得**"：对（模型档位 × 召回深度 top-k × 上下文长度）做 27 点网格扫描，
用质量分（faithfulness + answer_relevance）与成本（chars/2 × 档位单价）画帕累托前沿——
选型不靠感觉，靠"非支配点 + 为什么选这一点"。上下文长度已参数化（`MIRA_CONTEXT_CHARS`），
`--dry-run` 可离线验证网格；`docs/cost-quality-pareto.md` 记录方法与前沿判读方式。

### M3 · 压测口径修正（`scripts/bench_ttft.py`）

压测数字只有在口径诚实时才有意义。修正后的 TTFT 基准：

- `--concurrency` 显式声明顺序 / 并发（默认顺序基线；并发模式结果必须标注"并发 N"）
- **失败请求（异常 / 非 200）排除出延迟分位**，单独输出失败率——不把失败伪装成高延迟
- `--warmup 3` 预热丢弃，排除冷启动；默认 100 请求
- 分位用 nearest-rank；成功样本不足时 P99 如实标注「仅供参考」

`docs/performance-benchmark.md` 已同步修正口径（含"顺序"误标为"并发 30"的更正说明）。

### M4 · GraphRAG 可证伪化（`scripts/eval_graph_path.py`）

关系推理最容易变玄学——所以给它一条**可复现的判定程序**：关系路径正确率评测集
（多跳问题词面零重叠 / 单跳对照 / 负控制）+ `RAG_GRAPH_ENABLED` 总开关。

```bash
python scripts/eval_graph_path.py
# 路径正确率 1.0 ｜ 多跳增量 gain +0.75 ｜ 单跳增量 0（诚实对照）
# 结论: RAG_GRAPH_ENABLED 保持 true —— 若部署环境实测增量消失，关掉零代码改动
```

开/关收益差的判定规则与口径边界见 [docs/graph-falsifiable.md](docs/graph-falsifiable.md)。

---

## 架构

```mermaid
flowchart TD
    A["用户输入<br/>文本 / 图片"] --> B["意图分类<br/>规则 · 零延迟"]
    B --> C{"Agent 分发"}
    C -->|咨询| D["RAG 链路<br/>向量+BM25 → 融合 → 重排（可选）"]
    C -->|操作| E["工具调用<br/>高危二次确认"]
    C -->|投诉| F["情绪分级<br/>建单 + 升级"]
    C -->|闲聊| G["直达 LLM<br/>秒级回复"]
    A -.->|"带图片"| V["视觉链路<br/>qwen-vl + 定界知识库片段"]
    D --> H["引用登记与清洗<br/>sources[citation=1..N]"]
    V --> VG["_vision_guarded<br/>同一套引用清洗 + 忠实度护栏"]
    H --> I["忠实度护栏（fail-closed）<br/>数字硬校验 · 金融数值护栏"]
    VG --> I
    E --> J["答案组装"]
    F --> J
    G --> J
    I -->|"pass / warn"| J
    I -->|"不可用 / fail"| R["降级：原文摘录 / 拒答"]
    J --> K[("会话记忆 + 长期记忆<br/>仅已认证主体，按用户隔离")]
    K -.召回注入.-> D
    R --> OUT["响应 + X-Trace-Id"]
    J --> OUT
```

一次 `/api/v1/qa/ask/stream` 请求的时序：

```mermaid
sequenceDiagram
    autonumber
    participant C as 客户端 / Web
    participant API as FastAPI 路由 (qa.py)
    participant O as orchestrator
    participant R as 混合检索 (向量 + BM25 + 融合)
    participant L as LLM (对话 / 视觉)
    participant G as 出口护栏
    participant M as 记忆层 / SQLite+LanceDB

    C->>API: POST /api/v1/qa/ask/stream (question, image_base64?)
    API->>API: 鉴权 · 图片上限校验 · QA 缓存检查
    alt 携带图片
        API->>API: _merge_image_text → _vision_guarded
        API->>L: qwen-vl + 定界知识库片段
        L-->>API: 答案 + sources
        API->>G: 引用清洗 + 忠实度护栏
    else 纯文本
        API->>O: 意图路由 + Agent 分发
        O->>M: 记忆召回（仅已认证主体）
        O->>R: 检索 → 融合 → (可选) 重排
        R-->>O: docs + sources[citation]
        O->>L: 生成答案
        O->>G: 引用清洗 + 忠实度 + 金融数值护栏
    end
    alt 护栏不可用 / 低忠实度
        G-->>C: SSE 降级答案（原文摘录）+ low_fidelity
    else 通过
        G-->>C: SSE answer + sources + X-Trace-Id
    end
    API-)M: 异步写入记忆（仅已认证主体）+ 指标/Trace
```

---

## 在线演示

**👉 https://uniquedevjing.github.io/Mira/**

GitHub Pages 静态演示：页面与交互与真实前端一致，但 Pages 没有后端——问答由浏览器内**预置知识库**（`web/demo.js`，摘自本 README 公开事实）关键词匹配降级承担，界面横幅与每条回答均明确标注「演示模式」，未命中即拒答、不编造；上传与图片提问不可用。完整能力（混合检索、出口护栏、多模态）需按下方「快速开始」本地部署后端。

部署方式：`.github/workflows/pages.yml` 在 `main` 的 `web/**` 变更时自动组装并发布（`scripts/build-pages.sh`，相对路径适配 `/Mira/` base，本地可用 `make pages` 复现产物）。首次启用需在仓库 **Settings → Pages → Build and deployment → Source** 选择 **GitHub Actions**。

## 快速开始

```bash
git clone git@github.com:UniqueDevJing/Mira.git
cd Mira
pip install -e ".[dev]"

# 配置 .env (最小集)
cat > .env <<EOT
RAG_LLM_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
RAG_LLM_MODEL=qwen-plus
RAG_LLM_VL_MODEL=qwen-vl-plus
RAG_LLM_API_KEY=sk-xxx
RAG_API_KEY=your-api-key
RAG_API_KEY_ENABLED=true
# 单人 demo 想让匿名主体也能用长期记忆时再显式打开（默认关闭，防跨用户泄漏）：
# RAG_MEMORY_ALLOW_ANONYMOUS=true
EOT

# 启动
uvicorn api.main:app --host 0.0.0.0 --port 8000
# 前端: http://127.0.0.1:8000/web/
```

> **安全部署须知 (S5)**：公网/生产部署时 `RAG_API_KEY_ENABLED=true` **必须开启**，且 `RAG_API_KEY` 须为强随机值（生成：`python -c "import secrets;print(secrets.token_urlsafe(32))"`）。
> - 若未启用鉴权：公网接口会被匿名访问——代码层已把匿名主体降级为「非 admin、无权访问知识库」且**默认不读写长期记忆**，但数据接口仍可读，**不可作为已防护**。
> - 若绑定 `0.0.0.0` 且未启用：中间件直接拒绝公网请求（fail-closed）。
> - **经 nginx 等反代部署时，务必在反代配置加 `proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;`**，否则公网请求会被误判为本机直连（host=127.0.0.1）而绕过鉴权——这是 S5 漏洞的根因。

---

## API 示例

```bash
# 文本问答（流式）
curl -X POST http://127.0.0.1:8000/api/v1/qa/ask/stream \
  -H "Content-Type: application/json" -H "X-API-Key: YOUR_KEY" \
  -d '{"question": "七天内可以无理由退款吗"}'

# 图片提问（纯图片，视觉模型理解；流式接口同样支持）
curl -X POST http://127.0.0.1:8000/api/v1/qa/ask \
  -H "Content-Type: application/json" -H "X-API-Key: YOUR_KEY" \
  -d '{"question": "", "image_base64": "<base64>"}'

# 指定 Agent / 确认高危操作
curl -X POST http://127.0.0.1:8000/api/v1/qa/ask \
  -d '{"question": "删除文档 <doc_id>", "force_agent": "operation",
       "confirm_operation": true, "pending_operation_id": "OP..."}'
```

响应里的 `sources[]` 每项带 `citation`（1 起始编号）与内容片段；答案中的 `[来源N]` 经登记表核对后保留，编造编号被剥离。被降级或拒答时返回 `refusal` 原因（如 `low_fidelity`、`low_confidence`、`low_relevance`）。

---

## 项目结构

```
api/            FastAPI 应用 · 路由 · 编排 · 多Agent · 记忆层 · 护栏 · 错误账本(error_ledger)
  core/         citations(引用登记) · guardrails(忠实度 fail-closed) · finance_guard · skills · metrics
engines/        检索(向量/BM25/融合/重排) · 图谱 · 分块 · 路由 · 文档类型 · 金融数值引擎(纯标准库)
web/            零依赖原生 JS 前端 (流式 SSE + Agent 切换条 + 工单卡片)
scripts/        评测(gate/routing/kb) · 压测(bench_ttft) · 帕累托扫描(pareto_sweep) · 图谱路径评测(eval_graph_path) · 错误账本报告(m1_ledger_report) · 入库 · 闭环探针
docs/           评测报告(EVALUATION) · 压测口径 · 成本-质量帕累托 · 图谱可证伪 · assets/architecture.svg
tests/          723 用例（CI 口径）· PDF fixtures · 评测回归 · 安全护栏回归(test_security_guardrails_pytest.py)
.github/        CI: test(ruff + test-ci + core-gate + eval-routing) · Dependency Audit(pip-audit) · Recall Gate · frontend
```

---

## License

[MIT](LICENSE)

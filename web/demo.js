/* demo.js — GitHub Pages 静态演示降级（预置知识库问答）
 * Pages 无后端/向量库/大模型：浏览器内关键词匹配，明确标注「演示」，
 * 未命中即拒答、不编造，绝不假装连上真实后端。
 * 启用：*.github.io 或 ?demo=1；真实部署不命中，行为不变。 */
(function () {
  'use strict';

  var enabled = /(^|\.)github\.io$/i.test(location.hostname) ||
    /(?:[?&])demo=1(?:&|$)/.test(location.search);

  /* 预置知识库：摘自 README 公开事实；分数为本地关键词匹配度，
     非向量相似度，界面文案已如实说明。 */
  var KB = [
    {
      id: 'demo-arch', file: 'README.md · 架构', title: '系统架构与意图路由',
      keywords: ['架构', '意图', '路由', 'agent', '分流', '咨询', '投诉', '闲聊', '操作'],
      content: '用户消息先经规则意图分类（零延迟），再分发到咨询 / 操作 / 投诉 / 闲聊四个专职 Agent：咨询走混合检索增强生成，投诉自动建工单并按情绪升级人工，高危操作强制二次确认，闲聊跳过检索直达大模型。',
      answer: 'Mira 的入口是**意图路由**：规则分类器零延迟判定意图，再分发到四个专职 Agent[来源1]。\n\n- **咨询**：混合检索 → 融合 → 重排（可选）→ 生成，答案带编号来源引用\n- **操作**：文档查询直执行；删除等高危操作强制二次确认\n- **投诉**：情绪三级判定 → 自动建工单 → 高情绪升级人工\n- **闲聊**：跳过检索直达大模型，秒级轻量回复'
    },
    {
      id: 'demo-retrieval', file: 'README.md · 混合检索', title: '混合检索（向量 + BM25）',
      keywords: ['检索', '向量', 'bm25', '召回', '重排', 'rerank', '融合', 'rrf', 'lancedb', '混合'],
      content: '混合检索 = 向量召回（LanceDB）+ BM25 关键词召回，默认 interp 分数插值融合（可切 RRF）+ 自适应 α，可选 Cross-Encoder 重排，并支持跨库兜底与选择性扇出。',
      answer: '检索层是**向量 + BM25 混合召回**[来源1]：\n\n- 向量召回走 LanceDB，关键词召回走 BM25，两路互补语义与字面匹配\n- 默认 `interp` 分数插值融合（可切换 RRF）+ 自适应 α 权重\n- 可选 Cross-Encoder 重排（`rerank_enabled`）\n- 跨库兜底与选择性扇出，避免单库无结果时直接拒答'
    },
    {
      id: 'demo-guard', file: 'README.md · 护栏体系', title: '出口护栏与金融数值校验',
      keywords: ['护栏', '数值', '数字', '金融', '校验', '引用', '来源', '编造', '忠实', '拒答', '对账'],
      content: '出口护栏多层叠加：引用登记表剥离越界的 [来源N] 编号；忠实度护栏不可用时 fail-closed 降级为原文摘录；金融数值护栏是纯规则、确定性、零大模型成本的对账引擎，防「1.2 亿元写成 1.2 万元」这类数字改写。',
      answer: '这是 Mira 的核心差异点——**出口护栏**[来源1]，防的不是答非所问，而是数字被悄悄改写、引用被编造：\n\n- **引用登记表**：答案中的 `[来源N]` 必须命中真实检索结果，越界编号直接剥离并计数\n- **忠实度护栏 fail-closed**：护栏超时/异常时不放行模型输出，降级为原文摘录\n- **金融数值对账**：纯规则确定性引擎，量级（万/亿）、币种、百分比逐项与原文核对，零大模型成本\n- **置信度下限拒答**：宁可拒答并给候选来源，不编造'
    },
    {
      id: 'demo-degrade', file: 'README.md · 可观测与降级', title: '四级降级与可观测',
      keywords: ['降级', '熔断', '可观测', 'trace', '延迟', '超时', '兜底', '监控'],
      content: '4 级降级链：跳重排 → 仅 BM25 → 大模型兜底 → 原文摘录；另有大模型熔断器、分阶段延迟拆解与每请求 trace_id（回写 X-Trace-Id 响应头）。',
      answer: '系统有 **4 级降级链**[来源1]：跳重排 → 仅 BM25 → 大模型兜底 → 原文摘录，任一环节超时/失败都逐级退让而不是整请求报错。\n\n可观测侧：分阶段延迟拆解（路由/检索/重排/生成）、QA 质量近似指标、大模型熔断器；每个请求分配 `trace_id` 并回写 `X-Trace-Id` 响应头，全链路日志可串联。'
    },
    {
      id: 'demo-multimodal', file: 'README.md · 多模态输入', title: '多模态图片理解',
      keywords: ['图片', '多模态', '视觉', 'qwen-vl', 'ocr', '拍照', '图像'],
      content: '图片经 qwen-vl 视觉理解后结合知识库片段综合作答，OCR 纯文字提取作兜底；流式与非流式接口都走视觉链路并复用同一套引用清洗与忠实度护栏，输入侧对大小与像素设限。',
      answer: '**多模态链路**[来源1]：图片先经 qwen-vl 视觉理解，再结合知识库片段综合作答，OCR 纯文字提取是兜底路径。\n\n关键点：视觉回答与文本回答共用同一套出口护栏（引用清洗 + 忠实度校验），不会因为换了输入模态就绕过校验；输入侧对 base64 长度、字节数（默认 10MB）、像素数（默认 40MP）设限，超限返回 400。\n\n（演示模式不支持真实图片提问，此处仅为预置说明。）'
    },
    {
      id: 'demo-memory', file: 'README.md · 记忆层', title: '会话与长期记忆',
      keywords: ['记忆', '会话', '上下文', '长期', '历史', '多轮'],
      content: '短期记忆是会话滑动窗口（最近 20 条）；长期记忆是按用户隔离的向量存储，答后异步写入、问前召回注入。安全默认：匿名主体不读不写长期记忆，防跨用户泄漏。',
      answer: '记忆分两层[来源1]：\n\n- **短期**：会话滑动窗口，最近 20 条消息纳入提示词，超窗时界面会如实提示\n- **长期**：用户历史向量存储，按用户隔离，答后异步写入、问前召回注入上下文\n\n安全默认：长期记忆只对已认证主体开放；匿名主体默认不读不写，防止跨用户泄漏。'
    },
    {
      id: 'demo-quality', file: 'README.md · 质量门禁', title: '测试与质量门禁',
      keywords: ['测试', '覆盖率', '质量', 'ci', '评测', '召回率', 'recall', '指标'],
      content: 'CI 口径 723 passed / 0 failed；整体覆盖率 75.76%（门禁 70%），api/core 84%（门禁 80%）；生产对齐 Recall@10 = 1.00（n=80）；金融数值对抗门禁硬攻击拦截 29/29。',
      answer: '质量基线（README 公开数据）[来源1]：\n\n- 测试：**723 passed / 0 failed / 4 skipped**（CI 口径）\n- 覆盖率：整体 75.76%（门禁 70%）· `api/core` 84%（门禁 80%）\n- 召回：生产对齐 Recall@10 = **1.00**（n=80，10 个知识库）\n- 金融数值对抗：硬攻击拦截 29/29 = 100%，严格正常样本误拒 0/6\n- CI 常驻 pip-audit 阻断已知漏洞依赖'
    },
    {
      id: 'demo-run', file: 'README.md · 快速开始', title: '本地运行与部署',
      keywords: ['运行', '部署', '安装', '启动', '本地', 'docker', '快速开始', '怎么用', '后端'],
      content: '本地运行：pip install -e ".[dev]" 后配置 .env（大模型 base_url / model / api_key），再启动 FastAPI 后端；无模型 Key 也可跑 make test-fast 复现测试基线。',
      answer: '真实系统需要后端（本页只是静态演示）[来源1]。本地运行：\n\n```bash\ngit clone https://github.com/UniqueDevJing/Mira.git\ncd Mira\npip install -e ".[dev]"\n# 配置 .env：RAG_LLM_BASE_URL / RAG_LLM_MODEL / RAG_LLM_API_KEY\n```\n\n没有模型 Key 也能验证工程基线：`make test-fast` 与 CI 同口径。完整步骤见仓库 README「快速开始」。'
    }
  ];

  var SUGGESTIONS = [
    'Mira 的架构是怎样的？',
    '出口护栏怎么防数字被改写？',
    '混合检索是怎么做的？',
    '系统有哪些降级策略？'
  ];

  function score(entry, q) {
    var s = 0;
    entry.keywords.forEach(function (k) { if (q.indexOf(k) >= 0) s += k.length >= 3 ? 2 : 1; });
    return s;
  }

  /* 返回与真实 SSE finalize 同形的 {answer, sources, meta}，
     answer 恒带演示前缀；未命中返回拒答（不编造）。 */
  function answer(question) {
    var q = String(question || '').toLowerCase();
    var ranked = KB.map(function (e) { return { e: e, s: score(e, q) }; })
      .filter(function (r) { return r.s > 0; })
      .sort(function (a, b) { return b.s - a.s; })
      .slice(0, 3);
    var prefix = '> **演示模式**：以下为浏览器内预置知识库的摘录式回答，未调用真实后端 / 大模型。\n\n';
    if (!ranked.length) {
      return {
        answer: prefix + '预置知识库未覆盖这个问题，演示模式**拒答**（与真实系统的低置信拒答一致：宁可不答，不编造）。\n\n可以试问：' +
          SUGGESTIONS.map(function (s) { return '「' + s + '」'; }).join('、') +
          '。完整能力需本地部署后端，见仓库 README「快速开始」。',
        sources: [], meta: { message_type: 'consult', agent: 'demo', routing_source: '演示预置知识库', kb_id: 'demo-kb（演示）' }
      };
    }
    var top = ranked[0].e;
    var max = Math.max(ranked[0].s, 1);
    return {
      answer: prefix + top.answer,
      sources: ranked.map(function (r) {
        return {
          title: r.e.title, source_file: r.e.file, content: r.e.content,
          /* 本地关键词匹配度（0–1），非向量相似度；界面已标注演示 */
          score: Math.round((0.55 + 0.45 * (r.s / max)) * 1000) / 1000
        };
      }),
      meta: { message_type: 'consult', agent: 'demo', routing_source: '演示预置知识库', kb_id: 'demo-kb（演示）' }
    };
  }

  window.MIRA_DEMO = {
    enabled: enabled,
    answer: answer,
    suggestions: SUGGESTIONS,
    docs: KB.map(function (e) { return { doc_id: e.id, filename: e.title + '（演示预置）', status: 'ready' }; })
  };
})();

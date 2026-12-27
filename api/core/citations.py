"""引用登记表 + 越界丢弃 (RAGFlow 做法) —— 防「引用可以编造」。

问题
----
溯源此前只到**文档级**且**从不被核验**: `_build_context` 按 doc_id 分组打 `[来源N]` 标签,
但生成结果里出现 `[来源7]` / `[来源99]` 这类**本轮检索根本不存在**的编号时, 系统照单全收,
前端会渲染出一个指向不存在来源的"证据", 用户无从分辨真伪 —— 这是最典型的可信度事故。

做法 (与 RAGFlow 一致)
----------------------
1. 本轮检索结果 → **引用登记表** `{编号: source}`, 编号从 1 开始, 与 prompt 中的 `[来源N]` 标签同源;
2. 生成后解析答案中的引用标记, **编号不在登记表内的直接剥离**(不删改其余文字);
3. 每剥离一个记一次告警计数 (Prometheus Counter + 日志), 让"模型编造引用"可观测、可告警。

校验接口预留 (不在本次引入 NLI 模型)
------------------------------------
`register_citation_verifier(fn)` 允许后续挂接更重的语义校验 (NLI / Cross-Encoder):
注册后 `verify_citations()` 会把「答案片段 vs 被引 chunk 原文」交给校验器,
返回未通过校验的编号集合; 未注册时 `verify_citations()` 恒返回空集 (只做越界丢弃)。
校验器签名: `fn(claim: str, evidence: str) -> bool` (True = 该引用有据)。
"""

from __future__ import annotations

import logging
import re
from collections.abc import Callable, Iterable

logger = logging.getLogger(__name__)

# 与 _build_context 打出的标签同源: [来源1] / [来源 2] / [ 来源3 ]
CITATION_RE = re.compile(r"\[\s*来源\s*(\d+)\s*\]")

CitationVerifier = Callable[[str, str], bool]

_VERIFIER: CitationVerifier | None = None


def register_citation_verifier(fn: CitationVerifier | None) -> None:
    """注册/注销引用语义校验器 (预留接口: NLI / Cross-Encoder 等)。

    fn(claim, evidence) -> bool; 传 None 注销。注册后 `verify_citations` 才会真正调用。
    """
    global _VERIFIER
    _VERIFIER = fn


def get_citation_verifier() -> CitationVerifier | None:
    return _VERIFIER


def build_registry(docs: Iterable[dict] | None) -> dict[int, dict]:
    """本轮检索结果 → 引用登记表 {编号: source}。

    编号从 1 开始, 与 `_build_context` 写入 prompt 的 `[来源N]` 标签一一对应;
    source 保留 chunk 级身份 (chunk_id / chunk_ids), 供后续语义校验取证据原文。
    """
    return {i: d for i, d in enumerate(docs or [], start=1)}


def parse_citations(answer: str) -> list[int]:
    """解析答案中出现的全部引用编号 (按出现顺序, 去重)。"""
    seen: list[int] = []
    for m in CITATION_RE.finditer(answer or ""):
        try:
            n = int(m.group(1))
        except ValueError:  # noqa: PERF203 — 正则已保证是数字, 兜底防御
            continue
        if n not in seen:
            seen.append(n)
    return seen


def strip_invalid_citations(answer: str, valid_ids: Iterable[int]) -> tuple[str, int]:
    """剥离不在登记表内的引用标记。返回 (清洗后的答案, 被剥离的标记数)。

    只删标记本身, 不改动其余文字 —— 避免把"编造引用"变成"篡改答案"。
    """
    valid = {int(i) for i in valid_ids}
    dropped = 0

    def _sub(m: re.Match) -> str:
        nonlocal dropped
        try:
            n = int(m.group(1))
        except ValueError:
            return m.group(0)
        if n in valid:
            return m.group(0)
        dropped += 1
        return ""

    cleaned = CITATION_RE.sub(_sub, answer or "")
    return cleaned, dropped


def sanitize_answer(answer: str, docs: Iterable[dict] | None) -> tuple[str, int]:
    """越界引用丢弃的统一入口: 建登记表 → 剥离越界标记 → 计数告警。

    返回 (清洗后的答案, 被剥离的标记数)。**任何异常都不得影响问答主流程**:
    解析失败时原样返回答案 (与"宁可少拦一次, 不可让护栏自身故障阻断回答"一致)。
    """
    try:
        registry = build_registry(docs)
        cleaned, dropped = strip_invalid_citations(answer, registry.keys())
        if dropped:
            from api.core.metrics import citation_invalid_total

            citation_invalid_total.inc(dropped)
            logger.warning(
                "引用越界丢弃: 剥离 %d 个不在登记表内的引用标记 (登记表大小=%d)",
                dropped,
                len(registry),
            )
        return cleaned, dropped
    except Exception as e:  # noqa: BLE001 — 引用清洗不得阻断回答
        logger.warning("引用清洗失败(忽略): %s", str(e)[:120])
        return answer, 0


def verify_citations(answer: str, docs: Iterable[dict] | None) -> list[int]:
    """语义级引用核验 (预留接口)。返回**未通过校验**的引用编号列表。

    未注册校验器时恒返回 [] —— 本次只做越界丢弃, 不引入 NLI 模型。
    注册校验器后: 对答案中每个引用编号, 取该来源的原文作为 evidence,
    以答案全文作为 claim 交给校验器; 返回 False 视为"引用无据"。
    """
    verifier = _VERIFIER
    if verifier is None:
        return []
    try:
        registry = build_registry(docs)
        failed: list[int] = []
        for n in parse_citations(answer):
            src = registry.get(n)
            if src is None:
                continue  # 越界引用已由 strip_invalid_citations 剥离
            evidence = (src.get("context_full") or src.get("content") or "") if isinstance(src, dict) else ""
            if not evidence:
                continue
            try:
                ok = bool(verifier(answer, evidence))
            except Exception as e:  # noqa: BLE001 — 单条校验失败不影响其余
                logger.debug("引用语义校验单条失败(跳过) n=%s: %s", n, str(e)[:80])
                continue
            if not ok:
                failed.append(n)
        return failed
    except Exception as e:  # noqa: BLE001 — 校验接口不得阻断回答
        logger.warning("引用语义校验失败(忽略): %s", str(e)[:120])
        return []


def check_citation_attribution(answer: str, docs: Iterable[dict] | None) -> list[dict]:
    """Sentence-level semantic citation audit with Prometheus counting.

    Never raises or mutates the answer text; returns structured warning dicts
    (``citation``, ``claim``, ``reason``, ``detail``) for observability/UI hints.
    """
    try:
        from api.core.citation_verifier import audit_citations

        findings = audit_citations(answer, docs)
        if findings:
            from api.core.metrics import citation_misattributed_total

            for f in findings:
                citation_misattributed_total.labels(reason=f.reason).inc()
        return [f.to_dict() for f in findings]
    except Exception as e:  # noqa: BLE001 — 语义审计不得阻断回答
        logger.warning("句级引用语义审计失败(忽略): %s", str(e)[:120])
        return []

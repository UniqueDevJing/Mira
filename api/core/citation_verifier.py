"""Deterministic sentence-level citation attribution & polarity verifier.

Complements ``api.core.citations.sanitize_answer`` (which only drops out-of-range
``[来源N]`` tags). This module inspects each cited sentence against the referenced
source chunk using zero-LLM, millisecond rules:

1. **Numeric anchor check** — concrete numbers in a claim (excluding list indices)
   should appear in the cited source text.
2. **Negation polarity conflict** — flags direct flips such as source saying
   ``不支持七天无理由`` while the claim asserts ``支持七天无理由`` under that citation.
3. **Key-term overlap check** — flags ``[来源1]`` pointing to an unrelated chunk
   (classic misattribution where content actually came from ``[来源2]``).
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

from api.core.citations import CITATION_RE, build_registry

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[。！？；\n.!?;])")
_NUMBER_RE = re.compile(r"(?<!\d)(\d+(?:,\d{3})*(?:\.\d+)?)(?:\s*(%|％|元|万元|亿元|万|亿|天|日|年|月|小时|分钟|次|倍|个|名|项))?")
_LIST_PREFIX_RE = re.compile(r"^\s*\d+\s*[.、)\]]\s*")
_ASCII_TOKEN_RE = re.compile(r"[a-z0-9_.-]{2,}")
_CJK_RUN_RE = re.compile(r"[\u4e00-\u9fff]{2,}")

# Lightweight stopwords that add noise to Chinese/English overlap scores.
_STOPWORDS = frozenset(
    {
        "我们",
        "可以",
        "进行",
        "需要",
        "通过",
        "如果",
        "因为",
        "所以",
        "以及",
        "相关",
        "包括",
        "根据",
        "提供",
        "情况",
        "问题",
        "方式",
        "用户",
        "系统",
        "支持",
        "使用",
        "说明",
        "以下",
        "以上",
        "其中",
        "对于",
        "关于",
        "the",
        "and",
        "for",
        "with",
        "this",
        "that",
        "from",
        "are",
        "is",
    }
)

_NEGATION_PATTERNS = (
    re.compile(r"不支持([^\s，。！？；,.;!?]{2,8})"),
    re.compile(r"不能([^\s，。！？；,.;!?]{2,8})"),
    re.compile(r"不可([^\s，。！？；,.;!?]{2,8})"),
    re.compile(r"不得([^\s，。！？；,.;!?]{2,8})"),
    re.compile(r"无法([^\s，。！？；,.;!?]{2,8})"),
    re.compile(r"禁止([^\s，。！？；,.;!?]{2,8})"),
    re.compile(r"没有([^\s，。！？；,.;!?]{2,8})"),
    re.compile(r"未([^\s，。！？；,.;!?]{2,8})"),
)

_NEGATIVE_VERB_PREFIXES = ("不支持", "不能", "不可", "不得", "无法", "禁止", "没有", "未")


@dataclass(frozen=True)
class CitationFinding:
    """Structured finding for one potentially misattributed citation."""

    citation: int
    claim: str
    reason: str  # "number_unsupported" | "polarity_conflict" | "low_overlap"
    detail: str

    def to_dict(self) -> dict[str, object]:
        return {
            "citation": self.citation,
            "claim": self.claim,
            "reason": self.reason,
            "detail": self.detail,
        }


def _strip_tags(text: str) -> str:
    return CITATION_RE.sub("", text or "").strip()


def _extract_tokens(text: str) -> set[str]:
    clean = _strip_tags(text).lower()
    tokens: set[str] = set()
    for tok in _ASCII_TOKEN_RE.findall(clean):
        if tok not in _STOPWORDS:
            tokens.add(tok)
    for run in _CJK_RUN_RE.findall(clean):
        if len(run) == 2:
            if run not in _STOPWORDS:
                tokens.add(run)
        else:
            for i in range(len(run) - 1):
                bg = run[i : i + 2]
                if bg not in _STOPWORDS:
                    tokens.add(bg)
    return tokens


def _extract_numbers(text: str) -> set[str]:
    stripped = _LIST_PREFIX_RE.sub("", _strip_tags(text))
    found: set[str] = set()
    for m in _NUMBER_RE.finditer(stripped):
        raw_num = m.group(1).replace(",", "")
        unit = (m.group(2) or "").replace("％", "%")
        # Ignore trivial standalone integers <= 2 without unit (e.g. "第1步", "2种")
        if not unit and raw_num in {"0", "1", "2"}:
            continue
        found.add(f"{raw_num}{unit}")
    return found


def _has_polarity_conflict(claim: str, evidence: str) -> str | None:
    """Detect direct negation flips between claim and cited evidence."""
    c_text = _strip_tags(claim)
    e_text = _strip_tags(evidence)

    # Case 1: evidence negates "<phrase>", claim affirms "<phrase>" without negation before it.
    for pat in _NEGATION_PATTERNS:
        for m in pat.finditer(e_text):
            stem = m.group(1)[:4]
            if len(stem) >= 2 and stem in c_text:
                idx = c_text.find(stem)
                prefix = c_text[max(0, idx - 4) : idx]
                if not any(neg in prefix for neg in _NEGATIVE_VERB_PREFIXES):
                    return f"来源否定『{m.group(0)}』，但回答引用时未保留否定语义"

    # Case 2: claim negates "<phrase>", evidence contains affirmative "<phrase>" without negation.
    for pat in _NEGATION_PATTERNS:
        for m in pat.finditer(c_text):
            stem = m.group(1)[:4]
            if len(stem) >= 2 and stem in e_text:
                idx = e_text.find(stem)
                prefix = e_text[max(0, idx - 4) : idx]
                if not any(neg in prefix for neg in _NEGATIVE_VERB_PREFIXES):
                    return f"回答否定『{m.group(0)}』，但引用来源原文未否定"
    return None


def verify_claim_against_evidence(
    claim: str,
    evidence: str,
    *,
    min_overlap: float = 0.15,
    min_claim_tokens: int = 4,
) -> tuple[bool, str, str]:
    """Check one claim sentence against its cited evidence chunk.

    Returns ``(ok, reason, detail)`` where ``reason`` is ``"ok"`` or one of
    ``"number_unsupported"``, ``"polarity_conflict"``, ``"low_overlap"``.
    """
    clean_claim = _strip_tags(claim)
    clean_ev = _strip_tags(evidence)
    if not clean_claim or not clean_ev:
        return True, "ok", ""

    conflict = _has_polarity_conflict(clean_claim, clean_ev)
    if conflict is not None:
        return False, "polarity_conflict", conflict

    claim_nums = _extract_numbers(clean_claim)
    if claim_nums:
        ev_compact = clean_ev.replace(",", "").replace(" ", "").replace("％", "%")
        missing = [n for n in sorted(claim_nums) if n not in ev_compact]
        if missing:
            return (
                False,
                "number_unsupported",
                f"回答数字 {missing} 未出现在所引来源原文中",
            )

    claim_tokens = _extract_tokens(clean_claim)
    if len(claim_tokens) >= min_claim_tokens:
        ev_tokens = _extract_tokens(clean_ev)
        overlap = len(claim_tokens & ev_tokens) / len(claim_tokens)
        if overlap < min_overlap:
            return (
                False,
                "low_overlap",
                f"回答与所引来源关键词重合率过低 ({overlap:.2f} < {min_overlap:.2f})",
            )

    return True, "ok", ""


def default_citation_verifier(claim: str, evidence: str) -> bool:
    """Adapter matching ``api.core.citations.CitationVerifier`` signature."""
    ok, _reason, _detail = verify_claim_against_evidence(claim, evidence)
    return ok


def split_cited_sentences(answer: str) -> list[tuple[str, list[int]]]:
    """Split answer into sentences paired with the ``[来源N]`` IDs cited inside each."""
    pairs: list[tuple[str, list[int]]] = []
    for raw_sent in _SENTENCE_SPLIT_RE.split(answer or ""):
        sent = raw_sent.strip()
        if not sent:
            continue
        ids: list[int] = []
        for m in CITATION_RE.finditer(sent):
            n = int(m.group(1))
            if n not in ids:
                ids.append(n)
        if ids:
            pairs.append((sent, ids))
    return pairs


def audit_citations(answer: str, docs: Iterable[dict] | None) -> list[CitationFinding]:
    """Run sentence-level attribution checks for every valid ``[来源N]`` in ``answer``."""
    registry = build_registry(docs)
    findings: list[CitationFinding] = []
    for sent, ids in split_cited_sentences(answer):
        for n in ids:
            src = registry.get(n)
            if not isinstance(src, dict):
                continue
            evidence = str(src.get("context_full") or src.get("content") or "")
            if not evidence:
                continue
            ok, reason, detail = verify_claim_against_evidence(sent, evidence)
            if not ok:
                findings.append(
                    CitationFinding(
                        citation=n,
                        claim=_strip_tags(sent)[:160],
                        reason=reason,
                        detail=detail,
                    )
                )
    return findings

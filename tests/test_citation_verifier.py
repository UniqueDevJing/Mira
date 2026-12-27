"""Unit tests for deterministic sentence-level citation attribution verifier (MR-M1)."""

from __future__ import annotations

from api.core.citation_verifier import (
    audit_citations,
    default_citation_verifier,
    verify_claim_against_evidence,
)
from api.core.citations import (
    check_citation_attribution,
    register_citation_verifier,
    verify_citations,
)


def _sample_docs() -> list[dict]:
    return [
        {
            "doc_id": "policy-refund",
            "content": "普通商品支持七天无理由退款，退款将在3个工作日内原路退回。",
        },
        {
            "doc_id": "policy-digital",
            "content": "虚拟会员与已激活软件产品不支持七天无理由退款。",
        },
    ]


def test_valid_citation_passes() -> None:
    ok, reason, _detail = verify_claim_against_evidence(
        "普通商品支持七天无理由退款，3个工作日内退回[来源1]。",
        _sample_docs()[0]["content"],
    )
    assert ok is True
    assert reason == "ok"


def test_misattributed_citation_low_overlap_flagged() -> None:
    docs = [
        {"doc_id": "d1", "content": "数据中心位于北京，采用双路供电和冷通道隔离设计。"},
        {"doc_id": "d2", "content": "企业版客服提供全年无休电话专线响应服务。"},
    ]
    findings = audit_citations("企业版客服提供全年无休电话专线响应服务[来源1]。", docs)
    assert len(findings) == 1
    assert findings[0].citation == 1
    assert findings[0].reason == "low_overlap"


def test_polarity_conflict_flagged() -> None:
    docs = _sample_docs()
    findings = audit_citations("虚拟会员产品支持七天无理由退款[来源2]。", docs)
    assert len(findings) == 1
    assert findings[0].citation == 2
    assert findings[0].reason == "polarity_conflict"


def test_number_unsupported_flagged() -> None:
    docs = [{"doc_id": "d1", "content": "标准版试用期为7天，过期后自动转为只读模式。"}]
    findings = audit_citations("标准版试用期为14天，过期后自动转为只读模式[来源1]。", docs)
    assert len(findings) == 1
    assert findings[0].reason == "number_unsupported"
    assert "14天" in findings[0].detail


def test_mixed_sentences_flags_only_bad_citation() -> None:
    answer = (
        "普通商品支持七天无理由退款，3个工作日内退回[来源1]。"
        "虚拟会员支持七天无理由退款[来源2]。"
    )
    findings = audit_citations(answer, _sample_docs())
    assert [f.citation for f in findings] == [2]
    assert findings[0].reason == "polarity_conflict"


def test_integrates_with_citations_registry_hook_and_metrics() -> None:
    docs = _sample_docs()
    try:
        register_citation_verifier(default_citation_verifier)
        failed = verify_citations("虚拟会员支持七天无理由退款[来源2]。", docs)
        assert failed == [2]
    finally:
        register_citation_verifier(None)

    warnings = check_citation_attribution("虚拟会员支持七天无理由退款[来源2]。", docs)
    assert len(warnings) == 1
    assert warnings[0]["citation"] == 2
    assert warnings[0]["reason"] == "polarity_conflict"


def test_check_citation_attribution_never_raises_on_bad_input() -> None:
    assert check_citation_attribution("", None) == []
    assert check_citation_attribution("无引用文本", [{"content": "abc"}]) == []

"""Tests for Finance Guard 2.0 bounded N-item subset sum/mean recomputation (MR-M2)."""

from __future__ import annotations

from datetime import UTC, datetime

from engines.finance.crosscheck import Source
from engines.finance.verifier import verify_finance_answer

_NOW = datetime(2026, 12, 27, tzinfo=UTC)


def _src(text: str, name: str = "report-2026") -> list[Source]:
    return [Source(name=name, text=text, as_of=_NOW)]


def test_three_item_sum_is_exempted_as_computed() -> None:
    sources = _src("Q1营收1.2亿元，Q2营收2.3亿元，Q3营收1.5亿元。")
    verdict = verify_finance_answer("前三季度合计营收5.0亿元。", sources, now=_NOW)
    assert not verdict.failed
    assert any(f.kind == "computed" and "多项合计" in f.message for f in verdict.findings)


def test_four_item_sum_is_exempted_as_computed() -> None:
    sources = _src("各区域收入分别为1亿元、2亿元、3亿元、4亿元。")
    verdict = verify_finance_answer("总收入为10亿元。", sources, now=_NOW)
    assert not verdict.failed
    assert any(f.kind == "computed" and "多项合计" in f.message for f in verdict.findings)


def test_three_item_mean_is_exempted_as_computed() -> None:
    sources = _src("近三月费用为1.1亿元、2.2亿元、3.0亿元。")
    verdict = verify_finance_answer("月均费用为2.1亿元。", sources, now=_NOW)
    assert not verdict.failed
    assert any(f.kind == "computed" and "多项均值" in f.message for f in verdict.findings)


def test_fabricated_total_still_fails() -> None:
    sources = _src("Q1营收1.2亿元，Q2营收2.3亿元，Q3营收1.5亿元。")
    verdict = verify_finance_answer("前三季度合计营收9.8亿元。", sources, now=_NOW)
    assert verdict.verdict == "fail"
    assert any(f.kind == "unsupported" for f in verdict.findings)


def test_cross_unit_does_not_falsely_exempt() -> None:
    sources = _src("毛利率10%，净利率5%，增速3%。")
    verdict = verify_finance_answer("全年净利润18亿元。", sources, now=_NOW)
    assert verdict.verdict == "fail"
    assert any(f.kind == "unsupported" for f in verdict.findings)

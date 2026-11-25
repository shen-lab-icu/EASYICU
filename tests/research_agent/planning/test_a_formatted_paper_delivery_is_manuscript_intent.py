"""A delivered paper that names its format is still a request for the paper.

「请交付可供作者审阅的 PDF 稿件、BibTeX 参考文献…」 and "Deliver a PDF manuscript,
BibTeX references, …" named the paper with its document format. The intent
reader only knew bare "deliver a manuscript" and 「写成论文」, so the host
recommended the analysis package instead of the manuscript documents.
"""
import pytest

from easyicu.research_agent.contracts.product_files import manuscript_delivery_intent
from easyicu.research_agent.planning.requirement_coverage import prefill_plan_deliverables

ANALYSIS = "Compare in-hospital death between the two synthetic exposure groups."
FORMATTED_PAPER = (
    "请交付可供作者审阅的 PDF 稿件、BibTeX 参考文献、汇总结果表和运行日志。",
    "Deliver a PDF manuscript for author review, BibTeX references, result tables, and a run log.",
    "Provide the typeset paper and the analysis code.",
    "导出可供作者审阅的论文 PDF、汇总结果表和运行日志。",
    "提供稿件和结果表。",
)
NOT_A_PAPER = (
    "Deliver result tables, figures, and a run log.",
    "请交付汇总结果表和运行日志。",
    "提供参考论文中的定义。",
    "提供三篇参考论文。",
    "提供与既往论文相同的队列定义。",
    "不要交付 PDF 稿件。",
    "Do not deliver a PDF manuscript.",
)
DOCUMENTS = ("manuscript_pdf", "references")


@pytest.mark.parametrize("delivery", FORMATTED_PAPER)
def test_a_formatted_paper_delivery_recommends_the_manuscript(delivery):
    assert manuscript_delivery_intent(delivery)
    from_request = prefill_plan_deliverables(f"{ANALYSIS}\n\n{delivery}", infer_default=True)
    assert from_request.recommended_default.basis == "request_manuscript_intent"
    assert from_request.recommended_default.outputs[:2] == DOCUMENTS
    from_stated = prefill_plan_deliverables(
        ANALYSIS, infer_default=True, stated_requirements=({"kind": "delivery", "quote": delivery},),
    )
    assert from_stated.recommended_default.basis == "stated_manuscript_requirement"


@pytest.mark.parametrize("delivery", NOT_A_PAPER)
def test_other_deliveries_and_exclusions_are_not_a_paper_request(delivery):
    assert not manuscript_delivery_intent(delivery)

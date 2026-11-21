"""A question that lists its deliverables after "包括" / "including" asks for each one (0.1.5, E2).

The E2 question names "结果表、…、正文、引用、Web 预览和可下载 PDF" after "包括", mixed in
one clause with methods the study must describe.  The card then left the preview, PDF and
references as unanswered choices.  Each list item is read on its own, so a document name in a
delivery-only item is requested while a method or variable item never becomes a delivery.
"""

from __future__ import annotations

import pytest

from easyicu.research_agent.contracts.product_files import DeliveryRequest, delivery_requests

E2_QUESTION = (
    "在 MIMIC-IV 成人 ICU 患者中，评估入科后前24小时最高乳酸与院内死亡之间的关系，并完成可供期刊投稿前作者审阅的"
    "完整研究交付，包括有文献依据的研究设计、数据与人群说明、可复现分析、缺失与重复入住处理、必要的诊断和敏感性分析、"
    "结果表、信息充分且可读的图表、正文、引用、Web 预览和可下载 PDF；对无法支持的结论明确保留。"
)
ALL = {"article_preview", "manuscript_pdf", "references"}


def _read(question):
    return {kind: verdict for kind, verdict in delivery_requests(question).items()}


def test_the_listed_documents_of_a_full_delivery_request_are_all_requested():
    assert {kind for kind, verdict in _read(E2_QUESTION).items() if verdict is DeliveryRequest.REQUESTED} == ALL


@pytest.mark.parametrize("question", (
    "Please include the methods, tables, references, a web preview and a PDF.",
    "Estimate lactate and death, including the design basis, results tables, references, a web preview and a PDF.",
))
def test_an_english_include_list_is_read_item_by_item(question):
    assert {kind for kind, verdict in _read(question).items() if verdict is DeliveryRequest.REQUESTED} == ALL


def test_an_item_that_names_no_document_requests_nothing():
    verdicts = _read("包括有文献依据的研究设计、数据与人群说明、可复现分析")

    assert set(verdicts.values()) == {DeliveryRequest.UNMENTIONED}


def test_an_exclusion_before_the_list_still_holds():
    verdicts = _read("不要 PDF，包括参考文献")

    assert verdicts["manuscript_pdf"] is DeliveryRequest.NOT_REQUESTED
    assert verdicts["article_preview"] is DeliveryRequest.UNMENTIONED


def test_a_document_named_only_inside_a_method_item_is_not_requested_through_it():
    verdicts = _read("包括基于在线预览数据的敏感性分析")

    assert verdicts["article_preview"] is not DeliveryRequest.REQUESTED

"""Unit and graph-execution tests for NexusNode AI's Evaluator-Optimizer workflow."""

from __future__ import annotations

from pathlib import Path
import sys
import unittest

from langgraph.graph import END
from pydantic import ValidationError

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.graph_schema import (  # noqa: E402
    CriterionScore,
    FinancialReportState,
    ReportEvaluationRubric,
    build_evaluator_optimizer_graph,
    route_evaluation,
    run_pydantic_structural_gate,
)

SAMPLE_REPORT_PATH = PROJECT_ROOT / "data" / "hallucinated_report_sample.md"

CLEAN_VALID_REPORT = """# Financial Performance Report: NovaTech Global (Q3)

## 1. Executive Overview
NovaTech Global delivered $45.0M in Q3 revenue, representing 12% year-over-year expansion in enterprise subscriptions while managing elevated cloud infrastructure expenditure.

## 2. Key Metrics & Financials

| Metric | Q1 | Q2 | Q3 |
| :--- | :--- | :--- | :--- |
| **Gross Revenue** | $38.0M | $40.2M | $45.0M |
| **Operating Margin** | 18.0% | 19.5% | 17.2% |

## 3. Expense Breakdown
- **Cloud Infrastructure**: $14,200,000
- **Payroll**: $19,500,000
- **Total Operating Expenses**: $33,700,000

## 4. Summary and Forward-Looking Statements
Management remains focused on cloud unit-cost optimization entering Q4, with final audited EPS scheduled for release next week.
"""


class TestGraphSchemaAndRouting(unittest.TestCase):
    """Verify state schema, Pydantic rubric invariants, Stage 1 gate, and LangGraph routing."""

    def test_route_evaluation_thresholds_and_cap(self) -> None:
        passing_state: FinancialReportState = {
            "draft_report": CLEAN_VALID_REPORT,
            "evaluation_feedback": [],
            "iteration_count": 0,
            "final_score": 4,
        }
        self.assertEqual(route_evaluation(passing_state), END)

        retry_state: FinancialReportState = {
            "draft_report": "draft",
            "evaluation_feedback": ["Fix formatting"],
            "iteration_count": 2,
            "final_score": 3,
        }
        self.assertEqual(route_evaluation(retry_state), "optimizer")

        fallback_state: FinancialReportState = {
            "draft_report": "draft",
            "evaluation_feedback": ["Still ungrounded"],
            "iteration_count": 3,
            "final_score": 3,
        }
        self.assertEqual(route_evaluation(fallback_state), "human_fallback")

    def test_pydantic_rubric_enforces_bounds_and_conservative_cap(self) -> None:
        with self.assertRaises(ValidationError):
            CriterionScore(score=6, rationale="Out of range")

        rubric = ReportEvaluationRubric(
            data_extraction_accuracy=CriterionScore(score=1, rationale="Q5 hallucination."),
            financial_formatting=CriterionScore(score=5, rationale="Clean table."),
            professional_tone=CriterionScore(score=5, rationale="Formal prose."),
            final_score=5,
            feedback=["Remove fabricated Q5 column."],
        )
        self.assertEqual(rubric.final_score, 1)
        self.assertEqual(rubric.overall_score, 1)

    def test_stage1_structural_gate_catches_hallucinated_sample(self) -> None:
        sample_text = SAMPLE_REPORT_PATH.read_text(encoding="utf-8")
        result = run_pydantic_structural_gate(sample_text)
        self.assertFalse(result.passed)
        joined = "\n".join(result.errors)
        self.assertIn("2023-10-34", joined)
        self.assertIn("Q5", joined)
        self.assertIn("NaN", joined)
        self.assertIn("320.0%", joined)

    def test_stage1_structural_gate_passes_clean_report(self) -> None:
        result = run_pydantic_structural_gate(CLEAN_VALID_REPORT)
        self.assertTrue(result.passed, msg=f"Unexpected errors: {result.errors}")
        self.assertEqual(result.errors, [])

    def test_graph_recovers_within_iteration_limit(self) -> None:
        attempts = {"eval_calls": 0}

        def mock_evaluator(state: FinancialReportState) -> dict:
            attempts["eval_calls"] += 1
            if state["iteration_count"] < 2:
                return {
                    "final_score": 2,
                    "evaluation_feedback": [f"Revision needed at iter {state['iteration_count']}"],
                    "status": "revision_required",
                }
            return {
                "final_score": 5,
                "evaluation_feedback": [],
                "status": "approved",
            }

        def mock_optimizer(state: FinancialReportState) -> dict:
            return {
                "draft_report": CLEAN_VALID_REPORT,
                "iteration_count": state["iteration_count"] + 1,
            }

        graph = build_evaluator_optimizer_graph(
            evaluator_fn=mock_evaluator,
            optimizer_fn=mock_optimizer,
        )
        final_state = graph.invoke(
            {
                "draft_report": SAMPLE_REPORT_PATH.read_text(encoding="utf-8"),
                "evaluation_feedback": [],
                "iteration_count": 0,
                "final_score": 0,
            }
        )
        self.assertEqual(attempts["eval_calls"], 3)
        self.assertEqual(final_state["iteration_count"], 2)
        self.assertEqual(final_state["final_score"], 5)
        self.assertEqual(final_state["status"], "approved")

    def test_graph_escalates_to_human_fallback_at_iteration_cap(self) -> None:
        sample_text = SAMPLE_REPORT_PATH.read_text(encoding="utf-8")

        def mock_optimizer(state: FinancialReportState) -> dict:
            # Simulates an optimizer that fails to fix the structural defects
            return {
                "draft_report": sample_text,
                "iteration_count": state["iteration_count"] + 1,
            }

        graph = build_evaluator_optimizer_graph(optimizer_fn=mock_optimizer)
        final_state = graph.invoke(
            {
                "draft_report": sample_text,
                "evaluation_feedback": [],
                "iteration_count": 0,
                "final_score": 0,
            }
        )
        self.assertEqual(final_state["iteration_count"], 3)
        self.assertLess(final_state["final_score"], 4)
        self.assertEqual(final_state["status"], "human_fallback")
        self.assertTrue(
            any("human_fallback" in msg for msg in final_state["evaluation_feedback"])
        )


if __name__ == "__main__":
    unittest.main()

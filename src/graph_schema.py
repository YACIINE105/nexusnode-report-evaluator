"""LangGraph Evaluator-Optimizer schema and workflow for financial report generation.

Implements NexusNode AI's closed-loop report generation pipeline:
1. Deterministic Stage 1 Pydantic structural gate (zero tokens, sub-millisecond).
2. Heuristic Stage 2 LLM-as-a-Judge rubric evaluation (temperature=0.0).
3. Conditional routing with strict quality thresholds (>= 4) and iteration caps (< 3).
"""

from __future__ import annotations

from datetime import date
import logging
import os
import re
from typing import Callable, Literal, NotRequired, TypedDict

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field, model_validator

logger = logging.getLogger(__name__)

MAX_OPTIMIZER_ITERATIONS = 3
PASSING_SCORE_THRESHOLD = 4

EVALUATOR_SYSTEM_PROMPT = """You are an expert financial auditor and strict evaluator at NexusNode AI.
Your task is to evaluate the drafted financial report against the source data.
You must be extremely critical. Provide a score on a 1-5 scale for each of the following criteria:

CRITERIA:
1. Data Extraction Accuracy (data_extraction_accuracy): (1 = Severe hallucinations/fabricated quarters or metrics/missed data, 5 = Flawless alignment with source data)
2. Financial Formatting (financial_formatting): (1 = Erroneous structures/bad tables/NaN values/invalid dates, 5 = Perfect enterprise financial formatting)
3. Professional Tone (professional_tone): (1 = Inappropriate/casual/slang/emojis, 5 = Highly professional, objective, corporate tone)

You must return your evaluation in strict JSON format matching the schema provided.
Include specific, actionable feedback strings for any criterion scoring below 5."""

EVALUATOR_USER_PROMPT_TEMPLATE = """Input Source Data:
{source_data}

Drafted Report:
{draft_report}"""


class FinancialReportState(TypedDict):
    """Shared state propagated across the NexusNode Evaluator-Optimizer graph."""

    draft_report: str
    evaluation_feedback: list[str]
    iteration_count: int
    final_score: int
    source_data: NotRequired[str]
    structural_errors: NotRequired[list[str]]
    rubric_scores: NotRequired[dict[str, int]]
    status: NotRequired[str]


class CriterionScore(BaseModel):
    """Individual 1-5 rubric score and evidence-backed rationale."""

    score: int = Field(
        ...,
        ge=1,
        le=5,
        description="Integer rubric score from 1 (critical failure) to 5 (enterprise-grade perfection).",
    )
    rationale: str = Field(
        ...,
        min_length=1,
        description="Concise, evidence-backed explanation citing specific figures, tables, or passages.",
    )


class ReportEvaluationRubric(BaseModel):
    """Structured output schema returned by the LLM-as-a-Judge evaluator node."""

    data_extraction_accuracy: CriterionScore = Field(
        ...,
        description=(
            "1-5 score verifying factual alignment with source_data: no fabricated quarters (e.g., Q5), "
            "no invented expense categories, and no ungrounded revenue or margin figures."
        ),
    )
    financial_formatting: CriterionScore = Field(
        ...,
        description=(
            "1-5 score verifying clean markdown headings, well-formed financial tables, valid calendar dates, "
            "consistent currency formatting, and finite numeric totals (no NaN or Infinity)."
        ),
    )
    professional_tone: CriterionScore = Field(
        ...,
        description=(
            "1-5 score verifying an objective, board-ready institutional financial tone with zero slang, "
            "emojis, or flippant commentary."
        ),
    )
    final_score: int = Field(
        ...,
        ge=1,
        le=5,
        description=(
            "Conservative aggregate quality score from 1 to 5. Drafts only pass the quality gate when "
            "final_score >= 4; any single criterion below 4 caps final_score below 4."
        ),
    )
    feedback: list[str] = Field(
        default_factory=list,
        description="Actionable revision instructions for the optimizer node for every criterion scored below 5.",
    )

    @property
    def overall_score(self) -> int:
        """Alias for final_score to support callers expecting overall_score."""
        return self.final_score

    @model_validator(mode="after")
    def _enforce_conservative_aggregate(self) -> "ReportEvaluationRubric":
        """Prevent high scores on one dimension from masking critical failures on another."""
        min_criterion = min(
            self.data_extraction_accuracy.score,
            self.financial_formatting.score,
            self.professional_tone.score,
        )
        if min_criterion < PASSING_SCORE_THRESHOLD:
            self.final_score = min(self.final_score, min_criterion)
        return self


class StructuralCheckResult(BaseModel):
    """Outcome of the Stage 1 deterministic Pydantic structural gate."""

    passed: bool = Field(
        ...,
        description="True only when all deterministic date, quarter, numeric, and markdown checks pass.",
    )
    errors: list[str] = Field(
        default_factory=list,
        description="List of deterministic structural or numeric integrity violations found locally.",
    )


_ISO_DATE_RE = re.compile(r"\b(\d{4}-\d{2}-\d{2})\b")
_INVALID_QUARTER_RE = re.compile(r"\bQ([5-9]|\d{2,})\b", re.IGNORECASE)
_NAN_INF_RE = re.compile(r"\b(?:NaN|Infinity|-Infinity)\b")
_MALFORMED_HEADING_RE = re.compile(r"^#{1,6}\s+#", re.MULTILINE)
_MARGIN_LINE_RE = re.compile(r"profit\s*margin|operating\s*margin", re.IGNORECASE)
_PERCENT_RE = re.compile(r"(-?\d+(?:\.\d+)?)\s*%")


def run_pydantic_structural_gate(draft_report: str) -> StructuralCheckResult:
    """Execute Stage 1 deterministic structural validation at zero LLM token cost."""
    errors: list[str] = []
    stripped = draft_report.strip()

    if len(stripped) < 50:
        errors.append("Draft report is empty or below minimum structural length (50 chars).")
        return StructuralCheckResult(passed=False, errors=errors)

    for raw_date in _ISO_DATE_RE.findall(stripped):
        try:
            date.fromisoformat(raw_date)
        except ValueError:
            errors.append(f"Invalid calendar date detected: '{raw_date}'.")

    for bad_q in sorted(set(_INVALID_QUARTER_RE.findall(stripped))):
        errors.append(f"Invalid fiscal quarter 'Q{bad_q}' detected; only Q1-Q4 are valid.")

    if _NAN_INF_RE.search(stripped):
        errors.append("Non-finite numeric value ('NaN' or 'Infinity') detected in financial metrics.")

    if _MALFORMED_HEADING_RE.search(stripped):
        errors.append("Malformed markdown heading syntax detected (e.g., '## #').")

    for line_no, line in enumerate(stripped.splitlines(), start=1):
        if line.count("**") % 2 != 0:
            errors.append(f"Unclosed bold markdown marker '**' on line {line_no}.")
        if _MARGIN_LINE_RE.search(line):
            for pct_str in _PERCENT_RE.findall(line):
                pct_val = float(pct_str)
                if pct_val > 100.0 or pct_val < -100.0:
                    errors.append(
                        f"Implausible margin percentage ({pct_val}%) on line {line_no}; must be within [-100%, 100%]."
                    )

    lowered = stripped.lower()
    if "executive" not in lowered:
        errors.append("Missing required Executive Overview / Executive Summary section.")
    if "metric" not in lowered and "financial" not in lowered:
        errors.append("Missing required Key Metrics / Financials section.")

    return StructuralCheckResult(passed=len(errors) == 0, errors=errors)


def build_default_llm(temperature: float = 0.0):
    """Instantiate the default Gemini evaluator/optimizer chat model."""
    from langchain_google_genai import ChatGoogleGenerativeAI

    model_name = os.getenv("GEMINI_MODEL", "models/gemini-3-flash-preview").removeprefix("models/")
    api_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GOOGLE_AI_API_KEY_3")
    return ChatGoogleGenerativeAI(
        model=model_name,
        temperature=temperature,
        google_api_key=api_key,
    )


def evaluate_with_llm_judge(
    draft_report: str,
    source_data: str = "",
    llm=None,
) -> ReportEvaluationRubric:
    """Run Stage 2 LLM-as-a-Judge rubric scoring at temperature=0.0."""
    judge_llm = llm if llm is not None else build_default_llm(temperature=0.0)
    structured_judge = judge_llm.with_structured_output(ReportEvaluationRubric)
    user_prompt = EVALUATOR_USER_PROMPT_TEMPLATE.format(
        source_data=source_data or "No external source dataset supplied; verify internal consistency and plausibility.",
        draft_report=draft_report,
    )
    return structured_judge.invoke(
        [
            SystemMessage(content=EVALUATOR_SYSTEM_PROMPT),
            HumanMessage(content=user_prompt),
        ]
    )


def route_evaluation(
    state: FinancialReportState,
) -> Literal["__end__", "optimizer", "human_fallback"]:
    """Route the workflow based on evaluation score and bounded iteration count."""
    if state["final_score"] >= PASSING_SCORE_THRESHOLD:
        return END
    if state["iteration_count"] < MAX_OPTIMIZER_ITERATIONS:
        return "optimizer"
    return "human_fallback"


def build_evaluator_optimizer_graph(
    *,
    evaluator_fn: Callable[[FinancialReportState], dict] | None = None,
    optimizer_fn: Callable[[FinancialReportState], dict] | None = None,
    generator_fn: Callable[[FinancialReportState], dict] | None = None,
    llm=None,
    run_llm_judge_after_structural_fail: bool = False,
):
    """Build and compile the LangGraph Evaluator-Optimizer StateGraph."""

    def draft_generator_node(state: FinancialReportState) -> dict:
        if state.get("draft_report", "").strip():
            return {"status": state.get("status", "draft_ready")}
        if generator_fn is not None:
            return generator_fn(state)
        active_llm = llm if llm is not None else build_default_llm(temperature=0.2)
        source_data = state.get("source_data", "")
        response = active_llm.invoke(
            [
                SystemMessage(
                    content=(
                        "You are a senior financial analyst at NexusNode AI. Write a strictly grounded, "
                        "enterprise-grade financial report using only verified facts from the source data."
                    )
                ),
                HumanMessage(content=f"Source Data:\n{source_data}"),
            ]
        )
        return {"draft_report": str(response.content), "status": "draft_generated"}

    def evaluator_node(state: FinancialReportState) -> dict:
        if evaluator_fn is not None:
            return evaluator_fn(state)

        draft = state["draft_report"]
        source_data = state.get("source_data", "")
        structural = run_pydantic_structural_gate(draft)

        if not structural.passed and not run_llm_judge_after_structural_fail:
            logger.info("Stage 1 Pydantic gate failed with %d errors; skipping LLM judge.", len(structural.errors))
            return {
                "final_score": 1,
                "evaluation_feedback": structural.errors,
                "structural_errors": structural.errors,
                "rubric_scores": {
                    "data_extraction_accuracy": 1,
                    "financial_formatting": 1,
                    "professional_tone": 1,
                },
                "status": "structural_gate_failed",
            }

        rubric = evaluate_with_llm_judge(draft_report=draft, source_data=source_data, llm=llm)
        combined_feedback = list(structural.errors) + list(rubric.feedback)
        if not combined_feedback and rubric.final_score < PASSING_SCORE_THRESHOLD:
            combined_feedback = [
                f"Data extraction ({rubric.data_extraction_accuracy.score}/5): {rubric.data_extraction_accuracy.rationale}",
                f"Formatting ({rubric.financial_formatting.score}/5): {rubric.financial_formatting.rationale}",
                f"Tone ({rubric.professional_tone.score}/5): {rubric.professional_tone.rationale}",
            ]

        final_score = 1 if not structural.passed else rubric.final_score
        return {
            "final_score": final_score,
            "evaluation_feedback": combined_feedback,
            "structural_errors": structural.errors,
            "rubric_scores": {
                "data_extraction_accuracy": rubric.data_extraction_accuracy.score,
                "financial_formatting": rubric.financial_formatting.score,
                "professional_tone": rubric.professional_tone.score,
            },
            "status": "approved" if final_score >= PASSING_SCORE_THRESHOLD else "revision_required",
        }

    def optimizer_node(state: FinancialReportState) -> dict:
        next_iter = state["iteration_count"] + 1
        if optimizer_fn is not None:
            updates = optimizer_fn(state)
            updates.setdefault("iteration_count", next_iter)
            updates.setdefault("status", "optimized")
            return updates

        active_llm = llm if llm is not None else build_default_llm(temperature=0.0)
        feedback_block = "\n".join(f"- {item}" for item in state.get("evaluation_feedback", []))
        source_data = state.get("source_data", "No source data provided; remove any ungrounded claims.")
        response = active_llm.invoke(
            [
                SystemMessage(
                    content=(
                        "You are an institutional financial report editor at NexusNode AI. "
                        "Rewrite the draft report to resolve every audit critique strictly using grounded facts."
                    )
                ),
                HumanMessage(
                    content=(
                        f"Source Data:\n{source_data}\n\n"
                        f"Audit Critique:\n{feedback_block}\n\n"
                        f"Current Draft:\n{state['draft_report']}"
                    )
                ),
            ]
        )
        return {
            "draft_report": str(response.content),
            "iteration_count": next_iter,
            "status": "optimized",
        }

    def human_fallback_node(state: FinancialReportState) -> dict:
        notice = (
            f"Escalated to human_fallback after {state['iteration_count']} optimization iterations "
            f"(final_score={state['final_score']})."
        )
        logger.warning(notice)
        updated_feedback = list(state.get("evaluation_feedback", []))
        updated_feedback.append(notice)
        return {
            "evaluation_feedback": updated_feedback,
            "status": "human_fallback",
        }

    workflow = StateGraph(FinancialReportState)
    workflow.add_node("draft_generator", draft_generator_node)
    workflow.add_node("evaluator", evaluator_node)
    workflow.add_node("optimizer", optimizer_node)
    workflow.add_node("human_fallback", human_fallback_node)

    workflow.add_edge(START, "draft_generator")
    workflow.add_edge("draft_generator", "evaluator")
    workflow.add_conditional_edges(
        "evaluator",
        route_evaluation,
        {
            END: END,
            "optimizer": "optimizer",
            "human_fallback": "human_fallback",
        },
    )
    workflow.add_edge("optimizer", "evaluator")
    workflow.add_edge("human_fallback", END)

    return workflow.compile()

# Evaluator & Feedback Loop Specification

**Company:** NexusNode AI  
**Project:** Financial Report Generation Agent  
**Author:** Mohammad Ashraf Elsayed, Senior LLM Engineer  
**Date:** December 31, 2026  
**Implementation Reference:** [`src/graph_schema.py`](../src/graph_schema.py)

---

## 1. Judge Configuration

To guarantee deterministic, reproducible, and strictly critical grading across staging and production runs, the Stage 2 LLM-as-a-Judge must be configured with:

- **Temperature:** `0.0` (`temperature=0.0`)
- **Output Mode:** Strict structured JSON bound to `ReportEvaluationRubric` (`with_structured_output(ReportEvaluationRubric)`)
- **Pre-Condition:** Runs only after Stage 1 (`run_pydantic_structural_gate`) returns `passed=True` (unless explicitly configured for diagnostic full-rubric auditing).

---

## 2. LLM-as-a-Judge Prompt Template

### 2.1 System Prompt (`EVALUATOR_SYSTEM_PROMPT`)

```text
You are an expert financial auditor and strict evaluator at NexusNode AI.
Your task is to evaluate the drafted financial report against the source data.
You must be extremely critical. Provide a score on a 1-5 scale for each of the following criteria:

CRITERIA:
1. Data Extraction Accuracy (data_extraction_accuracy): (1 = Severe hallucinations/fabricated quarters or metrics/missed data, 5 = Flawless alignment with source data)
2. Financial Formatting (financial_formatting): (1 = Erroneous structures/bad tables/NaN values/invalid dates, 5 = Perfect enterprise financial formatting)
3. Professional Tone (professional_tone): (1 = Inappropriate/casual/slang/emojis, 5 = Highly professional, objective, corporate tone)

You must return your evaluation in strict JSON format matching the schema provided.
Include specific, actionable feedback strings for any criterion scoring below 5.
```

### 2.2 User Prompt (`EVALUATOR_USER_PROMPT_TEMPLATE`)

```text
Input Source Data:
{source_data}

Drafted Report:
{draft_report}
```

---

## 3. Scoring Rubric (1–5 Scale)

Every criterion is represented by `CriterionScore(score: int [1..5], rationale: str)` inside `ReportEvaluationRubric`:

| Score | `data_extraction_accuracy` | `financial_formatting` | `professional_tone` |
| :---: | :--- | :--- | :--- |
| **1** | Severe hallucinations: fabricated quarters (`Q5`), invented expenses (*Intergalactic Travel Tariffs*), impossible margins (`320%`), or contradicted source numbers. | Broken Markdown (`## #`), unclosed bold markers, `NaN`/`Infinity` values, invalid calendar dates (`2023-10-34`), or unreadable tables. | Slang, emojis (`🚀`, `💸`), jokes (*"YOLO!"*, *"hit the bar early"*), or reckless/unprofessional commentary. |
| **2** | Major ungrounded claims, missing primary KPIs from `source_data`, or unverified estimates presented as fact. | Missing required sections, inconsistent units/currencies, or misaligned table columns. | Overly casual phrasing, hype language, or colloquialisms unsuitable for investors. |
| **3** | Core metrics present, but minor discrepancies, ambiguous qualifiers, or omitted context from `source_data`. | Valid Markdown structure, but minor layout inconsistencies or missing subtotal clarity. | Generally business-oriented, but contains mild informality or promotional bias. |
| **4** | Accurate extraction matching `source_data` with no hallucinations; minor non-material wording refinement possible. | Clean, enterprise-grade Markdown tables, valid ISO dates, and consistent financial formatting. | Objective, restrained, institutional tone suitable for executive circulation. |
| **5** | 100% verbatim numeric and factual alignment with `source_data`; complete metric coverage and zero extrapolation. | Flawless audit-ready tables, balanced totals, clean section hierarchy, and consistent currency/precision. | Exemplary institutional financial prose ready for board/audit distribution. |

### 3.1 Conservative Aggregate Score Rule

`ReportEvaluationRubric._enforce_conservative_aggregate` enforces a strict safety invariant:

$$\text{min\_criterion} = \min(\text{data\_extraction\_accuracy.score},\ \text{financial\_formatting.score},\ \text{professional\_tone.score})$$

If $\text{min\_criterion} < 4$, then `final_score` is clamped to $\min(\text{final\_score}, \text{min\_criterion})$.  
**Effect:** A draft that scores `5` on formatting and tone but `1` on data accuracy **cannot** average above `4` and pass the gate.

---

## 4. Thresholds, Iteration Cap & Conditional Routing (`route_evaluation`)

The LangGraph conditional edge `route_evaluation(state: FinancialReportState)` enforces exact, deterministic control flow:

```python
def route_evaluation(
    state: FinancialReportState,
) -> Literal["__end__", "optimizer", "human_fallback"]:
    if state["final_score"] >= 4:
        return END
    if state["iteration_count"] < 3:
        return "optimizer"
    return "human_fallback"
```

### 4.1 State Transition Rules

| Condition | Next Node | State Updates & Behavior |
| :--- | :--- | :--- |
| `final_score >= 4` | `END` (`"__end__"`) | Draft meets quality bar; workflow completes and outputs `draft_report`. |
| `final_score < 4` and `iteration_count < 3` | `"optimizer"` | `optimizer` receives `evaluation_feedback` + `source_data`, rewrites `draft_report`, and increments `iteration_count += 1`, then loops back to `evaluator`. |
| `final_score < 4` and `iteration_count >= 3` | `"human_fallback"` | Loop short-circuits immediately after 3 failed optimization cycles. `human_fallback` appends an escalation notice to `evaluation_feedback`, sets `status = "human_fallback"`, and routes to `END` for human-in-the-loop review. |

### 4.2 Maximum Execution Bound

- **Initial Draft Evaluation:** `iteration_count = 0`
- **Optimizer Pass 1 -> Re-evaluation:** `iteration_count = 1`
- **Optimizer Pass 2 -> Re-evaluation:** `iteration_count = 2`
- **Optimizer Pass 3 -> Re-evaluation:** `iteration_count = 3` -> If still `< 4`, routes to `human_fallback` -> `END`.

This caps total automated generation/rewrite cycles at **3 optimizer iterations** (at most 4 evaluation passes), preventing runaway API spend and infinite retry loops.

---

## 5. Worked Audit Example (`data/hallucinated_report_sample.md`)

When [`data/hallucinated_report_sample.md`](../data/hallucinated_report_sample.md) enters `evaluator_node` at `iteration_count = 0`:

1. **Stage 1 Pydantic Gate (`run_pydantic_structural_gate`)** immediately flags:
   - Invalid calendar date: `'2023-10-34'`
   - Invalid fiscal quarter: `'Q5'`
   - Non-finite numeric value: `'NaN'`
   - Malformed heading syntax: `'## #'`
   - Unclosed bold marker on `**Total Operating Expenses: NaN`
   - Implausible profit margin: `320.0%`
2. **Stage 2 LLM Judge** (if invoked directly via `evaluate_with_llm_judge`) assigns `1/5` across `data_extraction_accuracy`, `financial_formatting`, and `professional_tone` due to the 14-month fiscal year claim, *Intergalactic Travel Tariffs*, `NaN` total, and *"YOLO! 💸"* tone (`final_score = 1`).
3. **Conditional Router (`route_evaluation`)** observes `final_score = 1 < 4` and `iteration_count = 0 < 3`, routing the state to `"optimizer"` with itemized `evaluation_feedback`—or to `"human_fallback"` once `iteration_count == 3`.

# NexusNode Financial Report Evaluator-Optimizer

Production architecture, validation trade-off analysis, evaluator rubric specification, and LangGraph `StateGraph` implementation for NexusNode AI's automated financial report generation pipeline.

## Repository Structure

```text
financial-agent-evaluator/
├── docs/
│   ├── architecture_proposal.md   # Proposal replacing 1D SequentialChain with LangGraph
│   ├── tradeoff_analysis.md       # Pydantic vs. LLM-as-a-Judge latency/cost/scope matrix
│   └── feedback_loop_spec.md      # Judge prompt (temp=0.0), 1-5 rubric, stopping rules
├── src/
│   ├── current_sequential_chain.py # Legacy v1.0 linear chain baseline (deprecated)
│   └── graph_schema.py             # TypedDict state, Pydantic rubric, 2-stage gate & StateGraph
├── data/
│   └── hallucinated_report_sample.md # Staging failure sample (Q5, 320% margin, NaN, YOLO tone)
├── tests/
│   └── test_graph_schema.py        # Unit & graph-routing verification suite
├── requirements.txt
└── README.md
```

## Architecture Highlights

- **Closed-Loop Self-Correction (`src/graph_schema.py`):** Replaces the open-loop `SequentialChain` in `src/current_sequential_chain.py` with a cyclical LangGraph `StateGraph` managing `FinancialReportState` (`draft_report`, `evaluation_feedback`, `iteration_count`, `final_score`).
- **Two-Stage Hybrid Validation Gate:**
  1. **Stage 1 — Deterministic Pydantic Gate (`run_pydantic_structural_gate`):** Catches invalid ISO dates (`2023-10-34`), fabricated quarters (`Q5`), `NaN`/`Infinity`, implausible margins (`320%`), and broken Markdown at **0 tokens** and **< 80 ms**.
  2. **Stage 2 — LLM-as-a-Judge (`evaluate_with_llm_judge`, `temperature=0.0`):** Evaluates `data_extraction_accuracy`, `financial_formatting`, and `professional_tone` on a strict 1–5 scale using `ReportEvaluationRubric`.
- **Bounded Conditional Routing (`route_evaluation`):**
  - `final_score >= 4` → `END`
  - `final_score < 4` and `iteration_count < 3` → `optimizer`
  - `final_score < 4` and `iteration_count >= 3` → `human_fallback` → `END`

## Quickstart & Verification

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Run the offline unit and LangGraph routing test suite
python -m unittest discover -s tests -v
```

### Live Judge Smoke Check

With `GOOGLE_API_KEY` (or `GOOGLE_AI_API_KEY_3`) configured in your environment, `evaluate_with_llm_judge` in `src/graph_schema.py` can audit `data/hallucinated_report_sample.md` directly against `ReportEvaluationRubric` at `temperature=0.0`.

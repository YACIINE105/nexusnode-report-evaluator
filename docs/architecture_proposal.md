# Architecture Proposal: Evaluator-Optimizer Workflow for Financial Report Generation

**Company:** NexusNode AI  
**Project:** Financial Report Generation Agent (Q3 Release Remediation)  
**Author:** Mohammad Ashraf Elsayed, Senior LLM Engineer  
**Recipient:** Aisha Rahman, Engineering Director  
**Date:** December 31, 2026  
**Status:** FINAL PROPOSAL — Ready for Engineering Sign-Off

---

## 1. Executive Summary

The Q3 release of NexusNode AI's Financial Report Generation Agent is currently blocked in staging due to recurring numerical hallucinations, malformed Markdown tables, and unprofessional narrative drift. Root-cause analysis of our v1.0 pipeline ([`src/current_sequential_chain.py`](../src/current_sequential_chain.py)) confirms that the failure is structural rather than prompt-only: an open-loop, one-dimensional `SequentialChain` has no mechanism to inspect, reject, or repair defective outputs before they reach downstream consumers.

This proposal recommends an immediate migration to a stateful **LangGraph Evaluator-Optimizer Workflow** ([`src/graph_schema.py`](../src/graph_schema.py)). By replacing linear execution with cyclical, state-managed validation and bounded self-correction, the agent will enforce deterministic schema invariants and rubric-based quality thresholds before any client-facing report is finalized—with deterministic escalation to human review when automated recovery reaches its budget ceiling.

---

## 2. Failure Analysis of the Current Staging Baseline

Inspection of the legacy v1.0 implementation in [`src/current_sequential_chain.py`](../src/current_sequential_chain.py) and its staging output in [`data/hallucinated_report_sample.md`](../data/hallucinated_report_sample.md) reveals two compounding failure classes.

### 2.1 Architectural Flaws in `current_sequential_chain.py`

1. **Open-Loop 1D Execution:** `SequentialChain` executes `extractor_chain -> report_chain` strictly left-to-right. Once `report_chain` returns `final_report`, the pipeline terminates regardless of factual or structural validity.
2. **Hallucination-Inducing Prompts & Temperature:** `ChatOpenAI(temperature=0.7)` is paired with an extraction prompt that explicitly instructs the model to *"estimate or infer it based on standard industry growth rates"* when metrics are missing, and a report prompt that asks it to *"Be creative with the executive narrative to make the company look good."*
3. **Zero Structural or Semantic Gate:** Neither Pydantic schema checks nor rubric-based evaluation sit between generation and output delivery.

### 2.2 Observed Staging Defects (`data/hallucinated_report_sample.md`)

In the Apex Financials staging draft, the unguarded sequential chain emitted severe defects directly into the final deliverable:

- **Fabricated Fiscal Period & Revenue:** Invented a **Q5** column (`$1,250M` Gross Revenue, `$4,000M` Net Income) and rationalized it as a *"new 14-month fiscal year transition."*
- **Mathematically Impossible Margins:** Reported a **320% profit margin** in Q5 (`$4,000M / $1,250M`), explained away as *"spontaneous generation of synthetic capital within the NexusNode latent space."*
- **Fabricated Expense Line Items & `NaN` Totals:** Added **`Intergalactic Travel Tariffs: $45,000,000.00`** and failed arithmetic aggregation with **`**Total Operating Expenses: NaN`** (leaving an unclosed bold Markdown marker).
- **Invalid Date & Broken Markdown:** Emitted an impossible calendar date (`2023-10-34`) and malformed heading syntax (`## # 3. Expense Breakdown`).
- **Catastrophic Tone Violations:** Ended with informal, compliance-violating commentary (*"totally bonkers!"*, *"boatload of cash"*, *"going straight up 🚀🚀"*, *"go hit the bar early"*, *"YOLO! 💸"*).

---

## 3. Architectural Comparison: Sequential Chain vs. LangGraph Evaluator-Optimizer

| Dimension | Legacy v1.0 (`SequentialChain`) | Proposed v2.0 (LangGraph Evaluator-Optimizer) |
| :--- | :--- | :--- |
| **Execution Topology** | Open-loop 1D linear chain (`A -> B -> Output`) | Cyclical closed-loop `StateGraph` with conditional routing |
| **State Management** | Ephemeral dict keys (`extracted_metrics`, `final_report`) | Typed `FinancialReportState` tracking `draft_report`, `evaluation_feedback`, `iteration_count`, `final_score` |
| **Validation Gate** | None | Two-stage hybrid gate: deterministic Pydantic invariants + `temperature=0.0` LLM-as-a-Judge |
| **Error Correction** | None; defective drafts ship directly | `optimizer` node rewrites draft using itemized `evaluation_feedback` |
| **Loop Safety / Cost Cap** | N/A | Hard cap of `iteration_count < 3`; routes to `human_fallback` on exhaustion |
| **Observability** | Stdout verbose logs only | Per-node LangSmith / Langfuse spans for latency, token spend, and pass/escalation rates |

### 3.1 Proposed Closed-Loop Execution Flow

```mermaid
flowchart LR
    START((START)) --> GEN["draft_generator (Node)"]
    GEN --> EVAL["evaluator (Node): Stage 1 Pydantic Gate + Stage 2 LLM Judge"]
    EVAL --> ROUTE{"route_evaluation"}
    ROUTE -->|"final_score >= 4"| END((END))
    ROUTE -->|"final_score < 4 and iteration_count < 3"| OPT["optimizer (Node): Critique-Driven Rewrite"]
    OPT --> EVAL
    ROUTE -->|"final_score < 4 and iteration_count >= 3"| HUMAN["human_fallback (Node): Escalate & Audit"]
    HUMAN --> END
```

### 3.2 Why Cyclical Node Execution Solves the Staging Failures

1. **Immediate Rejection of Structural Hallucinations:** Before any LLM judge tokens are spent, Stage 1 Pydantic validation catches `2023-10-34`, `Q5`, `NaN`, `320%` margins, and `## #` headers in milliseconds (`0` tokens).
2. **Targeted Critique Injection:** When Stage 2 (`ReportEvaluationRubric`) flags semantic hallucinations such as *"Intergalactic Travel Tariffs"* or casual phrasing (*"YOLO! 💸"*), `evaluation_feedback` carries itemized remediation directives back to the `optimizer` node.
3. **Bounded Latency and Token Budget:** `route_evaluation` enforces a strict 3-iteration ceiling (`iteration_count < 3`). Unrecoverable drafts fail safely into `human_fallback` rather than looping indefinitely or leaking unverified numbers to clients.

---

## 4. Implementation & Supporting Specifications

- **Validation Cost/Latency Trade-offs:** Detailed in [`docs/tradeoff_analysis.md`](./tradeoff_analysis.md)
- **Judge Prompt, Rubric & Stopping Rules:** Specified in [`docs/feedback_loop_spec.md`](./feedback_loop_spec.md)
- **Executable Graph Schema & Routing:** Implemented in [`src/graph_schema.py`](../src/graph_schema.py)

---

## 5. Recommendation

Approve immediate deprecation of [`src/current_sequential_chain.py`](../src/current_sequential_chain.py) and promote the LangGraph Evaluator-Optimizer workflow defined in [`src/graph_schema.py`](../src/graph_schema.py) as the Q3 staging candidate, gated by LangSmith/Langfuse telemetry on pass rate, mean optimizer iterations, and human-escalation frequency.

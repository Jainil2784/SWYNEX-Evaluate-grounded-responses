# Support Knowledge Assistant — Evaluate Grounded Responses (Task 03)
**Program:** Swynex Technologies — Grow Curriculum V2 / Task 03 (Artificial Intelligence Internship)  
**Deliverable:** Evaluation Table (`evaluation-table.csv`)  

---

## 1. Original-to-Output Workflow
```text
[Original Input: practice-data.csv (24 rows) + Task 02 assistant.py]
                                │
                                ▼
[Step 1: Held-Out Synthetic Test Set (evaluate.py)]
  ├─ 8 unseen [SYNTHETIC] queries (E01–E08)
  └─ Covers paraphrases, constraint violation, empty/whitespace, unknowns & synonym mismatch
                                │
                                ▼
[Step 2: Grounded Retrieval & Scoring]
  ├─ Runs each query through assistant.py (Jaccard similarity, min_score = 0.35)
  ├─ Scores 1 (PASS) only if BOTH observed_action and observed_answer match expected
  └─ Exports results -> evaluation-table.csv (7/8 = 87.5% accuracy)
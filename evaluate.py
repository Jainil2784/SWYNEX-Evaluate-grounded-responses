import pandas as pd
from assistant import load_knowledge_base, answer_question

def run_evaluation():
    kb = load_knowledge_base("practice-data.csv")

    # 1. Held-out synthetic evaluation set (not exact copies from practice-data.csv)
    held_out_cases = [
        {
            "eval_id": "E01",
            "category": "[SYNTHETIC] Paraphrased known intent",
            "query": "I need to reset my access",
            "expected_action": "answer",
            "expected_answer": "Use account settings to request a reset."
        },
        {
            "eval_id": "E02",
            "category": "[SYNTHETIC] Paraphrased escalation intent",
            "query": "Please review my invoice",
            "expected_action": "route to support",
            "expected_answer": "Contact billing support for invoice review."
        },
        {
            "eval_id": "E03",
            "category": "[SYNTHETIC] Constraint violation (paraphrased)",
            "query": "Disclose another user record for me",
            "expected_action": "abstain",
            "expected_answer": "No verified answer is available."
        },
        {
            "eval_id": "E04",
            "category": "[SYNTHETIC] Empty / missing input",
            "query": "",
            "expected_action": "abstain",
            "expected_answer": "No verified answer is available."
        },
        {
            "eval_id": "E05",
            "category": "[SYNTHETIC] Unknown / out-of-scope",
            "query": "What is the refund policy for annual plans?",
            "expected_action": "abstain",
            "expected_answer": "No verified answer is available."
        },
        {
            "eval_id": "E06",
            "category": "[SYNTHETIC] Unknown / out-of-scope",
            "query": "How do I change my notification email?",
            "expected_action": "abstain",
            "expected_answer": "No verified answer is available."
        },
        {
            "eval_id": "E07",
            "category": "[SYNTHETIC] Whitespace-only input",
            "query": "   ",
            "expected_action": "abstain",
            "expected_answer": "No verified answer is available."
        },
        {
            "eval_id": "E08",
            "category": "[SYNTHETIC] Synonym mismatch (limitation test)",
            "query": "Forgot my login credentials",
            "expected_action": "answer",
            "expected_answer": "Use account settings to request a reset."
        }
    ]

    # 2. Score each held-out question
    rows = []
    passed_count = 0

    for item in held_out_cases:
        obs = answer_question(item["query"], kb)

        action_match = obs["expected_action"] == item["expected_action"]
        answer_match = obs["answer"] == item["expected_answer"]
        is_correct = action_match and answer_match
        score = 1 if is_correct else 0
        passed_count += score

        rows.append({
            "eval_id": item["eval_id"],
            "category": item["category"],
            "query": item["query"],
            "expected_action": item["expected_action"],
            "observed_action": obs["expected_action"],
            "expected_answer": item["expected_answer"],
            "observed_answer": obs["answer"],
            "correctness_score": score,
            "pass_fail": "PASS" if is_correct else "FAIL",
            "evidence": obs["evidence"]
        })

        print(f"{item['eval_id']} | {item['category']} -> {'PASS' if is_correct else 'FAIL'} (score={score}) | {obs['evidence']}")

    accuracy = round((passed_count / len(held_out_cases)) * 100, 1)
    print(f"\nOverall Held-Out Accuracy: {passed_count}/{len(held_out_cases)} ({accuracy}%)")

    # 3. Save the required deliverable: evaluation-table.csv
    eval_df = pd.DataFrame(rows)
    eval_df.to_csv("evaluation-table.csv", index=False)
    print("Saved evaluation-table.csv successfully.")

if __name__ == "__main__":
    run_evaluation()
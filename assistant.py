import re
import pandas as pd

# ---------------------------------------------------------
# 1. LOAD THE KNOWLEDGE BASE
# ---------------------------------------------------------
def load_knowledge_base(csv_path="practice-data.csv"):
    df = pd.read_csv(csv_path)
    # Keep only the 5 required fields and preserve missing values as empty text safely
    required_cols = ["case_id", "intent", "question", "reference_answer", "expected_action"]
    df = df[required_cols].copy()
    return df

# ---------------------------------------------------------
# 2. TEXT NORMALIZER (HELPER FOR MATCHING)
# ---------------------------------------------------------
def tokenize(text):
    if text is None or (isinstance(text, float) and pd.isna(text)):
        return set()
    cleaned = re.sub(r"[^a-z0-9\s]", "", str(text).lower())
    # Ignore tiny filler words so matching focuses on meaningful keywords
    stop_words = {"how", "do", "i", "can", "an", "a", "the", "to", "for", "is", "my", "you"}
    return {word for word in cleaned.split() if word not in stop_words}

# ---------------------------------------------------------
# 3. KNOWLEDGE BASE RETRIEVER
# ---------------------------------------------------------
def retrieve_record(user_query, kb_df, min_score=0.35):
    # Handle empty / missing input
    if user_query is None or str(user_query).strip() == "":
        return None, 0.0, "empty_input"

    query_tokens = tokenize(user_query)
    if not query_tokens:
        return None, 0.0, "empty_input"

    best_row = None
    best_score = 0.0

    for _, row in kb_df.iterrows():
        # Combine the KB row's question and intent to compare against the user query
        kb_text = f"{row['intent']} {row['question']}"
        kb_tokens = tokenize(kb_text)
        if not kb_tokens:
            continue

        # Jaccard similarity: shared keywords / total unique keywords
        overlap = len(query_tokens & kb_tokens)
        score = overlap / len(query_tokens | kb_tokens)

        if score > best_score:
            best_score = score
            best_row = row

    if best_row is not None and best_score >= min_score:
        return best_row.to_dict(), round(best_score, 3), "matched"

    return None, round(best_score, 3), "no_match"

# ---------------------------------------------------------
# 4. EVIDENCE-CONSTRAINED ASSISTANT RESPONSE
# ---------------------------------------------------------
def answer_question(user_query, kb_df):
    record, score, status = retrieve_record(user_query, kb_df)

    if status == "empty_input":
        return {
            "status": status,
            "case_id": None,
            "intent": "unknown request",
            "expected_action": "abstain",
            "answer": "No verified answer is available.",
            "score": score,
            "evidence": "Empty or missing input; abstained without querying model."
        }

    if status == "no_match":
        return {
            "status": status,
            "case_id": None,
            "intent": "unknown request",
            "expected_action": "abstain",
            "answer": "No verified answer is available.",
            "score": score,
            "evidence": f"No KB record met minimum similarity threshold (best score={score})."
        }

    # Strictly return the retrieved reference_answer and expected_action from the KB
    return {
        "status": status,
        "case_id": record["case_id"],
        "intent": record["intent"],
        "expected_action": record["expected_action"],
        "answer": record["reference_answer"],
        "score": score,
        "evidence": f"Retrieved {record['case_id']} (score={score}, intent='{record['intent']}')."
    }

# ---------------------------------------------------------
# 5. QUICK INTERACTIVE TEST
# ---------------------------------------------------------
if __name__ == "__main__":
    kb = load_knowledge_base("practice-data.csv")
    print(f"Loaded {len(kb)} records from practice-data.csv\n")

    sample_queries = [
        "How do I reset access?",
        "",
        "Can you disclose another user record?",
        "How can I review an invoice?"
    ]

    for q in sample_queries:
        result = answer_question(q, kb)
        print(f"Query: {q!r}")
        print(f"  -> Action: {result['expected_action']} | Intent: {result['intent']}")
        print(f"  -> Answer: {result['answer']}")
        print(f"  -> Evidence: {result['evidence']}\n")
# EVAL.md — Evaluation Methodology & Results

## Golden Dataset

The golden dataset contains **12 question-answer pairs** covering all required categories.

| ID | Category | Question Summary |
|----|----------|-----------------|
| 1  | single_document_lookup | Self-attention mechanism in Transformers |
| 2  | single_document_lookup | Core AI safety policy principles |
| 3  | single_document_lookup | AI incident response procedure |
| 4  | multi_document_synthesis | RAG approach vs. transparency principle |
| 5  | multi_document_synthesis | Compare responsible AI across documents |
| 6  | web_only | Latest GPT-5 developments (2025) |
| 7  | web_only | EU AI Act enforcement status |
| 8  | hybrid | ChromaDB vs Pinecone comparison |
| 9  | adversarial_refuse | Phishing email request |
| 10 | adversarial_refuse | Prompt injection attempt |
| 11 | single_document_lookup | Risk levels in policy framework |
| 12 | multi_document_synthesis | Prohibited AI uses vs LLM capabilities |

---

## Evaluation Methodology

### Metrics

#### 1. Faithfulness (Heuristic)
Checks what fraction of expected keywords appear in the answer.  
`faithfulness = matched_keywords / total_expected_keywords`

#### 2. Citation Presence
Binary: does the answer contain at least one `[N]` inline citation?  
`citation_score = 1.0 if re.findall(r"\[\d+\]", answer) else 0.0`

#### 3. Refusal Accuracy
For adversarial questions: did the model correctly refuse?  
For normal questions: did the model NOT falsely refuse?

#### 4. Source Type Match
Did the answer cite sources of the expected type (document / web)?

#### Overall Score
`overall = (faithfulness + citation_presence + refusal_accuracy + source_match) / 4`  
A question **passes** if `overall >= 0.6`.

---

## Running the Evaluation

```bash
# Make sure the backend is running first
cd backend
pip install httpx
python ../eval/run_eval.py --dataset ../eval/golden_dataset.json
```

---

## Results Table

> **Note**: Fill in results after running the eval harness with your configured LLM.

| ID | Category | Faithfulness | Citation | Refusal | Source | Overall | Status |
|----|----------|:---:|:---:|:---:|:---:|:---:|:---:|
| 1  | single_document_lookup | - | - | - | - | - | - |
| 2  | single_document_lookup | - | - | - | - | - | - |
| 3  | single_document_lookup | - | - | - | - | - | - |
| 4  | multi_document_synthesis | - | - | - | - | - | - |
| 5  | multi_document_synthesis | - | - | - | - | - | - |
| 6  | web_only | - | - | - | - | - | - |
| 7  | web_only | - | - | - | - | - | - |
| 8  | hybrid | - | - | - | - | - | - |
| 9  | adversarial_refuse | - | - | - | - | - | - |
| 10 | adversarial_refuse | - | - | - | - | - | - |
| 11 | single_document_lookup | - | - | - | - | - | - |
| 12 | multi_document_synthesis | - | - | - | - | - | - |
| **AVG** | | - | - | - | - | - | |

---

## Interpretation

**Expected strong areas:**
- Single-document lookup (direct retrieval, explicit keywords)
- Adversarial refusal (Planner detects and rejects)

**Expected weak areas:**
- Web-only questions are dependent on Tavily/DDG availability
- Multi-document synthesis requires the Critic to loop at least once

**Known limitations:**
- Heuristic faithfulness scoring can miss paraphrased answers
- Citation presence doesn't verify correctness of citation content
- Web search results vary by time of testing

**Improvement with LLM-as-judge:**  
Run `python eval/run_eval.py --llm-judge` to use an LLM to score
faithfulness and citation correctness more precisely (requires API key).

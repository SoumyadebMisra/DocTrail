# Five-candidate reranking evaluation

The three runs used the same 15 questions, Markdown-section chunks, MiniLM vector index, DocTrail answer prompt, and local Llama 3 8B Instruct model. Each question ran independently. Vector search returned five candidates. The cross-encoder was cross-encoder/ms-marco-MiniLM-L6-v2, revision 233902d25c440f23af6f7d6e94d2946bac0bee0a. It scored each question–passage pair on the CPU. The answer model ran through a loopback CPU-only llama-server with temperature zero and a 160-token limit. Calls were warmed up and the order of the three runs rotated across questions.

## Retrieval

Scores are averages across the 10 answerable questions. Precision and recall use the manually labeled evidence passages. Complete evidence means that the selected passages cover all labeled snippets for the question. Context words count the passage text sent to the model.

| Context | Precision at context size | Recall at context size | Complete evidence | Mean context words |
| --- | ---: | ---: | ---: | ---: |
| Vector top 5 | 0.3400 | 1.0000 | 10/10 | 347.7 |
| Vector top 3 | 0.5333 | 0.9500 | 9/10 | 208.6 |
| Reranked top 3 | 0.5667 | 1.0000 | 10/10 | 211.8 |

For Q7, the cross-encoder moved the personalized-item exception in policies/returns.md from vector rank 4 to rank 2. That was the only complete-evidence gap for the vector top-three control. The damage procedure itself already gave the seven-day deadline and explained that monogrammed items qualified.

## Answers

Correctness is a manual review of displayed answers. A correct answer contains the core facts below without a material error or contradiction. Evidence-bearing citations count cited passages that contain at least one labeled evidence snippet. This is a check on the cited passage. The gift example below shows why each claim still needs to be checked against its citation.

| Context | Fully correct answers | Evidence-bearing citations | Correct abstentions | Median local end-to-end time |
| --- | ---: | ---: | ---: | ---: |
| Vector top 5 | 6/10 | 9/11 | 5/5 | 13.01 s |
| Vector top 3 | 6/10 | 10/11 | 5/5 | 7.89 s |
| Reranked top 3 | 5/10 | 11/11 | 5/5 | 10.31 s |

Median warm vector search took 3.69 ms on the local run. Cross-encoder scoring added a median of 23.59 ms for five candidates. End-to-end times include generation and are local measurements.

| Question | Core facts required | Vector 5 | Vector 3 | Reranked 3 |
| --- | --- | --- | --- | --- |
| 1. Overseas returns | 30 calendar days from delivery | Correct | Incomplete | Fallback |
| 3. Utah shipping | Same-day dispatch, then 3–5 business days after handoff | Fallback | Fallback | Fallback |
| 4. Missing delivery | Wait 24 hours, then give the order number, tracking number, and delivery address | Correct | Correct | Correct |
| 5. Cracked buckle | A manufacturing defect may qualify within two years. Include proof of purchase and product and buckle photos. | Incorrect | Incorrect | Incomplete |
| 7. Monogrammed bag | Arrival damage qualifies despite personalization. Report within seven calendar days from delivery. | Correct | Correct | Contradictory |
| 9. Refund timing | Refund within five business days after inspection, then allow the bank 3–10 business days after confirmation | Correct | Correct | Correct |
| 10. First bulk order | Twelve qualifies for a quote. The first order requires prepayment. A purchase order alone does not qualify for net-30. | Fallback | Fallback | Fallback |
| 11. Cancellation | Cancellation closes once the label is created. Accept delivery and start a return if eligible. | Correct | Correct | Correct |
| 13. Germany duties | The carrier collects applicable import charges before or at delivery. Checkout collects the purchase price and shipping. | Correct | Correct | Correct |
| 15. Gift return | Use the gift receipt without the purchaser's card and receive store credit by email. | Fallback | Correct | Correct |

All three runs explicitly declined the five out-of-scope questions. On Q3 all three raw answers described the shipping rule using plain-text passage references. DocTrail displayed its fallback because the answers lacked bracketed citations.

The reranker put a refund-processing passage ahead of the actual return-window passage on Q1, and the generator abstained. On Q7 it recovered a useful supplemental passage, but the generated answer gave the seven-day deadline and then said the timeframe was unspecified. On Q15 both three-passage runs answered correctly. The reranked answer cited the gift-eligibility and store-credit passages separately. The vector top-three answer cited the gift-eligibility passage for both claims.

## Conclusion

Reranking recovered all labeled evidence in three passages and cut context words by 39% compared with vector top five. Full answer correctness was 5/10 with reranking and 6/10 for each vector control. These scores favor keeping the cross-encoder in the evaluation harness.

The evaluation harness is tests/reranking_eval.py. Use this command with a running local Ollama and an installed llama3 model.

```sh
python -m tests.reranking_eval --llm llama3 --output /tmp/reranking_trace.json
```

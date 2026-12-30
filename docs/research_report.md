# Academic project report
## Agentic AI System for Automated Data Analysis

### Abstract
Structured-data analysis requires knowledge of database querying and statistics. This work implements a bounded LangGraph-orchestrated, LangChain-enabled agentic system that maps natural-language questions to analytical intentions, validates schema-grounded plans, and executes trusted SQL or statistical tools. Experiments on the UCI Wine dataset compare a keyword baseline, a TF-IDF/logistic-regression classifier, and the proposed hybrid method. The hybrid approach improved correct task execution on a curated evaluation from 21/40 to 40/40, but harder paraphrases revealed important generalization limitations.

### 1. Problem formulation
Given question q and dataset D with schema S, infer a typed plan p = (intent, columns, grouping, aggregation, constraints). The objective is to produce answer A = f(p,D) if validity V(p,S)=1; otherwise abstain. The key design separates planning (uncertain) from execution (deterministic).

### 2. Data and preparation
Source: UCI Wine Recognition, distributed through scikit-learn. There are 178 observations of 13 chemical measurements and three cultivars. Convert target identifiers to strings, normalize column names, enforce input bounds and unique headers, replace nonfinite values with missing values. Missing values are omitted from applicable statistical calculations.

No predictive model is trained on wine attributes. The ML model is an intent classifier trained on a small manually authored corpus of 49 analytical-language examples in seven classes. The Wine dataset supplies the analytical ground truth.

### 3. Proposed methodology
1. **Planner:** in LLM mode a LangChain prompt/model/Pydantic parser chain creates a typed plan. In local mode, convert question text to unigram/bigram TF-IDF vector. IDF uses sklearn's smoothed log((1+n)/(1+df))+1. Logistic regression estimates class probabilities using a linear classifier and regularization.
2. **Schema grounding:** match normalized column names with longest-phrase priority; use data types and structural linguistic cues to distinguish grouping, correlation, testing and ranking. Unlike a free-form generator, the planner emits a bounded structured plan.
3. **Validator:** enforce supported intent, existing columns, numeric/category type constraints, cardinality and valid group labels. Reject unsupported filtering, joins and predictions.
4. **Execution:** LangChain StructuredTool instances wrap the safe analytics functions; derive SQL only from the validated plan. Use fixed statistical functions where SQL is unnecessary. Dataset lives in a separate in-memory SQLite DB for each query.
5. **Graph and reporting:** LangGraph StateGraph manages shared state, input policy, conditional execution, and one local fallback after an invalid LLM plan. Repairs are revalidated. A deterministic LangChain runnable generates results solely from tool outputs and retains evidence and trace. There is no unlimited autonomous loop.

### 4. Mathematical operations
- Mean: sum of observations divided by n. Sample standard deviation: square root of sum of squared deviations divided by n−1.
- Pearson correlation: centered cross-product divided by the square root of the product of the two centered squared sums. Range −1 to +1; not causal evidence.
- Welch statistic: (mean_a − mean_b) / sqrt(var_a/n_a + var_b/n_b). Welch–Satterthwaite degrees of freedom are used by SciPy. The two-sided p-value addresses equality of population means under independence assumptions; reporting also includes a 95% confidence interval for the mean difference.
- Grouped mean: within-category sum of non-null values / number of non-null values. SQL handles count, sum and average; median uses Pandas.

### 5. Experimental design
The 40-question benchmark includes 30 supported queries covering seven intents and 10 rejection cases. Five types of evidence were checked numerically or structurally: scalar quantities, grouped mappings, ranked values, statistics and profile size. Correct supported tasks require correct intent, execution and numerical tolerance; invalid tasks require abstention. Latency is measured per request after warming the intent model and includes plan validation and computation. All three methods use shared tools and comparable core constraints, while the hybrid adds schema-specific cue and ambiguity rules. Results are machine-dependent.

### 6. Results
| Method | Overall | Supported | Rejected |
|---|---:|---:|---:|
| Keyword baseline | 21/40 | 12/30 | 9/10 |
| ML-only | 27/40 | 19/30 | 8/10 |
| Proposed hybrid | 40/40 | 30/30 | 10/10 |

Example actual result: alcohol vs proline, Pearson r ≈ 0.64372, n=178, p≈3.2884×10⁻²². Welch test of alcohol class_0 vs class_1: mean difference ≈ 1.466, p≈5.9264×10⁻³⁴, 95% CI [1.2924, 1.6396]. These are illustrative dataset associations; no causal claims are made.

The harder paraphrase diagnostic exposed failures (5/12 initially). After targeted rules for category-count ambiguity, group ranking, common synonyms and explicit group differences, 10/12 matched the expected intent/rejection. The remaining cases involved ambiguous variation and a spelled-out ranking phrase. Because the same diagnostic questions guided edits, the second score is not independent. The main benchmark is also curated; it does not demonstrate 100% accuracy for arbitrary natural language or unseen domains.

### 7. Limitations and future work
- Small training corpus and benchmark; language coverage is narrow.
- No joins, filters, arbitrary code execution, causal claims or multi-step analysis beyond bounded plan repair.
- SQL protection mitigates a limited threat model; production hosting needs authentication, request throttling, data-access controls and additional adversarial tests.
- LangGraph is the default orchestration engine, with LangChain planning and bounded tools integrated. The LLM provider path is opt-in; integration tests exercise the real chain with a mocked HTTP response rather than a live provider. No LLM quality claim follows from the local benchmark.
- The next scientific step is a blinded, multi-dataset benchmark with independently authored natural-language queries, separate training and test sets, and confidence intervals for accuracy.

### 8. Conclusion
The contribution is separation of language-based intent prediction from trustworthy analytical computation, with a reproducible ablation showing that schema grounding and structural validation improve performance on the selected questions. The system is demonstrable and its limits are explicit.

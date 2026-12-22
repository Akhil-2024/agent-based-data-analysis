# Interview preparation

## Two-minute explanation
Basically, the problem I wanted to address was that users need SQL, Python and statistics to extract insights from structured datasets. I designed an agent-based analytical framework which translates a natural-language question into an executable structured plan.

For my experiments, I used the public UCI Wine Recognition dataset, containing 178 records and 13 chemical attributes with three cultivar classes. The planner first predicts the analytical intent using TF-IDF and logistic regression. I then ground the plan in the dataset schema, using column and type validation. A deterministic execution layer performs operations using SQLite, Pandas, NumPy or SciPy.

For example, if the user asks for average alcohol by cultivar, the system identifies the numeric measure and categorical grouping, compiles a read-only SQL aggregate, and returns the numerical table and visualization. It also supports correlation and two-group Welch hypothesis tests.

I compared the keyword baseline, the ML-only classifier and the hybrid approach using a curated set of 40 questions. Correct tasks increased from 21 to 27 to 40, respectively. I also tested tougher paraphrases and found limits to generalization, so the results should not be interpreted as arbitrary-query accuracy. I created a FastAPI dashboard and exposed the full agent trace for transparency. The main contribution is converting uncertain language interpretation into bounded and reproducible analytical execution.

## Likely questions

**Why not use an LLM to generate SQL directly?** Free-text SQL can contain incorrect schema references, unsafe operations, or invented assumptions. A structured plan restricts the action space and supports deterministic compilation.

**What is agentic here?** Distinct planner, validator, tool executor and reporter roles share state through explicit transitions; optional LLM invalid plans can trigger one repair. The default planner is an ML/rule hybrid, not an autonomous LLM.

**Why TF-IDF?** It weights informative terms and provides a small, interpretable baseline. It does not capture all semantic paraphrases.

**Why a logistic regression classifier?** It is computationally cheap for sparse text features and returns class probabilities. Structural constraints help with ambiguous classes.

**How is accuracy calculated?** Supported tasks must have the appropriate intent and correct numerical result relative to independent reference calculations. Invalid tasks must abstain. 40-question results are curated and the 12-question challenge illustrates limitations.

**Why Welch's test?** It does not require equal population variances. It assumes sufficiently independent samples and compares population means; confidence intervals characterize uncertainty.

**How do you prevent hallucinations?** Never let the reporter invent a number; derive all numeric claims from tool results. Validate plans and withhold unsupported answers. This reduces a specific failure mode, not all possible semantic errors.

**How would you improve it?** More independent task data, semantic slot-filling, stronger ambiguity detection, multi-table retrieval, cost/latency evaluation and end-to-end access control.

## Resume bullet suggestion
- Developed a schema-grounded agent-based framework for natural-language data analysis using TF-IDF, logistic regression, constrained Text-to-SQL, and statistical tools.
- Evaluated keyword, ML-only and hybrid planning on a curated 40-question benchmark; implemented query validation, evidence-based reporting and FastAPI deployment interface.

Use only claims you have reviewed, reproduced and can defend. Do not claim real-world production deployment or independent external accuracy.

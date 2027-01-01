# Predictive Maintenance Risk Service

## 1. Overview, live demo & reuse
A synthetic industrial-asset failure-risk demo for assignment AIML-2027W01-B. Estimates 14-day failure risk, diagnoses sensor validity and drift, and supplies advisory maintenance triage. This is a **new AI-assisted project**, not a reused portfolio repository. No real plant data are used. **Live demo:** https://halcer-maintenance-demo.onrender.com (Render Free; no login). The submission tag identifies the final reviewed repository revision; live application uses the same code. Render may sleep on idle; allow approximately one minute for cold start.

## 2. Local setup and exact commands
Python 3.12.16; pinned dependencies. Use the terminal in the extracted project folder:
```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
# Regenerate synthetic data and train from scratch if desired:
python -m maintenance.data
python -c "from maintenance.model import train; train()"
# All offline tests, zero keys:
python -m unittest discover -s tests -v
# Reproduce fault drills and local 30-request benchmark:
python -m scripts.evidence
# Start the UI and API using committed artifacts:
python -m uvicorn maintenance.api:app --host 127.0.0.1 --port 8000
```
Open http://127.0.0.1:8000 and /docs. No credentials required for fallback mode. Set ADMIN_TOKEN privately in the shell or host to enable admin rollback. Optionally set GEMINI_API_KEY and GEMINI_MODEL privately on the host to enable live triage. Never commit an actual secret. CLI: python -m scripts.rollback v1 --url http://127.0.0.1:8000. On Windows use PowerShell environment syntax, e.g. $env:ADMIN_TOKEN = "<your private generated token>".

Deploy: create your own GitHub repository, commit (without secrets), connect it to a free Render Web Service, use the build/start settings in render.yaml, and set Python 3.12 compatible runtime. Verify /healthz, /v1/meta, /v1/metrics, all presets and the no-login UI in a private window; add the verified live URL to this README. Check current free plan and Gemini model/quota in the provider dashboard; do not enter payment credentials. Only after your own review, use the specified final commit message and submission tag, then send the repository and live URLs to the invite email. The demo was deployed on Render Free and tested without login. The candidate submits the repository and live URLs in a reply to the invite email.

## 3. Architecture, ADRs and non-goals
Reading → contract → drift diagnostics → calibrated pipeline → cost policy → local contributions → FLAG-only structured maintenance guidance. Train-only preprocessing uses imputation, one-hot encoding and scaling; estimator and fitted Platt logistic calibration are serialized together per version. Four chronological partitions are 9000/2700/2700/3600, with 330/70/81/131 positives; identifiers and the planted post-event outcome column excluded. Repeated assets are intentionally present across periods because deployment predicts future readings of known assets. The synthetic failure label is drawn from a known-at-reading risk distribution; it is not real event survival data. CV uses forward chaining with a 14-day purge before validation to approximate label maturity. Full four-period evaluation is offline retrospective; real periodic refitting needs label-availability checks at every boundary. Freeze hyperparameters and calibration before threshold/test. No GPU, clusters, real data, live retraining, or automatic maintenance actions.

**ADR 1:** Use calibrated logistic regression and histogram-gradient boosting with shared pipeline. Alternative: heavier neural models or replacing local values with global importance. The lightweight models permit inspectable row-specific perturbations. Measured result: v1 PR-AUC 0.3370, v2 0.2996; v1 also had higher train-CV PR-AUC. v2 is served initially to demonstrate rollback, not because it won. Recommend v1 for the next actual release given train-CV comparison; do not retune on the test period. Reverse model family only with new matured-label evaluation, cost and latency evidence.

**ADR 2:** Separate schema/units from statistical drift, and separate scoring from LLM triage. Alternative: inline unchecked LLM and automatic retraining on drift. Strict schema and grounding, fixed allowed action/summary grammar, bounded asynchronous live request with one validation retry and deterministic fallback. Microbatching groups concurrent single scores into one vectorized prediction, reducing the first measured p95 (~1549 ms; failed) to 178.0 ms on the latest local run. If a live provider frequently fails or causes slow responses, disable it and continue fallback. Use an independent durable metrics sink and deployment control plane for a real service.

## 4. Measured results, SLOs and unit-cost math
Synthetic dataset: 18,000 rows, 3.4% positives, fixed seed 73, evaluated 2027-01-01T12:50:28.054391+00:00. Test metrics, evaluated after training, calibration, and tuning:

| Version | PR-AUC | ROC-AUC | Test Brier raw → calibrated | Precision | Recall | F1 | Empirical threshold |
|---|---:|---:|---:|---:|---:|---:|---:|
| v1 | 0.3370 | 0.8087 | 0.1166 → 0.0297 | 0.1866 | 0.4885 | 0.2700 | 0.0632 |
| v2 | 0.2996 | 0.7559 | 0.0295 → 0.0300 | 0.1772 | 0.4275 | 0.2506 | 0.0531 |

PR-AUC is average precision. The deliberately leaked demonstration reached 1.000; this is invalid for deployment and not in any serving model. Threshold-period Brier v1 0.0907 → 0.0248; v2 0.0246 → 0.0251. Calibration improves v1 but slightly worsens v2 on this dataset: report both honestly. Class weighting shifts the raw posterior and makes a probability-based cost cut unreliable prior to calibration.

At FP=500 and FN=7500, Bayes threshold p*=500/(500+7500)=0.0625. Empirical threshold minimizes FP*500+FN*7500 on threshold tuning data only, ties favor higher threshold. Test total synthetic costs:

| Model | Empirical | Bayes | 0.5 | Flag none | Flag all |
|---|---:|---:|---:|---:|---:|
| v1 | 642,000 | 637,000 | 915,500 | 982,500 | 1,734,500 |
| v2 | 692,500 | 683,500 | 909,000 | 982,500 | 1,734,500 |

Presets 5:1, 15:1, 25:1 and custom positive costs use only stored tuning probabilities. SLO: actual 30 concurrent ASGI HTTP requests, 0 errors, p50 174.6 ms, p95 178.0 ms, p99 178.4 ms, throughput 165.4/s; p95 target <=300 ms. Local ASGI transport includes actual request handlers, not host networking; external LLM mocked. Event-loop heartbeat tick count 6 and scheduling jitter 77.4 ms are recorded. Candidate reran the benchmark on a Windows laptop with Python 3.11 on 2027-01-01: 30 requests, 0 errors, p50 127.42 ms, p95 136.28 ms, p99 136.95 ms, throughput 209.61/s; SLO passed. His reported output is recorded separately in eval/candidate_load_results.json. The original cloud benchmark is retained in eval/load_results.json. Quality regression floors chosen after baseline: AP >=0.24, Brier <=0.036, parity <=1e-6.

Live LLM token use was verified on a synthetic high-risk reading with Gemini 3.5 Flash-Lite: one FLAG request, one accepted generation attempt, 874 total tokens (isolated metric delta), zero fallback. See eval/live_llm_check.json. The offline/mocked benchmark makes zero billed calls. For 1,000 readings, if flag fraction f and live triage fraction g, the representative token estimate is 1,000 × f × g × 874, plus extra tokens on retries. At 10% and 30% flag rates with g=1, this is 87,400 and 262,200 total tokens respectively. The current free-tier configuration has no intended paid usage; consult provider quotas and use fallback when unavailable. For paid cost estimating, use input/output token counts separately with provider prices per million tokens; the service currently records combined provider token counts, so it does not claim an exact billed dollar figure. Output capped at 512 tokens and at most 20 provider attempts per UI session, with a bounded timeout.

## 5. Failure drills, rollback and limitations
`eval/failure_drill.json` records simulated unit-change quarantine, zero scored rows, offending fields, mocked timeout and invented-feature retry/fallback, and admin v2→v1 rollback. `eval/sample_trace.json` is an actual local request trace; metrics and anonymized synthetic identifiers are logged. Healthy and seasonal/covariate presets are valid and scored; faults are quarantined. PSI uses training quantile bins, deduplicated edges and epsilon smoothing. KS p-values depend on sample size; neither statistic establishes concept drift. Local contributions are score differences vs train reference values, not causal effects. The browser's public rollback is session-scoped rather than allowing visitors to change other users' active model. Admin rollback is process-local (single worker); a real multi-worker release needs shared control-plane state. Schema accepts normal missing numeric values; unit detection is heuristic. Logs and in-memory stats reset on restart; upload and session limits are demonstration limits, not hardened multi-tenant rate limiting. Live Gemini triage was verified after the candidate configured the key; deterministic labeled fallback remains available if the provider fails or quotas run out. Render Free deployment and public smoke tests passed; [GitHub offline CI](https://github.com/rish8434/hulcer_predictive_maintanance/actions/runs/53158523233) passed the original code commit. See eval/live_smoke.json. Admin token configured privately; authorized global rollback was tested offline and unauthorized live access rejected. Root-cause matrix: PR-AUC drop with stable PSI → inspect delayed labels/label definition, class prevalence, software/model version, score parity, sampling bias and data joins before claiming drift. See RUNBOOK.md.

## 6. AI-use log and citations
AI assistant (ChatGPT) helped implement the fresh scaffold, model, service, UI, tests and documentation, and executed the recorded local benchmarks. Candidate reported personally exercising low/high readings, four drift presets, browser-scoped rollback/restore, and the decision-cost controls; candidate configured live Gemini privately. The assistant independently verified a live Gemini FLAG response and token-use evidence. Candidate also installed pinned dependencies on Python 3.11 on his Windows laptop and shared a successful locally measured 30-request load benchmark. Candidate shared the actual local offline test output: all 10 tests passed in 0.886 seconds (eval/candidate_test_results.json). Candidate should be prepared to explain the modules and modify a function live in the technical interview. No AI-generated performance is presented as a candidate's manual measurement. Data is generated in maintenance/data.py; no external datasets. Dependencies: scikit-learn, pandas, NumPy, SciPy, joblib, FastAPI, Pydantic, HTTPX and Uvicorn. Project specification: candidate-provided Halcer invite and common guide (summarized, not reproduced). Provider docs: https://ai.google.dev/gemini-api/docs/ and https://render.com/docs/free. Consult actual dashboards for available free model/hosting settings.

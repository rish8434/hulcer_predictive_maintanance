# Candidate walkthrough (Hinglish)

1. Data generation: deterministic seed, recurring asset, six-plus months, 3.4% positives. Leakage field failure ke baad milta hai, isliye train mein use nahi hota.
2. Split: Train fits imputer/model; calibration fits Platt; threshold split optimizes costs; Test only reports. Forward CV prevents looking ahead.
3. Explain v1 vs v2: v1 is linear and transparent; trees learn nonlinear interactions. On this dataset v1 did better. Explain why you should not claim v2 improved.
4. Bayes threshold = FP/(FP+FN) = .0625. Empirical threshold evaluates tuning-period probabilities to minimize inspection/breakdown cost.
5. Drift: contract pehle; PSI/KS only afterwards. Unit-change preset must quarantine. Seasonal/covariate shift remains scoreable.
6. LLM: FLAG only; strict structure and signal equality; validation retry; fallback template. Never claim live Gemini was verified without running it.
7. Concurrency: first p95 failed, vectorized microbatching fixed it; explain why CPU work happens in a thread and the event loop remains responsive.
8. Demo rollback affects only browser session; admin rollback updates global model in the single server process.

## Your pre-submission checks
- Read the code, run the tests and evidence on your own machine, note results/changes in README.
- Start local server, verify low/high and drift presets, try rollback and invalid cost.
- Configure Gemini in a host environment variable only if desired; verify live output or report fallback honestly.
- Create your own repository, deploy on free service, verify UI without login, update README with actual URL and run CI.
- Then final commit and `submission` tag; reply to the original invite with verified URLs. Do not send unverified results as final.

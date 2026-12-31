# Taking this to production
This is a prototype. Below is how I would approach a real bank deployment. None of it is built unless stated.

## Who it serves and what matters
Branch and operations staff checking KYC rules. A confident wrong answer costs more than no answer,
so correctness, citations and refusal come before speed.

## Release gates (proposed)
| Check | Gate |
|---|---|
| Correct page in top 5 | 95% or more on an expert-written test set |
| Answer supported by its citation | 98% or more, human reviewed |
| Out-of-scope questions declined | 95% or more |
| Response time (p95) | Under 10 seconds |

## Main risks
| Risk | Mitigation |
|---|---|
| Outdated regulation | Version every document, show its update date, re-run the evaluation on each amendment |
| Wrong or unsupported answer | Citations, refusal rule, expert review of sampled answers |
| Sensitive data in questions | Local model, no question text in logs, access control, retention limits |
| Instructions hidden in documents | Index approved sources only, treat retrieved text as data |

## Rollout
1. Shadow mode: experts compare answers with their own.
2. Pilot with a small team and a feedback button.
3. Wider release only if the gates hold.

## Built today
Hybrid retrieval, retrieval evaluation, API, health check, latency logging and automated tests.

## Not built yet
Authentication, document versioning, answer-quality evaluation, monitoring and load testing.

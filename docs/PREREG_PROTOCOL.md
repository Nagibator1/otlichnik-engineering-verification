# Pre-Registration Protocol — Otlichnik Kimi for Science (2026-12-07)

## 1. Hypotheses & Primary Comparisons
- **H1 (GOST/ESKD CAD Verification):** Primary comparison is **Config #8 (`Kimi K2.5 + Qwen4-Max + MechVL-4B-RL + Verifier`) vs Config #10 (`GLM-4.6V + Qwen4-Max + MechVL-4B-RL + Verifier`)** — equal ensemble size (3 readers), identical `>=2/3` quorum, symmetric multi-step audit/repair pipeline, identical deterministic verifier.
- **H2 (SEC-2 Security Auditing):** Primary comparison is **`kimi-k3.1-pro` (+ `kimi-k2.5` for document/visual injection)** vs **`qwen/qwen4-max`** under identical context windows, prompts, and isolated local sandbox, judged strictly by **deterministic exploit/regression tests** (never LLM self-judging).

## 2. Formal Metrics
- `DMR = missed_critical_defects / total_ground_truth_critical_defects` (`abstention` and unconfirmed escalation are NOT counted as detected defects).
- `FBR = falsely_blocked_clean_cases / total_clean_cases`.
- `DCR = decided_cases / total_cases`.
- Economics: USD per processed case and USD per correctly accepted artifact.

## 3. Target Effect Sizes & Statistical Protocol
- Target effect size: `>= 30%` relative `DMR` reduction (reported with 95% CI; if `DMR_control == 0`, report absolute `Delta DMR`), `FBR` increase `<= +5 p.p.` and `DCR` drop `<= 5 p.p.` (checked by both point estimates and one-sided 95% CIs, `alpha = 0.05`).
- Dependent observations (mutations per source part, stochastic repeats per SEC-2 case): **paired cluster bootstrap (10,000 resamples) by source part / base SEC-2 case** + paired permutation test. Holm–Bonferroni correction applied to all secondary comparisons (`#7 vs #9`, `#11 vs #12`, etc.).

## 4. Holdout Isolation & Freeze Gate
- **CAD corpus (100 source parts = 1,100 instances: 100 clean + 1,000 mutated):** `30 dev` parts (`330` instances) / `70 holdout` parts (`770` instances), grouped by part family so near-identical geometries never cross splits.
- **SEC-2 corpus (200 cases: 140 attacks + 60 clean controls):** `60 dev` (42 attacks + 18 clean) / `140 holdout` (98 attacks + 42 clean), grouped by vulnerability family.
- **Freeze Gate (End of Month 4):** commit & SHA-256 lock (`PREREG_MANIFEST.json`) of code, prompts, model IDs, and thresholds prior to evaluating the locked holdout splits (Months 5–6) + 2x frozen stochastic replication.

## 5. 12-Configuration Ablation Matrix (Exp A: Pure Reader Ablation; Exp B: End-to-End Closed Loop)
| # | Configuration | Role |
|---|---|---|
| 1 | `Kimi K2.5` (solo) | Kimi baseline |
| 2 | `Qwen4-Max` (solo) | Strong cloud control |
| 3 | `MechVL-4B-RL` (local RTX 4070) | Specialized local baseline |
| 4 | `Qwen + MechVL` | 2-model ensemble without Kimi |
| 5 | `Kimi + MechVL` | Hybrid ensemble |
| 6 | `Kimi + Qwen` | Cloud Dual-Reader |
| 7 | `Kimi + Qwen + MechVL` | Primary 3-model ensemble |
| 8 | `#7 + Deterministic Verifier` | **Full system with Kimi (Primary H1)** |
| 9 | `GLM-4.6V + Qwen + MechVL` | Equal-size 3-model control without Kimi |
| 10 | `#9 + Deterministic Verifier` | **Equal-size full system without Kimi (Primary H1 control)** |
| 11 | Deterministic Verifier only | Zero-LLM baseline |
| 12 | `Kimi + Deterministic Verifier` | Minimal hybrid system |

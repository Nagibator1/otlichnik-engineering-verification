# Otlichnik — Verifiable Multi-Agent CAD & SEC-2 Engineering AI Showcase

Public reproducibility showcase for the **Moonshot Kimi for Science** research proposal (Master's research at **Nizhny Novgorod State Technical University n.a. R.E. Alekseev**).

## Research Question
> Can multimodal and long-context **Moonshot Kimi** models (`kimi-k2.5`, `kimi-k3.1-pro`) paired with deterministic CAD and security verifiers statistically significantly reduce critical engineering and security defect miss rates (**DMR**) while controlling cost and false-blocking rates (**FBR**)?

## Repository Structure
```text
src/
  cad_drawmind_verify.py    # Deterministic PDF <-> PartSpec JSON Hungarian bipartite matcher (0 LLM tokens)
  cad_vlm_bench.py          # 6-VLM GOST/ESKD drawing benchmark harness & Dual-Reader merger
  cad_triple_reader.py      # Parallel 3-model Triple-Reader (qwen4-max + kimi-k2.5 + local MechVL-4B-RL) with >=2/3 quorum
  kimi_grant_telemetry.py   # Reproducible OpenRouter/Kimi call, token, and USD telemetry aggregator
  red_team_critic.py        # SEC-2 dual-critic AND-gate & self-learning critic lesson store
  cad_dxf_layers.py         # SPDS / GOST 21.501 architectural DXF/SVG exporter (secondary engineering track)
tests/
  test_cad_drawmind_verify.py  # Hungarian matching, GOST glyph normalization, mutation tests (-O)
  test_cad_vlm_bench.py        # Loose JSON parser, scoring, Dual-Reader union tests (-O)
  test_cad_triple_reader.py    # 3-model quorum hallucination filtering & graceful degradation (-O)
docs/
  PREREG_PROTOCOL.md        # Pre-registered H1/H2 hypotheses, 12-config ablation, dev/holdout split, cluster-bootstrap protocol
  telemetry_2026-12-07.md   # Verified OpenRouter/Kimi usage telemetry (403 Kimi calls, 6.28M tokens, $15.27)
examples/
  demo_plan_gost.svg        # Sample GOST/SPDS vector output
  demo_plan_dark.svg        # Dark-theme vector preview
```

## Verified Baseline Results (as of 2026-12-07)

### 1. Real Moonshot Kimi Usage (`docs/telemetry_2026-12-07.md`)
- **403 paid Moonshot Kimi calls**, **6,280,102 tokens**, **$15.27** actual spend (`357` `kimi-k3.1-pro` + `44` `kimi-k2.5` + `1` `kimi-k3` + `1` `kimi-k2.7-code`) out of **15,463 total OpenRouter calls / 353.3M tokens / $141.49** (0 skipped/corrupted rows).

### 2. Deterministic `PDF <-> PartSpec JSON` Verification (`src/cad_drawmind_verify.py`)
- Pure-Python Kuhn–Munkres (Hungarian) algorithm matching 2D vector PDF callouts (hole arrays, bores, fits, threads, chamfers, fillets, keyways, GOST 2.403 gear tables) against 3D `partspec.json`.
- Verified on **15 benchmark GOST/ESKD parts**: **15/15 matched, 61/61 features, recall = 1.00, 0.9 s, 0 LLM tokens** (plus 2/2 mutation tests catching altered hole counts and phantom threads).
- *Scope boundary:* current module verifies normative `PDF <-> PartSpec JSON` semantics; independent 3D geometry verification of exported `STEP/B-Rep` (`OpenCascade / OCP`) is a Month 1–2 deliverable.

### 3. Six-VLM GOST/ESKD Pre-Pilot (`src/cad_vlm_bench.py`, `src/cad_triple_reader.py`)
Evaluated on 6 diverse raster GOST/ESKD engineering drawings (32 labeled features, macro-averaged per sheet; statistical significance is not claimed at `N=6`):

| # | Model / Ensemble | Runtime | macro-Recall | macro-Precision | macro-F1 | Time (6 sheets) | Cost (6 sheets) |
|---|---|---|---:|---:|---:|---:|---:|
| 1 | **Triple-Reader (Quorum `>=2/3`)** | 2 API + RTX 4070 | **0.931** | **0.948** | **0.936** | 68.7 s (11.5 s/sheet) | $0.0360 |
| 2 | `qwen/qwen4-max` | OpenRouter API | 0.944 | 0.914 | 0.924 | 61.4 s | $0.0464 |
| 3 | **`moonshotai/kimi-k2.5`** | OpenRouter API | 0.879 | 0.887 | 0.876 | **19.5 s (3.2 s/sheet)** | $0.0163 |
| 4 | **Triple-Reader (Union `>=1/3`)** | 2 API + RTX 4070 | **1.000** | 0.785 | 0.875 | 68.7 s | $0.0360 |
| 5 | `z-ai/glm-4.6v` | OpenRouter API | 0.744 | 0.759 | 0.748 | 305.4 s | $0.0156 |
| 6 | `ollama:gemma4:12b` | Local RTX 4070 | 0.605 | 0.599 | 0.596 | 28.9 s | $0 cloud |
| 7 | `ollama:MechVL-4B-RL` (`Q4_K_M`) | Local RTX 4070 | 0.528 | 0.587 | 0.543 | **16.9 s (2.8 s/sheet)** | $0 cloud |
| 8 | `qwen/qwen3-vl-8b-instruct` | OpenRouter API | 0.444 | 0.611 | 0.497 | 27.5 s | $0.0061 |

## Quickstart (Reproduce Tests Locally)
Requires Python 3.11+ (no API keys required to run deterministic unit & mutation tests):
```bash
python -O tests/test_cad_drawmind_verify.py
python -O tests/test_cad_vlm_bench.py
python -O tests/test_cad_triple_reader.py
```

## License
MIT License — see `LICENSE`. All benchmark drawings and specifications published in this repository are anonymized, author-generated synthetic GOST/ESKD artifacts.

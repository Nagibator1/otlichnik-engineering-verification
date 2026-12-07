# Scope & Known Limitations (Honest Disclosure)

1. **`PDF <-> PartSpec JSON` vs 3D `STEP/B-Rep` Geometry:**
   - `src/cad_drawmind_verify.py` verifies normative ESKD/GOST callout consistency between 2D vector PDFs and 3D `partspec.json` specifications (15/15 parts, 61/61 features).
   - Independent 3D B-Rep geometry verification of exported STEP files (`OpenCascade / OCP`) is a planned Month 1–2 deliverable of the grant and is explicitly separated from normative ESKD semantics (fits, roughness, conventional thread callouts, material, technical requirements).

2. **Pre-Pilot Sample Size (`N = 6` drawings, 32 features):**
   - The 6-VLM comparison (`benchmark/results/vlm_benchmark_api.json` and `triple_reader.json`) is a pre-pilot demonstrating feasibility and error complementarity; statistical significance is not claimed at `N = 6`.
   - Full statistical evaluation (paired cluster bootstrap by source part, `30 dev / 70 holdout`, 1,100 clean/mutated instances) is the core work of the grant.

3. **Standalone Dependencies & Cloud Client:**
   - All 8/8 modules under `src/` import cleanly offline; deterministic verification (`cad_drawmind_verify.py`), offline replay (`replay_benchmark.py`), and all 5 test suites (`22/22` tests under `python -B -O`) run fully offline with only `pymupdf` (`pip install -r requirements.txt`) and zero API keys.
   - For live cloud VLM calls, `cad_vlm_bench.py` includes an experimental standalone `urllib` HTTP client reading `OPENROUTER_API_KEY` or `MOONSHOT_API_KEY` from environment variables (when internal `providers.py`/`keystore.py` are absent); pre-request budget enforcement and direct Moonshot model-ID mapping are planned hardening tasks. Local VLM runs use standard Ollama HTTP API (`http://127.0.0.1:11434/api/chat`).
   - Current nominal matching uses a soft 1% / 0.15 mm correspondence tolerance (`cad_drawmind_verify._pair_cost`); separating correspondence matching from strict nominal tolerance checking is a planned Month 1–2 upgrade.

4. **Historical Evaluator Versioning & Offline Replay Scope:**
   - The saved single-VLM pre-pilot reports (`vlm_benchmark_api.json`, `vlm_benchmark_local.json`) were recorded under evaluator `v0.1`, where `extract_spec_features` counted 1 chamfer per shaft step (e.g., 3/4/4/3 chamfers on КП401/402/404/405).
   - In `v0.2` (current `src/cad_drawmind_verify.py`), `extract_spec_features` was upgraded to count exact geometric outer step edges (`left_outer + right_outer`), matching the 4/5/5/4 chamfers rendered on the KOMPAS-3D drawings and extracted by the Triple-Reader.
   - `src/replay_benchmark.py` re-evaluates the saved structured Triple-Reader outputs (`confirmed` and `union`) against the current `v0.2` ground-truth `partspec.json` (`Quorum macro-F1 = 0.93558`, `Union macro-F1 = 0.87458`), rather than re-running live VLM APIs or re-clustering raw per-model JSON strings. All grant-funded benchmark runs (`N >= 50` dev/holdout) will freeze a single evaluator version (`>= v0.2`) and store full per-model raw responses for end-to-end replay.
   - Note on partial credit: partial feature matches (`0.35 <= cost < 0.99`, such as mismatched fit grade or chamfer count) receive `0.5` weight in Recall/Precision/F1 (`cad_vlm_bench.score_features_vs_spec`) while strictly failing deterministic verification (`ok=False` in `cad_drawmind_verify.py`).

5. **Benchmark Drawing Quality:**
   - The published engineering drawings are preliminary, synthetic, author-generated research artifacts. They may contain residual drafting, layout, dimensional annotation, and GOST/ESKD compliance defects.
   - They are not certified manufacturing-ready drawings. The current benchmark evaluates a defined subset of engineering feature extraction and PDF-to-PartSpec consistency rather than complete drawing correctness.
   - Independent expert validation, correction of reference annotations, and expansion of the benchmark corpus are planned deliverables of the proposed research.

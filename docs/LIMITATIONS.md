# Scope & Known Limitations (Honest Disclosure)

1. **`PDF <-> PartSpec JSON` vs 3D `STEP/B-Rep` Geometry:**
   - `src/cad_drawmind_verify.py` verifies normative ESKD/GOST callout consistency between 2D vector PDFs and 3D `partspec.json` specifications (15/15 parts, 61/61 features).
   - Independent 3D B-Rep geometry verification of exported STEP files (`OpenCascade / OCP`) is a planned Month 1–2 deliverable of the grant and is explicitly separated from normative ESKD semantics (fits, roughness, conventional thread callouts, material, technical requirements).

2. **Pre-Pilot Sample Size (`N = 6` drawings, 32 features):**
   - The 6-VLM comparison (`benchmark/results/vlm_benchmark_api.json` and `triple_reader.json`) is a pre-pilot demonstrating feasibility and error complementarity; statistical significance is not claimed at `N = 6`.
   - Full statistical evaluation (paired cluster bootstrap by source part, `30 dev / 70 holdout`, 1,100 clean/mutated instances) is the core work of the grant.

3. **Standalone Dependencies:**
   - Deterministic verification (`cad_drawmind_verify.py`) and all 4 test suites (`tests/test_*.py`) run fully offline with only `pymupdf` (`pip install -r requirements.txt`) and zero API keys.
   - Live cloud VLM calls in `cad_vlm_bench.py` / `cad_triple_reader.py` integrate with Otlichnik's internal `providers.py` / `keystore.py` (excluded from this public showcase for credential safety); local VLM runs use standard Ollama HTTP API (`http://127.0.0.1:11434/api/chat`).

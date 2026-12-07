# Security Policy

## Scope
This repository is a public, anonymized reproducibility showcase for deterministic GOST/ESKD CAD verification and SEC-2 multi-agent security guardrails.

- **No secrets or credentials** are stored in this repository. All API keys are loaded at runtime from environment variables or an external OS-encrypted keystore (`DPAPI`), never committed to git.
- **No proprietary industrial drawings** are included: all 15 benchmark PDFs, `partspec.json` files, and rendered PNGs are synthetic, author-generated GOST/ESKD artifacts.

## Reporting a Vulnerability
If you discover a security issue (e.g., prompt-injection bypass in `red_team_critic.py`, parser bug in `cad_drawmind_verify.py`, or accidental secret exposure), please open a GitHub Security Advisory or issue with minimal reproduction steps.

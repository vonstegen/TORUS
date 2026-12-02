# TORUS v1 — Claim Register (compact)

**Purpose:** one row per claim at v1 close, with v1 disposition and links to the decisive evidence. The full per-claim record (statement, thresholds, supporting_experiments, history) remains in each claim YAML under the indicated path. This file is the index layer.

**Authoritative source for the v1 disposition per claim:** the `v1_final_disposition` field added to each claim YAML at v1 close (2026-09-02). See `TORUS-V1-FINAL-REPORT.md` for the controlling conclusion and `V1-EXPERIMENT-LEDGER.yaml` for the per-experiment evidence map.

**Categories in use:** CONFIRMED_POSITIVE_NARROW, CONFIRMED_NEGATIVE, REGIME_CONDITIONAL, UNRESOLVED.

## The 13 v1 claims

| ID | Track | Title | Historical state | v1 disposition | Architectural effect | Decisive evidence |
|---|---|---|---|---|---|---|
| [A-RP-001](research/track-a-residual-ternary/residual-falsification/claims/A-RP-001.yaml) | A | T2 adds capacity beyond equal training time | CONFIRMED_FAIL | **CONFIRMED_NEGATIVE** | NOT_SUPPORTED (equal-training-time branch closes) | [EXP-AF-001 + EXP-AF-001-R](research/track-a-residual-ternary/residual-falsification/experiments/) |
| [A-RP-002](research/track-a-residual-ternary/residual-falsification/claims/A-RP-002.yaml) | A | T2 competitive with equal-storage non-ternary correction (COMPOSITE — decomposed into TSP + LRN) | CONFIRMED_PASS | **CONFIRMED_POSITIVE_NARROW** | NARROW_MECHANISM_ONLY (site-local, TWN only) | [EXP-AF-002 + EXP-AF-002-R + EXP-AF-002-D](research/track-a-residual-ternary/residual-falsification/experiments/) |
| [A-RP-003](research/track-a-residual-ternary/residual-falsification/claims/A-RP-003.yaml) | A | Sequential freezing superior to joint training | CONFIRMED_FAIL | **CONFIRMED_NEGATIVE** | NOT_SUPPORTED (sequential curriculum) | [EXP-AF-004 + EXP-AF-004-R](research/track-a-residual-ternary/residual-falsification/experiments/) |
| [A-RP-LRN](research/track-a-residual-ternary/residual-falsification/claims/A-RP-LRN.yaml) | A | Learning adds value beyond ternary structural prior | CONFIRMED_AT_AF2D_TWN_BAND | **REGIME_CONDITIONAL** | NARROW_MECHANISM_ONLY (LRN positive at AF2-D TWN; null/inverted at L15 Gaussian) | [EXP-AF-002-D + EXP-RPM-AF2D-SEVERITY + EXP-RPM-T02](research/residual-pareto/experiments/) |
| [A-RP-TSP](research/track-a-residual-ternary/residual-falsification/claims/A-RP-TSP.yaml) | A | Ternary structural prior is useful | CONFIRMED_AT_AF2D_TWN_BAND | **REGIME_CONDITIONAL** | NARROW_MECHANISM_ONLY (TSP positive at AF2-D TWN + L15 Gaussian) | [EXP-AF-002-D + Stage 2 v6 + Stage 2 v3/v4](research/residual-pareto/experiments/) |
| [A-RP-HET](research/track-a4-heterogeneous-precision/claims/A-RP-HET.yaml) | A4 | Heterogeneous precision: one protected FP16 layer beats uniform ternary | FAILED | **CONFIRMED_NEGATIVE** | NOT_SUPPORTED (coarse one-protected-layer design fails; finer allocation not falsified) | [EXP-A4-001](research/track-a4-heterogeneous-precision/experiments/) |
| [A-RP-HAD](research/track-a5-hadamard/claims/A-RP-HAD.yaml) | A5 | Native Hadamard ternary training beats standard ternary training | DECIDED FAIL (valid run 4) | **CONFIRMED_NEGATIVE** | NOT_SUPPORTED (H-NATIVE falsified; line closes with H-POST per CP3.2) | [EXP-A-H1](research/track-a5-hadamard/EXP-A-H1/) (3 INVALID + 1 VALID run) |
| [RPM-001](research/residual-pareto/claims/RPM-001.yaml) | A | T2 Pareto-optimal at ≥1 nontrivial combination | UNTESTED | **UNRESOLVED** | PARTIAL_CONSTRAINTS_NO_PASS (tentative Pareto at AF2-D; PASS+ requires Stage 5 energy + Stage 2/3/4 evidence — none closed thresholds; E null in v1) | [Stage 1 + 1.5 + 5](research/residual-pareto/experiments/) |
| [RPM-002](research/residual-pareto/claims/RPM-002.yaml) | A | T2 value increases monotonically with damage severity | UNTESTED | **UNRESOLVED** | PARTIAL_CONSTRAINTS_NO_PASS (no 3-consecutive non-decreasing subsequence in either stage; non-monotonic pattern) | [RPM-001-002-006-verdict-corrected.md](research/residual-pareto/experiments/) |
| [RPM-003](research/residual-pareto/claims/RPM-003.yaml) | A | T2 Pareto-optimal at ≥2 layer categories | UNTESTED | **UNRESOLVED** | PARTIAL_CONSTRAINTS_NO_PASS (NO_SECOND_SITE in 239-cell sweep; catastrophic damage pinned to layer 0) | [EXP-RPM-SITE-DISCOVERY](research/residual-pareto/experiments/EXP-RPM-SITE-DISCOVERY/) |
| [RPM-004](research/residual-pareto/claims/RPM-004.yaml) | A | Best residual representation is task-dependent | UNTESTED | **UNRESOLVED** | PARTIAL_CONSTRAINTS_NO_PASS (one combination satisfies the ppl-vs-task mechanism split; broader robustness unaddressed) | [EXP-RPM-T02](research/residual-pareto/experiments/EXP-RPM-T02/) |
| [RPM-005](research/residual-pareto/claims/RPM-005.yaml) | A | T2 more competitive as budget tightens | UNTESTED | **UNRESOLVED** | PARTIAL_CONSTRAINTS_NO_PASS (sweep preregistered but never executed; T2 ≤2 MB infeasible at AF2-D) | [EXP-RPM-B1 (proposed, never run)](research/residual-pareto/experiments/EXP-RPM-B1/manifest.yaml) |
| [RPM-006](research/residual-pareto/claims/RPM-006.yaml) | A | Trained T2 separates from random T2 when base requires correction | UNTESTED | **UNRESOLVED** | PARTIAL_CONSTRAINTS_NO_PASS (separation confirmed at every damaged regime; PASS+ ≥2 layer categories blocked by NO_SECOND_SITE) | [EXP-RPM-AF2D-SEVERITY + EXP-RPM-T02 + EXP-RPM-SITE-DISCOVERY](research/residual-pareto/experiments/) |

## Disposition counts

| Disposition | Count | Claims |
|---|---:|---|
| CONFIRMED_POSITIVE_NARROW | 1 | A-RP-002 |
| CONFIRMED_NEGATIVE | 5 | A-RP-001, A-RP-003, A-RP-HET, A-RP-HAD, (plus A-RP-LRN/TSP partial) |
| REGIME_CONDITIONAL | 2 | A-RP-LRN, A-RP-TSP |
| UNRESOLVED | 6 | RPM-001..006 |
| **Total** | **13** | |

(Note: counts above treat A-RP-LRN and A-RP-TSP as REGIME_CONDITIONAL. The "CONFIRMED_NEGATIVE" row lists the four claims whose v1 disposition is purely negative; A-RP-LRN/TSP have positive evidence within their bounded regime and so fall under REGIME_CONDITIONAL, not CONFIRMED_NEGATIVE.)

## Scorecard (front-facing)

| V1 proposition | Final result |
|---|---|
| T2 learns beyond a random structural prior | Confirmed in AF2-D/TWN regime |
| T2 recovery generalizes across sites | Not supported |
| T2 recovery generalizes across damage mechanisms | Falsified |
| T2 beats continued training | Falsified |
| T2 beats INT8 at matched storage | Falsified |
| Sequential residual curriculum is superior | Falsified |
| Hadamard-native recipe improves downstream quality | Failed at tested recipe |
| One protected FP16 layer makes ternary competitive | Falsified |
| Adaptive gating yields realized efficiency | Not tested; prerequisites failed |
| Recursive context yields end-to-end advantage | Not tested |
| Native ternary pretraining can approach dense quality | Outside v1 scope |

The full scorecard narrative appears in `TORUS-V1-FINAL-REPORT.md` §"Final scorecard."

## Cross-references

- **Controlling conclusion:** `research/reports/TORUS-V1-FINAL-REPORT.md` (umbrella for `RESIDUAL-PLANE-CLOSURE-2026-08-30.md`, `CROSS-PROGRAM-SYNTHESIS-2026-08-30.md`, `TORUS-PROGRAM-SYNTHESIS-2026-08-30.md`, `TRACK-B-REASSESSMENT-2026-08-28.md`)
- **Per-experiment evidence map:** `research/V1-EXPERIMENT-LEDGER.yaml`
- **Normalized metrics dataset:** `research/releases/v1/metrics.csv`
- **v2 motivation:** `research/reports/TORUS-V1-FINAL-REPORT.md` §"Motivation for v2"; `research/v2-native-ternary/` (skeleton)
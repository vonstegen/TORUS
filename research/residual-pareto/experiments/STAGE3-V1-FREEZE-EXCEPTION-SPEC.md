# Stage 3 v1 — Driver Extension (Freeze Exception Spec)

**Date:** 2026-09-02
**Driver SHA at baseline:** `230d0e7` (Stage 2 v2 / Stage 4 T02-capable driver, latest main HEAD)
**Authority:** OPERATING-PLAN §6 (feature freeze) and §7 (driver changes require a documented exception).

## Why this exception is needed

RPM-005's registered PASS rule requires a Stage-3 budget sweep at 0.5, 1, 2, 4, 8 MB
per correction site, with **every mechanism resized to fall within ±1% of the target
serialized bytes**. The resize knobs the claim names are:

> "T2 — active rows/columns, grouping, # planes, packed structure.
> INT4/INT8 — masks/group sizes. LoRA — rank. Dense — bottleneck width."

The current driver at HEAD only exposes two of these knobs:

- **LoRA rank** — already parameterized; CLI flag `--rank` exists.
- **intN column_mask_fraction** — exists, default = 1.0.

The other three are missing as CLI surfaces:

- **T2 active rows/columns / num_planes / packing** — `T2TernaryAdapter` hardcodes
  the full latent shape `(out_features, in_features)` and a single 2-bpw packed
  format. No resize path. At the AF2-D site (in=8192, out=2048) the minimum
  achievable serialized bytes is roughly `ceil(2048×8192/4) + 2048×2 ≈ 4.19 MB`,
  so T2 **cannot** hit 0.5, 1, or 2 MB at this site. This is a real, falsifiable
  constraint that EXP-RPM-B1 records as a structural finding in the verdict;
  the driver extension does not soften the rule.
- **intN group_size** — driver uses per-row quantization with no grouping knob.
- **dense bottleneck width** — `dense_adapter_bottleneck` hardcodes
  `bottleneck=192` inside the builder; no CLI override.

This spec defines a narrow, documented exception to the feature freeze that adds
the missing knobs as new CLI flags, without altering any existing default behavior
or packing format.

## Scope of the exception

### In-scope changes to `examples/af2_storage_tournament.py`

All changes are **additive**: new CLI flags with safe defaults that reproduce
the current behavior when omitted.

1. **New CLI flag: `--t2-active-rows INT`** (T2TernaryAdapter only)
   - Default: `out_features` (i.e., all rows; current behavior).
   - When set, the latent is restricted to the first `active_rows` output rows;
     the rest are zero-padded in the residual and not stored.
   - Forward path: `y = F.linear(x, q_ste[:active_rows, :])` then zero-pad back
     to `out_features`. Padded rows contribute zero (deterministic).
   - Packed bytes scale roughly linearly with `active_rows / out_features`.
   - **Documented constraint**: at the AF2-D site (out_features=2048), the minimum
     `active_rows` that keeps `pack_bytes_per_code = 2` and the row-fp16-scale
     layout is constrained by 4-byte alignment of the packed buffer. The driver
     must round `active_rows` UP to the next multiple of 4 and document this.

2. **New CLI flag: `--t2-num-planes INT`** (T2TernaryAdapter only)
   - Default: `1` (current behavior; single ternary plane + per-row scale).
   - When >1, each plane is an independent `out_features × in_features` latent
     with its own per-row scale. Forward sum: `y = Σ_p F.linear(x, q_ste_p) * scale_p`.
   - Packed bytes scale linearly with `num_planes`. Useful for the 4 → 8 MB
     transition at the AF2-D site where T2 cannot otherwise reach 8 MB.

3. **New CLI flag: `--t2-active-cols INT`** (T2TernaryAdapter only)
   - Default: `in_features` (current behavior).
   - When set, only the first `active_cols` input columns are stored. Forward
     restricts `F.linear(x[:, :active_cols], q_ste[:, :active_cols])`.
   - Bytes scale linearly with `active_cols / in_features`.
   - **Documented constraint**: at the AF2-D site (in_features=8192), this is
     the primary knob for hitting 0.5/1/2 MB — but it changes the residual's
     effective input dimension, which the AF2-D site handles cleanly because
     `x` has shape `(batch, seq, 8192)` and slicing is well-defined.

4. **New CLI flag: `--intN-column-mask FLOAT`** (int4_residual, int8_residual)
   - Promotes the existing builder kwarg `column_mask_fraction` to a CLI flag.
   - Default: `1.0` (current behavior — all columns retained).
   - When `< 1.0`, the first `int(column_mask_fraction * out_features)` columns
     are kept; the rest are zero in the residual.
   - Bytes scale linearly with `column_mask_fraction` for both int4 and int8.

5. **New CLI flag: `--intN-group-size INT`** (int4_residual, int8_residual)
   - Default: `1` (per-element quantization, current behavior).
   - When >1, quantization is per-group (group-shared scale); the packed layout
     remains 4-bit or 8-bit per code, with one fp16 scale per group.
   - At the AF2-D site this trades quantization granularity for scale-metadata
     overhead and is most useful for hitting very small byte targets on the
     int4/int8 arms.

6. **New CLI flag: `--dense-bottleneck INT`** (dense_adapter)
   - Default: `192` (current behavior — matches AF2-D's existing tournament).
   - When set, the bottleneck width is overridden in `dense_adapter_bottleneck`.
   - Bytes scale linearly with bottleneck (W_down + W_up each `bottleneck × dim`).
   - **Preserved default**: the existing Stage 1/1.5/2 runs at bottleneck=192 are
     unaffected when the flag is omitted.

7. **Knob-→bytes estimator helper: `estimate_arm_bytes(arm_id, site_dims, **knobs)`**
   - Returns the predicted serialized bytes for a given (arm, site_dims, knobs)
     combination without running the training loop.
   - Used by EXP-RPM-B1's manifest to enumerate the per-arm knob choice that
     lands within ±1% of each target.
   - Not a substitute for the actual `serialize()` byte count; the manifest's
     `matched_bytes_tolerance_pct` still applies to the post-train byte count.

8. **No new arm types, no changes to `resolve_target_module`, `resolve_site_dims`,
   `damage_target_module*`, or any packing format**. Existing metadata fields
   on the saved `.npz` are preserved; new metadata fields are added under new
   names so existing audit scripts are unaffected.

### Out-of-scope (forbidden by freeze exception)

- No changes to arm constructors' default geometry. When all new flags are
  omitted, every arm's serialized bytes reproduce the Stage 1 / Stage 1.5 / Stage 2
  audit SHA exactly.
- No changes to the TWN damage path (`--damage-ptq`), the Gaussian damage mode
  (`--damage-gaussian`, `--damage-sigma`, `--damage-seed`), or any of the
  Stage 2 v2 extensions.
- No changes to `build_site_adapter`'s dispatch logic beyond accepting the new
  kwargs and forwarding them to the appropriate adapter constructor.
- No changes to `CostVector`, `SiteAdapter`, `eval_arm`, `aggregate`, or the
  audit-script surface area.
- No new arm types added to `ALL_ARMS` or `TRAINED_ARMS`; the EXP-RPM-B1
  manifest enumerates its arms explicitly per its own budget table.

## Construction + restoration tests

New tests in `tests/test_af2_driver_extension_stage3.py` (freeze exception
proof). Pattern mirrors the Stage 2 v2 extension test file.

1. **`test_t2_default_matches_af2d_sha`**: T2TernaryAdapter constructed with
   default kwargs at the AF2-D site produces `adapter.npz` byte-identical
   to the SHA in `runs/a/AF2-D/.../seed-001/t2_ternary/adapter.npz` (the
   Stage 1 anchor). This pins the no-regression guarantee.

2. **`test_t2_active_rows_halves_bytes`**: `active_rows = out_features // 2`
   produces a packed artifact whose `deployed_bytes` is within 5% of
   `0.5 × default_bytes`. Accounts for the per-row fp16 scale that does not
   halve.

3. **`test_t2_num_planes_doubles_bytes`**: `num_planes = 2` produces a packed
   artifact whose `deployed_bytes` is within 5% of `2 × default_bytes`.

4. **`test_t2_active_cols_scales_bytes`**: `active_cols = in_features // 2`
   produces deployed_bytes within 5% of `0.5 × default_bytes`.

5. **`test_int4_column_mask_halves_bytes`**: `--intN-column-mask 0.5` on
   int4_residual halves deployed_bytes within 5%.

6. **`test_dense_bottleneck_halves_bytes`**: `--dense-bottleneck 96`
   halves the dense_adapter deployed_bytes within 5%.

7. **`test_estimate_arm_bytes_within_tolerance`**: For each (arm, target,
   knob) cell in EXP-RPM-B1's budget table, the estimator predicts within
   ±10% of the post-train actual. This pins the budget-sweep enumeration.

8. **`test_no_op_when_flags_omitted`**: Calling the driver with no new
   flags reproduces the Stage 2 v2 audit SHA on the AF2-D site.

9. **`test_help_lists_new_flags`**: `--help` output lists every new flag
   with its one-line description (parity with the Stage 2 v2 audit
   requirement).

## Cross-mode equivalence

For `model.layers.0.mlp.down_proj` (the AF2-D site), the existing audit
SHA must reproduce byte-for-byte when all new flags are omitted. This is
the dominant correctness check: any silent change to the default packing
path would invalidate every Stage 1 / Stage 1.5 / Stage 2 audit, which
is unacceptable.

For non-default knob combinations, the estimator's ±10% tolerance is the
operating window. EXP-RPM-B1 enumerates per-cell knob choices from this
estimator and accepts the actual post-train byte count within the
manifest's `matched_bytes_tolerance_pct: 1.0`.

## Commit boundary

- One commit: `research: Stage 3 v1 driver extension (per-mechanism resize knobs for RPM-005 budget sweep)`.
- Manifest SHA: `230d0e7` (current main HEAD at this spec's date) → new SHA after extension.
- Stage 1 / Stage 1.5 / Stage 2 driver references (`692e8ee`, `e7b2442`,
  `230d0e7` for Stage 4) preserved as separate audit SHAs. The Stage 3 v1
  extension sits on top of `230d0e7` (the latest main HEAD) and does NOT
  touch the SHAs of any earlier stage's audit anchor.
- All existing tests must still pass (207/207 baseline; new tests added on top).

## Reversibility

A single `git revert` of the extension commit restores the pre-Stage-3
behavior. No data is migrated; no audit SHA is invalidated because the
default-knobs path is unchanged.

## Authorized by

- OPERATING-PLAN §6 (driver changes documented; mutation range bounded to
  new additive CLI flags + a new helper)
- OPERATING-PLAN §7 (freeze exception preregistration with test proof)
- ROADMAP §2.18 (Stage 3 required by RPM-005 PASS rule; Stage 2 v2
  driver extension is the precedent for this style of addition)
- RPM-005 registered PASS rule (`research/residual-pareto/claims/RPM-005.yaml`):
  "PASS: At the Stage-2-confirmed combinations, T2 is Pareto-optimal at a
  budget <= 2 MB AND not Pareto-optimal at a budget >= 4 MB (relative-frontier
  improvement under tightening). ... Budget sweep: 0.5, 1, 2, 4, 8 MB per
  correction site. Every mechanism resized to fall within ±1% of target
  serialized bytes (compare actual packed bytes, not bits/weight)."
- User direction 2026-09-02: "Option B — driver extension + real manifest."

## Audit note (governance trail)

This spec was originally drafted alongside a manifest (EXP-RPM-B1) that
proposed a "monotone-rank-improvement" reformulation of the PASS rule for
the budgets where T2 is structurally infeasible. That reformulation was
rejected per OPERATING-PLAN §3 ("claim definitions are NOT altered to fit
available evidence") on review 2026-09-02. The spec's justification is
unchanged in substance — the extension enables collecting whatever evidence
the rule finds — but the framing has been corrected to drop any suggestion
that the registered rule requires softening. EXP-RPM-B1's AUDIT NOTE in
the manifest header documents the rejection.
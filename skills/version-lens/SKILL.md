---
name: version-lens
description: Advisory lens for runtime/language version-migration planning. Use for "migrate from version X to Y", "upgrade Zig/Rust/Node/Bun/TS to <version>", "what changed between X and Y", "migration impact", "what breaks if I upgrade"; RU "миграция/обновление проекта на новую версию", "что сломается при обновлении". Produces a MigrationBrief with per-symbol deltas + blast radius; advisory only, no gates/verdicts/tiers.
---

# Version Lens — Runtime-Migration Planner

`version-lens` is an advisory analytical lens that takes (current version, target version, project source tree, pre-seeded catalog) and produces a structured **`MigrationBrief`** that the operator uses to formulate one or more concrete wave tracks / plan items.

It is **not** a phase gate, not a DA review, and not a refactor executor. It surfaces *what changed* and *where in this codebase the change touches*, classified by action character (REPLACE / REWORK / SIGNATURE / ANNOTATE / REMOVE / FIX / SIMPLIFY / ARCHITECTURE). Authority for verdicts, tiers, and roadmap shaping stays with `workflow-run`, `adversarial-critic-util`, and `adversarial-verify-util`.

v1 ships seeded catalogs for **Zig 0.15.2 → 0.16.0** and **Zig 0.16.0 → 0.17.0**. The schema, paths, scripts, and CLI contract are runtime-parametric (the runtime identifier is just another column in the catalog), so adding TypeScript, Node, Bun, Rust catalogs in v2 is *catalog-authoring work*, not lens refactoring.

## Role

Use `version-lens` when an operator needs to migrate a project across a runtime version boundary and needs to understand:

- exactly which source-incompatible changes are documented in upstream release notes,
- which of those changes actually intersect this project's source (blast radius),
- how to group the changes into a sensible set of wave tracks / plan items,
- where to direct the next gate review (`adversarial-critic-util` / `adversarial-verify-util`) or wave plan (`workflow-run`).

This skill is the planning prequel to a migration task — it does **not** perform the migration.

## Boundary Contract

**Primary question.** *Given this codebase and these release notes, what concrete migration tasks must be created, and what is the blast radius and action character for each?*

**Inputs.**
- `runtime` — one of `zig` (v1; future: `rust`, `node`, `bun`, `typescript`, ...).
- `from_version`, `to_version` — semver-like identifiers.
- `project_root` — absolute path to the project being analyzed.
- `catalog_path` (optional) — overrides the default `catalogs/<runtime>-<from>-to-<to>/catalog.jsonl` lookup.
- `scope_globs` / `exclude_globs` (optional).
- `requests_md_path` (optional) — path to an optional `requests.md` / wave requirements file for migration UR traceability.
- `migration_ur_keywords` (optional) — extends the migration-UR regex set.

**Outputs.**
- `MigrationBrief.json` — envelope schema `version-lens.brief/v1`.
- `MigrationBrief.md` — human-readable rendering produced alongside the JSON.
- `MigrationBrief.evidence.jsonl` — per-step audit trail.

**Non-goals.**
- Does NOT execute code changes.
- Does NOT issue `PROCEED` / `REVISE` / `BLOCK`.
- Does NOT apply DA gate verdict matrices itself — that authority stays with `adversarial-critic-util` / `adversarial-verify-util` (`PASS` requires zero open findings; LOW findings are tracked per project policy).
- Does NOT compute DQS.
- Does NOT assign workflow/plan tiers (`assigns_tier: false`); emits its own `complexity_class` (STANDALONE / MULTI_FILE / CROSS_SUBSYSTEM / ARCHITECTURAL) instead.
- Does NOT fetch upstream documentation. Catalogs are pre-seeded; missing catalogs FAIL LOUDLY (exit 3 with a bootstrap-command hint).

## Interaction Model

- Type: non-interactive (default). The workflow is deterministic given a pre-seeded catalog and a project root; the lens never makes a choice the operator has to second-guess at runtime.
- Override: `INTERACTIVE=true` pauses at brief-assembly to confirm borderline `complexity_class` assignments (crossing STANDALONE→MULTI_FILE→CROSS_SUBSYSTEM→ARCHITECTURAL) via `AskUserQuestion`.

## Decision Points

| Question | Where it lives in the lens |
|---|---|
| Is the catalog seeded for this `(runtime, from, to)`? | Step 1 (catalog load). FAIL LOUDLY if missing. |
| Which catalog rows intersect the codebase? | Step 2 (codebase scan). |
| Is a hit "partial migration" (already half-converted)? | Step 3, optional via `after_matchers`. |
| Which of the URs in `requests.md` does this brief address? | Step 4 (UR scan, migration-UR regex). |
| How should the changes group into proposed tasks? | Step 5 (brief assembly). Subsystem + action-class clustering. |

The lens never decides whether to *apply* a change. It surfaces evidence; the operator decides.

## Workflow (5-step pipeline)

1. **Catalog load.** Read `catalogs/<runtime>-<from>-to-<to>/catalog.jsonl`. Compute `content_sha256`. Missing/unreadable → exit 3 with a bootstrap hint ("Seed catalog manually at catalogs/<r>-<f>-to-<t>/catalog.jsonl").
2. **Codebase scan.** `scripts/scan-codebase.ts` applies each catalog row's `matchers[]` to project files, honoring `context.exclude_comment_lines` / `context.exclude_string_literals` and `exclude_globs` (per-runtime defaults + operator overrides). Emits `blast-radius.json`.
3. **Blast-radius classification.** Merge rows with hit counts; apply `after_matchers[]` where defined and flag `partial_state_detected: true` on any hit. The lens does NOT auto-discount — it surfaces the flag.
4. **UR scan.** Read `requests.md`; apply the migration-UR regex (`migrate`, `upgrade`, `update runtime`, `version delta`, `миграц(ия|ии|ию)`, `обновлени(е|ю|я)`, `перевод проекта`, plus operator-supplied `migration_ur_keywords`). Each match → one `ur_traceability` row, `status: "ADDRESSED"` (v1 scope: `PARTIAL`/`SCOPE_OUTSIDE` reserved for v2; operators promote manually). Missing/zero-match `requests.md` → `ur_traceability: null`.
5. **Brief assembly.** Compose `MigrationBrief.json` from catalog + blast-radius + UR scan. Group into `task_proposal[]` by subsystem + action class, assign `complexity_class` by a deterministic heuristic (single file → STANDALONE; multiple files same subsystem → MULTI_FILE; multiple subsystems → CROSS_SUBSYSTEM; ARCHITECTURE action class → ARCHITECTURAL). `for_human_review: true`. Render `.md`.

Every step writes one row to `MigrationBrief.evidence.jsonl` so the brief is fully audit-replayable.

## Output Envelope + Catalog Schema (summary)

Envelope schema `version-lens.brief/v1`. Key disciplines: no top-level
`risk_tier` (risk is per-change); no `tier` on `task_proposal[]`
(`complexity_class` is skill-local vocabulary, plan/wave tier assigned downstream);
`for_human_review: true` baked in. Full worked JSON example →
`references/extended-detail.md`.

`catalog.jsonl` rows carry `id/runtime/from_version/to_version/subsystem/action/
action_subclass/severity/title/matchers/after_matchers/negative_matchers/
precondition/depends_on/before_anchor/after_anchor/snippet_before/
snippet_after/notes`. `catalog.jsonl` is canonical; `release-notes-<to>.md` is
a rendered projection (`scripts/render-catalog.ts`). Full annotated schema,
the three REQUIRED reference artifacts per catalog directory
(`release-notes-<to>.md`, `docs-<from>-index.md`, `docs-<to>-index.md`,
`source-urls.md`), and the "when questions arise during migration" consult
order → `references/extended-detail.md`.

## When NOT to Use

- Patch-only upgrades within the same minor where upstream guarantees source compatibility — the catalog would be empty.
- Refactors that don't cross a runtime version boundary — use `research` and `adversarial-critic-util` instead.
- Greenfield projects (no existing source to scan).
- General "what's new in Zig 0.16 / 0.17" curiosity — that's documentation reading, not migration planning.

## Extended Detail (references/)

`references/extended-detail.md` holds: the full `version-lens.brief/v1`
worked envelope, the full annotated catalog-row schema, the catalog directory
layout + three-reference-artifact rationale, CLI Surface (`scan-codebase.ts`/
`build-brief.ts`/`render-catalog.ts`), Default Globs per runtime, the full
Integration-With-Other-Skills table, the honest Coverage Estimate + compiler-
oracle workflow + inverse signals, the "Adding a New Catalog" procedure,
Testing (smoke tests + validation gates), and the Error Handling table.

## Related Skills

- `research` — read-only codebase/source investigation and Context Pack preparation.
- `workflow-run` — declarative wave/workflow execution and state transitions.
- `adversarial-critic-util` — pre-implementation devil's-advocate review of migration plans.
- `adversarial-verify-util` — post-implementation verification against `HEAD`.

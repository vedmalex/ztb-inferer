# version-lens — Implementation Notes

This document is for *skill maintainers* — not for end users. Operators consume the
skill via `SKILL.md`; this README documents the catalog authoring workflow and
the v2 backlog.

## Adding a new `(runtime, from_version, to_version)` catalog

**Required directory layout** — every new catalog ships these five files (the
trio of reference artifacts is mandatory, not optional — see the rationale
below):

```
catalogs/
  <runtime>-<from>-to-<to>/
    catalog.jsonl              # canonical, authored by hand from release notes
    release-notes-<to>.md      # (1) WHAT CHANGED — rendered from catalog.jsonl
    docs-<from>-index.md       # (2) HOW IT WAS — before-version doc anchor snapshot
    docs-<to>-index.md         # (3) HOW IT IS NOW — after-version doc anchor snapshot
    source-urls.md             # provenance + license + re-fetch policy
```

**Why the trio is mandatory.** Real-world migration runs (zigsim 0.15.2 →
0.16.0 was the validating case) showed that release notes alone leave operator
open-questions unresolved: "where do I construct `std.Io`?", "what's the new
`main` signature?", "does `build.zig.zon` become mandatory?". The operator
*must* be able to cross-reference the prior-version contract (artifact 2) and
the new-version contract (artifact 3) without re-fetching live URLs mid-run.
A catalog that ships only (1) without (2) and (3) is incomplete by design.

Per-artifact role:
- **(1) `release-notes-<to>.md`** — action-class organized list of changes.
  Operator reads this *first* to find rows that intersect their codebase.
- **(2) `docs-<from>-index.md`** — anchor map of the *previous* version.
  Operator reads this when they need to understand the prior contract before
  rewriting (e.g., what guarantees did `std.fs.File` make in 0.15.x?).
- **(3) `docs-<to>-index.md`** — anchor map of the *target* version.
  Operator reads this when an open question surfaces that release notes don't
  answer (e.g., how the new `main(init: std.process.Init)` threads `io`
  through subsystems). This artifact closed the zigsim open-questions list.

Live URLs and fetch dates are recorded in `source-urls.md` for re-fetch policy.

### Authoring steps

1. **Identify the three upstream sources:**
   - Release notes for `<to>`: typically `<vendor>/release-notes/<to>.html`.
   - Documentation landing page for `<from>`: typically `<vendor>/docs/<from>/`.
   - Documentation landing page for `<to>`: typically `<vendor>/docs/<to>/`.

   Save all three URLs (plus license, fetch date) under `source-urls.md`.

2. **Snapshot the three reference artifacts.** Fetch each upstream source and
   write the corresponding artifact file. The shape that has worked in
   practice (and that downstream agents can consume) is:
   - Top-level Table of Contents.
   - Anchor map for migration-relevant subjects.
   - Brief inventory (page size, whether stdlib is inline or linked out).
   - **For `docs-<to>-index.md` specifically:** an "Open-Question Resolution
     Affordances" section that calls out where the new docs help upgraders.

3. **For every source-incompatible change in the release notes, emit one
   `catalog.jsonl` row.** Use stable `id` of the form
   `<RUNTIME-UPPERCASE>-<to-major-minor>-NNN` (e.g., `ZIG-016-001`).

4. **Pick the right `action` class:**
   - `REPLACE` — mechanical substitution (`A → B`).
   - `REWORK` — semantic change requiring structural rewrite.
   - `SIGNATURE` — same symbol, parameters changed (add/remove `Io` etc.).
   - `ANNOTATE` — explicit annotation now mandatory.
   - `REMOVE` — dropped without replacement.
   - `FIX` — newly compile-error condition; existing code relied on leniency.
   - `SIMPLIFY` — verbose code that can now drop casts/wrappers.
   - `ARCHITECTURE` — touches global state model, module composition, or `Init`.

5. **Author `matchers[]`:**
   - Default to regex. For language-aware matching, future `kind: "ast"` is
     planned but not implemented in v1.
   - Always include `context: { exclude_comment_lines: true,
     exclude_string_literals: true }` for builtins and identifier patterns,
     unless the matcher specifically targets comments/strings.
   - If a "partial migration" state is detectable, add `after_matchers[]`.
   - For known false-positive classes (e.g., self-references, indexed
     access), add `negative_matchers[]` — see ZIG-016-005 for a worked
     example.

6. **Add `before_anchor` and `after_anchor` URLs** that resolve to specific
   sections in (2) and (3) respectively. The lens prefers anchored docs over
   release-notes paragraphs; release-notes-as-anchor is the fallback for
   symbols removed without replacement.

7. **Render the markdown view from JSONL:**
   ```
   bun scripts/render-catalog.ts \
     --catalog catalogs/<dir>/catalog.jsonl \
     --output catalogs/<dir>/release-notes-<to>.md
   ```

8. **Add per-runtime defaults** to the `RUNTIME_DEFAULTS` table in
   `scripts/scan-codebase.ts` (default `scope_globs` and `exclude_globs`) and
   to the corresponding table in `SKILL.md` §Default Globs.

9. **Add a smoke fixture** under `__tests__/fixtures/<runtime>-<from>-to-<to>/`
   with one positive-match and one false-positive case per row, then add a
   `__tests__/<runtime>-<from>-to-<to>.test.ts` exercising the matchers.

10. **Run the skill-\* pipeline** against the updated `SKILL.md`:
    ```
    python3 /Users/vedmalex/work/agent-skills/skills/skill-validator/scripts/validate_qa_gates.py \
      skills/version-lens
    ```
    Then invoke `skill-critic` and `skill-enhancer` via their respective
    subagents.

11. **Run an end-to-end smoke** on a real project. The success criteria from
    the zigsim validation: scan completes in seconds, blast-radius produces
    actionable counts, `MigrationBrief.md` is human-readable, open questions
    surface in the brief and the operator can resolve them by consulting
    artifacts (2) and (3).

## Version-skip migrations (deferred to v2)

A `0.14 → 0.16` migration requires composing two catalogs (`0.14→0.15` and
`0.15→0.16`). v1 does not support composition. The recommended interim
procedure: run the lens twice — first with the intermediate catalog, then with
the final catalog — and stitch the briefs by hand. v2 will introduce a
catalog-composition step that detects identifier-rename chains and folds them
into single rows.

## Partial-migration detection (v1 scope)

v1 ships `after_matchers[]` as an *advisory* signal — `blast_radius.partial_state_detected`
flags files where both `before` and `after` patterns appear. The lens does NOT
auto-discount partial sites from the blast radius count, because that would hide
sites where the operator started migrating and stopped midway. The operator
decides whether to treat partial sites as completed or as remaining work.

v2 will add an explicit `partial_class` field on each `blast_radius` entry:
- `NONE` — only `before` matched.
- `PARTIAL` — both `before` and `after` matched in the same file.
- `LIKELY_COMPLETE` — only `after` matched (file may still hold residual `before` in non-active code paths).

## Bootstrap utility (out of scope for v1)

`SKILL.md` references a `version-lens bootstrap-catalog <runtime> <from>
<to>` utility in its fail-loud message. The utility is NOT implemented in v1;
the message exists to point the operator at the right next step. v2 will add a
companion utility (likely a separate `version-catalog` skill) that:

1. Accepts upstream URLs explicitly (operator supplies them; no live fetch
   chained into the lens).
2. Uses an LLM step (Claude) to draft initial `catalog.jsonl` rows from the
   release notes.
3. Pauses for operator review (matcher correctness, action-class refinement,
   anchor verification).
4. Writes the catalog + a draft `release-notes-<to>.md`.

Until then, catalogs are authored by hand.

## Drift detection between `catalog.jsonl` and `release-notes-<to>.md`

`bun run check:catalog` is planned (not yet wired into `package.json` scripts).
It will:

1. Re-render every `catalogs/<dir>/release-notes-<to>.md` from its sibling
   `catalog.jsonl`.
2. Compare against the on-disk markdown.
3. Exit 1 if any drift is found.

Until that check is wired, the operator MUST run `scripts/render-catalog.ts`
after every `catalog.jsonl` edit and commit the regenerated markdown.

## Out of scope for v1

- Live fetch of release notes (deferred to a future `version-catalog`
  bootstrap utility).
- Version-skip catalog composition (deferred to v2; manual chaining works
  today).
- Multi-runtime catalogs (Zig is the only runtime in v1; the contract is
  parametric, so adding runtimes is catalog-authoring, not lens refactoring).
- AST-aware matchers (deferred; regex with context filters covers the v1 Zig
  catalog).
- Automatic `migration_ur_keywords` translation (operator extends manually for
  non-English request languages).

## Local install notes

In `jyoti`, `skills/version-lens/` is a standalone tracked skill directory
exposed to agents via `.agents/skills`, `.claude/skills`, and `.codex/skills`
symlinks (`../skills`). Edit files directly under `skills/version-lens/`.

## New in v2 — schema and engine extensions (post field-test feedback)

After two real-world migrations (jyoti and zigsim) the lens grew to address
generic gaps the field testers flagged. All new fields are **optional and
backwards compatible** — existing rows without the new fields continue to
work with safe defaults.

### Catalog row schema additions

| Field | Type | Purpose |
|---|---|---|
| `severity` | `"compile_error" \| "deprecation_warning" \| "behavioural" \| "stylistic"` | Drives "Most Likely to Break First" ordering. Default: `"compile_error"`. |
| `action_subclass` | `"rename" \| "reshape" \| "semantic" \| "addition"` | Refines REPLACE/SIGNATURE: `rename` = sed-like, `reshape` = adds a parameter to thread, `semantic` = behaviour changes (operator must pick `@trunc` vs `@floor`). |
| `depends_on` | `string[]` (catalog row IDs) | Used by the brief composer to topo-sort task proposals — cascades land after their dependency. |
| `precondition` | `{ any_match: string[] }` (regex patterns) | Row's matchers only fire if at least one precondition regex hits anywhere in the project. Avoids regex churn on inapplicable rules (e.g., `@cImport` rule gated by `@cInclude` presence). |

### Engine additions

- **Per-runtime `codegen_output` globs** in `RUNTIME_DEFAULTS` — matched files
  under these globs get `is_generated_output: true` and the brief warns
  "identify the emitter source instead". Zig: `*-out/**`, `**/gen/**`, `**/generated/**`.
- **Per-runtime `entry_point_globs`** — files matching these (Zig: `**/main.zig`)
  force `complexity_class: ARCHITECTURAL` on the containing task proposal,
  regardless of file count.
- **`.versionlensignore`** in project root — line-per-glob additional exclude
  patterns merged with runtime defaults and user `--exclude-globs`. Lines
  starting with `#` are comments.
- **Brief rendering**: snippets (`snippet_before` / `snippet_after`) now render
  inline in `MigrationBrief.md` so operators don't need to fetch release notes.
- **"Most Likely to Break First" section** in brief — top-5 changes by severity
  + blast radius, with 🔴/🟡/⚪ markers.
- **"Catalog Rows With No Hits" inverse section** — calls out high-severity
  rows that didn't fire (catalog-gap candidates to compare against compiler
  output).
- **`--emit-ur-drafts <path>` flag** on build-brief — writes markdown UR
  templates from each task proposal (operator copies into active requests.md).
- **Topo-sorted task proposals** — REPLACE → FIX/SIMPLIFY → SIGNATURE/REWORK
  → ANNOTATE/REMOVE → ARCHITECTURE (last). `depends_on` chain is honored.

### Workflow honesty

The brief now explicitly frames itself as a **first-pass static inventory**,
not a compiler replacement. Coverage of real breaking changes is empirically
~10–30% per release; the brief ends with a "Next Steps (compiler-as-oracle
workflow)" section directing operators to verify with `zig build` / `cargo
check` / `tsc --noEmit` and to file catalog issues when the compiler reports
errors that no row covered.

## Upgrading the skill in a project that previously ran the lens

If you ran the lens **before** the v2 evidence-path fix (the version that wrote
`MigrationBrief.evidence.jsonl` into the project root), clean up the stale
file once after upgrading:

```sh
rm -f <project_root>/MigrationBrief.evidence.jsonl
```

From v2 onward the evidence file is written next to `--output` (typically
`.tmp/version-lens/MigrationBrief.evidence.jsonl`), never in the project root.

## Matcher limitations (residual false positives — by design)

The regex matcher in v1 cannot do AST-level scope resolution. The known
residual false-positive classes:

| Catalog row | Residual class | Why regex cannot fix |
|---|---|---|
| ZIG-016-005 (`return &x;`) | `pub const lowercase_const = ...; ... return &lowercase_const;` | Syntactically identical to `return &stack_local;`. Scope resolution is required to distinguish. |
| ZIG-016-009 (`extern enum` / `extern packed`) | Multi-line: `pub const X = packed struct { ... }; pub export var x: X = ...` | Type identity flows across lines through a named type. Single-line regex misses it. |

These are documented in each row's `notes` field. v2 will introduce AST-aware
matchers (`kind: "ast"`) for runtimes with stable parser exposure (Zig has
`std.zig.Ast`, Rust has `syn`, etc.). Until then, operators should expect a
small false-positive tail and audit row notes carefully.

## File-type notes (per runtime)

| File | Comment syntax | Notes |
|---|---|---|
| `*.zig` | `// ...` | Single-line comments; multi-line via `///` doc comments. Both handled by current `stripContext`. |
| `build.zig.zon` | `// ...` | Zig-flavor `.zon` uses the same `//` comment style; same `stripContext` rules apply. |
| `*.rs`, `*.ts`, `*.js`, `*.go`, `*.c`, `*.cpp` | `// ...` | C-family — already covered by current `stripContext`. |
| `*.py`, `*.rb` | `# ...` | NOT covered in v1 — needs per-runtime `comment_prefix` (backlog). |
| `*.sql`, `*.hs`, `*.lua` | `-- ...` | NOT covered in v1 — needs per-runtime `comment_prefix` (backlog). |

## Related backlog

- F7 v2 follow-up: full partial-migration classification.
- Version-skip composition utility.
- `bun run check:catalog` consistency check wired into project check chain.
- Bootstrap utility for new catalogs (LLM-assisted authoring).
- AST-aware matchers (kind: "ast") for languages with stable parsers exposed.

# Zig 0.16.0 — Documentation Structural Index (To-Side Reference)

> **Source:** https://ziglang.org/documentation/0.16.0/ (fetched 2026-05-13).
> **Purpose:** Frozen anchor map of the *target* version. The migration-lens
> operator consults this artifact when open questions surface during the
> migration that the release notes alone cannot answer — e.g., "what does the
> new `main(init: std.process.Init)` signature actually expose?", "where do I
> construct `std.Io`?", "what's the canonical way to use the new type-constructor
> builtins?".
> **Caveat:** stdlib autodoc lives at `https://ziglang.org/documentation/0.16.0/std/`
> — many `std.*` symbols below resolve there, not on the language-reference page.

---

## 1. Top-Level Table of Contents (Language Reference)

Same overall shape as 0.15.2 (Introduction → Comments → Variables → Aggregate
Types → Control Flow → Functions → Errors → Type System → Compile-Time →
Builtin Functions → Build & Runtime). The structural changes vs 0.15.2:

- `Hello World` example now uses `pub fn main(init: std.process.Init) !void`.
- **NEW type-constructor builtins** added to the alphabetical builtin list:
  `@EnumLiteral`, `@Int`, `@Tuple`, `@Pointer`, `@Fn`, `@Struct`, `@Union`, `@Enum`.
- `packed struct` / `packed union` sections expanded with new bit-width / no-pointer constraints.
- `Vectors` section adds the runtime-indexing-forbidden restriction.
- Entry Point (`Compilation Model § Entry Point`) documents the new `main` signature.
- No dedicated "what's new" callout — operators must compare side-by-side with 0.15.2 docs.

---

## 2. Anchor Map for Migration-Relevant Subjects (the "After" anchors)

| Topic | 0.16.0 Anchor | Hosted on |
|---|---|---|
| `@cImport` | `#cImport` (still documented as deprecated; release notes recommends `addTranslateC`) | language reference |
| `@Int` / `@Tuple` / `@Pointer` / `@Fn` / `@Struct` / `@Union` / `@Enum` / `@EnumLiteral` | `#Int` … `#EnumLiteral` | language reference (NEW) |
| `@intFromFloat` | `#intFromFloat` (deprecated; use `@trunc`/`@floor`/`@ceil`/`@round`) | language reference |
| `@trunc`, `@floor`, `@ceil`, `@round` | `#trunc` etc. | language reference |
| `@sqrt`, `@sin`, `@cos`, `@tan` (forwarded result type) | `#sqrt` … `#tan` | language reference |
| `packed struct` (with new constraints) | `#packed-struct` | language reference |
| `packed union` (with new constraints) | `#packed-union` | language reference |
| Vectors (runtime indexing forbidden) | `#Vectors` | language reference |
| Error Set Type | `#Error-Set-Type` | language reference |
| `Entry Point` (new `main(init: std.process.Init)` signature) | `#Entry-Point` | language reference |
| `std.Io.Dir`, `std.Io.File`, `std.Io.*` | — | stdlib autodoc (`/std/Io/`) |
| `std.process.Init` | mentioned in `#Hello-World` and `#Entry-Point` | language reference + stdlib autodoc |
| `std.process.spawn`, `replace`, `run` | — | stdlib autodoc |
| `std.Io.Timestamp` | — | stdlib autodoc |
| `std.Io.Group`, `Batch`, `Event`, `Mutex`, `Condition`, `Semaphore`, `RwLock`, `Futex` | — | stdlib autodoc |
| `std.compress.deflate` | — | stdlib autodoc |
| Build system: `addTranslateC` | — | language ref §Zig-Build-System (overview); stdlib autodoc for full API |
| `std.heap.ArenaAllocator` (now lock-free) | — | stdlib autodoc |

---

## 3. Inventory Notes

- **Page size:** Large (single-page language reference). Loads offline (official guarantee).
- **Stdlib APIs:** Live in a separate autodoc tree at `/documentation/0.16.0/std/`; the language-reference page only orients to it.
- **Version banner:** Top of page links 0.1.1 → 0.16.0 + master. URL pattern `https://ziglang.org/documentation/<VERSION>/` is stable for cross-version diffing.
- **Build system content:** Brief overview only on the language-reference page; the in-depth API surface is on `/std/Build/`.

---

## 4. Open-Question Resolution Affordances

The 0.16.0 docs page provides no dedicated migration guide. To resolve
questions that arise during migration (e.g., `build.zig.zon` requirements,
where to construct `std.Io`, how to handle codegen templates), operators
should cross-reference all three surfaces:

1. **`release-notes-0.16.0.md`** — the *what changed* and *action class*. Read
   first to identify a row's REPLACE/REWORK/SIGNATURE/ARCHITECTURE character.
2. **`docs-0.15.2-index.md`** — the *before* anchor: how it was, what
   guarantees existed. Read when you need to understand the prior contract
   before rewriting.
3. **`docs-0.16.0-index.md`** *(this artifact)* — the *after* anchor: how it
   is now, what new helpers exist. Read when an open question surfaces
   ("how does `main(init: ...)` actually thread `io` through subsystems?",
   "what's the canonical pattern for `build.zig.zon`?") and the release notes
   alone don't answer it.

Concrete affordances on this page:
- `Hello World` example demonstrates the new `main` signature.
- `Entry Point` section documents `std.process.Init` shape.
- Builtin functions section shows the new type-constructor builtin signatures.
- Cross-link from a 0.15.2 anchor to the same-name 0.16.0 anchor is a one-step
  URL transformation: replace `/0.15.2/` with `/0.16.0/` in the URL.

---

## 5. Cross-Version Linking Convention (for the skill)

For any 0.15.2 → 0.16.0 entry the skill emits two URLs (`before_anchor` and
`after_anchor`):

- **Before:** `https://ziglang.org/documentation/0.15.2/<anchor-or-stdpath>`
- **After:** `https://ziglang.org/documentation/0.16.0/<anchor-or-stdpath>`
  *(or `release-notes.html#…` if the anchor was removed)*

For removed APIs that have no successor anchor on 0.16.0, fall back to the
release-note section that documents the removal.

---

## 6. Frozen-Snapshot Note

This index file freezes the *structure* of the 0.16.0 docs as observed on the
fetch date. Re-fetch (and update this artifact) only when:
- the URL still resolves (Zig keeps versioned docs online — confirm),
- a new language-ref minor revision changes anchors (0.16.1, 0.16.2, …),
- the migration lens grows a "deep section preview" feature that needs full
  per-anchor text.

Until then, this artifact is the seed for `after:` open-question resolution;
re-fetching the live site each run is unnecessary.

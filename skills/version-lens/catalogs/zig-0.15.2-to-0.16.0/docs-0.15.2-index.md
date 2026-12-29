# Zig 0.15.2 — Documentation Structural Index (Reference Snapshot)

> **Source:** https://ziglang.org/documentation/0.15.2/ (fetched 2026-04-29).
> **Purpose:** Frozen anchor map of the *previous* version. The migration-lens skill links every release-note item to the corresponding 0.15.2 anchor (the "before" view) so the operator can read the prior contract verbatim.
> **Caveat:** stdlib autodoc (`https://ziglang.org/documentation/0.15.2/std/`) is a separate site — most `std.*` symbols listed below resolve there, not on the language-reference page.

---

## 1. Top-Level Table of Contents (Language Reference)

- Introduction (#Introduction)
- Zig Standard Library (#Zig-Standard-Library)
- Hello World (#Hello-World)
- Comments (#Comments)
  - Doc Comments / Top-Level Doc Comments
- Values (#Values)
  - Primitive Types / Primitive Values / String Literals / Assignment / Destructuring
- Zig Test (#Zig-Test) — Test Declarations / Doctests / Failure / Skip / Memory Leaks / Logging / Testing namespace / Tool docs
- Variables (#Variables) — Identifiers / Container Level / Static Local / Thread Local / Local
- Integers / Floats / Operators / Arrays / Vectors / Pointers / Slices
- struct / enum / union / opaque
  - Including: extern struct, packed struct, extern enum, packed union, Tuples, Tagged union, etc.
- Blocks (Shadowing, Empty)
- switch (Exhaustive, Enum-Literals, Labeled, Inline Prongs)
- while / for / if / defer / unreachable / noreturn
- Functions (Pass-by-value, Type Inference, inline fn, Reflection)
- Errors (Set Type, Union Type, catch, try, errdefer, Merging, Inferred, Return Traces)
- Optionals (Type, null, Optional Pointers)
- Casting (Type Coercion subtopics, Explicit Casts, Peer Type Resolution)
- Zero Bit Types / Result Location Semantics / comptime / Assembly / Atomics / Async Functions
- **Builtin Functions** — full alphabetic list (incl. all migration-relevant builtins)
- Build Mode (Debug / ReleaseFast / ReleaseSafe / ReleaseSmall)
- Single Threaded Builds
- Illegal Behavior (full enumeration)
- Memory (Choosing an Allocator, Lifetime, Heap failure, Recursion)
- Compile Variables / Compilation Model (Source File Structs, File Discovery, Special Root Decls)
- Zig Build System
- C (C Type Primitives, Import from C Header File, C Translation CLI, Caching, Macros, Pointers, Variadics, Exporting, Mixing Object Files)
- WebAssembly (Freestanding / WASI)
- Targets / Style Guide / Source Encoding / Keyword Reference / Appendix (Containers, Grammar, Zen)

---

## 2. Anchor Map for Migration-Relevant Subjects (the "Before" anchors)

| Topic | 0.15.2 Anchor | Hosted on |
|---|---|---|
| `@cImport` | `#cImport` | language reference |
| `@Type` | `#Type` | language reference |
| `@intFromFloat` | `#intFromFloat` | language reference |
| `@sqrt` / `@sin` / `@cos` / `@tan` / `@floor` / `@ceil` / `@round` / `@trunc` | `#sqrt` … `#trunc` | language reference |
| `packed struct` | `#packed-struct` | language reference |
| `packed union` | `#packed-union` | language reference |
| Vectors | `#Vectors` | language reference |
| Error Set Type | `#Error-Set-Type` | language reference |
| `std.fs.*` (Dir, File, cwd, openFile, etc.) | — | stdlib autodoc (`/std/`) |
| `std.process.Child` / `execv` | — | stdlib autodoc |
| Environment vars | — | stdlib autodoc |
| `std.crypto.random`, `std.posix.getrandom` | — | stdlib autodoc |
| `std.time.Instant` / `Timer` / `timestamp` | — | stdlib autodoc |
| `std.Thread.*` (Mutex, Condition, Pool, etc.) | — | stdlib autodoc |
| `std.heap.ThreadSafeAllocator`, `ArenaAllocator` | — | stdlib autodoc |
| `std.Io.GenericReader`, `std.fmt.format`, `bufPrintZ` | — | stdlib autodoc |
| Build system: `addTranslateC`, package overrides | — | language ref §Zig-Build-System (overview only); stdlib autodoc for full API |

---

## 3. Inventory Notes

- **Page size:** Large single-page language reference. Loads offline (per official statement).
- **Stdlib APIs:** Live in a separate autodoc tree at `https://ziglang.org/documentation/0.15.2/std/`; the language-reference page only orients to it.
- **Version banner:** Top of page links 0.1.1 → 0.16.0 + master. Use the banner URL pattern `https://ziglang.org/documentation/<VERSION>/` for cross-version diffing.
- **Build system content:** Brief overview only on the language-reference page; the in-depth API surface is on `/std/Build/`.

---

## 4. Cross-Version Linking Convention (for the skill)

For any 0.15.2 → 0.16.0 entry the skill should emit two URLs:

- **Before:** `https://ziglang.org/documentation/0.15.2/<anchor-or-stdpath>`
- **After:** `https://ziglang.org/documentation/0.16.0/<anchor-or-stdpath>` *(or `release-notes.html#…` if the anchor is removed)*

For removed APIs that have no successor anchor on 0.16.0, the skill should fall back to the release-note section that documents the removal.

---

## 5. Frozen-Snapshot Note

This index file freezes the *structure* of the 0.15.2 docs as observed on the fetch date. Re-fetch (and update this artifact) only when:
- the URL still resolves (Zig keeps versioned docs online — confirm),
- a new language-ref minor revision changes anchors,
- the migration lens grows a "deep section preview" feature that needs full per-anchor text.

Until then, this artifact is the seed for `before:` links; re-fetching the live site each run is unnecessary.

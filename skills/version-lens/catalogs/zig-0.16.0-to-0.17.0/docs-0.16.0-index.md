# Zig 0.16.0 — Documentation Structural Index (From-Side Reference Snapshot)

> **Source:** https://ziglang.org/documentation/0.16.0/ (fetched 2026-10-13).
> **Purpose:** Frozen anchor map of the *previous* version (0.16.0). The migration-lens skill links every release-note item to the corresponding 0.16.0 anchor (the "before" view) so the operator can read the prior contract verbatim before migrating to 0.17.0.
> **Caveat:** stdlib autodoc lives at `https://ziglang.org/documentation/0.16.0/std/` — many `std.*` symbols resolve there, not on the language-reference page.

---

## 1. Top-Level Table of Contents (Language Reference)

- Introduction (#Introduction)
- Zig Standard Library (#Zig-Standard-Library)
- Hello World (#Hello-World) — `pub fn main(init: std.process.Init) !void`
- Comments (#Comments)
  - Doc Comments / Top-Level Doc Comments
- Values (#Values)
  - Primitive Types / Primitive Values / String Literals / Assignment / Destructuring
- Zig Test (#Zig-Test)
  - Test Declarations / Doctests / Failure / Skip / Memory Leaks / Logging / Testing Namespace / Tool Docs
- Variables (#Variables)
  - Identifiers / Container Level / Static Local / Thread Local / Local
- Integers / Floats / Operators / Arrays / Vectors / Pointers / Slices
- struct / enum / union / opaque
  - Including: extern struct, packed struct, extern enum, packed union, Tuples, Tagged union
- Blocks (Shadowing, Empty)
- switch (Exhaustive, Enum-Literals, Labeled, Inline Prongs)
- while / for / if / defer / unreachable / noreturn
- Functions (Pass-by-value, Type Inference, inline fn, Reflection)
- Errors (Set Type, Union Type, catch, try, errdefer, Merging, Inferred, Return Traces)
- Optionals (Type, null, Optional Pointers)
- Casting (Type Coercion, Explicit Casts, Peer Type Resolution)
- Zero Bit Types / Result Location Semantics / comptime / Assembly / Atomics / Async Functions
- Builtin Functions:
  - `@bitCast` (#bitCast)
  - `@intFromEnum` (#intFromEnum) / `@enumFromInt` (#enumFromInt)
  - `@hasDecl` (#hasDecl)
  - `@Type` (deprecated in 0.16) / dedicated type builtins (`@Int`, `@Tuple`, `@Pointer`, `@Fn`, `@Struct`, `@Union`, `@Enum`, `@EnumLiteral`)
  - `@cImport` (#cImport — deprecated in 0.16)
  - `@intFromFloat` (#intFromFloat — deprecated in 0.16) / `@trunc`, `@floor`, `@ceil`, `@round`
- Build Mode (Debug / ReleaseFast / ReleaseSafe / ReleaseSmall)
- Single Threaded Builds
- Illegal Behavior
- Memory (Choosing an Allocator, Lifetime, Heap failure, Recursion)
- Compilation Model / Entry Point (#Entry-Point)
- Zig Build System (#Zig-Build-System)
- C (C Type Primitives, Import from C Header File, C Translation CLI, Macros, Pointers, Exporting)
- WebAssembly (Freestanding / WASI)
- Targets / Style Guide / Appendix

---

## 2. Anchor Map for Migration-Relevant Subjects (the "Before" anchors)

| Topic | 0.16.0 Anchor | Hosted on |
|---|---|---|
| `@bitCast` (type-punning extern struct/union allowed) | `#bitCast` | language reference |
| `@cImport` (deprecated in 0.16; still existed) | `#cImport` | language reference |
| `@intFromEnum` / `@enumFromInt` | `#intFromEnum`, `#enumFromInt` | language reference |
| Array multiplication `a ** b` | `#Operators` | language reference |
| `@hasDecl` (returns true for file-local private decls) | `#hasDecl` | language reference |
| `void{}` syntax | `#void` | language reference |
| `errdefer \|err\|` capture syntax | `#errdefer` | language reference |
| `i0` primitive integer type | `#Primitive-Types` | language reference |
| `std.mem.containsAtLeastScalar` (old param order: count, element) | — | stdlib autodoc (`/std/mem/`) |
| `std.heap.StackFallbackAllocator` / `stackFallback` | — | stdlib autodoc (`/std/heap/`) |
| `std.heap.DebugAllocator` | — | stdlib autodoc (`/std/heap/`) |
| `std.ArrayList.{getLastOrNull, getLast}` | — | stdlib autodoc (`/std/ArrayList/`) |
| `std.fmt.allocPrint` | — | stdlib autodoc (`/std/fmt/`) |
| `std.zon.parse` (old positional args) | — | stdlib autodoc (`/std/zon/`) |
| `std.bit_set.{IntegerBitSet, ArrayBitSet, DynamicBitSet}` | — | stdlib autodoc (`/std/bit_set/`) |
| `std.lang.OptimizeMode` (Debug, ReleaseSafe, ReleaseFast, ReleaseSmall) | — | stdlib autodoc (`/std/lang/`) |
| `@import("builtin").{cpu, os, abi, object_format}` | — | language reference |
| `std.Uri.getHost` / `getHostAlloc` | — | stdlib autodoc (`/std/Uri/`) |
| `std.builtin` (module) | — | stdlib autodoc (`/std/`) |
| `b.build_root` (`Directory`) | — | stdlib autodoc (`/std/Build/`) |
| `b.args` in build configure phase | — | stdlib autodoc (`/std/Build/`) |
| `b.findProgram` | — | stdlib autodoc (`/std/Build/`) |
| `LazyPath.{basename, getDisplayName}` | — | stdlib autodoc (`/std/Build/`) |
| `Run.addArtifactArg` etc. | — | stdlib autodoc (`/std/Build/`) |
| `b.addTranslateC` (`std.Build.Step.TranslateC`) | — | stdlib autodoc (`/std/Build/`) |

---

## 3. Inventory Notes

- **Page size:** Large single-page language reference. Loads offline.
- **Stdlib APIs:** Live in separate autodoc tree at `https://ziglang.org/documentation/0.16.0/std/`.
- **Version banner:** Top of page links 0.1.1 → 0.16.0 + master.

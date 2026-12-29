# Zig 0.17.0 — Documentation Structural Index (To-Side Reference)

> **Source:** https://ziglang.org/documentation/0.17.0/ (fetched 2026-10-13).
> **Purpose:** Frozen anchor map of the *target* version (0.17.0). The migration-lens
> operator consults this artifact when open questions surface during migration that
> release notes alone cannot answer — e.g., "what's the new `@bitCast` rule for
> logical vs in-memory representation?", "how do I convert `@enumFromInt` to `@fromBackingInt`?",
> "where did `std.heap.StackFallbackAllocator` move?", "what is the signature of `addPassthruArgs()`?".
> **Caveat:** stdlib autodoc lives at `https://ziglang.org/documentation/0.17.0/std/`
> — many `std.*` symbols below resolve there, not on the language-reference page.

---

## 1. Top-Level Table of Contents (Language Reference)

- Introduction (#Introduction)
- Zig Standard Library (#Zig-Standard-Library)
- Hello World (#Hello-World)
- Comments (#Comments)
  - Doc Comments / Top-Level Doc Comments
- Namespace (#Namespace) / Identifiers (#Identifiers)
- Values (#Values)
  - Primitive Types (#Primitive-Types) — note: `i0` removed
  - Primitive Values (#Primitive-Values) — note: `void{}` removed, use `{}`
  - String Literals and Unicode Code Point Literals
  - Assignment (#Assignment) / undefined / Destructuring
- Zig Test (#Zig-Test)
  - Test Declarations / Doctests / Test Failure / Skip Tests / Report Memory Leaks
- Variables (#Variables)
  - Namespace Level / Locally-Scoped / Thread Local / Local
- Integers / Floats / Operators (#Operators) — note: `**` array multiplication removed, use `@splat`
- Vectors / Pointers / Slices
  - Note: Dereference and coercion to array pointer of comptime length slices now allowed
- struct / enum / union / opaque
  - Empty enum requires `noreturn` backing integer: `enum(noreturn) {}`
- Blocks / switch / while / for / if / defer / unreachable / noreturn
- Functions
- Errors (#Errors)
  - Set Type / catch / try / errdefer (#errdefer) — note: `errdefer |err|` capture removed
- Builtin Functions:
  - `@bitCast` (#bitCast) — redefined as logical bit representation; extern struct/union forbidden
  - `@backingInt` / `@fromBackingInt` (NEW) — replaces `@intFromEnum` / `@enumFromInt`
  - `@divCeil` (NEW) — integer division rounded towards positive infinity
  - `@SpirvType` (NEW) — type constructor for SPIR-V shader types
  - `@hasDecl` (#hasDecl) — returns true ONLY for public declarations
  - `@splat` (#splat) — replaces `**` array multiplication
  - `@ptrCast` (#ptrCast) — used for pointer type punning
- Build Mode / Compilation Model / Entry Point
- Zig Build System (#Zig-Build-System)
  - Maker / Configurer separation
  - Build Server Protocol (`--listen=-`)
  - External package migration for `translate-c` and `rc` (resinator)

---

## 2. Anchor Map for Migration-Relevant Subjects (the "After" anchors)

| Topic | 0.17.0 Anchor | Hosted on |
|---|---|---|
| `@bitCast` (logical bit representation; no extern struct/union) | `#bitCast` | language reference |
| `@backingInt` / `@fromBackingInt` | `#backingInt`, `#fromBackingInt` | language reference (NEW) |
| `@divCeil` | `#divCeil` | language reference (NEW) |
| `@SpirvType` | `#SpirvType` | language reference (NEW) |
| `@hasDecl` (pub-only semantics) | `#hasDecl` | language reference |
| `@splat` (array init replacement for `**`) | `#splat` | language reference |
| `void` / `{}` syntax | `#void` | language reference |
| `errdefer` (no payload capture) | `#errdefer` | language reference |
| Comptime slice coercion to array pointer | `#Slices` | language reference |
| `std.mem.containsAtLeastScalar` (swapped: element, min_count) | — | stdlib autodoc (`/std/mem/`) |
| `std.heap.BufferFirstAllocator` | — | stdlib autodoc (`/std/heap/`) |
| `std.heap.SafeAllocator` | — | stdlib autodoc (`/std/heap/`) |
| `std.ArrayList.last` / `lastPtr` | — | stdlib autodoc (`/std/ArrayList/`) |
| `std.mem.Allocator.print` | — | stdlib autodoc (`/std/mem/`) |
| `std.zon.parse` (arena + struct options) | — | stdlib autodoc (`/std/zon/`) |
| `std.bit_set.{Integer, Array, Static, Dynamic}` | — | stdlib autodoc (`/std/bit_set/`) |
| `std.lang.Type` (SoA style `field_names`, `field_types`) | — | stdlib autodoc (`/std/lang/`) |
| `std.lang.Optimize` (`debug`, `safe`, `fast`, `small`) | — | stdlib autodoc (`/std/lang/`) |
| `@import("builtin").target.{cpu, os, abi, ofmt}` | — | language reference |
| `std.net.HostName.fromUri` | — | stdlib autodoc (`/std/net/`) |
| `b.root` (`Path` replacing `Directory`) | — | stdlib autodoc (`/std/Build/`) |
| `run_cmd.addPassthruArgs()` | — | stdlib autodoc (`/std/Build/`) |
| `b.findProgramLazy` | — | stdlib autodoc (`/std/Build/`) |
| `b.pathList` | — | stdlib autodoc (`/std/Build/`) |
| `addArtifactArg2`, `addOutputFileArg2`, `addFileArg2` | — | stdlib autodoc (`/std/Build/`) |
| `translate_c` package dependency | — | external package (`codeberg.org/ziglang/translate-c`) |

---

## 3. Inventory Notes

- **Page size:** Large single-page reference manual.
- **Stdlib APIs:** Live in separate autodoc tree at `https://ziglang.org/documentation/0.17.0/std/`.
- **Version banner:** Top of page links 0.1.1 → 0.17.0 + master.

---

## 4. Open-Question Resolution Affordances

The 0.17.0 release notes and docs resolve critical migration patterns:

1. **`@bitCast` vs `@ptrCast`:**
   - If casting between integers or float/integer: `@bitCast` works (endian-agnostic).
   - If casting `extern struct` or `extern union`: `@bitCast` is a compile error. Replace with `@ptrCast(&bytes)` with `*align(1) const T` pointer dereference, or use an `extern union`.
2. **Enum integer conversions:**
   - Replace `@intFromEnum(e)` with `@backingInt(e)`.
   - Replace `@enumFromInt(i)` with `@fromBackingInt(i)`.
   - Note: `zig fmt` in 0.17.0 automatically performs this upgrade!
3. **Array multiplication syntax:**
   - Replace `[1]T{0} ** N` with `@splat(0)` with explicit type annotation: `var arr: [N]T = @splat(0);`.
4. **`containsAtLeastScalar` footgun:**
   - Old: `containsAtLeastScalar(T, slice, min_count, element)`
   - New: `containsAtLeastScalar(T, slice, element, min_count)`
   - Be vigilant: types may match (e.g., both integer scalars) and compile without error!
5. **Build system C translation:**
   - Add `zig fetch --save git+https://codeberg.org/ziglang/translate-c`
   - In `build.zig`: `const translate_c = b.dependency("translate_c", .{});`
   - `const translator: Translator = .init(translate_c, .{ .c_source_file = b.path("src/c.h"), ... });`
   - Use `translator.mod` instead of `translate_c.createModule()`.
6. **Build runner removal:**
   - Third-party IDEs / tooling must use the Build Server Protocol via `zig build --listen=-`.

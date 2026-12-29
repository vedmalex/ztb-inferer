# Zig 0.16.0 — Migration-Organized Release Notes

> **Source:** https://ziglang.org/download/0.16.0/release-notes.html (fetched 2026-04-29).
> **Target migration:** 0.15.2 → 0.16.0.
> **Format:** Restructured for the generic migration-lens skill — every entry maps to (subsystem, before-snippet/anchor, after-snippet/replacement, action class). Free of marketing language.
> **Caveat:** Source page is large; this summary may be partially truncated. Re-fetch and diff before locking the seed catalog.

---

## 1. Breaking Changes (Source-Incompatible)

### 1.1 `@cImport` Deprecated → Build System Migration
- **Subsystem:** Language / Build System
- **Action:** REPLACE
- **Before:**
  ```zig
  pub const c = @cImport({
      @cInclude("stdio.h");
      @cInclude("math.h");
  });
  ```
- **After:**
  ```zig
  // build.zig
  const translate_c = b.addTranslateC(.{
      .root_source_file = b.path("src/c.h"),
      .target = target,
      .optimize = optimize,
  });
  ```

### 1.2 `@Type` Removed → Individual Type Builtins
- **Subsystem:** Language
- **Action:** REPLACE
- **Replacements:** `@Int`, `@Tuple`, `@Pointer`, `@Fn`, `@Struct`, `@Union`, `@Enum`, `@EnumLiteral`
- **Before:** `@Type(.{ .int = .{ .signedness = .unsigned, .bits = 10 } })`
- **After:**  `@Int(.unsigned, 10)`

### 1.3 Runtime Vector Indexes Forbidden
- **Subsystem:** Language
- **Action:** REWORK (compile error)
- **Migration:** Coerce vector to array, iterate the array.

### 1.4 No In-Memory Coercion Between Vectors and Arrays
- **Subsystem:** Language
- **Action:** REPLACE — vector-to-array `@ptrCast` no longer permitted; use direct coercion.

### 1.5 Forbid Returning Addresses of Local Variables
- **Subsystem:** Language
- **Action:** FIX — now compile error: "returning address of expired local variable".

### 1.6 Unary Float Builtins Forward Result Type
- **Subsystem:** Language
- **Action:** SIMPLIFY — `@sqrt`, `@sin`, `@floor`, `@ceil`, `@round`, `@trunc` now forward result types (previously failed without explicit cast).

### 1.7 `@intFromFloat` Deprecated
- **Subsystem:** Language
- **Action:** REPLACE — use `@trunc`, `@floor`, `@ceil`, or `@round`.

### 1.8 Forbid Unused Bits in Packed Unions
- **Subsystem:** Language
- **Action:** REWORK — every field of `packed union` must have same `@bitSizeOf` as backing integer; pad explicitly with sub-`packed struct`.

### 1.9 No Pointers in Packed Structs/Unions
- **Subsystem:** Language
- **Action:** REPLACE — store `usize`, convert with `@ptrFromInt` / `@intFromPtr`.

### 1.10 Explicit Backing Types Required in Extern Contexts
- **Subsystem:** Language
- **Action:** ANNOTATE — `enum`, `packed struct`, `packed union` exposed via `extern` must declare backing integer.

### 1.11 Zero-bit Tuple Fields No Longer Implicitly Comptime
- **Subsystem:** Language
- **Action:** FIX — `@typeInfo(...).struct.fields[i].is_comptime` may flip from `true` to `false` at runtime.

### 1.12 Small Integer Coercion to Float
- **Subsystem:** Language
- **Action:** SIMPLIFY — types fitting fully into a float significand may coerce without explicit `@floatFromInt`.

---

## 2. Standard Library Changes

### 2.1 File System API → `std.Io.Dir` / `std.Io.File`
- **Subsystem:** stdlib (`std.fs` → `std.Io`)
- **Action:** RENAME + SIGNATURE — APIs now require `Io` parameter.

| Old | New |
|---|---|
| `fs.Dir` | `std.Io.Dir` |
| `fs.File` | `std.Io.File` |
| `fs.cwd()` | `std.Io.Dir.cwd()` |
| `fs.Dir.openFile(dir, io, path, opts)` | `std.Io.Dir.openFile(dir, io, path, opts)` |
| `file.close()` | `file.close(io)` |
| `file.read(buf)` | `file.readStreaming(io, buf)` |
| `file.write(buf)` | `file.writeStreaming(io, buf)` |
| `file.seekTo(pos)` | `file.reader.seekTo(pos)` |
| `file.getPos()` | `file.reader.logicalPos()` |
| `file.setEndPos(len)` | `file.setLength(io, len)` |
| `file.updateTimes(...)` | `file.setTimestamps(io, ...)` |
| `file.chmod(mode)` | `file.setPermissions(io, perms)` |
| `fs.File.Mode` | `std.Io.File.Permissions` |

**Removed without replacement:** `fs.realpathZ/W/W2`, `fs.makeDirAbsoluteZ`, `fs.openDirAbsoluteZ`, `fs.renameAbsoluteZ`, `fs.Dir.deleteFileZ`, `fs.Dir.symLinkZ`, `fs.Dir.readLinkZ` (and `W` variants), `fs.Dir.adaptToNewApi`, `fs.Dir.adaptFromNewApi`.

**Moved to `std.Io.Dir`:** `fs.copyFileAbsolute`, `fs.makeDirAbsolute`, `fs.deleteDirAbsolute`, `fs.openFileAbsolute`, `fs.accessAbsolute`, `fs.createFileAbsolute`.

**Moved to `std.process`:**
- `fs.openSelfExe()` → `std.process.openExecutable(io)`
- `fs.selfExePathAlloc()` → `std.process.executablePathAlloc(io, alloc)`
- `fs.selfExePath()` → `std.process.executablePath(buf)`
- `fs.selfExeDirPath()` → `std.process.executableDirPath(buf)`
- `fs.Dir.setAsCwd()` → `std.process.setCurrentDir(io, dir)`

### 2.2 Process Spawning Reworked
- **Subsystem:** stdlib `std.process`
- **Action:** REPLACE
- **Before:**
  ```zig
  var child = std.process.Child.init(argv, gpa);
  child.stdin_behavior = .Pipe;
  try child.spawn(io);
  ```
- **After:**
  ```zig
  var child = try std.process.spawn(io, .{
      .argv = argv,
      .stdin = .pipe,
      .stdout = .pipe,
      .stderr = .pipe,
  });
  ```

### 2.3 Process Execution Renamed
- `std.process.execv(arena, argv)` → `std.process.replace(io, .{ .argv = argv })`
- `std.process.Child.run(alloc, io, opts)` → `std.process.run(alloc, io, opts)`

### 2.4 Environment Variables & Arguments Become Non-Global
- **Subsystem:** stdlib `std.process`
- **Action:** ARCHITECTURE — accessible via `std.process.Init.minimal.environ` / `args`; per-application init.

### 2.5 Entropy APIs Migrated
| Old | New |
|---|---|
| `std.crypto.random.bytes(buf)` | `io.random(buf)` |
| `std.crypto.random` | `std.Random.IoSource { .io = io }.interface()` |
| `std.posix.getrandom(buf)` | `io.random(buf)` |
- New: `io.randomSecure(buf)` — always fresh, no fallback.

### 2.6 Time APIs Renamed
| Old | New |
|---|---|
| `std.time.Instant` | `std.Io.Timestamp` |
| `std.time.Timer` | `std.Io.Timestamp` |
| `std.time.timestamp()` | `std.Io.Timestamp.now(io)` |

### 2.7 Sync Primitives Renamed
| Old | New |
|---|---|
| `std.Thread.ResetEvent` | `std.Io.Event` |
| `std.Thread.WaitGroup` | `std.Io.Group` |
| `std.Thread.Futex` | `std.Io.Futex` |
| `std.Thread.Mutex` | `std.Io.Mutex` |
| `std.Thread.Condition` | `std.Io.Condition` |
| `std.Thread.Semaphore` | `std.Io.Semaphore` |
| `std.Thread.RwLock` | `std.Io.RwLock` |
| `std.once` | *removed* |

### 2.8 Allocator Changes
- `heap.ThreadSafeAllocator` removed → use lock-free allocators.
- `heap.ArenaAllocator` now lock-free and thread-safe by default.

### 2.9 Removed Mid-Level Abstractions
- Most `std.posix` and `std.os.windows` functions removed; pick `std.Io` (higher) or `std.posix.system` (lower).

### 2.10 I/O Reader/Writer Removals
| Removed | Migration |
|---|---|
| `Io.GenericReader`, `Io.AnyReader` | Use specific reader types |
| `Io.FixedBufferStream` | Use `Io.File` |
| `Io.CountingReader` | — |
| `std.fmt.format` | `std.Io.Writer.print` |
| `std.fmt.bufPrintZ` | `std.fmt.bufPrintSentinel` |

### 2.11 Compression
- `std.compress.lzma`, `lzma2`, `xz` updated to `Io.Reader`/`Io.Writer`.
- New: `std.compress.deflate`.

### 2.12 Error Set Renames
| Old | New |
|---|---|
| `error.RenameAcrossMountPoints` | `error.CrossDevice` |
| `error.NotSameFileSystem` | `error.CrossDevice` |
| `error.SharingViolation` | `error.FileBusy` |
| `error.EnvironmentVariableNotFound` | `error.EnvironmentVariableMissing` |
- `std.Io.Dir.rename` returns `error.DirNotEmpty` instead of `error.PathAlreadyExists`.

### 2.13 Miscellaneous Removals
- `SegmentedList`, `std.meta.declList`, `std.Thread.Mutex.Recursive`, `std.Thread.Pool`, `fs.getAppDataDir()`, `fs.File.isCygwinPty()`, `builtin.subsystem`.

---

## 3. Build System Changes

- **`@cImport` → `addTranslateC` step** (see 1.1). Modules from `translate_c.createModule()` imported via `.imports`.
- **Package override & local fetch** — override transitive deps per-project; packages fetched into project-local directory.
- **Unit test timeouts** — new build-config capability.
- **Error output flags** — `--error-style`, `--multiline-errors`.
- **Temporary files API** — new for build steps.

---

## 4. Language / Syntax Changes

- Switch supports `packed struct` / `packed union` prongs (compared by backing integer).
- Switch prong captures allowed for all prongs (not just `inline`).
- Switch prong may contain errors not in error set if marked `=> comptime unreachable`.
- Lazy field analysis — types-as-namespaces no longer trigger codegen.
- Pointers to comptime-only types (`*comptime_int`, `[]comptime_int`) are runtime types (deref at compile-time only).
- `*u8` and `*align(1) u8` now distinct types (still coerce).
- Simplified dependency-loop rules.

---

## 5. Compiler / Toolchain Changes

- LLVM 21 (loop vectorization disabled as workaround).
- Native CI added: `aarch64-freebsd`, `aarch64-netbsd`, `x86_64-freebsd`, `x86_64-netbsd`, `x86_64-openbsd`, `powerpc64le-linux`, `s390x-linux`, `loongarch64-linux`.
- New target tiers for many BSD and RISC-V variants; Tier 4 (asm-only) for Alpha, PA-RISC, KVX, MicroBlaze, OpenRISC, SuperH.
- Removed: Oracle Solaris, IBM AIX, IBM z/OS. illumos remains.
- Big-endian: ARM emits BE8 (was BE32); various stdlib/compiler BE fixes.
- Stack tracing: nearly all major targets; Windows resolves inline callers from PDB.
- All stdlib Windows functionality uses NtDll. Remaining DLL calls: `kernel32!CreateProcessW`, `crypt32` (10 cert functions).
- New custom ELF linker.

---

## 6. Deprecations & Removals (Quick Reference)

| Item | Status | Replacement |
|---|---|---|
| `@cImport` | Deprecated | `addTranslateC` in build.zig |
| `@Type` | Removed | `@Int`, `@Struct`, etc. |
| `@intFromFloat` | Deprecated | `@trunc` / `@floor` / `@round` / `@ceil` |
| `std.meta.Int` | Deprecated | `@Int` |
| `std.meta.Tuple` | Deprecated | `@Tuple` |
| `std.Thread.Pool` | Removed | `std.Io.Group` / `std.Io.Batch` |
| `std.once` | Removed | manual logic |
| `std.time.Instant` | Renamed | `std.Io.Timestamp` |
| `std.meta.declList` | Removed | — |
| `SegmentedList` | Removed | — |
| `std.DynLib` (Windows) | Removed | `LoadLibraryExW` / `GetProcAddress` |
| `std.progress` max node len | 40 → 120 chars | — |

---

## 7. New Features (Migration-Relevant Replacements)

- **`std.Io` interface** — central `Io` parameter across fs, net, time, entropy, sync. Implementations: `Io.Threaded` (stable), `Io.Evented` (experimental), `Io.Uring` / `Io.Kqueue` (PoC). New types: `Io.Future(T)`, `Io.Group`, `Io.Batch`, `Io.Queue(T)`, `Io.Select`, `Io.Clock`, `Io.Duration`, `Io.Timestamp`, `Io.Timeout`.
- **`std.process.Init` ("Juicy Main")** — `pub fn main(init: std.process.Init) !void` exposes `gpa`, `arena`, `io`, `environ_map`.
- **Stack-trace API rework** — `captureCurrentStackTrace`, `writeCurrentStackTrace`, `dumpCurrentStackTrace`. Replaces `captureStackTrace`, `dumpStackTraceFromBase`, `walkStackWindows`, `writeStackTraceWindows`.
- **`std.compress.deflate`** — ~9.7% faster than zlib at default level.
- **Windows networking via AFD** — drops `ws2_32.dll`.
- **File mmap sync points** — explicit and better-defined.
- **ArenaAllocator** lock-free + thread-safe.
- **New targets**: `loongarch32-linux` (syscalls), `aarch64-maccatalyst`, `x86_64-maccatalyst`.

---

## Action-Class Legend (for migration-lens use)

- **REPLACE** — symbol renamed/relocated; mechanical substitution.
- **REWORK** — semantic change requires structural rewrite (e.g., packed-union padding).
- **SIGNATURE** — call site must add/remove parameters (e.g., `Io` argument).
- **ANNOTATE** — explicit annotation now mandatory (e.g., backing types in extern).
- **REMOVE** — dropped without replacement; capability either reimplemented or abandoned.
- **FIX** — newly compile-error condition; code that relied on prior leniency.
- **SIMPLIFY** — code that was previously verbose can drop casts/wrappers.
- **ARCHITECTURE** — touches global state model, module composition, or Init lifecycle.

This legend is the seed taxonomy for the skill's diff-classifier; expand as new corpora are added.

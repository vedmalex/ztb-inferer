# Provenance — Zig 0.16.0 → 0.17.0 Seed Catalog

| Artifact | Source URL | Fetched | License |
|---|---|---|---|
| `release-notes-0.17.0.md` | https://ziglang.org/download/0.17.0/release-notes.html | 2026-10-13 | upstream Zig project (CC-BY equivalent on docs; verify before redistribution) |
| `docs-0.16.0-index.md` | https://ziglang.org/documentation/0.16.0/ | 2026-10-13 | upstream Zig project |
| `docs-0.17.0-index.md` | https://ziglang.org/documentation/0.17.0/ | 2026-10-13 | upstream Zig project |
| stdlib autodoc 0.16.0 (linked, not snapshotted) | https://ziglang.org/documentation/0.16.0/std/ | n/a | upstream Zig project |
| stdlib autodoc 0.17.0 (linked, not snapshotted) | https://ziglang.org/documentation/0.17.0/std/ | n/a | upstream Zig project |

## Re-fetch policy

- Treat these artifacts as **seed-frozen**. Do not re-fetch on every skill invocation.
- Re-fetch & update only when:
  1. A new patch release of the *target* version (`0.17.x`) is published.
  2. A reported migration-lens defect traces back to outdated source content.
  3. A new "before/after" anchor lookup fails because upstream renamed it.

## Generic-skill note

For non-Zig languages the same provenance file pattern applies: one row per (artifact, source URL, fetch date, license). The skill's seed catalog uses this file as the index when extending to TypeScript / Rust / etc.

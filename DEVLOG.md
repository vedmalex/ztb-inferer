# DEVLOG — ztb-inferer

Журнал волн разработки, baseline-замеров, коммитов и вердиктов DA/LV (Rule 4).

## 2026-12-29 — Bootstrap & Workflow Init (Wave 0)

- **Branch:** `main`
- **Workflow:** `https://github.com/vedmalex/workflow` (`v1.2.1`) + дополнительные скиллы из `z-infer` (`inference-optimisation`, `training-optimisation`, `version-lens`)
- **Symlinks:** `.agents/skills`, `.claude/skills`, `.codex/skills` → `../skills` (проверены)
- **Toolchain:** `blood 0.0.26 (#26b18274, store vintage #33f2e756)` (`macos-arm64`)
- **Baseline (скелет `ztb_inferer`, 1 тест):**
  - `blood check`: cold **0.630s**, warm **0.067s** (`ok: check`)
  - `blood test`: cold **19.386s** (`passed=1 failed=0`), warm **0.036s** (`cached=1`)
  - `blood build`: cold **16.731s**, warm **0.069s** (`ok: built ztb_inferer.main -> ztb_inferer`)
- **DST (Rule 8):** План DST-харнесса на базе `needs`-эффектов + `blood test --seed/--fuzz/--replay` зафиксирован в `AGENTS.md` §4 и `RISK_REGISTER.md` (`R-003`).
- **Риски:** заведены `R-001` (pre-alpha toolchain), `R-002` (SIMD/mmap parity vs Zig), `R-003` (DST-харнесс под Blood).
- **Следующий шаг:** согласование матрицы моделей (`AGENTS.md` §3) и плана Wave 1 (`docs/WAVE1_PLAN.md`) — ядро (`f32`/`q8` matmul на `std.simd`, RMSNorm, Softmax) + сравнительные замеры с `z-infer`.

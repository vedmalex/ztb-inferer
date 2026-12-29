---
workflow_state:
  workflow: wave-coding
  wave: 2
  state: IN_PROGRESS
  plan_gate: APPROVED
  model_matrix: confirmed (repo AGENTS.md §3; DA/LV = Gemini Helium High)
---

# Wave 2 Plan — End-to-End EmbeddingGemma 300M (`embeddinggemma_300m_q8_0.gguf`)

- **Цель:** перенести первую полноценную end-to-end модель из `z-infer` в `ztb-inferer` на Blood `0.0.26` (`embeddinggemma_300m_q8_0.gguf`), заложив общий zero-copy фундамент (`gguf.blood`, `tokenizer.blood`) и подтвердив численный parity (`cos >= 0.9999`) и скорость инференса против `z-infer embed`.
- **Референс:** `z-infer/src/core/gguf.zig`, `z-infer/src/core/tokenizer.zig`, `z-infer/src/models/embeddinggemma.zig`.

## 1. Треки и файловые локи

| Трек | Файлы (lock) | Зона ответственности |
|---|---|---|
| **W2-A: GGUF Parser** | `gguf.blood` | Zero-copy GGUF v3 парсер поверх `std.ReadMap` (`mmap_ro_os`): заголовок, KV-метаданные (`gemma-embedding.*`, `tokenizer.ggml.*`), `general.alignment`, таблица тензоров (`f32` = 0, `q8_0` = 8), валидация границ. |
| **W2-B: SPM-BPE Tokenizer** | `tokenizer.blood` | SentencePiece BPE (`encode`): нормализация `' ' → '▁'`, UTF-8 символы, greedy max-score bigram merge, lookup `ttype == 1` + byte fallback `<0xXX>` (`ttype == 6`), `bos_id`/`eos_id`. Parity по token IDs с `z-infer`. |
| **W2-C: EmbeddingGemma Forward** | `embeddinggemma.blood`, `kernels.blood` | Полный 24-слойный Bidirectional Gemma-3 encoder: `dequant_row_q8_0 * sqrt(768)`, precomputed RoPE (`swa=10k`, `full=1M`), pre/post RMSNorm, Q/K per-head RMSNorm + NEOX RoPE, bidirectional GQA (3Q:1KV, SWA window=512 на `(l+1)%6 != 0`), GeGLU (`gelu_tanh`), final RMSNorm + mean pooling, `dense_2` (`768→3072`), `dense_3` (`3072→768`), L2 norm (`768d` + `256d`). |
| **W2-D: CLI, Parity & Speed vs z-infer** | `main.blood`, `DEVLOG.md` | CLI `ztb_inferer embed <gguf> <text>`, парный parity-тест (`cos >= 0.9999`) и замер скорости против `z-infer embed` на `/Users/vedmalex/work/z-infer/models/embeddinggemma_300m_q8_0.gguf`, `blood test --release`, `DA_VERIFY` (`Gemini Helium (High)`). |

## 2. Критерии приёмки (Quality Gates)
- `blood check`, `blood test`, `blood test --release`, `blood build --opt 3 --lto thin` — 0 ошибок.
- **Tokenization parity:** 100% совпадение `token_ids` с `z-infer` на тестовых фразах (ASCII + UTF-8/кириллица/санскрит).
- **Embedding parity:** `cos(blood_vec768, zig_vec768) >= 0.9999` и `cos(blood_vec256, zig_vec256) >= 0.9999` на реальном `embeddinggemma_300m_q8_0.gguf`.
- **Speed:** замер cold load + embed latency (single-thread и при наличии multi-thread) vs `z-infer embed`.

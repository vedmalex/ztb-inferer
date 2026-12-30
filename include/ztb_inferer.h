#ifndef ZTB_INFERER_H
#define ZTB_INFERER_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define ZTB_INFERER_ABI_VERSION 1

/* Returns ZTB_INFERER_ABI_VERSION (1). */
uint32_t ztb_abi_version(void);

/*
 * Opens a TinyASR (.tzf) STT model via zero-copy mmap + Apple Metal GPU (with CPU fallback).
 * Returns an opaque non-zero handle on success, or 0 on failure.
 */
uint64_t ztb_stt_open(const uint8_t* model_path, size_t model_path_len, uint32_t n_threads);

/*
 * Thread-safely transcribes 16 kHz mono float32 PCM samples.
 * lang: UTF-8 slice ("ru", "en", or "uk").
 * Writes UTF-8 transcript bytes (not NUL-terminated) into out_buf[0..out_cap].
 * Returns number of bytes written (>= 0) on success, or < 0 on error.
 */
int32_t ztb_stt_transcribe_f32(
    uint64_t handle,
    const float* pcm_16k,
    size_t n_samples,
    const uint8_t* lang,
    size_t lang_len,
    uint8_t* out_buf,
    size_t out_cap
);

/* Closes the handle, unbinds/destroys Metal GPU resources, and unmaps the model. */
void ztb_stt_close(uint64_t handle);

#ifdef __cplusplus
}
#endif

#endif /* ZTB_INFERER_H */

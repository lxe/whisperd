# whisperd

A tiny, zero-Python, OpenAI-compatible HTTP transcription daemon over [`whisper.cpp`](https://github.com/ggml-org/whisper.cpp), with prebuilt binaries for **CUDA**, **Vulkan**, **Metal**, and **CPU**.

Designed to be embedded by desktop apps (like [Superharness](https://github.com/lxe/superharness)) or run standalone without Python, virtualenvs, OpenVINO, or a local CUDA toolkit.

## Why

- **Single native executable**: static `libwhisper` + `libggml` + single-header `cpp-httplib` with zero OpenSSL/Zlib/Brotli/Zstd bloat.
- **Universal GPU support**:
  - **macOS Apple Silicon**: Metal shaders embedded directly in the binary (~3 MB).
  - **Linux & Windows (Intel Arc/Iris Xe, AMD, NVIDIA)**: Vulkan (~12 MB compressed) — works on any Vulkan GPU with no SDK required.
  - **Linux & Windows (NVIDIA)**: Prebuilt multi-arch CUDA fatbin (`sm_75`–`sm_120` + PTX) with minimal CUDA runtime libs bundled.
  - **CPU fallback**: Portable x64 / arm64 (~1.5 MB compressed).
- **Fast & production-ready**:
  - Fast zero-dep 16 kHz mono WAV decode + automatic `ffmpeg` pipe fallback for `.m4a`, `.webm`, `.ogg`, and `.mp3`.
  - Trailing silence padding so Whisper doesn't clip the final word.
  - Warm-up pass on startup + single-line JSON lifecycle events on stdout (`status`, `ready`, `error`).
  - Loopback-only by default, optional constant-time Bearer token auth (`WHISPERD_TOKEN`), and Linux `PR_SET_PDEATHSIG` so it never leaks orphan GPU processes.

## Benchmarks (`ggml-large-v3-turbo-q8_0.bin`, RTX 5090, 5 s audio)

| Backend | Cold boot + warm-up | 5 s WAV | 5 s M4A (via ffmpeg) |
|---|---|---|---|
| **CUDA** | ~425 ms | **62 ms** | 134 ms |
| **Vulkan** | ~6.9 s (shader cache) | **55 ms** | 137 ms |

## Quick Start

```bash
# Download a GGML model from Hugging Face
curl -L -o ggml-large-v3-turbo-q8_0.bin \
  https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-large-v3-turbo-q8_0.bin

# Run whisperd
WHISPERD_TOKEN=secret ./whisperd \
  --model-path ./ggml-large-v3-turbo-q8_0.bin \
  --model-name large-v3-turbo-q8_0 \
  --port 8122

# Transcribe audio (OpenAI-compatible)
curl http://127.0.0.1:8122/v1/audio/transcriptions \
  -H "Authorization: Bearer secret" \
  -F file=@speech.wav
```

## API

- `GET /health` — returns `{"status":"ok","model":"...","engine":"whisperd","version":"...","backend":"...","device":"..."}`
- `GET /v1/models` — OpenAI model list (Bearer auth if `WHISPERD_TOKEN` is set)
- `POST /v1/audio/transcriptions` — multipart `file` (+ optional `language`, `prompt`, `response_format=json|text`)

## Building from Source

```bash
# CPU
node scripts/package.mjs --backend cpu

# Vulkan (Intel / AMD / NVIDIA)
node scripts/package.mjs --backend vulkan

# CUDA (NVIDIA)
node scripts/package.mjs --backend cuda

# Apple Silicon Metal
node scripts/package.mjs --backend metal
```

Pass `--portable` to disable `-march=native` and compile multi-arch CUDA fatbins (`75;80;86;89;90;120-real;120-virtual`).

## License

MIT

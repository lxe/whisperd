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

## Benchmarks (RTX 5090, Whisper Large v3 Turbo, real JFK speech)

Median of 5 requests after 1 warm-up call, all returning identical transcripts (`"And so, my fellow Americans, ask not what your country can do for you, ask what you can do for your country."`):

| Server | Stack | Runtime Size | Cold Boot | VRAM | 5s WAV (16k) | 5s M4A (16k) | 11s WAV (16k) | 11s M4A (16k) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`whisperd` v0.1.4 (CUDA, FP16, `beam=1`)** | Native C++17 (`whisper.cpp` + `minimp4`/`fdk-aac`) | 450 MB | 509 ms | 2,464 MiB | **36 ms** | **38 ms** | **50 ms** | **54 ms** |
| **`whisperd` v0.1.4 (CUDA, FP16, `beam=5` default)** | Native C++17 (`whisper.cpp` + `minimp4`/`fdk-aac`) | 450 MB | **509 ms** | 2,524 MiB | **49 ms** | **50 ms** | **78 ms** | **81 ms** |
| **`whisperd` v0.1.4 (Vulkan, FP16, `beam=1`)** | Native C++17 (`whisper.cpp` + `minimp4`/`fdk-aac`) | **15 MB** | 1.4 s* | **1,911 MiB** | **41 ms** | **41 ms** | **62 ms** | **65 ms** |
| **`whisperd` v0.1.4 (Vulkan, FP16, `beam=5`)** | Native C++17 (`whisper.cpp` + `minimp4`/`fdk-aac`) | **15 MB** | 1.4 s* | **1,911 MiB** | **53 ms** | **55 ms** | **87 ms** | **92 ms** |
| `whisper.cpp` `whisper-server` (CUDA, Q8_0, greedy) | Official C++ (`v1.9.6`, `--convert`) | Source build | 355 ms† | 1,748 MiB | 70 ms | 70 ms | 85 ms | 84 ms |
| `faster-whisper` + FastAPI (CUDA, `int8`, `beam=1`) | Python 3.13 + CTranslate2 4.9.1 | 387 MB venv | 1,880 ms | 1,622 MiB | 118 ms | 102 ms | 126 ms | 120 ms |
| `Speaches` (`latest-cuda` Docker, `int8`) | Python 3.12 + FastAPI + `faster-whisper` | 5.59 GB image | 4,943 ms | 1,630 MiB | 199 ms | 202 ms | 240 ms | 253 ms |

<sub>*Vulkan first-ever cold boot compiles shaders (~7 s once); subsequent boots are ~456 ms.<br>
†Stock `whisper-server` skips warm-up at startup (first inference pays kernel init).</sub>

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

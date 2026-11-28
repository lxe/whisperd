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
  - **In-process WAV & M4A/AAC decoding**: zero subprocesses for 16 kHz/multi-rate WAV and MP4/M4A (`minimp4` + static `fdk-aac` + 256-phase Hann-windowed sinc resampler; ~1.8 ms for 5s / ~3.9 ms for 11s M4A), with a CUDA-safe `posix_spawn` `ffmpeg` fallback for `.webm`, `.ogg`, and `.mp3`.
  - **No redundant double-encode**: patches upstream `whisper.cpp` so `language="auto"` reuses the `seek = 0` encoder output instead of running the 32-layer encoder twice (-20 ms on CUDA / -25–30 ms on Vulkan, bit-for-bit identical output).
  - **Accuracy & anti-hallucination defaults**: 5-beam search (`--beam-size 5`, configurable), Flash Attention enabled, `< -80 dBFS` pre-Whisper silence gate (~1 ms short-circuit), `suppress_nst`, per-segment `no_speech_prob` filtering, and 0.5 s trailing silence padding.
  - Warm-up pass on startup + single-line JSON lifecycle events on stdout (`status`, `ready`, `error`).
  - Loopback-only by default, optional constant-time Bearer token auth (`WHISPERD_TOKEN`), and Linux `PR_SET_PDEATHSIG` so it never leaks orphan GPU processes.

## Benchmarks

Measured on an **NVIDIA RTX 5090** with **Whisper Large v3 Turbo** (`language="auto"`), median of 5 requests after 1 warm-up call on real JFK English speech (`5s`, `11s`, and `22s` clips). All servers returned identical transcripts (*"And so, my fellow Americans, ask not what your country can do for you, ask what you can do for your country."*).

### End-to-End Transcription Latency (lower is better)

| Server | Precision / Search | 5s WAV (16k) | 5s M4A (16k) | 11s WAV (16k) | 11s M4A (16k) | 22s M4A (16k) |
|---|---|---:|---:|---:|---:|---:|
| **`whisperd` v0.1.4 (CUDA)** | FP16, `beam=1` | **36 ms** | **38 ms** | **50 ms** | **54 ms** | **84 ms** |
| **`whisperd` v0.1.4 (CUDA)** | FP16, `beam=5` (default) | **49 ms** | **50 ms** | **78 ms** | **81 ms** | **139 ms** |
| **`whisperd` v0.1.4 (Vulkan)** | FP16, `beam=1` | **41 ms** | **41 ms** | **62 ms** | **65 ms** | **105 ms** |
| **`whisperd` v0.1.4 (Vulkan)** | FP16, `beam=5` (default) | **53 ms** | **55 ms** | **87 ms** | **92 ms** | 159 ms |
| `whisper.cpp` `whisper-server` (CUDA) | Q8_0, greedy (`--convert`) | 70 ms | 70 ms | 85 ms | 84 ms | — |
| `faster-whisper` 1.2.1 + FastAPI (CUDA) | CTranslate2 `int8`, `beam=1` | 118 ms | 102 ms | 126 ms | 120 ms | — |
| `Speaches` (`latest-cuda` Docker) | `faster-whisper` `int8` | 199 ms | 202 ms | 240 ms | 253 ms | — |

With full unquantized **FP16 + 5-beam search + 99-language auto-detect**, `whisperd v0.1.4` (CUDA) is **4.0× faster than `Speaches`**, **2.0× faster than greedy `faster-whisper`**, and **29% faster than stock `whisper-server` (Q8 greedy)** — and in `beam=1` mode reaches **5.3× faster than `Speaches`** and **2.7× faster than `faster-whisper`**.

### Footprint, Cold Boot & VRAM

| Server | Stack | Runtime Size | Cold Boot | VRAM |
|---|---|---:|---:|---:|
| **`whisperd` v0.1.4 (CUDA, FP16)** | Native C++17 (`whisper.cpp` + `minimp4`/`fdk-aac`) | 450 MB | **509 ms** | 2,464–2,524 MiB |
| **`whisperd` v0.1.4 (Vulkan, FP16)** | Native C++17 (`whisper.cpp` + `minimp4`/`fdk-aac`) | **15 MB** | 1.4 s* | **1,911 MiB** |
| **`whisperd` v0.1.1 (CUDA, Q8_0)** | Native C++17 (`whisper.cpp` + `minimp4`/`fdk-aac`) | 450 MB | 433 ms | 1,748 MiB |
| **`whisperd` v0.1.1 (Vulkan, Q8_0)** | Native C++17 (`whisper.cpp` + `minimp4`/`fdk-aac`) | **15 MB** | 456 ms* | **1,133 MiB** |
| `whisper.cpp` `whisper-server` (CUDA, Q8_0) | Official C++ (`v1.9.6`, `--convert`) | Source build | 355 ms† | 1,748 MiB |
| `faster-whisper` + FastAPI (CUDA, `int8`) | Python 3.13 + CTranslate2 4.9.1 | 387 MB venv | 1,880 ms | 1,622 MiB |
| `Speaches` (`latest-cuda` Docker, `int8`) | Python 3.12 + FastAPI + `faster-whisper` | 5.59 GB image | 4,943 ms | 1,630 MiB |

<sub>*Vulkan compiles SPIR-V shaders once on first-ever launch (~7 s); subsequent boots use the driver pipeline cache.<br>
†Stock `whisper-server` skips warm-up at startup, so the first transcription pays kernel initialization.</sub>

### Profiling & Optimization Breakdown (RTX 5090, FP16)

| Optimization | Measured Impact | Notes |
|---|---|---|
| **Eliminate `language="auto"` double-encode** (`v0.1.3 → v0.1.4`) | **-20 ms CUDA** (`70 → 50 ms` 5s M4A, `101 → 81 ms` 11s M4A)<br>**-25–30 ms Vulkan** | Reuses `seek = 0` encoder tensors computed during language detection; bit-for-bit identical output |
| **In-process M4A/AAC decode** (`minimp4` + `fdk-aac`) | **1.8 ms** (5s) / **3.9 ms** (11s) / **7.7 ms** (22s) | Replaces ~35–50 ms `ffmpeg` subprocess; `1.000000` waveform correlation vs `ffmpeg` |
| **Flash Attention** (`flash_attn = true`) | **-29 ms** encoder (`19 ms` vs `48 ms`) | Enabled by default |
| **FP16 vs Q8_0** (RTX 5090 Tensor Cores) | **0–2 ms** delta (`beam=1`) | Unquantized FP16 runs at full Tensor Core speed with higher transcription fidelity |
| **Pre-Whisper silence gate** (`< -80 dBFS`) | **~1 ms** short-circuit | Returns `""` immediately; eliminates silence hallucinations |
| **`GGML_CUDA_GRAPHS`** | **0 ms** delta (left off) | Whisper's growing KV-cache invalidates graph capture each token |

## Quick Start

```bash
# Download a GGML model from Hugging Face (FP16 recommended for GPUs with >= 6 GB VRAM, or q8_0 for lower VRAM)
curl -L -o ggml-large-v3-turbo.bin \
  https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-large-v3-turbo.bin

# Run whisperd (defaults to --beam-size 5; pass --beam-size 1 for greedy decoding)
WHISPERD_TOKEN=secret ./whisperd \
  --model-path ./ggml-large-v3-turbo.bin \
  --model-name large-v3-turbo \
  --port 8122

# Transcribe audio (OpenAI-compatible)
curl http://127.0.0.1:8122/v1/audio/transcriptions \
  -H "Authorization: Bearer secret" \
  -F file=@speech.m4a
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

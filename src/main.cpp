// whisperd — tiny, zero-Python OpenAI-compatible Whisper transcription daemon over whisper.cpp.
//
// In-process zero-subprocess decoding for WAV (16-bit PCM, any rate/channels) and M4A/MP4 (AAC via minimp4 + fdk-aac),
// with a CUDA-safe posix_spawn() ffmpeg fallback for exotic formats (webm/ogg/mp3/flac).
//
// Endpoints (loopback by default, optional Bearer auth via WHISPERD_TOKEN):
//   GET  /health
//   GET  /v1/models
//   POST /v1/audio/transcriptions

#if defined(_WIN32)
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#endif

// Include httplib before windows.h so winsock2.h precedes winsock.h on MSVC.
#include <httplib.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#if defined(__linux__)
#include <spawn.h>
#include <sys/prctl.h>
#include <sys/wait.h>
#include <unistd.h>
extern char **environ;
#elif defined(__APPLE__)
#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>
extern char **environ;
#elif defined(_WIN32)
#include <windows.h>
#endif

#include <aacdecoder_lib.h>
#include <whisper.h>

#define MINIMP4_IMPLEMENTATION
#define MP4D_INFO_SUPPORTED 1
#include <minimp4.h>

#ifndef WHISPERD_VERSION
#define WHISPERD_VERSION "0.1.1"
#endif

#ifndef WHISPERD_BACKEND
#define WHISPERD_BACKEND "cpu"
#endif

#ifndef WHISPERD_WHISPER_VERSION
#define WHISPERD_WHISPER_VERSION "unknown"
#endif

namespace {

constexpr int kSampleRate = 16000;
constexpr double kPi = 3.14159265358979323846;

std::mutex g_stdout_mu;
std::atomic<httplib::Server *> g_active_server{nullptr};

std::string json_escape(const std::string &s) {
  std::string out;
  out.reserve(s.size() + 8);
  for (unsigned char c : s) {
    switch (c) {
      case '"':  out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\b': out += "\\b"; break;
      case '\f': out += "\\f"; break;
      case '\n': out += "\\n"; break;
      case '\r': out += "\\r"; break;
      case '\t': out += "\\t"; break;
      default:
        if (c < 0x20) {
          char buf[8];
          std::snprintf(buf, sizeof(buf), "\\u%04x", c);
          out += buf;
        } else {
          out.push_back(static_cast<char>(c));
        }
    }
  }
  return out;
}

void emit_json_line(const std::string &json) {
  std::lock_guard<std::mutex> lock(g_stdout_mu);
  std::cout << json << "\n" << std::flush;
}

void emit_status(const std::string &msg) {
  emit_json_line("{\"event\":\"status\",\"message\":\"" + json_escape(msg) + "\"}");
}

void emit_error(const std::string &msg) {
  emit_json_line("{\"event\":\"error\",\"message\":\"" + json_escape(msg) + "\"}");
}

void emit_ready(const std::string &host, int port, const std::string &model,
                const std::string &backend, const std::string &device) {
  emit_json_line(
      "{\"event\":\"ready\",\"host\":\"" + json_escape(host) +
      "\",\"port\":" + std::to_string(port) +
      ",\"model\":\"" + json_escape(model) +
      "\",\"engine\":\"whisperd\",\"backend\":\"" + json_escape(backend) +
      "\",\"device\":\"" + json_escape(device) + "\"}");
}

bool constant_time_equals(const std::string &a, const std::string &b) {
  if (a.size() != b.size()) return false;
  unsigned char diff = 0;
  for (size_t i = 0; i < a.size(); ++i) {
    diff |= static_cast<unsigned char>(a[i]) ^ static_cast<unsigned char>(b[i]);
  }
  return diff == 0;
}

std::string trim(const std::string &s) {
  size_t start = 0;
  while (start < s.size() && std::isspace(static_cast<unsigned char>(s[start]))) ++start;
  size_t end = s.size();
  while (end > start && std::isspace(static_cast<unsigned char>(s[end - 1]))) --end;
  return s.substr(start, end - start);
}

// Fast anti-aliased Hann-windowed sinc resampler to 16 kHz mono float32 (< 2 ms for 11s 44.1k audio).
void resample_to_16k(const std::vector<float> &in, int src_rate, std::vector<float> &out) {
  if (in.empty() || src_rate <= 0) {
    out.clear();
    return;
  }
  if (src_rate == kSampleRate) {
    out = in;
    return;
  }

  const double ratio = static_cast<double>(kSampleRate) / static_cast<double>(src_rate);
  const size_t out_len = static_cast<size_t>(std::llround(static_cast<double>(in.size()) * ratio));
  out.resize(out_len);

  const double cutoff = std::min(1.0, ratio);
  constexpr int kHalfTaps = 8;
  constexpr int kTaps = 2 * kHalfTaps;
  constexpr int kPhases = 256;

  // Precompute normalized filter bank (256 fractional phases x 16 taps = 16 KB, L1-resident).
  float table[kPhases][kTaps];
  for (int p = 0; p < kPhases; ++p) {
    const double frac = static_cast<double>(p) / static_cast<double>(kPhases);
    double wsum = 0.0;
    double tmp[kTaps];
    for (int t = 0; t < kTaps; ++t) {
      const int k = t - kHalfTaps + 1;
      const double x = frac - static_cast<double>(k);
      const double ax = std::abs(x);
      if (ax >= static_cast<double>(kHalfTaps)) {
        tmp[t] = 0.0;
        continue;
      }
      const double sinc = (ax < 1e-9) ? 1.0 : std::sin(kPi * cutoff * x) / (kPi * cutoff * x);
      const double win = 0.5 * (1.0 + std::cos(kPi * x / static_cast<double>(kHalfTaps)));
      tmp[t] = sinc * win;
      wsum += tmp[t];
    }
    const double inv_sum = (wsum > 1e-9) ? (1.0 / wsum) : 0.0;
    for (int t = 0; t < kTaps; ++t) {
      table[p][t] = static_cast<float>(tmp[t] * inv_sum);
    }
  }

  const int64_t in_len = static_cast<int64_t>(in.size());
  const float *src = in.data();
  const double inv_ratio = 1.0 / ratio;

  for (size_t i = 0; i < out_len; ++i) {
    const double src_pos = static_cast<double>(i) * inv_ratio;
    const int64_t center = static_cast<int64_t>(src_pos);
    const int phase = std::min(kPhases - 1, static_cast<int>((src_pos - static_cast<double>(center)) * kPhases));
    const float *w = table[phase];
    const int64_t base = center - kHalfTaps + 1;

    float sum = 0.0f;
    if (base >= 0 && base + kTaps <= in_len) {
      for (int t = 0; t < kTaps; ++t) {
        sum += src[base + t] * w[t];
      }
    } else {
      for (int t = 0; t < kTaps; ++t) {
        const int64_t idx = base + t;
        if (idx >= 0 && idx < in_len) sum += src[idx] * w[t];
      }
    }
    out[i] = sum;
  }
}

// Fast in-process WAV parser (16-bit PCM, mono or multi-channel, any sample rate).
bool try_decode_wav(const std::string &data, std::vector<float> &out) {
  if (data.size() < 44) return false;
  if (std::memcmp(data.data(), "RIFF", 4) != 0) return false;
  if (std::memcmp(data.data() + 8, "WAVE", 4) != 0) return false;

  auto read_u16 = [&](size_t off) -> uint16_t {
    return static_cast<uint16_t>(static_cast<unsigned char>(data[off])) |
           (static_cast<uint16_t>(static_cast<unsigned char>(data[off + 1])) << 8);
  };
  auto read_u32 = [&](size_t off) -> uint32_t {
    return static_cast<uint32_t>(static_cast<unsigned char>(data[off])) |
           (static_cast<uint32_t>(static_cast<unsigned char>(data[off + 1])) << 8) |
           (static_cast<uint32_t>(static_cast<unsigned char>(data[off + 2])) << 16) |
           (static_cast<uint32_t>(static_cast<unsigned char>(data[off + 3])) << 24);
  };

  bool got_fmt = false;
  uint16_t audio_format = 0;
  uint16_t channels = 0;
  uint32_t sample_rate = 0;
  uint16_t bits_per_sample = 0;

  size_t pos = 12;
  while (pos + 8 <= data.size()) {
    const char *chunk_id = data.data() + pos;
    uint32_t chunk_size = read_u32(pos + 4);
    pos += 8;
    if (pos + chunk_size > data.size()) {
      if (std::memcmp(chunk_id, "data", 4) == 0) {
        chunk_size = static_cast<uint32_t>(data.size() - pos);
      } else {
        return false;
      }
    }

    if (std::memcmp(chunk_id, "fmt ", 4) == 0 && chunk_size >= 16) {
      audio_format = read_u16(pos);
      channels = read_u16(pos + 2);
      sample_rate = read_u32(pos + 4);
      bits_per_sample = read_u16(pos + 14);
      got_fmt = true;
    } else if (std::memcmp(chunk_id, "data", 4) == 0) {
      if (!got_fmt || audio_format != 1 || channels == 0 || channels > 8 ||
          sample_rate == 0 || bits_per_sample != 16) {
        return false;
      }
      const size_t bytes_per_frame = static_cast<size_t>(channels) * 2;
      const size_t n_frames = chunk_size / bytes_per_frame;
      std::vector<float> mono(n_frames);
      const uint8_t *pcm = reinterpret_cast<const uint8_t *>(data.data() + pos);
      const float inv_ch = 1.0f / (32768.0f * static_cast<float>(channels));
      for (size_t i = 0; i < n_frames; ++i) {
        float acc = 0.0f;
        for (uint16_t c = 0; c < channels; ++c) {
          const size_t off = (i * channels + c) * 2;
          int16_t s = static_cast<int16_t>(
              static_cast<uint16_t>(pcm[off]) |
              (static_cast<uint16_t>(pcm[off + 1]) << 8));
          acc += static_cast<float>(s);
        }
        mono[i] = acc * inv_ch;
      }
      resample_to_16k(mono, static_cast<int>(sample_rate), out);
      return true;
    }

    pos += chunk_size + (chunk_size & 1u);
  }
  return false;
}

struct Mp4MemReader {
  const uint8_t *data;
  size_t size;
};

int mp4_mem_read_cb(int64_t offset, void *buffer, size_t size, void *token) {
  auto *r = static_cast<Mp4MemReader *>(token);
  if (offset < 0 || static_cast<size_t>(offset) + size > r->size) {
    return 1;
  }
  std::memcpy(buffer, r->data + offset, size);
  return 0;
}

// Fast in-process M4A/MP4 AAC decoder via minimp4 + fdk-aac (~1–2 ms for 5s iPhone audio).
bool try_decode_m4a_aac(const std::string &data, std::vector<float> &out) {
  if (data.size() < 16) return false;
  // Quick box signature check (MP4/M4A files start with a box like 'ftyp', 'moov', 'mdat', 'free', 'wide').
  const char *box = data.data() + 4;
  const bool looks_mp4 =
      std::memcmp(box, "ftyp", 4) == 0 || std::memcmp(box, "moov", 4) == 0 ||
      std::memcmp(box, "mdat", 4) == 0 || std::memcmp(box, "free", 4) == 0 ||
      std::memcmp(box, "wide", 4) == 0;
  if (!looks_mp4) return false;

  Mp4MemReader reader{reinterpret_cast<const uint8_t *>(data.data()), data.size()};
  MP4D_demux_t mp4{};
  if (!MP4D_open(&mp4, mp4_mem_read_cb, &reader, static_cast<int64_t>(data.size()))) {
    return false;
  }

  int audio_track = -1;
  for (unsigned t = 0; t < mp4.track_count; ++t) {
    const MP4D_track_t &tr = mp4.track[t];
    if (tr.handler_type == MP4D_HANDLER_TYPE_SOUN && tr.sample_count > 0 &&
        tr.dsi != nullptr && tr.dsi_bytes > 0) {
      // 0x40 = MPEG-4 Audio (AAC-LC / HE-AAC), 0x66-0x68 = MPEG-2 AAC
      if (tr.object_type_indication == 0x40 || tr.object_type_indication == 0x66 ||
          tr.object_type_indication == 0x67 || tr.object_type_indication == 0x68) {
        audio_track = static_cast<int>(t);
        break;
      }
    }
  }

  if (audio_track < 0) {
    MP4D_close(&mp4);
    return false;
  }

  const MP4D_track_t &tr = mp4.track[audio_track];
  HANDLE_AACDECODER dec = aacDecoder_Open(TT_MP4_RAW, 1);
  if (!dec) {
    MP4D_close(&mp4);
    return false;
  }

  UCHAR *conf_arr[1] = {tr.dsi};
  UINT conf_len[1] = {tr.dsi_bytes};
  if (aacDecoder_ConfigRaw(dec, conf_arr, conf_len) != AAC_DEC_OK) {
    aacDecoder_Close(dec);
    MP4D_close(&mp4);
    return false;
  }

  // Up to 8 channels * 2048 samples per SBR/HE-AAC frame.
  std::vector<INT_PCM> pcm_buf(8 * 2048);
  std::vector<float> mono;
  mono.reserve(static_cast<size_t>(tr.sample_count) * 1024);
  int decoded_rate = 0;

  for (unsigned i = 0; i < tr.sample_count; ++i) {
    unsigned frame_bytes = 0;
    unsigned dts = 0;
    unsigned pts = 0;
    unsigned duration = 0;
    int is_sync = 0;
    MP4D_file_offset_t off = MP4D_frame_offset(
        &mp4, static_cast<unsigned>(audio_track), i, &frame_bytes, &dts, &pts, &duration, &is_sync);
    if (frame_bytes == 0 || static_cast<size_t>(off) + frame_bytes > data.size()) {
      continue;
    }

    UCHAR *in_ptr = const_cast<UCHAR *>(reinterpret_cast<const UCHAR *>(data.data() + off));
    UINT in_size = frame_bytes;
    UINT valid = frame_bytes;
    if (aacDecoder_Fill(dec, &in_ptr, &in_size, &valid) != AAC_DEC_OK) {
      continue;
    }

    AAC_DECODER_ERROR err = aacDecoder_DecodeFrame(
        dec, pcm_buf.data(), static_cast<INT>(pcm_buf.size()), 0);
    if (err != AAC_DEC_OK) {
      continue;
    }

    CStreamInfo *info = aacDecoder_GetStreamInfo(dec);
    if (!info || info->sampleRate <= 0 || info->numChannels <= 0 || info->frameSize <= 0) {
      continue;
    }
    decoded_rate = info->sampleRate;
    const int ch = info->numChannels;
    const int n_frames = info->frameSize;
    const float inv_ch = 1.0f / (32768.0f * static_cast<float>(ch));

    for (int f = 0; f < n_frames; ++f) {
      float acc = 0.0f;
      for (int c = 0; c < ch; ++c) {
        acc += static_cast<float>(pcm_buf[static_cast<size_t>(f * ch + c)]);
      }
      mono.push_back(acc * inv_ch);
    }
  }

  aacDecoder_Close(dec);
  MP4D_close(&mp4);

  if (mono.empty() || decoded_rate <= 0) {
    return false;
  }

  resample_to_16k(mono, decoded_rate, out);
  return true;
}

#if !defined(_WIN32)
// CUDA-safe ffmpeg fallback via posix_spawn (avoids fork() page-table duplication across GPU mappings).
bool decode_via_ffmpeg(const std::string &data, std::vector<float> &out, std::string &err) {
  int in_pipe[2] = {-1, -1};
  int out_pipe[2] = {-1, -1};
  if (pipe(in_pipe) != 0) {
    err = "pipe() failed";
    return false;
  }
  if (pipe(out_pipe) != 0) {
    close(in_pipe[0]);
    close(in_pipe[1]);
    err = "pipe() failed";
    return false;
  }

  posix_spawn_file_actions_t actions;
  posix_spawn_file_actions_init(&actions);
  posix_spawn_file_actions_adddup2(&actions, in_pipe[0], STDIN_FILENO);
  posix_spawn_file_actions_adddup2(&actions, out_pipe[1], STDOUT_FILENO);
  posix_spawn_file_actions_addclose(&actions, in_pipe[0]);
  posix_spawn_file_actions_addclose(&actions, in_pipe[1]);
  posix_spawn_file_actions_addclose(&actions, out_pipe[0]);
  posix_spawn_file_actions_addclose(&actions, out_pipe[1]);

  const char *argv[] = {
      "ffmpeg", "-nostdin", "-loglevel", "error",
      "-i", "pipe:0",
      "-f", "f32le", "-ac", "1", "-ar", "16000",
      "pipe:1",
      nullptr,
  };

  pid_t pid = -1;
  int rc = posix_spawnp(&pid, "ffmpeg", &actions, nullptr, const_cast<char *const *>(argv), environ);
  posix_spawn_file_actions_destroy(&actions);

  close(in_pipe[0]);
  close(out_pipe[1]);

  if (rc != 0) {
    close(in_pipe[1]);
    close(out_pipe[0]);
    err = "Send WAV or M4A, or install ffmpeg for webm/ogg/mp3 decoding";
    return false;
  }

  std::thread writer([&]() {
    size_t written = 0;
    while (written < data.size()) {
      ssize_t n = write(in_pipe[1], data.data() + written, data.size() - written);
      if (n <= 0) break;
      written += static_cast<size_t>(n);
    }
    close(in_pipe[1]);
  });

  std::vector<uint8_t> raw;
  raw.reserve(1024 * 128);
  uint8_t buf[16384];
  while (true) {
    ssize_t n = read(out_pipe[0], buf, sizeof(buf));
    if (n <= 0) break;
    raw.insert(raw.end(), buf, buf + n);
  }
  close(out_pipe[0]);
  writer.join();

  int status = 0;
  waitpid(pid, &status, 0);
  if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) {
    err = "Could not decode audio payload";
    return false;
  }

  size_t n_floats = raw.size() / sizeof(float);
  out.resize(n_floats);
  if (n_floats > 0) {
    std::memcpy(out.data(), raw.data(), n_floats * sizeof(float));
  }
  return true;
}
#else
bool decode_via_ffmpeg(const std::string &data, std::vector<float> &out, std::string &err) {
  SECURITY_ATTRIBUTES sa{};
  sa.nLength = sizeof(sa);
  sa.bInheritHandle = TRUE;

  HANDLE in_r = nullptr, in_w = nullptr;
  HANDLE out_r = nullptr, out_w = nullptr;
  if (!CreatePipe(&in_r, &in_w, &sa, 0) || !CreatePipe(&out_r, &out_w, &sa, 0)) {
    err = "CreatePipe failed";
    return false;
  }
  SetHandleInformation(in_w, HANDLE_FLAG_INHERIT, 0);
  SetHandleInformation(out_r, HANDLE_FLAG_INHERIT, 0);

  STARTUPINFOA si{};
  si.cb = sizeof(si);
  si.dwFlags = STARTF_USESTDHANDLES;
  si.hStdInput = in_r;
  si.hStdOutput = out_w;
  si.hStdError = GetStdHandle(STD_ERROR_HANDLE);

  PROCESS_INFORMATION pi{};
  std::string cmd = "ffmpeg -nostdin -loglevel error -i pipe:0 -f f32le -ac 1 -ar 16000 pipe:1";
  BOOL ok = CreateProcessA(nullptr, cmd.data(), nullptr, nullptr, TRUE, CREATE_NO_WINDOW,
                           nullptr, nullptr, &si, &pi);
  CloseHandle(in_r);
  CloseHandle(out_w);
  if (!ok) {
    CloseHandle(in_w);
    CloseHandle(out_r);
    err = "Send WAV or M4A, or install ffmpeg for webm/ogg/mp3 decoding";
    return false;
  }

  std::thread writer([&]() {
    size_t written = 0;
    while (written < data.size()) {
      DWORD chunk = static_cast<DWORD>(std::min<size_t>(data.size() - written, 65536));
      DWORD did = 0;
      if (!WriteFile(in_w, data.data() + written, chunk, &did, nullptr) || did == 0) break;
      written += did;
    }
    CloseHandle(in_w);
  });

  std::vector<uint8_t> raw;
  raw.reserve(1024 * 128);
  uint8_t buf[16384];
  DWORD n = 0;
  while (ReadFile(out_r, buf, sizeof(buf), &n, nullptr) && n > 0) {
    raw.insert(raw.end(), buf, buf + n);
  }
  CloseHandle(out_r);
  writer.join();

  WaitForSingleObject(pi.hProcess, 120000);
  DWORD code = 1;
  GetExitCodeProcess(pi.hProcess, &code);
  CloseHandle(pi.hProcess);
  CloseHandle(pi.hThread);

  if (code != 0) {
    err = "Could not decode audio payload";
    return false;
  }

  size_t n_floats = raw.size() / sizeof(float);
  out.resize(n_floats);
  if (n_floats > 0) {
    std::memcpy(out.data(), raw.data(), n_floats * sizeof(float));
  }
  return true;
}
#endif

// Append a short trailing silence so Whisper does not clip the final syllable,
// without creating a multi-second silent tail that triggers "Thank you." hallucinations.
double trailing_pad_seconds(double duration, double pad = 0.5, double window = 30.0) {
  double position = std::fmod(duration, window);
  if (duration > 0.0 && position + pad > window) {
    return window - position;
  }
  return pad;
}

bool has_speech_char(const std::string &s) {
  for (unsigned char c : s) {
    if (c >= 0x80 || std::isalnum(c)) return true;
  }
  return false;
}

bool is_silent_audio(const std::vector<float> &audio) {
  if (audio.empty()) return true;
  float peak = 0.0f;
  for (float s : audio) {
    float a = std::abs(s);
    if (a > peak) peak = a;
  }
  return peak < 1e-4f;  // < -80 dBFS pure digital silence
}

void append_trailing_silence(std::vector<float> &audio) {
  const double duration = static_cast<double>(audio.size()) / static_cast<double>(kSampleRate);
  const double pad = trailing_pad_seconds(duration);
  const size_t pad_samples = static_cast<size_t>(std::max(0.0, pad) * kSampleRate);
  audio.resize(audio.size() + pad_samples, 0.0f);
}

void handle_signal(int) {
  if (auto *svr = g_active_server.load()) {
    svr->stop();
  }
}

void silent_whisper_log(enum ggml_log_level level, const char *text, void *) {
  if (level >= GGML_LOG_LEVEL_ERROR && text) {
    std::fprintf(stderr, "%s", text);
  }
}

void print_help() {
  std::cout << "whisperd " << WHISPERD_VERSION
            << " (backend=" << WHISPERD_BACKEND
            << ", whisper.cpp=" << WHISPERD_WHISPER_VERSION << ")\n\n"
            << "Usage: whisperd --model-path <ggml.bin> [options]\n\n"
            << "Options:\n"
            << "  -m, --model-path <path>   Path to GGML Whisper model (.bin)\n"
            << "      --model-name <name>   Display/API model ID (defaults to filename)\n"
            << "      --device <label>      Accelerator label reported by /health\n"
            << "      --host <ip>           Bind address (default: 127.0.0.1)\n"
            << "      --port <n>            Port to bind (default: 0 = ephemeral)\n"
            << "      --threads <n>         Worker threads (default: min(cores, 16))\n"
            << "      --beam-size <n>       Beam search size (default: 5; 1 = greedy)\n"
            << "      --token <secret>      Bearer token (or set WHISPERD_TOKEN env var)\n"
            << "      --no-gpu              Disable GPU acceleration\n"
            << "      --version             Print version and build backend\n"
            << "  -h, --help                Show this help\n";
}

}  // namespace

int main(int argc, char **argv) {
#if defined(__linux__)
  prctl(PR_SET_PDEATHSIG, SIGTERM);
#endif
#if !defined(_WIN32)
  std::signal(SIGPIPE, SIG_IGN);
#endif
  std::signal(SIGINT, handle_signal);
  std::signal(SIGTERM, handle_signal);

  std::string model_path;
  std::string model_name;
  std::string device_label = WHISPERD_BACKEND;
  std::string host = "127.0.0.1";
  std::string cli_token;
  int port = 0;
  int threads = 0;
  int beam_size = 5;
  bool no_gpu = false;

  for (int i = 1; i < argc; ++i) {
    std::string arg = argv[i];
    auto next_val = [&]() -> std::string {
      if (i + 1 >= argc) {
        emit_error("Missing value for " + arg);
        std::exit(2);
      }
      return argv[++i];
    };
    if (arg == "-m" || arg == "--model-path") {
      model_path = next_val();
    } else if (arg == "--model-name") {
      model_name = next_val();
    } else if (arg == "--device") {
      device_label = next_val();
    } else if (arg == "--host") {
      host = next_val();
    } else if (arg == "--port") {
      port = std::atoi(next_val().c_str());
    } else if (arg == "--threads") {
      threads = std::atoi(next_val().c_str());
    } else if (arg == "--beam-size") {
      beam_size = std::max(1, std::atoi(next_val().c_str()));
    } else if (arg == "--token") {
      cli_token = next_val();
    } else if (arg == "--no-gpu") {
      no_gpu = true;
    } else if (arg == "--version") {
      std::cout << "whisperd " << WHISPERD_VERSION
                << " backend=" << WHISPERD_BACKEND
                << " whisper=" << WHISPERD_WHISPER_VERSION << "\n";
      return 0;
    } else if (arg == "-h" || arg == "--help") {
      print_help();
      return 0;
    }
  }

  if (model_path.empty()) {
    emit_error("--model-path is required");
    return 2;
  }
  if (model_name.empty()) {
    auto slash = model_path.find_last_of("/\\");
    model_name = (slash == std::string::npos) ? model_path : model_path.substr(slash + 1);
  }
  if (threads <= 0) {
    unsigned hw = std::thread::hardware_concurrency();
    threads = static_cast<int>(std::max(1u, std::min(hw ? hw : 4u, 16u)));
  }

  std::string auth_token = cli_token;
  if (auth_token.empty()) {
    const char *env_tok = std::getenv("WHISPERD_TOKEN");
    if (!env_tok || !*env_tok) env_tok = std::getenv("SH_DICTATION_TOKEN");
    if (env_tok && *env_tok) auth_token = env_tok;
  }
  const std::string expected_header = auth_token.empty() ? std::string() : ("Bearer " + auth_token);

  whisper_log_set(silent_whisper_log, nullptr);

  emit_status("Loading " + model_name + " (" + device_label + ")...");
  whisper_context_params cparams = whisper_context_default_params();
  cparams.use_gpu = !no_gpu;
  cparams.flash_attn = !no_gpu;

  whisper_context *ctx = whisper_init_from_file_with_params(model_path.c_str(), cparams);
  if (!ctx) {
    emit_error("Failed to load Whisper model: " + model_path);
    return 1;
  }

  std::mutex infer_mu;
  auto run_transcribe = [&](const std::vector<float> &audio,
                            const std::string &language,
                            const std::string &prompt) -> std::string {
    const bool use_beam = beam_size > 1;
    whisper_full_params wparams = whisper_full_default_params(
        use_beam ? WHISPER_SAMPLING_BEAM_SEARCH : WHISPER_SAMPLING_GREEDY);
    wparams.n_threads = threads;
    wparams.print_progress = false;
    wparams.print_realtime = false;
    wparams.print_special = false;
    wparams.print_timestamps = false;
    // Keep timestamp tokens enabled during decoding: whisper-large-v3-turbo is trained with them,
    // and disabling them (`no_timestamps = true`) noticeably degrades transcription accuracy.
    wparams.no_timestamps = false;
    wparams.no_context = true;
    wparams.suppress_blank = true;
    wparams.suppress_nst = true;
    wparams.no_speech_thold = 0.6f;
    wparams.translate = false;
    wparams.detect_language = false;
    if (use_beam) {
      wparams.beam_search.beam_size = beam_size;
    }
    wparams.language = language.empty() ? "auto" : language.c_str();
    if (!prompt.empty()) {
      wparams.initial_prompt = prompt.c_str();
    }

    std::lock_guard<std::mutex> lock(infer_mu);
    if (whisper_full(ctx, wparams, audio.data(), static_cast<int>(audio.size())) != 0) {
      return "";
    }

    std::string combined;
    const int n_seg = whisper_full_n_segments(ctx);
    for (int i = 0; i < n_seg; ++i) {
      const float no_speech = whisper_full_get_segment_no_speech_prob(ctx, i);
      const char *seg = whisper_full_get_segment_text(ctx, i);
      if (!seg) continue;
      std::string piece = trim(seg);
      if (piece.empty() || !has_speech_char(piece)) continue;
      if (no_speech > wparams.no_speech_thold) {
        std::fprintf(stderr, "[whisperd] dropped no-speech segment (p=%.2f): %s\n",
                     no_speech, piece.c_str());
        continue;
      }
      if (!combined.empty()) combined.push_back(' ');
      combined += piece;
    }
    return combined;
  };

  emit_status("Warming up Whisper engine...");
  {
    auto t0 = std::chrono::steady_clock::now();
    std::vector<float> silence(kSampleRate, 0.0f);
    (void)run_transcribe(silence, "", "");
    auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                  std::chrono::steady_clock::now() - t0)
                  .count();
    std::fprintf(stderr, "[whisperd] warm-up done in %lldms (backend=%s, threads=%d)\n",
                 static_cast<long long>(ms), WHISPERD_BACKEND, threads);
  }

  httplib::Server svr;
  svr.set_payload_max_length(64 * 1024 * 1024);

  auto is_authorized = [&](const httplib::Request &req) -> bool {
    if (expected_header.empty()) return true;
    if (!req.has_header("Authorization")) return false;
    return constant_time_equals(req.get_header_value("Authorization"), expected_header);
  };

  svr.Get("/health", [&](const httplib::Request &, httplib::Response &res) {
    res.set_content(
        "{\"status\":\"ok\",\"model\":\"" + json_escape(model_name) +
        "\",\"engine\":\"whisperd\",\"version\":\"" + json_escape(WHISPERD_VERSION) +
        "\",\"backend\":\"" + json_escape(WHISPERD_BACKEND) +
        "\",\"device\":\"" + json_escape(device_label) + "\"}",
        "application/json");
  });

  svr.Get("/v1/models", [&](const httplib::Request &req, httplib::Response &res) {
    if (!is_authorized(req)) {
      res.status = 401;
      res.set_content("{\"error\":\"missing or wrong API token\"}", "application/json");
      return;
    }
    res.set_content(
        "{\"object\":\"list\",\"data\":[{\"id\":\"" + json_escape(model_name) +
        "\",\"object\":\"model\"}]}",
        "application/json");
  });

  svr.Post("/v1/audio/transcriptions", [&](const httplib::Request &req, httplib::Response &res) {
    if (!is_authorized(req)) {
      res.status = 401;
      res.set_content("{\"error\":\"missing or wrong API token\"}", "application/json");
      return;
    }
    if (!req.has_file("file")) {
      res.status = 400;
      res.set_content("{\"error\":\"multipart field 'file' is required\"}", "application/json");
      return;
    }

    const auto &upload = req.get_file_value("file");
    std::vector<float> audio;
    const char *decoder_used = "wav";
    auto t_dec0 = std::chrono::steady_clock::now();

    if (try_decode_wav(upload.content, audio)) {
      decoder_used = "wav";
    } else if (try_decode_m4a_aac(upload.content, audio)) {
      decoder_used = "m4a-inproc";
    } else {
      decoder_used = "ffmpeg";
      std::string decode_err;
      if (!decode_via_ffmpeg(upload.content, audio, decode_err)) {
        res.status = 400;
        res.set_content("{\"error\":\"" + json_escape(decode_err) + "\"}", "application/json");
        return;
      }
    }
    auto decode_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                         std::chrono::steady_clock::now() - t_dec0)
                         .count();

    std::string language;
    std::string prompt;
    std::string response_format = "json";
    if (req.has_file("language")) language = trim(req.get_file_value("language").content);
    if (req.has_file("prompt")) prompt = trim(req.get_file_value("prompt").content);
    if (req.has_file("response_format")) {
      std::string rf = trim(req.get_file_value("response_format").content);
      if (!rf.empty()) response_format = rf;
    }

    const double audio_sec = static_cast<double>(audio.size()) / static_cast<double>(kSampleRate);
    std::string text;
    long long infer_ms = 0;
    if (!is_silent_audio(audio)) {
      append_trailing_silence(audio);
      auto t0 = std::chrono::steady_clock::now();
      text = run_transcribe(audio, language, prompt);
      infer_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                     std::chrono::steady_clock::now() - t0)
                     .count();
    }
    std::fprintf(stderr, "[whisperd] transcribed %.1fs (%s decode=%lldms, infer=%lldms)\n",
                 audio_sec, decoder_used, static_cast<long long>(decode_ms), infer_ms);

    if (response_format == "text") {
      res.set_content(text, "text/plain; charset=utf-8");
    } else {
      res.set_content("{\"text\":\"" + json_escape(text) + "\"}", "application/json");
    }
  });

  int bound_port = 0;
  if (port > 0) {
    if (!svr.bind_to_port(host, port)) {
      emit_error("Failed to bind to " + host + ":" + std::to_string(port));
      whisper_free(ctx);
      return 1;
    }
    bound_port = port;
  } else {
    bound_port = svr.bind_to_any_port(host);
    if (bound_port <= 0) {
      emit_error("Failed to bind ephemeral port on " + host);
      whisper_free(ctx);
      return 1;
    }
  }

  g_active_server.store(&svr);
  emit_ready(host, bound_port, model_name, WHISPERD_BACKEND, device_label);
  svr.listen_after_bind();
  g_active_server.store(nullptr);

  whisper_free(ctx);
  return 0;
}

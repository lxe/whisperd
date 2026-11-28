// whisperd — tiny, zero-Python OpenAI-compatible Whisper transcription daemon over whisper.cpp.
//
// Endpoints (loopback by default, optional Bearer auth via WHISPERD_TOKEN):
//   GET  /health
//   GET  /v1/models
//   POST /v1/audio/transcriptions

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
#include <sys/prctl.h>
#include <sys/wait.h>
#include <unistd.h>
#elif defined(__APPLE__)
#include <sys/wait.h>
#include <unistd.h>
#elif defined(_WIN32)
#define NOMINMAX
#include <windows.h>
#endif

#include <httplib.h>
#include <whisper.h>

#ifndef WHISPERD_VERSION
#define WHISPERD_VERSION "0.1.0"
#endif

#ifndef WHISPERD_BACKEND
#define WHISPERD_BACKEND "cpu"
#endif

#ifndef WHISPERD_WHISPER_VERSION
#define WHISPERD_WHISPER_VERSION "unknown"
#endif

namespace {

constexpr int kSampleRate = 16000;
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

// Fast zero-dep parser for 16 kHz mono 16-bit PCM WAV.
bool try_decode_wav_16k_mono(const std::string &data, std::vector<float> &out) {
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
      if (!got_fmt || audio_format != 1 || channels != 1 ||
          sample_rate != kSampleRate || bits_per_sample != 16) {
        return false;
      }
      const size_t n_samples = chunk_size / 2;
      out.resize(n_samples);
      const uint8_t *pcm = reinterpret_cast<const uint8_t *>(data.data() + pos);
      for (size_t i = 0; i < n_samples; ++i) {
        int16_t s = static_cast<int16_t>(
            static_cast<uint16_t>(pcm[2 * i]) |
            (static_cast<uint16_t>(pcm[2 * i + 1]) << 8));
        out[i] = static_cast<float>(s) / 32768.0f;
      }
      return true;
    }

    pos += chunk_size + (chunk_size & 1u);
  }
  return false;
}

#if !defined(_WIN32)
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

  pid_t pid = fork();
  if (pid < 0) {
    close(in_pipe[0]);
    close(in_pipe[1]);
    close(out_pipe[0]);
    close(out_pipe[1]);
    err = "fork() failed";
    return false;
  }

  if (pid == 0) {
    dup2(in_pipe[0], STDIN_FILENO);
    dup2(out_pipe[1], STDOUT_FILENO);
    close(in_pipe[0]);
    close(in_pipe[1]);
    close(out_pipe[0]);
    close(out_pipe[1]);

    const char *argv[] = {
        "ffmpeg", "-nostdin", "-loglevel", "error",
        "-i", "pipe:0",
        "-f", "f32le", "-ac", "1", "-ar", "16000",
        "pipe:1",
        nullptr,
    };
    execvp("ffmpeg", const_cast<char *const *>(argv));
    _exit(127);
  }

  close(in_pipe[0]);
  close(out_pipe[1]);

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
  if (!WIFEXITED(status)) {
    err = "ffmpeg terminated abnormally";
    return false;
  }
  int code = WEXITSTATUS(status);
  if (code == 127) {
    err = "Send 16 kHz mono WAV, or install ffmpeg for m4a/webm/ogg decoding";
    return false;
  }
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
    err = "Send 16 kHz mono WAV, or install ffmpeg for m4a/webm/ogg decoding";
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

// Append trailing silence so Whisper does not clip the last word without crossing a 30s window.
double trailing_pad_seconds(double duration, double pad = 2.0, double window = 30.0) {
  double position = std::fmod(duration, window);
  if (duration > 0.0 && position + pad > window) {
    return window - position;
  }
  return pad;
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
    whisper_full_params wparams = whisper_full_default_params(WHISPER_SAMPLING_GREEDY);
    wparams.n_threads = threads;
    wparams.print_progress = false;
    wparams.print_realtime = false;
    wparams.print_special = false;
    wparams.print_timestamps = false;
    wparams.no_timestamps = true;
    wparams.translate = false;
    wparams.detect_language = false;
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
      const char *seg = whisper_full_get_segment_text(ctx, i);
      if (!seg) continue;
      std::string piece = trim(seg);
      if (piece.empty()) continue;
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
    if (!try_decode_wav_16k_mono(upload.content, audio)) {
      std::string decode_err;
      if (!decode_via_ffmpeg(upload.content, audio, decode_err)) {
        res.status = 400;
        res.set_content("{\"error\":\"" + json_escape(decode_err) + "\"}", "application/json");
        return;
      }
    }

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
    append_trailing_silence(audio);

    auto t0 = std::chrono::steady_clock::now();
    std::string text = run_transcribe(audio, language, prompt);
    auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                  std::chrono::steady_clock::now() - t0)
                  .count();
    std::fprintf(stderr, "[whisperd] transcribed %.1fs in %lldms\n",
                 audio_sec, static_cast<long long>(ms));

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

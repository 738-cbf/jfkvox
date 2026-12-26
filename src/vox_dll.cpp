#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include "vox_engine.h"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace {

constexpr size_t kMaxJobQueue = 32;
constexpr size_t kMaxSubmitTextLen = 160;
constexpr size_t kMaxSyncTextLen = 512;
constexpr size_t kMaxLaunchStrLen = 1024;
constexpr const char* kDefaultCorpusPath = "p\\vox_corpus.bin";
constexpr const char* kDefaultOutDir = "p\\vox_out";

HMODULE g_hModule = nullptr;

struct SynthJob {
    int32_t speaker_id;
    int32_t slot;
    std::string text;
};

struct SynthResult {
    int32_t speaker_id;
    int32_t slot;
    int32_t dur_ms;
    std::string rel_path;
};

struct GlobalState {
    std::mutex state_mtx;      // protects initialized, stop_flag, worker, out_dir, engine lifecycle
    std::atomic<bool> initialized{false};
    bool stop_flag = false;
    std::string out_dir;

    std::mutex job_mtx;
    std::condition_variable job_cv;
    std::deque<SynthJob> jobs;

    std::mutex done_mtx;
    std::deque<SynthResult> done;

    vox::VoxEngine engine;
    std::thread worker;
};

GlobalState g_state;

void writeErrString(void* out, int out_sz, const char* msg) {
    if (!out || out_sz <= 0 || !msg) return;
    char* dst = static_cast<char*>(out);
    const size_t max_copy = static_cast<size_t>(out_sz - 1);
    size_t len = std::strlen(msg);
    if (len > max_copy) len = max_copy;
    if (len > 0) std::memcpy(dst, msg, len);
    dst[len] = '\0';
}

std::string readBoundedString(const char* src, size_t max_bytes, size_t clamp_len) {
    if (!src || max_bytes == 0) return std::string();
    const void* nul = std::memchr(src, '\0', max_bytes);
    size_t len = nul ? static_cast<size_t>(static_cast<const char*>(nul) - src) : max_bytes;
    if (len > clamp_len) len = clamp_len;
    return std::string(src, len);
}

std::string dirOfModule(HMODULE mod) {
    char buf[MAX_PATH]{};
    DWORD len = GetModuleFileNameA(mod, buf, MAX_PATH);
    if (len == 0 || len >= MAX_PATH) {
        return std::string();
    }
    std::string path(buf, len);
    const size_t pos = path.find_last_of("\\/");
    if (pos == std::string::npos) {
        return std::string();
    }
    return path.substr(0, pos);
}

std::string resolveTempDir() {
    char buf[MAX_PATH]{};
    DWORD len = GetTempPathA(MAX_PATH, buf);
    if (len == 0 || len >= MAX_PATH) {
        return std::string();
    }
    std::string path(buf, len);
    while (!path.empty() && (path.back() == '\\' || path.back() == '/')) {
        path.pop_back();
    }
    return path;
}

void appendDiagLog(const char* msg) {
    if (!msg) return;
    std::string temp_dir = resolveTempDir();
    std::string log_path = temp_dir.empty() ? "edges_diag.log" : (temp_dir + "\\edges_diag.log");

    SYSTEMTIME st{};
    GetLocalTime(&st);

    char hdr[64];
    const int hdr_len = std::snprintf(
        hdr,
        sizeof(hdr),
        "[%04u-%02u-%02u %02u:%02u:%02u] ",
        static_cast<unsigned>(st.wYear),
        static_cast<unsigned>(st.wMonth),
        static_cast<unsigned>(st.wDay),
        static_cast<unsigned>(st.wHour),
        static_cast<unsigned>(st.wMinute),
        static_cast<unsigned>(st.wSecond)
    );
    if (hdr_len <= 0) return;

    std::string line;
    line.reserve(static_cast<size_t>(hdr_len) + std::strlen(msg) + 2);
    line.append(hdr, static_cast<size_t>(hdr_len));
    line.append(msg);
    line.append("\r\n", 2);

    HANDLE h = CreateFileA(
        log_path.c_str(),
        FILE_APPEND_DATA,
        FILE_SHARE_READ | FILE_SHARE_WRITE,
        nullptr,
        OPEN_ALWAYS,
        FILE_ATTRIBUTE_NORMAL,
        nullptr
    );
    if (h == INVALID_HANDLE_VALUE) return;
    DWORD written = 0;
    WriteFile(h, line.data(), static_cast<DWORD>(line.size()), &written, nullptr);
    CloseHandle(h);
}

bool ensureWritableDir(const std::string& dir) {
    if (dir.empty()) return false;
    if (!CreateDirectoryA(dir.c_str(), nullptr)) {
        if (GetLastError() != ERROR_ALREADY_EXISTS) {
            return false;
        }
    }
    const DWORD attrs = GetFileAttributesA(dir.c_str());
    if (attrs == INVALID_FILE_ATTRIBUTES || (attrs & FILE_ATTRIBUTE_DIRECTORY) == 0) {
        return false;
    }

    char probe_name[64];
    std::snprintf(probe_name, sizeof(probe_name), "\\.probe_%lu", static_cast<unsigned long>(GetCurrentProcessId()));
    std::string probe_path = dir + probe_name;
    HANDLE h = CreateFileA(
        probe_path.c_str(),
        GENERIC_WRITE,
        FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
        nullptr,
        CREATE_ALWAYS,
        FILE_ATTRIBUTE_TEMPORARY | FILE_FLAG_DELETE_ON_CLOSE,
        nullptr
    );
    if (h == INVALID_HANDLE_VALUE) {
        return false;
    }
    CloseHandle(h);
    return true;
}

std::string resolveOutDir() {
    std::string temp_dir = resolveTempDir();
    if (!temp_dir.empty()) {
        std::string candidate = temp_dir + "\\edges_vox";
        if (ensureWritableDir(candidate)) {
            return candidate;
        }
    }
    std::string dll_dir = dirOfModule(g_hModule);
    if (!dll_dir.empty()) {
        std::string candidate = dll_dir + "\\vox_out";
        if (ensureWritableDir(candidate)) {
            return candidate;
        }
    }
    CreateDirectoryA("p", nullptr);
    CreateDirectoryA(kDefaultOutDir, nullptr);
    return std::string(kDefaultOutDir);
}

void deleteOldSlotWavs() {
    if (g_state.out_dir.empty()) return;
    char pattern_name[64];
    std::snprintf(pattern_name, sizeof(pattern_name), "\\p%lu_s*.wav", static_cast<unsigned long>(GetCurrentProcessId()));
    std::string pattern = g_state.out_dir + pattern_name;

    WIN32_FIND_DATAA ffd{};
    HANDLE hFind = FindFirstFileA(pattern.c_str(), &ffd);
    if (hFind == INVALID_HANDLE_VALUE) return;
    do {
        if ((ffd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) == 0) {
            std::string path = g_state.out_dir + "\\" + ffd.cFileName;
            DeleteFileA(path.c_str());
        }
    } while (FindNextFileA(hFind, &ffd));
    FindClose(hFind);
}

void workerLoop(std::string out_dir) {
    const unsigned long pid = static_cast<unsigned long>(GetCurrentProcessId());
    for (;;) {
        SynthJob job;
        {
            std::unique_lock<std::mutex> lk(g_state.job_mtx);
            g_state.job_cv.wait(lk, []() {
                return g_state.stop_flag || !g_state.jobs.empty();
            });
            if (g_state.stop_flag) {
                return;
            }
            job = std::move(g_state.jobs.front());
            g_state.jobs.pop_front();
        }

        try {
            char fname_buf[64];
            std::snprintf(
                fname_buf,
                sizeof(fname_buf),
                "\\p%lu_s%02u.wav",
                pid,
                static_cast<unsigned>(job.slot & 0xFF)
            );
            std::string full_path = out_dir + fname_buf;

            const bool stereo = (job.speaker_id == -1);
            int32_t dur_ms = 0;
            std::string err;
            if (g_state.engine.synthesize(job.text, full_path, true, dur_ms, err, stereo)) {
                std::lock_guard<std::mutex> dlk(g_state.done_mtx);
                if (g_state.done.size() >= kMaxJobQueue) {
                    g_state.done.pop_front();
                }
                g_state.done.push_back(SynthResult{job.speaker_id, job.slot, dur_ms, std::move(full_path)});
            } else {
                std::string log_msg = "synthesize failed: " + (err.empty() ? std::string("unknown error") : err) + " path=" + full_path;
                appendDiagLog(log_msg.c_str());
            }
        } catch (...) {
            appendDiagLog("synthesize exception in workerLoop");
        }
    }
}

} // namespace

extern "C" {

__declspec(dllexport) int __cdecl vox_init(const void* in, int in_sz, void* out, int out_sz) {
    try {
        std::lock_guard<std::mutex> slk(g_state.state_mtx);
        if (g_state.initialized.load(std::memory_order_acquire)) {
            return 1;
        }

        std::string corpus_path = kDefaultCorpusPath;
        if (in && in_sz > 0) {
            std::string supplied = readBoundedString(static_cast<const char*>(in), static_cast<size_t>(in_sz), 1024);
            if (!supplied.empty()) {
                corpus_path = std::move(supplied);
            }
        }

        g_state.out_dir = resolveOutDir();
        deleteOldSlotWavs();

        std::string err;
        if (!g_state.engine.load(corpus_path, err)) {
            std::string dll_dir = dirOfModule(g_hModule);
            std::string fallback_path = dll_dir.empty() ? std::string() : (dll_dir + "\\vox_corpus.bin");
            std::string err2;
            bool loaded_fallback = false;
            if (!fallback_path.empty() && fallback_path != corpus_path) {
                loaded_fallback = g_state.engine.load(fallback_path, err2);
            }
            if (!loaded_fallback) {
                std::string msg = "vox_init load failed: " + (err.empty() ? std::string("load failed") : err) +
                                  " primary=" + corpus_path;
                if (!fallback_path.empty()) {
                    msg += " fallback=" + fallback_path;
                    if (!err2.empty()) msg += " (" + err2 + ")";
                }
                appendDiagLog(msg.c_str());
                writeErrString(out, out_sz, err.empty() ? "load failed" : err.c_str());
                return 0;
            }
        }

        {
            std::lock_guard<std::mutex> jlk(g_state.job_mtx);
            g_state.stop_flag = false;
            g_state.jobs.clear();
        }
        {
            std::lock_guard<std::mutex> dlk(g_state.done_mtx);
            g_state.done.clear();
        }

        g_state.worker = std::thread(workerLoop, g_state.out_dir);
        g_state.initialized.store(true, std::memory_order_release);
        return 1;
    } catch (...) {
        g_state.engine.reset();
        g_state.initialized.store(false, std::memory_order_release);
        appendDiagLog("vox_init exception");
        writeErrString(out, out_sz, "vox_init exception");
        return 0;
    }
}

__declspec(dllexport) int __cdecl vox_submit(const void* in, int in_sz, void* out, int out_sz) {
    (void)out;
    (void)out_sz;
    try {
        if (!g_state.initialized.load(std::memory_order_acquire)) {
            return 0;
        }
        if (!in || in_sz < 8) {
            return 0;
        }

        const uint8_t* ptr = static_cast<const uint8_t*>(in);
        int32_t speaker_id = 0;
        int32_t slot = 0;
        std::memcpy(&speaker_id, ptr + 0, sizeof(int32_t));
        std::memcpy(&slot, ptr + 4, sizeof(int32_t));

        std::string text;
        if (in_sz > 8) {
            text = readBoundedString(reinterpret_cast<const char*>(ptr + 8), static_cast<size_t>(in_sz - 8), kMaxSubmitTextLen);
        }

        {
            std::lock_guard<std::mutex> jlk(g_state.job_mtx);
            if (g_state.stop_flag) return 0;
            if (g_state.jobs.size() >= kMaxJobQueue) {
                g_state.jobs.pop_front();
            }
            g_state.jobs.push_back(SynthJob{speaker_id, slot, std::move(text)});
        }
        g_state.job_cv.notify_one();
        return 1;
    } catch (...) {
        return 0;
    }
}

__declspec(dllexport) int __cdecl vox_poll(const void* in, int in_sz, void* out, int out_sz) {
    (void)in;
    (void)in_sz;
    try {
        if (!out || out_sz < 13) {
            return 0;
        }

        SynthResult res;
        {
            std::lock_guard<std::mutex> dlk(g_state.done_mtx);
            if (g_state.done.empty()) {
                return 0;
            }
            res = std::move(g_state.done.front());
            g_state.done.pop_front();
        }

        uint8_t* dst = static_cast<uint8_t*>(out);
        std::memcpy(dst + 0, &res.speaker_id, sizeof(int32_t));
        std::memcpy(dst + 4, &res.slot, sizeof(int32_t));
        std::memcpy(dst + 8, &res.dur_ms, sizeof(int32_t));

        const size_t max_path = static_cast<size_t>(out_sz - 12 - 1);
        size_t copy_len = res.rel_path.size();
        if (copy_len > max_path) copy_len = max_path;
        if (copy_len > 0) {
            std::memcpy(dst + 12, res.rel_path.data(), copy_len);
        }
        dst[12 + copy_len] = '\0';
        return 1;
    } catch (...) {
        return 0;
    }
}

__declspec(dllexport) int __cdecl vox_synth_sync(const void* in, int in_sz, void* out, int out_sz) {
    try {
        if (!g_state.initialized.load(std::memory_order_acquire)) {
            return 0;
        }
        if (!in || in_sz < 6) {
            return 0;
        }

        const char* base = static_cast<const char*>(in);
        int32_t flags = 0;
        std::memcpy(&flags, base, sizeof(int32_t));

        const char* p_path = base + 4;
        const size_t rem_after_flags = static_cast<size_t>(in_sz - 4);
        const void* path_nul = std::memchr(p_path, '\0', rem_after_flags);
        if (!path_nul) {
            return 0;
        }
        const size_t path_len = static_cast<size_t>(static_cast<const char*>(path_nul) - p_path);
        if (path_len == 0) {
            return 0;
        }
        const std::string out_wav_path(p_path, path_len);

        const char* p_text = static_cast<const char*>(path_nul) + 1;
        const size_t rem_after_path = rem_after_flags - path_len - 1;
        const std::string text = readBoundedString(p_text, rem_after_path, kMaxSyncTextLen);

        const bool use_verbatim = (flags & 1) == 0;
        const bool stereo = (flags & 2) != 0;
        int32_t dur_ms = 0;
        std::string err;
        if (!g_state.engine.synthesize(text, out_wav_path, use_verbatim, dur_ms, err, stereo)) {
            std::string log_msg = "vox_synth_sync failed: " + (err.empty() ? std::string("unknown error") : err) + " path=" + out_wav_path;
            appendDiagLog(log_msg.c_str());
            return 0;
        }

        if (out && out_sz >= 4) {
            std::memcpy(out, &dur_ms, sizeof(int32_t));
        }
        return 1;
    } catch (...) {
        appendDiagLog("vox_synth_sync exception");
        return 0;
    }
}

__declspec(dllexport) int __cdecl vox_launch_exe(const void* in, int in_sz, void* out, int out_sz) {
    try {
        if (!in || in_sz <= 0) {
            const char* msg = "vox_launch_exe invalid input";
            appendDiagLog(msg);
            writeErrString(out, out_sz, msg);
            return 0;
        }

        const char* base = static_cast<const char*>(in);
        const size_t total = static_cast<size_t>(in_sz);
        const void* exe_nul = std::memchr(base, '\0', total);

        std::string exe_name;
        std::string args;
        if (exe_nul) {
            size_t exe_len = static_cast<size_t>(static_cast<const char*>(exe_nul) - base);
            if (exe_len > kMaxLaunchStrLen) exe_len = kMaxLaunchStrLen;
            exe_name.assign(base, exe_len);

            const char* p_args = static_cast<const char*>(exe_nul) + 1;
            const size_t rem_after_exe = total - (static_cast<size_t>(static_cast<const char*>(exe_nul) - base) + 1);
            if (rem_after_exe > 0) {
                args = readBoundedString(p_args, rem_after_exe, kMaxLaunchStrLen);
            }
        } else {
            size_t exe_len = total > kMaxLaunchStrLen ? kMaxLaunchStrLen : total;
            exe_name.assign(base, exe_len);
        }

        if (exe_name.empty()) {
            const char* msg = "vox_launch_exe empty exe_name";
            appendDiagLog(msg);
            writeErrString(out, out_sz, msg);
            return 0;
        }

        std::string game_dir = dirOfModule(nullptr);
        if (game_dir.empty()) {
            const char* msg = "vox_launch_exe failed to resolve game_dir";
            appendDiagLog(msg);
            writeErrString(out, out_sz, msg);
            return 0;
        }

        std::string full_path = game_dir + "\\" + exe_name;
        std::string cmd_line = "\"" + full_path + "\"";
        if (!args.empty()) {
            cmd_line.push_back(' ');
            cmd_line.append(args);
        }
        std::vector<char> cmd_buf(cmd_line.begin(), cmd_line.end());
        cmd_buf.push_back('\0');

        STARTUPINFOA si{};
        si.cb = sizeof(si);
        si.dwFlags = STARTF_USESHOWWINDOW;
        si.wShowWindow = SW_SHOWNORMAL;
        PROCESS_INFORMATION pi{};

        if (!CreateProcessA(
                full_path.c_str(),
                cmd_buf.data(),
                nullptr,
                nullptr,
                FALSE,
                CREATE_NEW_PROCESS_GROUP,
                nullptr,
                game_dir.c_str(),
                &si,
                &pi
            )) {
            const DWORD err = GetLastError();
            std::string msg = "CreateProcess failed err=" + std::to_string(static_cast<unsigned long>(err)) +
                              " path=" + full_path;
            appendDiagLog(msg.c_str());
            writeErrString(out, out_sz, msg.c_str());
            return 0;
        }

        CloseHandle(pi.hThread);
        CloseHandle(pi.hProcess);
        return 1;
    } catch (...) {
        const char* msg = "vox_launch_exe exception";
        appendDiagLog(msg);
        writeErrString(out, out_sz, msg);
        return 0;
    }
}

__declspec(dllexport) int __cdecl vox_shutdown(const void* in, int in_sz, void* out, int out_sz) {
    (void)in;
    (void)in_sz;
    (void)out;
    (void)out_sz;
    try {
        std::thread to_join;
        {
            std::lock_guard<std::mutex> slk(g_state.state_mtx);
            g_state.initialized.store(false, std::memory_order_release);
            {
                std::lock_guard<std::mutex> jlk(g_state.job_mtx);
                g_state.stop_flag = true;
                g_state.jobs.clear();
            }
            if (g_state.worker.joinable()) {
                to_join = std::move(g_state.worker);
            }
        }

        g_state.job_cv.notify_all();
        if (to_join.joinable()) {
            to_join.join();
        }

        std::lock_guard<std::mutex> slk(g_state.state_mtx);
        {
            std::lock_guard<std::mutex> dlk(g_state.done_mtx);
            g_state.done.clear();
        }
        g_state.engine.reset();
        deleteOldSlotWavs();
        return 1;
    } catch (...) {
        return 0;
    }
}

} // extern "C"

BOOL WINAPI DllMain(HINSTANCE hinstDLL, DWORD fdwReason, LPVOID lpvReserved) {
    (void)lpvReserved;
    if (fdwReason == DLL_PROCESS_ATTACH) {
        g_hModule = hinstDLL;
    }
    // CRITICAL: NEVER join std::thread in DllMain (loader-lock deadlock).
    return TRUE;
}

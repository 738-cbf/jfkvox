#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

#include "vox_engine.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>

namespace vox {

namespace {

constexpr int kImaStepTable[89] = {
    7, 8, 9, 10, 11, 12, 13, 14, 16, 17,
    19, 21, 23, 25, 28, 31, 34, 37, 41, 45,
    50, 55, 60, 66, 73, 80, 88, 97, 107, 118,
    130, 143, 157, 173, 190, 209, 230, 253, 279, 307,
    337, 371, 408, 449, 494, 544, 598, 658, 724, 796,
    876, 963, 1060, 1166, 1282, 1411, 1552, 1707, 1878, 2066,
    2272, 2499, 2749, 3024, 3327, 3660, 4026, 4428, 4871, 5358,
    5894, 6484, 7132, 7845, 8630, 9493, 10442, 11487, 12635, 13899,
    15289, 16818, 18500, 20350, 22385, 24623, 27086, 29794, 32767
};

constexpr int kImaIndexTable[16] = {
    -1, -1, -1, -1, 2, 4, 6, 8,
    -1, -1, -1, -1, 2, 4, 6, 8
};

// Proven Approach C DP cost weights
constexpr float kLambdaConcat = 4.6f;
constexpr float kWMfcc = 0.45f;
constexpr float kWLmel = 0.50f;
constexpr float kWF0 = 0.34f;
constexpr float kWEnergy = 0.16f;
constexpr float kWContext = 0.90f;
constexpr float kWQuality = 1.95f;
constexpr float kVerbatimBonus = -6.5f;
constexpr float kMaxUnitGapMs = 35.0f;
constexpr int kMaxUnitLen = 4;
constexpr int kMaxCandsPerSpan = 48;
constexpr int kMaxDpStates = 128;
constexpr int kMaxTargetPhones = 220;

// Waveform rendering constants
constexpr float kTargetPeak = 0.74989421f; // -2.5 dBFS
constexpr float kTargetRms = 0.165f;
constexpr float kDefaultXfadeMs = 16.0f;
constexpr float kStopXfadeMs = 6.0f;
constexpr float kPi = 3.14159265358979323846f;

inline bool checkRange(uint64_t offset, uint64_t count, uint64_t elem_size, uint64_t total_size) {
    if (offset > total_size) return false;
    if (count > 0 && elem_size > (total_size - offset) / count) return false;
    return true;
}

inline int snapZeroCrossing(const std::vector<int16_t>& tr, int idx, int max_shift = 88) {
    const int n = static_cast<int>(tr.size());
    if (n <= 3) return std::max(0, std::min(n - 1, idx));
    idx = std::max(1, std::min(n - 2, idx));
    const int lo = std::max(1, idx - max_shift);
    const int hi = std::min(n - 2, idx + max_shift);

    int best_zc = -1;
    int best_dist = max_shift + 1;
    for (int i = lo; i < hi; ++i) {
        const int a = tr[i];
        const int b = tr[i + 1];
        if ((a <= 0 && b >= 0) || (a >= 0 && b <= 0)) {
            const int d = std::abs(i - idx);
            if (d < best_dist) {
                best_dist = d;
                best_zc = i;
            }
        }
    }
    if (best_zc >= 0) return best_zc;

    int best_abs = lo;
    int best_val = std::abs(static_cast<int>(tr[lo]));
    for (int i = lo + 1; i <= hi; ++i) {
        const int v = std::abs(static_cast<int>(tr[i]));
        if (v < best_val) {
            best_val = v;
            best_abs = i;
        }
    }
    return best_abs;
}

inline const char* digitWord(char d) {
    static const char* kDigits[10] = {
        "ZERO", "ONE", "TWO", "THREE", "FOUR",
        "FIVE", "SIX", "SEVEN", "EIGHT", "NINE"
    };
    if (d < '0' || d > '9') return "";
    return kDigits[d - '0'];
}

void expandNumberToken(const std::string& digits, std::vector<std::string>& out_words) {
    static const char* kSmall[20] = {
        "ZERO", "ONE", "TWO", "THREE", "FOUR", "FIVE", "SIX", "SEVEN", "EIGHT", "NINE",
        "TEN", "ELEVEN", "TWELVE", "THIRTEEN", "FOURTEEN", "FIFTEEN",
        "SIXTEEN", "SEVENTEEN", "EIGHTEEN", "NINETEEN"
    };
    static const char* kTens[10] = {
        "", "", "TWENTY", "THIRTY", "FORTY", "FIFTY", "SIXTY", "SEVENTY", "EIGHTY", "NINETY"
    };

    // Strip leading zeros except keep single zero
    size_t pos = 0;
    while (pos + 1 < digits.size() && digits[pos] == '0') ++pos;
    std::string s = digits.substr(pos);

    if (s.empty()) return;
    if (s.size() > 3) {
        // Digit-by-digit for longer numbers
        for (char c : digits) {
            out_words.emplace_back(digitWord(c));
        }
        return;
    }

    int val = std::atoi(s.c_str());
    if (val >= 100) {
        out_words.emplace_back(kSmall[val / 100]);
        out_words.emplace_back("HUNDRED");
        val %= 100;
        if (val == 0) return;
    }
    if (val < 20) {
        out_words.emplace_back(kSmall[val]);
    } else {
        out_words.emplace_back(kTens[val / 10]);
        if (val % 10 != 0) {
            out_words.emplace_back(kSmall[val % 10]);
        }
    }
}

inline bool isAlphaAscii(unsigned char c) {
    return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z');
}

inline bool isDigitAscii(unsigned char c) {
    return c >= '0' && c <= '9';
}

inline bool isUpperVowel(char c) {
    return c == 'A' || c == 'E' || c == 'I' || c == 'O' || c == 'U';
}

} // namespace

void VoxEngine::reset() {
    loaded_ = false;
    header_ = JVOXHeader{};
    mfcc_q_scale_ = 1.0f;
    lmel_q_scale_ = 1.0f;
    tracks_.clear();
    phones_.clear();
    phone_meta_.clear();
    word_entries_.clear();
    word_spans_.clear();
    lex_entries_.clear();
    strings_.clear();
    lex_phones_.clear();
    ngram_index_.clear();
    best_single_phone_.clear();
    std::fill(std::begin(med_dur_ms_), std::end(med_dur_ms_), 65.0f);
}

bool VoxEngine::decodeAdpcmTrack(
    const uint8_t* file_data,
    size_t file_size,
    const TrackDesc& td,
    std::vector<int16_t>& out_pcm,
    std::string& err_out
) const {
    if (td.num_samples == 0) {
        out_pcm.clear();
        return true;
    }
    if (td.init_step_index > 88) {
        err_out = "bad adpcm step index";
        return false;
    }
    const uint64_t adpcm_start = static_cast<uint64_t>(header_.off_adpcm) + static_cast<uint64_t>(td.adpcm_offset);
    if (!checkRange(adpcm_start, td.adpcm_bytes, 1, file_size)) {
        err_out = "adpcm range out of bounds";
        return false;
    }
    const uint64_t needed_bytes = (static_cast<uint64_t>(td.num_samples - 1) + 1) / 2;
    if (td.adpcm_bytes < needed_bytes) {
        err_out = "adpcm truncated";
        return false;
    }

    out_pcm.resize(td.num_samples);
    int predictor = static_cast<int>(td.init_predictor);
    int step_idx = static_cast<int>(td.init_step_index);
    out_pcm[0] = static_cast<int16_t>(predictor);

    const uint8_t* src = file_data + adpcm_start;
    for (uint32_t i = 1; i < td.num_samples; ++i) {
        const uint32_t nib_i = i - 1;
        const uint8_t byte_val = src[nib_i >> 1];
        const int nibble = (nib_i & 1) ? ((byte_val >> 4) & 0x0F) : (byte_val & 0x0F);

        const int step = kImaStepTable[step_idx];
        int diff = step >> 3;
        if (nibble & 4) diff += step;
        if (nibble & 2) diff += (step >> 1);
        if (nibble & 1) diff += (step >> 2);
        if (nibble & 8) predictor -= diff;
        else predictor += diff;

        if (predictor > 32767) predictor = 32767;
        else if (predictor < -32768) predictor = -32768;

        step_idx += kImaIndexTable[nibble];
        if (step_idx < 0) step_idx = 0;
        else if (step_idx > 88) step_idx = 88;

        out_pcm[i] = static_cast<int16_t>(predictor);
    }
    return true;
}

bool VoxEngine::load(const std::string& corpus_path, std::string& err_out) {
    reset();

    std::ifstream ifs(corpus_path, std::ios::binary | std::ios::ate);
    if (!ifs.is_open()) {
        err_out = "corpus open failed";
        return false;
    }
    const std::streampos end_pos = ifs.tellg();
    if (end_pos < static_cast<std::streampos>(sizeof(JVOXHeader))) {
        err_out = "corpus too small";
        return false;
    }
    const size_t file_size = static_cast<size_t>(end_pos);
    ifs.seekg(0, std::ios::beg);
    std::vector<uint8_t> buf(file_size);
    if (!ifs.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(file_size))) {
        err_out = "corpus read failed";
        return false;
    }
    ifs.close();

    return load(buf.data(), buf.size(), err_out);
}

bool VoxEngine::load(const uint8_t* data, size_t file_size, std::string& err_out) {
    reset();
    if (!data || file_size < sizeof(JVOXHeader)) {
        err_out = "corpus too small";
        return false;
    }

    std::memcpy(&header_, data, sizeof(JVOXHeader));
    if (std::memcmp(header_.magic, "JVOX", 4) != 0) {
        err_out = "bad corpus magic";
        return false;
    }
    if (header_.version != kJvoxVersion) {
        err_out = "bad corpus version";
        return false;
    }
    if (header_.sample_rate == 0 || header_.sample_rate > 96000) {
        err_out = "bad sample rate";
        return false;
    }
    if (header_.num_tracks == 0 || header_.num_phones == 0) {
        err_out = "empty corpus";
        return false;
    }

    // Validate all section bounds
    if (!checkRange(header_.off_tracks, header_.num_tracks, sizeof(TrackDesc), file_size) ||
        !checkRange(header_.off_phones, header_.num_phones, sizeof(PhoneRec), file_size) ||
        !checkRange(header_.off_word_entries, header_.num_word_entries, sizeof(WordEntry), file_size) ||
        !checkRange(header_.off_word_spans, header_.num_word_spans, sizeof(WordSpan), file_size) ||
        !checkRange(header_.off_lex_entries, header_.num_lex_entries, sizeof(LexEntry), file_size) ||
        header_.off_adpcm > file_size ||
        header_.off_strings > file_size ||
        header_.off_lex_phones > file_size) {
        err_out = "corpus bounds invalid";
        return false;
    }

    mfcc_q_scale_ = (header_.mfcc_q_scale > 0.0f && std::isfinite(header_.mfcc_q_scale)) ? header_.mfcc_q_scale : 1.0f;
    lmel_q_scale_ = (header_.lmel_q_scale > 0.0f && std::isfinite(header_.lmel_q_scale)) ? header_.lmel_q_scale : 1.0f;

    // Decode all tracks into PCM16 RAM
    tracks_.resize(header_.num_tracks);
    for (uint32_t i = 0; i < header_.num_tracks; ++i) {
        TrackDesc td{};
        std::memcpy(&td, data + header_.off_tracks + static_cast<size_t>(i) * sizeof(TrackDesc), sizeof(TrackDesc));
        if (!decodeAdpcmTrack(data, file_size, td, tracks_[i], err_out)) {
            reset();
            return false;
        }
    }

    // Copy PhoneRec table and validate indices
    phones_.resize(header_.num_phones);
    std::memcpy(phones_.data(), data + header_.off_phones, static_cast<size_t>(header_.num_phones) * sizeof(PhoneRec));
    for (uint32_t i = 0; i < header_.num_phones; ++i) {
        const PhoneRec& p = phones_[i];
        if (p.track_id >= header_.num_tracks) {
            err_out = "phone bad track_id";
            reset();
            return false;
        }
        if (p.phone_id >= kNumPhonesTotal) {
            err_out = "phone bad phone_id";
            reset();
            return false;
        }
        if (p.s1 > tracks_[p.track_id].size() || p.s0 > p.s1) {
            err_out = "phone bad sample range";
            reset();
            return false;
        }
    }

    // Copy strings blob up to end of file (or off_lex_phones if after off_strings)
    size_t strings_end = file_size;
    if (header_.off_lex_phones > header_.off_strings) {
        strings_end = header_.off_lex_phones;
    }
    if (strings_end > header_.off_strings) {
        strings_.assign(data + header_.off_strings, data + strings_end);
    }

    // Copy lex_phones blob
    size_t lex_phones_end = file_size;
    if (header_.off_strings > header_.off_lex_phones) {
        lex_phones_end = header_.off_strings;
    }
    if (lex_phones_end > header_.off_lex_phones) {
        lex_phones_.assign(data + header_.off_lex_phones, data + lex_phones_end);
    }

    // Copy WordEntry & WordSpan
    if (header_.num_word_entries > 0) {
        word_entries_.resize(header_.num_word_entries);
        std::memcpy(
            word_entries_.data(),
            data + header_.off_word_entries,
            static_cast<size_t>(header_.num_word_entries) * sizeof(WordEntry)
        );
    }
    if (header_.num_word_spans > 0) {
        word_spans_.resize(header_.num_word_spans);
        std::memcpy(
            word_spans_.data(),
            data + header_.off_word_spans,
            static_cast<size_t>(header_.num_word_spans) * sizeof(WordSpan)
        );
    }

    // Validate word entries & spans, ensure strings are NUL-terminated
    auto validStrOffset = [this](uint32_t off) -> bool {
        if (off >= strings_.size()) return false;
        return std::memchr(strings_.data() + off, '\0', strings_.size() - off) != nullptr;
    };

    phone_meta_.assign(header_.num_phones, PhoneMeta{UINT32_MAX, UINT32_MAX});
    for (uint32_t wi = 0; wi < header_.num_word_entries; ++wi) {
        const WordEntry& we = word_entries_[wi];
        if (!validStrOffset(we.str_offset)) {
            err_out = "word str_offset invalid";
            reset();
            return false;
        }
        if (we.span_start > header_.num_word_spans || we.span_count > header_.num_word_spans - we.span_start) {
            err_out = "word span range invalid";
            reset();
            return false;
        }
        for (uint32_t si = we.span_start; si < we.span_start + we.span_count; ++si) {
            const WordSpan& ws = word_spans_[si];
            if (ws.phone_count == 0 || ws.first_phone_idx > header_.num_phones || ws.phone_count > header_.num_phones - ws.first_phone_idx) {
                err_out = "wordspan phone range invalid";
                reset();
                return false;
            }
            const uint8_t tr_id = phones_[ws.first_phone_idx].track_id;
            if (ws.s1 > tracks_[tr_id].size() || ws.s0 > ws.s1) {
                err_out = "wordspan sample range invalid";
                reset();
                return false;
            }
            for (uint16_t k = 0; k < ws.phone_count; ++k) {
                phone_meta_[ws.first_phone_idx + k].word_entry_idx = wi;
                phone_meta_[ws.first_phone_idx + k].span_uid = si;
            }
        }
    }

    // Copy & validate LexEntry
    if (header_.num_lex_entries > 0) {
        lex_entries_.resize(header_.num_lex_entries);
        std::memcpy(
            lex_entries_.data(),
            data + header_.off_lex_entries,
            static_cast<size_t>(header_.num_lex_entries) * sizeof(LexEntry)
        );
        for (uint32_t li = 0; li < header_.num_lex_entries; ++li) {
            const LexEntry& le = lex_entries_[li];
            if (!validStrOffset(le.str_offset)) {
                err_out = "lex str_offset invalid";
                reset();
                return false;
            }
            if (le.phones_offset > lex_phones_.size() || le.phone_count > lex_phones_.size() - le.phones_offset) {
                err_out = "lex phones range invalid";
                reset();
                return false;
            }
        }
    }

    // Build contiguous 1..4 phone n-gram index
    ngram_index_.reserve(static_cast<size_t>(header_.num_phones) * 2);
    const uint32_t np = header_.num_phones;
    uint8_t seq[kMaxUnitLen];
    for (uint32_t i = 0; i < np; ++i) {
        const uint8_t tid = phones_[i].track_id;
        seq[0] = phones_[i].phone_id;
        ngram_index_[packNgram(seq, 1)].push_back(i);

        for (int len = 2; len <= kMaxUnitLen; ++len) {
            const uint32_t j = i + static_cast<uint32_t>(len - 1);
            if (j >= np || phones_[j].track_id != tid) break;
            if (phones_[j - 1].gap_after_ms > kMaxUnitGapMs) break;
            seq[len - 1] = phones_[j].phone_id;
            ngram_index_[packNgram(seq, len)].push_back(i);
        }
    }

    // Compute median durations per phone and best fallback single phone per ID
    std::vector<float> durs[kNumPhonesTotal];
    best_single_phone_.assign(kNumPhonesTotal, UINT32_MAX);
    float best_score[kNumPhonesTotal];
    std::fill(std::begin(best_score), std::end(best_score), -1e9f);
    const float sr_f = static_cast<float>(header_.sample_rate);

    for (uint32_t i = 0; i < np; ++i) {
        const PhoneRec& p = phones_[i];
        if (p.phone_id < kNumPhonesTotal) {
            const float dur_ms = static_cast<float>(p.s1 - p.s0) * 1000.0f / sr_f;
            durs[p.phone_id].push_back(dur_ms);
            const float sc = p.conf + p.rms * 2.0f - (dur_ms > 200.0f ? 0.5f : 0.0f);
            if (sc > best_score[p.phone_id]) {
                best_score[p.phone_id] = sc;
                best_single_phone_[p.phone_id] = i;
            }
        }
    }
    for (int ph = 0; ph < kNumPhonesTotal; ++ph) {
        auto& v = durs[ph];
        if (v.empty()) {
            med_dur_ms_[ph] = 65.0f;
        } else {
            const size_t mid = v.size() / 2;
            std::nth_element(v.begin(), v.begin() + static_cast<ptrdiff_t>(mid), v.end());
            if ((v.size() & 1) == 0 && mid > 0) {
                const float hi = v[mid];
                const float lo = *std::max_element(v.begin(), v.begin() + static_cast<ptrdiff_t>(mid));
                med_dur_ms_[ph] = 0.5f * (lo + hi);
            } else {
                med_dur_ms_[ph] = v[mid];
            }
        }
    }

    loaded_ = true;
    return true;
}

int32_t VoxEngine::findWordEntry(const std::string& word) const {
    if (word_entries_.empty()) return -1;
    const char* strs = reinterpret_cast<const char*>(strings_.data());
    auto it = std::lower_bound(
        word_entries_.begin(),
        word_entries_.end(),
        word,
        [strs](const WordEntry& e, const std::string& key) {
            return std::strcmp(strs + e.str_offset, key.c_str()) < 0;
        }
    );
    if (it != word_entries_.end() && std::strcmp(strs + it->str_offset, word.c_str()) == 0) {
        return static_cast<int32_t>(it - word_entries_.begin());
    }
    return -1;
}

int32_t VoxEngine::findLexEntry(const std::string& word) const {
    if (lex_entries_.empty()) return -1;
    const char* strs = reinterpret_cast<const char*>(strings_.data());
    auto it = std::lower_bound(
        lex_entries_.begin(),
        lex_entries_.end(),
        word,
        [strs](const LexEntry& e, const std::string& key) {
            return std::strcmp(strs + e.str_offset, key.c_str()) < 0;
        }
    );
    if (it != lex_entries_.end() && std::strcmp(strs + it->str_offset, word.c_str()) == 0) {
        return static_cast<int32_t>(it - lex_entries_.begin());
    }
    return -1;
}

std::vector<VoxEngine::Token> VoxEngine::tokenize(const std::string& text) const {
    std::vector<Token> tokens;
    std::string cur_alpha;
    std::string cur_digits;
    size_t start = 0;
    size_t end = 0;

    auto flushCur = [&]() {
        if (!cur_alpha.empty()) {
            tokens.push_back(Token{cur_alpha, 0.0f, start, end});
            cur_alpha.clear();
        }
        if (!cur_digits.empty()) {
            std::vector<std::string> num_words;
            expandNumberToken(cur_digits, num_words);
            for (const auto& nw : num_words) {
                tokens.push_back(Token{nw, 0.0f, start, end});
            }
            cur_digits.clear();
        }
    };

    const size_t n = text.size();
    for (size_t i = 0; i < n; ++i) {
        const unsigned char uc = static_cast<unsigned char>(text[i]);
        if (isAlphaAscii(uc)) {
            if (!cur_digits.empty()) flushCur();
            if (cur_alpha.empty()) start = i;
            end = i + 1;
            cur_alpha.push_back(static_cast<char>(std::toupper(uc)));
        } else if (isDigitAscii(uc)) {
            if (!cur_alpha.empty()) flushCur();
            if (cur_digits.empty()) start = i;
            end = i + 1;
            cur_digits.push_back(static_cast<char>(uc));
        } else if (uc == '\'' || uc == '`') {
            // Strip interior apostrophes (e.g., DON'T -> DONT)
            const bool prev_alpha = !cur_alpha.empty();
            const bool next_alpha = (i + 1 < n) && isAlphaAscii(static_cast<unsigned char>(text[i + 1]));
            if (prev_alpha && next_alpha) {
                continue;
            }
            flushCur();
        } else if (uc == ',') {
            flushCur();
            if (!tokens.empty()) {
                tokens.back().pause_after_ms = std::max(tokens.back().pause_after_ms, 110.0f);
            }
        } else if (uc == '.' || uc == '!' || uc == '?' || uc == ';' || uc == ':') {
            flushCur();
            if (!tokens.empty()) {
                tokens.back().pause_after_ms = std::max(tokens.back().pause_after_ms, 180.0f);
            }
        } else {
            flushCur();
        }
    }
    flushCur();

    // Trim trailing pause on the final word (edge fade handles ending cleanly)
    if (!tokens.empty()) {
        tokens.back().pause_after_ms = 0.0f;
    }
    return tokens;
}

void VoxEngine::g2pFallback(const std::string& w, std::vector<uint8_t>& out_phones) const {
    const size_t n = w.size();
    if (n == 0) return;

    struct Rule {
        const char* pat;
        uint8_t len;
        uint8_t plen;
        uint8_t p[3];
    };
    static const Rule kRules[] = {
        {"TION", 4, 3, {PH_SH, PH_AH, PH_N}},
        {"SION", 4, 3, {PH_ZH, PH_AH, PH_N}},
        {"OUGH", 4, 1, {PH_AO}},
        {"AUGH", 4, 1, {PH_AO}},
        {"IGH",  3, 1, {PH_AY}},
        {"TCH",  3, 1, {PH_CH}},
        {"DGE",  3, 1, {PH_JH}},
        {"SH",   2, 1, {PH_SH}},
        {"CH",   2, 1, {PH_CH}},
        {"TH",   2, 1, {PH_TH}},
        {"DH",   2, 1, {PH_DH}},
        {"PH",   2, 1, {PH_F}},
        {"WH",   2, 1, {PH_W}},
        {"CK",   2, 1, {PH_K}},
        {"NG",   2, 1, {PH_NG}},
        {"QU",   2, 2, {PH_K, PH_W}},
        {"EE",   2, 1, {PH_IY}},
        {"EA",   2, 1, {PH_IY}},
        {"OO",   2, 1, {PH_UW}},
        {"OA",   2, 1, {PH_OW}},
        {"OW",   2, 1, {PH_OW}},
        {"OU",   2, 1, {PH_AW}},
        {"OI",   2, 1, {PH_OY}},
        {"OY",   2, 1, {PH_OY}},
        {"AI",   2, 1, {PH_EY}},
        {"AY",   2, 1, {PH_EY}},
        {"AU",   2, 1, {PH_AO}},
        {"AW",   2, 1, {PH_AO}},
        {"ER",   2, 1, {PH_ER}},
        {"IR",   2, 1, {PH_ER}},
        {"UR",   2, 1, {PH_ER}},
        {"OR",   2, 2, {PH_AO, PH_R}},
        {"AR",   2, 2, {PH_AA, PH_R}},
        {"KN",   2, 1, {PH_N}},
        {"WR",   2, 1, {PH_R}},
        {"GN",   2, 1, {PH_N}},
        {"MB",   2, 1, {PH_M}},
    };

    const size_t start_size = out_phones.size();
    size_t i = 0;
    while (i < n) {
        const char ch = w[i];
        // Silent trailing 'E'
        if (i == n - 1 && ch == 'E' && (out_phones.size() - start_size) >= 2) {
            break;
        }

        // Check multi-letter rules
        bool matched = false;
        for (const auto& r : kRules) {
            if (i + r.len <= n && std::memcmp(w.data() + i, r.pat, r.len) == 0) {
                for (uint8_t k = 0; k < r.plen; ++k) {
                    out_phones.push_back(r.p[k]);
                }
                i += r.len;
                matched = true;
                break;
            }
        }
        if (matched) continue;

        // Skip duplicate consecutive consonants
        if (i + 1 < n && w[i + 1] == ch && !isUpperVowel(ch)) {
            ++i;
            continue;
        }

        // Magic-E pattern: vowel + single consonant + final 'E'
        if (isUpperVowel(ch) && i + 2 == n - 1 && w[n - 1] == 'E' && !isUpperVowel(w[i + 1])) {
            const char c2 = w[i + 1];
            if (c2 != 'W' && c2 != 'X' && c2 != 'Y') {
                switch (ch) {
                    case 'A': out_phones.push_back(PH_EY); break;
                    case 'E': out_phones.push_back(PH_IY); break;
                    case 'I': out_phones.push_back(PH_AY); break;
                    case 'O': out_phones.push_back(PH_OW); break;
                    case 'U': out_phones.push_back(PH_UW); break;
                    default: break;
                }
                ++i;
                continue;
            }
        }

        // Soft C/G before E, I, Y
        if (ch == 'C' && i + 1 < n && (w[i + 1] == 'E' || w[i + 1] == 'I' || w[i + 1] == 'Y')) {
            out_phones.push_back(PH_S);
        } else if (ch == 'G' && i + 1 < n && (w[i + 1] == 'E' || w[i + 1] == 'I' || w[i + 1] == 'Y')) {
            out_phones.push_back(PH_JH);
        } else if (ch == 'Y' && i == 0) {
            out_phones.push_back(PH_Y);
        } else {
            switch (ch) {
                case 'A': out_phones.push_back(PH_AE); break;
                case 'B': out_phones.push_back(PH_B); break;
                case 'C': out_phones.push_back(PH_K); break;
                case 'D': out_phones.push_back(PH_D); break;
                case 'E': out_phones.push_back(PH_EH); break;
                case 'F': out_phones.push_back(PH_F); break;
                case 'G': out_phones.push_back(PH_G); break;
                case 'H': out_phones.push_back(PH_HH); break;
                case 'I': out_phones.push_back(PH_IH); break;
                case 'J': out_phones.push_back(PH_JH); break;
                case 'K': out_phones.push_back(PH_K); break;
                case 'L': out_phones.push_back(PH_L); break;
                case 'M': out_phones.push_back(PH_M); break;
                case 'N': out_phones.push_back(PH_N); break;
                case 'O': out_phones.push_back(PH_AA); break;
                case 'P': out_phones.push_back(PH_P); break;
                case 'Q': out_phones.push_back(PH_K); break;
                case 'R': out_phones.push_back(PH_R); break;
                case 'S': out_phones.push_back(PH_S); break;
                case 'T': out_phones.push_back(PH_T); break;
                case 'U': out_phones.push_back(PH_AH); break;
                case 'V': out_phones.push_back(PH_V); break;
                case 'W': out_phones.push_back(PH_W); break;
                case 'X': out_phones.push_back(PH_K); out_phones.push_back(PH_S); break;
                case 'Y': out_phones.push_back(PH_IY); break;
                case 'Z': out_phones.push_back(PH_Z); break;
                default: break;
            }
        }
        ++i;
    }
}

void VoxEngine::appendWordPhones(
    const Token& token, std::vector<uint8_t>& out_phones, Trace trace
) const {
    const std::string& word = token.word;
    if (word.empty()) return;

    // 1. Direct lexicon lookup
    if (trace) trace(TraceStage::Lexicon, token.start, token.end, 0);
    const int32_t li = findLexEntry(word);
    if (li >= 0) {
        const LexEntry& le = lex_entries_[li];
        for (uint16_t k = 0; k < le.phone_count; ++k) {
            const uint8_t ph = lex_phones_[le.phones_offset + k];
            if (ph < kNumRealPhones) out_phones.push_back(ph);
        }
        return;
    }

    // 2. Morphology-aware suffix stripping with lexicon stem check
    if (trace) trace(TraceStage::Rules, token.start, token.end, 0);
    auto appendLexOrG2p = [this, &out_phones](const std::string& stem) {
        const int32_t sli = findLexEntry(stem);
        if (sli >= 0) {
            const LexEntry& le = lex_entries_[sli];
            for (uint16_t k = 0; k < le.phone_count; ++k) {
                const uint8_t ph = lex_phones_[le.phones_offset + k];
                if (ph < kNumRealPhones) out_phones.push_back(ph);
            }
        } else {
            g2pFallback(stem, out_phones);
        }
    };

    const size_t n = word.size();
    auto endsWith = [&word](const char* suf) -> bool {
        const size_t sl = std::strlen(suf);
        return word.size() > sl && word.compare(word.size() - sl, sl, suf) == 0;
    };

    if (n > 4 && endsWith("ING")) {
        std::string stem = word.substr(0, n - 3);
        if (stem.size() >= 2 && stem.back() == stem[stem.size() - 2] && !isUpperVowel(stem.back())) {
            stem.pop_back();
        }
        if (findLexEntry(stem) >= 0) {
            appendLexOrG2p(stem);
            out_phones.push_back(PH_IH);
            out_phones.push_back(PH_NG);
            return;
        }
        if (findLexEntry(stem + "E") >= 0) {
            appendLexOrG2p(stem + "E");
            out_phones.push_back(PH_IH);
            out_phones.push_back(PH_NG);
            return;
        }
    }
    if (n > 3 && endsWith("ED")) {
        std::string stem = word.substr(0, n - 2);
        std::string stem_e = word.substr(0, n - 1);
        std::string matched;
        if (findLexEntry(stem) >= 0) matched = stem;
        else if (findLexEntry(stem_e) >= 0) matched = stem_e;
        else if (stem.size() >= 2 && stem.back() == stem[stem.size() - 2] && !isUpperVowel(stem.back()) &&
                 findLexEntry(stem.substr(0, stem.size() - 1)) >= 0) {
            matched = stem.substr(0, stem.size() - 1);
        }
        if (!matched.empty()) {
            const size_t before = out_phones.size();
            appendLexOrG2p(matched);
            if (out_phones.size() > before) {
                const uint8_t last = out_phones.back();
                if (last == PH_T || last == PH_D) {
                    out_phones.push_back(PH_IH);
                    out_phones.push_back(PH_D);
                } else if (isUnvoicedObstruent(last)) {
                    out_phones.push_back(PH_T);
                } else {
                    out_phones.push_back(PH_D);
                }
                return;
            }
        }
    }
    if (n > 4 && endsWith("LY")) {
        std::string stem = word.substr(0, n - 2);
        if (findLexEntry(stem) >= 0) {
            appendLexOrG2p(stem);
            out_phones.push_back(PH_L);
            out_phones.push_back(PH_IY);
            return;
        }
    }
    if (n > 4 && endsWith("ER")) {
        std::string stem = word.substr(0, n - 2);
        if (findLexEntry(stem) >= 0) {
            appendLexOrG2p(stem);
            out_phones.push_back(PH_ER);
            return;
        }
    }
    if (n > 3 && endsWith("ES")) {
        std::string stem = word.substr(0, n - 2);
        if (findLexEntry(stem) >= 0) {
            const size_t before = out_phones.size();
            appendLexOrG2p(stem);
            if (out_phones.size() > before) {
                const uint8_t last = out_phones.back();
                if (last == PH_S || last == PH_Z || last == PH_SH || last == PH_ZH || last == PH_CH || last == PH_JH) {
                    out_phones.push_back(PH_IH);
                    out_phones.push_back(PH_Z);
                } else if (isUnvoicedObstruent(last)) {
                    out_phones.push_back(PH_S);
                } else {
                    out_phones.push_back(PH_Z);
                }
                return;
            }
        }
    }
    if (n > 2 && endsWith("S") && !endsWith("SS")) {
        std::string stem = word.substr(0, n - 1);
        if (findLexEntry(stem) >= 0) {
            const size_t before = out_phones.size();
            appendLexOrG2p(stem);
            if (out_phones.size() > before) {
                const uint8_t last = out_phones.back();
                if (last == PH_S || last == PH_Z || last == PH_SH || last == PH_ZH || last == PH_CH || last == PH_JH) {
                    out_phones.push_back(PH_IH);
                    out_phones.push_back(PH_Z);
                } else if (isUnvoicedObstruent(last)) {
                    out_phones.push_back(PH_S);
                } else {
                    out_phones.push_back(PH_Z);
                }
                return;
            }
        }
    }

    // 3. Full G2P fallback (with trailing suffix hints even for OOV stems)
    if (n > 4 && endsWith("LY")) {
        g2pFallback(word.substr(0, n - 2), out_phones);
        out_phones.push_back(PH_L);
        out_phones.push_back(PH_IY);
        return;
    }
    if (n > 4 && endsWith("ING")) {
        std::string stem = word.substr(0, n - 3);
        if (stem.size() >= 2 && stem.back() == stem[stem.size() - 2] && !isUpperVowel(stem.back())) {
            stem.pop_back();
        }
        g2pFallback(stem, out_phones);
        out_phones.push_back(PH_IH);
        out_phones.push_back(PH_NG);
        return;
    }
    if (n > 3 && endsWith("ED")) {
        std::string stem = word.substr(0, n - 2);
        const size_t before = out_phones.size();
        g2pFallback(stem, out_phones);
        if (out_phones.size() > before) {
            const uint8_t last = out_phones.back();
            if (last == PH_T || last == PH_D) {
                out_phones.push_back(PH_IH);
                out_phones.push_back(PH_D);
            } else if (isUnvoicedObstruent(last)) {
                out_phones.push_back(PH_T);
            } else {
                out_phones.push_back(PH_D);
            }
            return;
        }
    }
    if (n > 3 && endsWith("ES")) {
        const size_t before = out_phones.size();
        g2pFallback(word.substr(0, n - 2), out_phones);
        if (out_phones.size() > before) {
            const uint8_t last = out_phones.back();
            if (last == PH_S || last == PH_Z || last == PH_SH || last == PH_ZH || last == PH_CH || last == PH_JH) {
                out_phones.push_back(PH_IH);
                out_phones.push_back(PH_Z);
            } else if (isUnvoicedObstruent(last)) {
                out_phones.push_back(PH_S);
            } else {
                out_phones.push_back(PH_Z);
            }
            return;
        }
    }
    if (n > 2 && endsWith("S") && !endsWith("SS") && !endsWith("US") && !endsWith("IS")) {
        const size_t before = out_phones.size();
        g2pFallback(word.substr(0, n - 1), out_phones);
        if (out_phones.size() > before) {
            const uint8_t last = out_phones.back();
            if (last == PH_S || last == PH_Z || last == PH_SH || last == PH_ZH || last == PH_CH || last == PH_JH) {
                out_phones.push_back(PH_IH);
                out_phones.push_back(PH_Z);
            } else if (isUnvoicedObstruent(last)) {
                out_phones.push_back(PH_S);
            } else {
                out_phones.push_back(PH_Z);
            }
            return;
        }
    }
    if (n > 4 && endsWith("ER")) {
        g2pFallback(word.substr(0, n - 2), out_phones);
        out_phones.push_back(PH_ER);
        return;
    }

    g2pFallback(word, out_phones);
}

float VoxEngine::contextCost(uint8_t actual, uint8_t expected) const {
    if (actual == expected) return 0.0f;
    const PhoneClass ca = phoneClass(actual);
    const PhoneClass ce = phoneClass(expected);
    if (ca == ce) return 0.35f;
    if ((ca == PC_SIL) != (ce == PC_SIL)) return 0.55f;
    return 0.85f;
}

bool VoxEngine::isFullWordCheat(
    uint32_t sid,
    uint16_t len,
    const std::vector<int32_t>& target_word_entry_idxs,
    int t0,
    int target_len
) const {
    // Small stack arrays: target_len <= 4
    int32_t tgt_we[kMaxUnitLen];
    int n_tgt_we = 0;
    for (int k = 0; k < target_len; ++k) {
        const int32_t we = target_word_entry_idxs[t0 + k];
        if (we >= 0) {
            bool dup = false;
            for (int m = 0; m < n_tgt_we; ++m) {
                if (tgt_we[m] == we) { dup = true; break; }
            }
            if (!dup && n_tgt_we < kMaxUnitLen) {
                tgt_we[n_tgt_we++] = we;
            }
        }
    }
    if (n_tgt_we == 0) return false;

    uint32_t span_ids[kMaxUnitLen];
    int32_t span_wes[kMaxUnitLen];
    uint16_t span_cnts[kMaxUnitLen];
    int n_spans = 0;

    for (uint16_t k = 0; k < len; ++k) {
        const PhoneMeta& pm = phone_meta_[sid + k];
        if (pm.span_uid == UINT32_MAX || pm.word_entry_idx == UINT32_MAX) continue;
        bool found = false;
        for (int m = 0; m < n_spans; ++m) {
            if (span_ids[m] == pm.span_uid) {
                span_cnts[m]++;
                found = true;
                break;
            }
        }
        if (!found && n_spans < kMaxUnitLen) {
            span_ids[n_spans] = pm.span_uid;
            span_wes[n_spans] = static_cast<int32_t>(pm.word_entry_idx);
            span_cnts[n_spans] = 1;
            n_spans++;
        }
    }

    for (int m = 0; m < n_spans; ++m) {
        const WordSpan& ws = word_spans_[span_ids[m]];
        if (span_cnts[m] == ws.phone_count) {
            for (int j = 0; j < n_tgt_we; ++j) {
                if (span_wes[m] == tgt_we[j]) return true;
            }
        }
    }
    return false;
}

float VoxEngine::computeTargetCost(
    uint32_t sid,
    uint16_t phone_len,
    const std::vector<uint8_t>& target_phones,
    const std::vector<int32_t>& target_word_idxs,
    const std::vector<float>& pause_after,
    int t0,
    int target_len,
    bool is_verbatim
) const {
    const PhoneRec& r0 = phones_[sid];
    const PhoneRec& r1 = phones_[sid + phone_len - 1];

    uint8_t exp_prev = PH_SIL;
    if (t0 > 0 && pause_after[t0 - 1] <= 0.0f) {
        exp_prev = target_phones[t0 - 1];
    }
    uint8_t exp_next = PH_SIL;
    const int t_end = t0 + target_len;
    if (t_end < static_cast<int>(target_phones.size()) && pause_after[t_end - 1] <= 0.0f) {
        exp_next = target_phones[t_end];
    }

    const float c_ctx = 0.5f * (contextCost(r0.prev_phone, exp_prev) + contextCost(r1.next_phone, exp_next));

    const float sr_f = static_cast<float>(header_.sample_rate);
    float q_pen = 0.0f;
    for (uint16_t k = 0; k < phone_len; ++k) {
        const PhoneRec& rec = phones_[sid + k];
        if (rec.conf < 0.72f) {
            q_pen += (0.72f - rec.conf) * 2.5f;
        }
        if (rec.rms < 0.030f) {
            q_pen += (0.030f - rec.rms) * 35.0f;
        }
        const float dur_ms = static_cast<float>(rec.s1 - rec.s0) * 1000.0f / sr_f;
        const float md = (rec.phone_id < kNumPhonesTotal) ? med_dur_ms_[rec.phone_id] : 65.0f;
        const float ratio = std::max(dur_ms, 10.0f) / std::max(md, 10.0f);
        const float log_r = std::abs(std::log(ratio));
        if (ratio > 1.65f || ratio < 0.48f) {
            q_pen += log_r * 1.15f;
        } else {
            q_pen += log_r * 0.22f;
        }
        if (dur_ms > 190.0f) {
            q_pen += (dur_ms - 190.0f) / 80.0f;
        }
    }
    q_pen /= static_cast<float>(phone_len);

    float gap_pen = 0.0f;
    const bool same_target_word = (target_word_idxs[t0] == target_word_idxs[t_end - 1]);
    if (same_target_word && phone_len > 1) {
        for (uint16_t k = 0; k + 1 < phone_len; ++k) {
            const float g = phones_[sid + k].gap_after_ms;
            if (g > 20.0f) {
                gap_pen += std::min(1.5f, (g - 20.0f) / 30.0f);
            }
        }
    }

    float cost = kLambdaConcat + kWContext * c_ctx + kWQuality * q_pen + gap_pen;
    if (is_verbatim) {
        cost += kVerbatimBonus;
    }
    return cost;
}

float VoxEngine::computeJoinCost(uint32_t prev_end_id, uint32_t cur_start_id) const {
    const PhoneRec& pr = phones_[prev_end_id];
    const PhoneRec& cr = phones_[cur_start_id];

    float mfcc_sq = 0.0f;
    for (int i = 0; i < 12; ++i) {
        const float d = static_cast<float>(static_cast<int>(pr.mfcc_r_q[i]) - static_cast<int>(cr.mfcc_l_q[i])) * mfcc_q_scale_;
        mfcc_sq += d * d;
    }
    float lmel_sq = 0.0f;
    for (int i = 0; i < 26; ++i) {
        const float d = static_cast<float>(static_cast<int>(pr.lmel_r_q[i]) - static_cast<int>(cr.lmel_l_q[i])) * lmel_q_scale_;
        lmel_sq += d * d;
    }

    const float c_spec = kWMfcc * (std::sqrt(mfcc_sq) / 3.0f) + kWLmel * (std::sqrt(lmel_sq) / 6.0f);

    const float f0_p = (pr.f0_r > 0.0f) ? pr.f0_r : pr.f0_med;
    const float f0_c = (cr.f0_l > 0.0f) ? cr.f0_l : cr.f0_med;
    float c_f0 = 0.0f;
    if (f0_p > 0.0f && f0_c > 0.0f) {
        const float semi = std::abs(12.0f * std::log2(std::max(f0_p, 1e-2f) / std::max(f0_c, 1e-2f)));
        c_f0 = kWF0 * std::min(10.0f, semi);
    } else if ((f0_p > 0.0f) != (f0_c > 0.0f)) {
        if (isVoiced(pr.phone_id) && isVoiced(cr.phone_id)) {
            c_f0 = kWF0 * 2.2f;
        }
    }

    const float de = std::abs(pr.rms_r_db - cr.rms_l_db);
    const float c_en = kWEnergy * std::min(16.0f, de);
    return c_spec + c_f0 + c_en;
}

bool VoxEngine::viterbiSelect(
    const std::vector<Token>& tokens,
    bool use_verbatim,
    std::vector<SelectedUnit>& out_units,
    Trace trace
) const {
    out_units.clear();
    if (tokens.empty()) return true;

    std::vector<uint8_t> target_phones;
    std::vector<int32_t> target_word_idxs;
    std::vector<int32_t> target_word_entry_idxs;
    std::vector<float> pause_after;

    struct WordSpanTarget {
        int t0;
        int t_end;
        int32_t word_entry_idx;
    };
    std::vector<WordSpanTarget> target_words;

    target_phones.reserve(kMaxTargetPhones);
    for (size_t wi = 0; wi < tokens.size(); ++wi) {
        std::vector<uint8_t> wphones;
        appendWordPhones(tokens[wi], wphones, trace);
        if (wphones.empty()) continue;

        if (target_phones.size() >= static_cast<size_t>(kMaxTargetPhones)) break;
        const size_t remain = static_cast<size_t>(kMaxTargetPhones) - target_phones.size();
        const size_t take = std::min(wphones.size(), remain);

        const int32_t we_idx = findWordEntry(tokens[wi].word);
        const int w_t0 = static_cast<int>(target_phones.size());
        for (size_t k = 0; k < take; ++k) {
            target_phones.push_back(wphones[k]);
            target_word_idxs.push_back(static_cast<int32_t>(wi));
            target_word_entry_idxs.push_back(we_idx);
            pause_after.push_back(0.0f);
        }
        pause_after.back() = tokens[wi].pause_after_ms;
        // Only register verbatim target if we kept the full word's phone sequence
        if (take == wphones.size()) {
            target_words.push_back(WordSpanTarget{w_t0, w_t0 + static_cast<int>(take), we_idx});
        }
    }

    const int N = static_cast<int>(target_phones.size());
    if (N == 0) return true;

    // Collect candidates grouped by ending target position t_end (1..N)
    std::vector<std::vector<Candidate>> cands_by_end(static_cast<size_t>(N + 1));

    auto pruneAndAppend = [this, &cands_by_end](std::vector<Candidate>& scored, int t_end) {
        if (scored.empty()) return;
        std::sort(scored.begin(), scored.end(), [](const Candidate& a, const Candidate& b) {
            return a.target_cost < b.target_cost;
        });

        std::vector<Candidate> picked;
        picked.reserve(std::min<size_t>(scored.size(), kMaxCandsPerSpan));
        std::vector<uint8_t> used(scored.size(), 0);

        // Diversity pass: <= 2 per (track_id, prev_phone, next_phone)
        std::unordered_map<uint32_t, int> ctx_count;
        ctx_count.reserve(scored.size());
        for (size_t i = 0; i < scored.size() && static_cast<int>(picked.size()) < kMaxCandsPerSpan; ++i) {
            const Candidate& c = scored[i];
            const PhoneRec& r0 = phones_[c.sid];
            const PhoneRec& r1 = phones_[c.sid + c.phone_len - 1];
            const uint32_t key = (static_cast<uint32_t>(r0.track_id) << 16) |
                                 (static_cast<uint32_t>(r0.prev_phone) << 8) |
                                 static_cast<uint32_t>(r1.next_phone);
            int& cnt = ctx_count[key];
            if (cnt < 2) {
                picked.push_back(c);
                used[i] = 1;
                ++cnt;
            }
        }
        // Top up to cap if diversity pass picked fewer
        for (size_t i = 0; i < scored.size() && static_cast<int>(picked.size()) < kMaxCandsPerSpan; ++i) {
            if (!used[i]) {
                picked.push_back(scored[i]);
            }
        }

        auto& dst = cands_by_end[static_cast<size_t>(t_end)];
        dst.insert(dst.end(), picked.begin(), picked.end());
    };

    // 1. Sub-word contiguous 1..4 phone candidates
    for (int t0 = 0; t0 < N; ++t0) {
        if (trace && (t0 == 0 || target_word_idxs[t0] != target_word_idxs[t0 - 1])) {
            const Token& token = tokens[target_word_idxs[t0]];
            trace(TraceStage::PhoneIndex, token.start, token.end, 0);
        }
        const int max_l = std::min(kMaxUnitLen, N - t0);
        for (int len = 1; len <= max_l; ++len) {
            // Do not let a sub-word unit bridge across a punctuation pause
            if (len > 1 && pause_after[t0 + len - 2] > 0.0f) {
                break;
            }
            const uint64_t key = packNgram(target_phones.data() + t0, len);
            auto it = ngram_index_.find(key);
            if (it == ngram_index_.end()) continue;

            std::vector<Candidate> scored;
            const auto& raw_ids = it->second;
            scored.reserve(raw_ids.size());
            for (uint32_t sid : raw_ids) {
                if (!use_verbatim && isFullWordCheat(sid, static_cast<uint16_t>(len), target_word_entry_idxs, t0, len)) {
                    continue;
                }
                const float tc = computeTargetCost(
                    sid,
                    static_cast<uint16_t>(len),
                    target_phones,
                    target_word_idxs,
                    pause_after,
                    t0,
                    len,
                    false
                );
                const PhoneRec& r0 = phones_[sid];
                const PhoneRec& r1 = phones_[sid + len - 1];
                if (r1.s1 <= r0.s0) continue;
                scored.push_back(Candidate{
                    static_cast<uint16_t>(t0),
                    static_cast<uint16_t>(len),
                    sid,
                    static_cast<uint16_t>(len),
                    r0.s0,
                    r1.s1,
                    tc,
                    false
                });
            }
            pruneAndAppend(scored, t0 + len);
        }
    }

    // 2. Verbatim full-word candidates (when enabled)
    if (use_verbatim) {
        for (const auto& tw : target_words) {
            if (tw.word_entry_idx < 0) continue;
            const WordEntry& we = word_entries_[tw.word_entry_idx];
            if (we.span_count == 0) continue;
            if (trace) {
                const Token& token = tokens[target_word_idxs[tw.t0]];
                trace(TraceStage::WordSpans, token.start, token.end, 0);
            }

            std::vector<Candidate> scored;
            scored.reserve(we.span_count);
            const int target_len = tw.t_end - tw.t0;
            for (uint32_t si = we.span_start; si < we.span_start + we.span_count; ++si) {
                const WordSpan& ws = word_spans_[si];
                if (ws.phone_count == 0 || ws.first_phone_idx + ws.phone_count > phones_.size()) continue;
                if (ws.s1 <= ws.s0) continue;
                const float tc = computeTargetCost(
                    ws.first_phone_idx,
                    ws.phone_count,
                    target_phones,
                    target_word_idxs,
                    pause_after,
                    tw.t0,
                    target_len,
                    true
                );
                scored.push_back(Candidate{
                    static_cast<uint16_t>(tw.t0),
                    static_cast<uint16_t>(target_len),
                    ws.first_phone_idx,
                    ws.phone_count,
                    ws.s0,
                    ws.s1,
                    tc,
                    true
                });
            }
            pruneAndAppend(scored, tw.t_end);
        }
    }

    // 3. Safety fallback: ensure every single target phone position has >= 1 candidate
    for (int t0 = 0; t0 < N; ++t0) {
        const int t_end = t0 + 1;
        bool has_len1 = false;
        for (const auto& c : cands_by_end[static_cast<size_t>(t_end)]) {
            if (c.t0 == t0) { has_len1 = true; break; }
        }
        if (!has_len1) {
            uint8_t ph = target_phones[t0];
            uint32_t sid = (ph < kNumPhonesTotal) ? best_single_phone_[ph] : UINT32_MAX;
            if (sid == UINT32_MAX) sid = 0; // ultimate non-crash guard
            const PhoneRec& r = phones_[sid];
            cands_by_end[static_cast<size_t>(t_end)].push_back(Candidate{
                static_cast<uint16_t>(t0),
                1,
                sid,
                1,
                r.s0,
                r.s1,
                12.0f,
                false
            });
        }
    }

    // 4. Forward Viterbi DP
    std::vector<DpNode> nodes;
    nodes.reserve(static_cast<size_t>(N) * 64);
    std::vector<std::vector<int32_t>> states_at(static_cast<size_t>(N + 1));

    const float kInf = std::numeric_limits<float>::infinity();
    for (int t_end = 1; t_end <= N; ++t_end) {
        const auto& cands = cands_by_end[static_cast<size_t>(t_end)];
        auto& cur_states = states_at[static_cast<size_t>(t_end)];
        cur_states.reserve(cands.size());

        for (const auto& c : cands) {
            const int t0 = c.t0;
            if (t0 == 0) {
                const int32_t nid = static_cast<int32_t>(nodes.size());
                nodes.push_back(DpNode{c, -1, c.target_cost});
                cur_states.push_back(nid);
            } else {
                const auto& prev_states = states_at[static_cast<size_t>(t0)];
                if (prev_states.empty()) continue;

                const bool across_pause = (pause_after[t0 - 1] > 0.0f);
                float best_tot = kInf;
                int32_t best_prev = -1;
                for (int32_t pnid : prev_states) {
                    const DpNode& pn = nodes[static_cast<size_t>(pnid)];
                    float jc = 0.0f;
                    if (!across_pause) {
                        const uint32_t prev_end_id = pn.cand.sid + pn.cand.phone_len - 1;
                        jc = computeJoinCost(prev_end_id, c.sid);
                    }
                    const float tot = pn.total_cost + jc + c.target_cost;
                    if (tot < best_tot) {
                        best_tot = tot;
                        best_prev = pnid;
                    }
                }
                if (best_prev >= 0) {
                    const int32_t nid = static_cast<int32_t>(nodes.size());
                    nodes.push_back(DpNode{c, best_prev, best_tot});
                    cur_states.push_back(nid);
                }
            }
        }

        if (static_cast<int>(cur_states.size()) > kMaxDpStates) {
            std::partial_sort(
                cur_states.begin(),
                cur_states.begin() + kMaxDpStates,
                cur_states.end(),
                [&nodes](int32_t a, int32_t b) {
                    return nodes[static_cast<size_t>(a)].total_cost < nodes[static_cast<size_t>(b)].total_cost;
                }
            );
            cur_states.resize(kMaxDpStates);
        }
    }

    const auto& end_states = states_at[static_cast<size_t>(N)];
    if (end_states.empty()) return false;

    int32_t best_end = end_states[0];
    for (size_t i = 1; i < end_states.size(); ++i) {
        if (nodes[static_cast<size_t>(end_states[i])].total_cost < nodes[static_cast<size_t>(best_end)].total_cost) {
            best_end = end_states[i];
        }
    }

    // Backtrack
    int32_t cur = best_end;
    while (cur >= 0) {
        const DpNode& nd = nodes[static_cast<size_t>(cur)];
        const Candidate& c = nd.cand;
        const int t_last = static_cast<int>(c.t0) + static_cast<int>(c.target_len) - 1;
        out_units.push_back(SelectedUnit{
            c.sid,
            c.phone_len,
            phones_[c.sid].track_id,
            c.s0,
            c.s1,
            pause_after[static_cast<size_t>(t_last)],
            c.is_verbatim,
            static_cast<size_t>(target_word_idxs[c.t0]),
            static_cast<size_t>(target_word_idxs[t_last])
        });
        cur = nd.prev_nid;
    }
    std::reverse(out_units.begin(), out_units.end());
    return true;
}

std::vector<float> VoxEngine::renderWaveform(
    const std::vector<SelectedUnit>& units,
    const std::vector<Token>& tokens,
    Trace trace
) const {
    const int sr = static_cast<int>(header_.sample_rate);
    const int handle_s = std::max(1, static_cast<int>(std::lround(0.010 * sr)));
    const int lead_s = std::max(1, static_cast<int>(std::lround(0.004 * sr)));
    const int tail_s = std::max(1, static_cast<int>(std::lround(0.006 * sr)));
    const int fade10_s = std::max(1, static_cast<int>(std::lround(0.010 * sr)));

    if (units.empty()) {
        // Short quiet silence for empty/punctuation-only input (120 ms)
        return std::vector<float>(static_cast<size_t>(std::lround(0.120 * sr)), 0.0f);
    }

    std::vector<std::vector<float>> clips;
    clips.reserve(units.size());

    for (size_t idx = 0; idx < units.size(); ++idx) {
        const SelectedUnit& u = units[idx];
        const auto& tr = tracks_[u.track_id];
        const int tr_len = static_cast<int>(tr.size());
        const bool after_pause = (idx > 0 && units[idx - 1].pause_after_ms > 0.0f);
        const bool before_pause = (u.pause_after_ms > 0.0f);

        int raw_s0 = static_cast<int>(u.s0) - ((idx > 0 && !after_pause) ? handle_s : lead_s);
        int raw_s1 = static_cast<int>(u.s1) + ((idx + 1 < units.size() && !before_pause) ? handle_s : tail_s);
        raw_s0 = std::max(0, std::min(tr_len, raw_s0));
        raw_s1 = std::max(0, std::min(tr_len, raw_s1));

        int s0 = (idx > 0 && !after_pause) ? snapZeroCrossing(tr, raw_s0, 88) : raw_s0;
        int s1 = (idx + 1 < units.size() && !before_pause) ? snapZeroCrossing(tr, raw_s1, 88) : raw_s1;
        if (s1 <= s0 + 120) {
            s0 = std::max(0, std::min(tr_len, static_cast<int>(u.s0)));
            s1 = std::max(s0, std::min(tr_len, static_cast<int>(u.s1)));
        }

        const int len = s1 - s0;
        std::vector<float> seg(static_cast<size_t>(std::max(1, len)), 0.0f);
        if (len > 0) {
            if (trace) {
                for (size_t ti = u.first_token; ti <= u.last_token; ++ti) {
                    const Token& token = tokens[ti];
                    trace(TraceStage::Pcm, token.start, token.end, u.track_id);
                }
            }
            double sum = 0.0;
            for (int i = 0; i < len; ++i) {
                const float v = static_cast<float>(tr[s0 + i]) / 32768.0f;
                seg[static_cast<size_t>(i)] = v;
                sum += v;
            }
            const float mean = static_cast<float>(sum / len);
            double sum_sq = 0.0;
            for (int i = 0; i < len; ++i) {
                const float v = seg[static_cast<size_t>(i)] - mean;
                seg[static_cast<size_t>(i)] = v;
                sum_sq += static_cast<double>(v) * v;
            }
            const float u_rms = static_cast<float>(std::sqrt(sum_sq / len) + 1e-12);

            bool all_unv = true;
            for (uint16_t k = 0; k < u.phone_len; ++k) {
                if (!isUnvoicedObstruent(phones_[u.sid + k].phone_id)) {
                    all_unv = false;
                    break;
                }
            }
            const float tgt_r = kTargetRms * (all_unv ? 0.68f : 1.0f);
            float gain = std::pow(tgt_r / u_rms, 0.55f);
            if (gain < 0.55f) gain = 0.55f;
            else if (gain > 2.3f) gain = 2.3f;
            for (int i = 0; i < len; ++i) {
                seg[static_cast<size_t>(i)] *= gain;
            }
        }
        clips.push_back(std::move(seg));
    }

    auto applyFadeIn = [](std::vector<float>& buf, int nf) {
        nf = std::min(nf, static_cast<int>(buf.size()) / 2);
        if (nf <= 1) return;
        for (int i = 0; i < nf; ++i) {
            const float w = 0.5f * (1.0f - std::cos(kPi * static_cast<float>(i) / static_cast<float>(nf - 1)));
            buf[static_cast<size_t>(i)] *= w;
        }
    };
    auto applyFadeOut = [](std::vector<float>& buf, int nf) {
        nf = std::min(nf, static_cast<int>(buf.size()) / 2);
        if (nf <= 1) return;
        const size_t base = buf.size() - static_cast<size_t>(nf);
        for (int i = 0; i < nf; ++i) {
            const float w = 0.5f * (1.0f + std::cos(kPi * static_cast<float>(i) / static_cast<float>(nf - 1)));
            buf[base + static_cast<size_t>(i)] *= w;
        }
    };

    std::vector<float> out = std::move(clips[0]);
    for (size_t i = 1; i < clips.size(); ++i) {
        auto& nxt = clips[i];
        const float pause_ms = units[i - 1].pause_after_ms;
        if (pause_ms > 0.0f) {
            applyFadeOut(out, fade10_s);
            const size_t sil_len = static_cast<size_t>(std::lround(sr * (pause_ms / 1000.0f)));
            out.insert(out.end(), sil_len, 0.0f);
            applyFadeIn(nxt, fade10_s);
            out.insert(out.end(), nxt.begin(), nxt.end());
            continue;
        }

        const uint8_t p_end = phones_[units[i - 1].sid + units[i - 1].phone_len - 1].phone_id;
        const uint8_t c_start = phones_[units[i].sid].phone_id;
        const bool crisp = isStop(p_end) || isStop(c_start);
        const float xf_ms = crisp ? kStopXfadeMs : kDefaultXfadeMs;
        int xf = static_cast<int>(std::lround(sr * xf_ms / 1000.0f));
        xf = std::min({xf, static_cast<int>(out.size()) / 3, static_cast<int>(nxt.size()) / 3});

        if (xf < 16) {
            out.insert(out.end(), nxt.begin(), nxt.end());
        } else {
            const size_t base = out.size() - static_cast<size_t>(xf);
            for (int k = 0; k < xf; ++k) {
                const float angle = kPi * static_cast<float>(k) / static_cast<float>(xf - 1);
                const float c = std::cos(angle);
                const float w_out = 0.5f * (1.0f + c);
                const float w_in = 0.5f * (1.0f - c);
                out[base + static_cast<size_t>(k)] = out[base + static_cast<size_t>(k)] * w_out + nxt[static_cast<size_t>(k)] * w_in;
            }
            out.insert(out.end(), nxt.begin() + xf, nxt.end());
        }
    }

    // DC removal
    if (!out.empty()) {
        double sum = 0.0;
        for (float v : out) sum += v;
        const float mean = static_cast<float>(sum / out.size());
        for (float& v : out) v -= mean;
    }

    // 10 ms edge fades
    const int edge_nf = std::min(fade10_s, static_cast<int>(out.size()) / 4);
    if (edge_nf > 1) {
        applyFadeIn(out, edge_nf);
        applyFadeOut(out, edge_nf);
    }

    // -2.5 dBFS peak ceiling
    float pk = 1e-12f;
    for (float v : out) {
        const float av = std::abs(v);
        if (av > pk) pk = av;
    }
    if (pk > kTargetPeak) {
        const float scale = kTargetPeak / pk;
        for (float& v : out) v *= scale;
    }

    // 50 ms leading/trailing silence pad prevents clipped onsets in FMOD/DirectSound
    const size_t pad_s = static_cast<size_t>(std::lround(0.050 * sr));
    if (pad_s > 0) {
        std::vector<float> padded;
        padded.reserve(out.size() + pad_s * 2);
        padded.insert(padded.end(), pad_s, 0.0f);
        padded.insert(padded.end(), out.begin(), out.end());
        padded.insert(padded.end(), pad_s, 0.0f);
        out.swap(padded);
    }

    return out;
}

bool VoxEngine::writeWavAtomic(
    const std::string& out_wav_path,
    const std::vector<float>& samples,
    int32_t& dur_ms_out,
    std::string& err_out,
    bool stereo
) const {
    if (out_wav_path.empty()) {
        err_out = "empty wav path";
        return false;
    }

    const uint32_t sr = header_.sample_rate ? header_.sample_rate : kDefaultSampleRate;
    const uint16_t channels = stereo ? 2 : 1;
    const uint16_t block_align = static_cast<uint16_t>(channels * 2);
    const uint32_t byte_rate = sr * block_align;
    const uint32_t num_samples = static_cast<uint32_t>(samples.size());
    const uint32_t data_bytes = num_samples * block_align;
    const uint32_t riff_size = 36 + data_bytes;

    std::vector<int16_t> pcm(static_cast<size_t>(num_samples) * channels);
    for (uint32_t i = 0; i < num_samples; ++i) {
        float v = samples[i];
        if (v > 1.0f) v = 1.0f;
        else if (v < -1.0f) v = -1.0f;
        const int16_t s = static_cast<int16_t>(std::lround(v * 32767.0f));
        if (stereo) {
            pcm[static_cast<size_t>(i) * 2] = s;
            pcm[static_cast<size_t>(i) * 2 + 1] = s;
        } else {
            pcm[i] = s;
        }
    }

    uint8_t hdr[44];
    std::memcpy(hdr + 0, "RIFF", 4);
    std::memcpy(hdr + 4, &riff_size, 4);
    std::memcpy(hdr + 8, "WAVE", 4);
    std::memcpy(hdr + 12, "fmt ", 4);
    const uint32_t fmt_size = 16;
    const uint16_t audio_fmt = 1; // PCM
    const uint16_t bits_per_sample = 16;
    std::memcpy(hdr + 16, &fmt_size, 4);
    std::memcpy(hdr + 20, &audio_fmt, 2);
    std::memcpy(hdr + 22, &channels, 2);
    std::memcpy(hdr + 24, &sr, 4);
    std::memcpy(hdr + 28, &byte_rate, 4);
    std::memcpy(hdr + 32, &block_align, 2);
    std::memcpy(hdr + 34, &bits_per_sample, 2);
    std::memcpy(hdr + 36, "data", 4);
    std::memcpy(hdr + 40, &data_bytes, 4);

    auto writeAll = [&hdr, &pcm, data_bytes](const std::string& path, std::string& local_err) -> bool {
        std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
        if (!ofs.is_open()) {
            local_err = "wav open failed";
            return false;
        }
        ofs.write(reinterpret_cast<const char*>(hdr), sizeof(hdr));
        if (data_bytes > 0) {
            ofs.write(reinterpret_cast<const char*>(pcm.data()), static_cast<std::streamsize>(data_bytes));
        }
        ofs.flush();
        const bool ok = ofs.good();
        ofs.close();
        if (!ok) {
            local_err = "wav write failed";
            return false;
        }
        return true;
    };

    const std::string tmp_path = out_wav_path + ".tmp";
    if (!writeAll(tmp_path, err_out)) {
        std::remove(tmp_path.c_str());
        return false;
    }

#ifdef _WIN32
    bool moved = false;
    for (int attempt = 0; attempt < 6; ++attempt) {
        if (MoveFileExA(tmp_path.c_str(), out_wav_path.c_str(), MOVEFILE_REPLACE_EXISTING)) {
            moved = true;
            break;
        }
        Sleep(15);
    }

    if (!moved) {
        DeleteFileA(tmp_path.c_str());
        bool direct_ok = false;
        std::string direct_err;
        for (int attempt = 0; attempt < 3; ++attempt) {
            if (writeAll(out_wav_path, direct_err)) {
                direct_ok = true;
                break;
            }
            Sleep(15);
        }
        if (!direct_ok) {
            err_out = direct_err.empty() ? "wav move failed" : direct_err;
            return false;
        }
    }

#else
    if (std::rename(tmp_path.c_str(), out_wav_path.c_str()) != 0) {
        std::remove(tmp_path.c_str());
        err_out = "wav move failed";
        return false;
    }
#endif

    dur_ms_out = static_cast<int32_t>((static_cast<uint64_t>(num_samples) * 1000ULL) / sr);
    return true;
}

bool VoxEngine::synthesize(
    const std::string& text,
    const std::string& out_wav_path,
    bool use_verbatim,
    int32_t& dur_ms_out,
    std::string& err_out,
    bool stereo
) const {
    dur_ms_out = 0;
    std::vector<float> samples;
    if (!synthesizeSamples(text, use_verbatim, samples, err_out)) {
        return false;
    }
    return writeWavAtomic(out_wav_path, samples, dur_ms_out, err_out, stereo);
}

bool VoxEngine::synthesizeSamples(
    const std::string& text,
    bool use_verbatim,
    std::vector<float>& samples,
    std::string& err_out,
    Trace trace
) const {
    samples.clear();
    if (!loaded_) {
        err_out = "engine not loaded";
        return false;
    }

    const std::vector<Token> tokens = tokenize(text);
    if (trace) {
        for (const Token& token : tokens) trace(TraceStage::Tokenizer, token.start, token.end, 0);
    }
    std::vector<SelectedUnit> units;
    if (!viterbiSelect(tokens, use_verbatim, units, trace)) {
        err_out = "viterbi failed";
        return false;
    }

    samples = renderWaveform(units, tokens, trace);
    return true;
}

} // namespace vox

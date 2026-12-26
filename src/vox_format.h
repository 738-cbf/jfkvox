#pragma once

#include <cstdint>
#include <cstring>

namespace vox {

constexpr uint32_t kJvoxVersion = 1;
constexpr uint32_t kDefaultSampleRate = 22050;
constexpr uint8_t kPhoneSil = 39;
constexpr int kNumRealPhones = 39; // 0..38
constexpr int kNumPhonesTotal = 40; // 0..38 + 39(SIL)

// Alphabetical 39-phone ARPAbet IDs + 39:SIL
enum PhoneId : uint8_t {
    PH_AA = 0,  PH_AE = 1,  PH_AH = 2,  PH_AO = 3,  PH_AW = 4,  PH_AY = 5,
    PH_B  = 6,  PH_CH = 7,  PH_D  = 8,  PH_DH = 9,  PH_EH = 10, PH_ER = 11,
    PH_EY = 12, PH_F  = 13, PH_G  = 14, PH_HH = 15, PH_IH = 16, PH_IY = 17,
    PH_JH = 18, PH_K  = 19, PH_L  = 20, PH_M  = 21, PH_N  = 22, PH_NG = 23,
    PH_OW = 24, PH_OY = 25, PH_P  = 26, PH_R  = 27, PH_S  = 28, PH_SH = 29,
    PH_T  = 30, PH_TH = 31, PH_UH = 32, PH_UW = 33, PH_V  = 34, PH_W  = 35,
    PH_Y  = 36, PH_Z  = 37, PH_ZH = 38, PH_SIL = 39
};

enum PhoneClass : uint8_t {
    PC_SIL = 0,
    PC_VOWEL,
    PC_STOP,
    PC_AFFRICATE,
    PC_FRICATIVE,
    PC_NASAL,
    PC_LIQUID,
    PC_GLIDE,
    PC_OTHER
};

inline bool isVowel(uint8_t p) {
    switch (p) {
        case PH_AA: case PH_AE: case PH_AH: case PH_AO: case PH_AW: case PH_AY:
        case PH_EH: case PH_ER: case PH_EY: case PH_IH: case PH_IY: case PH_OW:
        case PH_OY: case PH_UH: case PH_UW:
            return true;
        default: return false;
    }
}

inline bool isStop(uint8_t p) {
    switch (p) {
        case PH_B: case PH_D: case PH_G: case PH_K: case PH_P: case PH_T:
            return true;
        default: return false;
    }
}

inline bool isAffricate(uint8_t p) {
    return p == PH_CH || p == PH_JH;
}

inline bool isFricative(uint8_t p) {
    switch (p) {
        case PH_DH: case PH_F: case PH_HH: case PH_S: case PH_SH:
        case PH_TH: case PH_V: case PH_Z: case PH_ZH:
            return true;
        default: return false;
    }
}

inline bool isNasal(uint8_t p) {
    return p == PH_M || p == PH_N || p == PH_NG;
}

inline bool isLiquid(uint8_t p) {
    return p == PH_L || p == PH_R;
}

inline bool isGlide(uint8_t p) {
    return p == PH_W || p == PH_Y;
}

inline bool isVoiced(uint8_t p) {
    if (isVowel(p) || isNasal(p) || isLiquid(p) || isGlide(p)) return true;
    switch (p) {
        case PH_B: case PH_D: case PH_G: case PH_JH:
        case PH_V: case PH_DH: case PH_Z: case PH_ZH:
            return true;
        default: return false;
    }
}

inline bool isUnvoicedObstruent(uint8_t p) {
    switch (p) {
        case PH_P: case PH_T: case PH_K: case PH_CH:
        case PH_F: case PH_TH: case PH_S: case PH_SH: case PH_HH:
            return true;
        default: return false;
    }
}

inline PhoneClass phoneClass(uint8_t p) {
    if (p == PH_SIL) return PC_SIL;
    if (isVowel(p)) return PC_VOWEL;
    if (isStop(p)) return PC_STOP;
    if (isAffricate(p)) return PC_AFFRICATE;
    if (isFricative(p)) return PC_FRICATIVE;
    if (isNasal(p)) return PC_NASAL;
    if (isLiquid(p)) return PC_LIQUID;
    if (isGlide(p)) return PC_GLIDE;
    return PC_OTHER;
}

#pragma pack(push, 1)

struct JVOXHeader {
    char magic[4];              // "JVOX"
    uint32_t version;           // 1
    uint32_t sample_rate;       // 22050
    uint32_t num_tracks;
    uint32_t num_phones;
    uint32_t num_word_entries;
    uint32_t num_word_spans;
    uint32_t num_lex_entries;
    uint32_t off_tracks;
    uint32_t off_adpcm;
    uint32_t off_phones;
    uint32_t off_word_entries;
    uint32_t off_word_spans;
    uint32_t off_lex_entries;
    uint32_t off_strings;
    uint32_t off_lex_phones;
    float mfcc_q_scale;
    float lmel_q_scale;
    uint8_t reserved[56];
};

struct TrackDesc {
    uint32_t adpcm_offset;
    uint32_t adpcm_bytes;
    uint32_t num_samples;
    int16_t init_predictor;
    uint8_t init_step_index;
    uint8_t pad;
    uint32_t reserved;
};

struct PhoneRec {
    uint8_t track_id;
    uint8_t phone_id;
    uint8_t prev_phone;
    uint8_t next_phone;
    uint8_t pos_in_word;
    uint8_t word_len_phones;
    uint16_t pad;
    uint32_t s0;
    uint32_t s1;
    float gap_after_ms;
    float conf;
    float rms;
    float rms_l_db;
    float rms_r_db;
    float f0_med;
    float f0_l;
    float f0_r;
    int8_t mfcc_l_q[12];
    int8_t mfcc_r_q[12];
    int8_t lmel_l_q[26];
    int8_t lmel_r_q[26];
};

struct WordEntry {
    uint32_t str_offset;
    uint32_t span_start;
    uint32_t span_count;
};

struct WordSpan {
    uint32_t first_phone_idx;
    uint16_t phone_count;
    uint16_t flags;
    uint32_t s0;
    uint32_t s1;
};

struct LexEntry {
    uint32_t str_offset;
    uint32_t phones_offset;
    uint16_t phone_count;
    uint16_t pad;
};

#pragma pack(pop)

static_assert(sizeof(JVOXHeader) == 128, "JVOXHeader must be 128 bytes");
static_assert(sizeof(TrackDesc) == 20, "TrackDesc must be 20 bytes");
static_assert(sizeof(PhoneRec) == 124, "PhoneRec must be 124 bytes");
static_assert(sizeof(WordEntry) == 12, "WordEntry must be 12 bytes");
static_assert(sizeof(WordSpan) == 16, "WordSpan must be 16 bytes");
static_assert(sizeof(LexEntry) == 12, "LexEntry must be 12 bytes");

} // namespace vox

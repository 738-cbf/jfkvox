#pragma once

#include "vox_format.h"

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace vox {

class VoxEngine {
public:
    enum class TraceStage { Tokenizer, Lexicon, Rules, PhoneIndex, WordSpans, Pcm };
    // The range is measured in UTF-8 bytes. PCM events carry a zero-based track ID.
    using Trace = void (*)(TraceStage stage, size_t start, size_t end, int detail);

    VoxEngine() = default;
    ~VoxEngine() = default;

    // Loads and decodes a JVOX v1 corpus file into RAM and builds n-gram index.
    // Returns false and populates err_out on failure.
    bool load(const std::string& corpus_path, std::string& err_out);

    // Loads a packed corpus from memory without retaining the input buffer.
    bool load(const uint8_t* data, size_t file_size, std::string& err_out);

    // Thread-safe after load(). Returns mono PCM at sampleRate().
    bool synthesizeSamples(
        const std::string& text,
        bool use_verbatim,
        std::vector<float>& samples,
        std::string& err_out,
        Trace trace = nullptr
    ) const;

    // Clears all loaded corpus memory.
    void reset();

    bool isLoaded() const { return loaded_; }
    uint32_t sampleRate() const { return header_.sample_rate; }
    uint32_t numTracks() const { return header_.num_tracks; }
    uint32_t numPhones() const { return header_.num_phones; }
    uint32_t numWordEntries() const { return header_.num_word_entries; }
    uint32_t numLexEntries() const { return header_.num_lex_entries; }

    // Thread-safe after load(). Synthesizes text to out_wav_path atomically.
    // If use_verbatim is true, exact corpus words get a -6.5 bonus and use WordSpan s0..s1.
    // If use_verbatim is false, enforces strict Approach C pure-synth anti-cheat rule.
    // Sets dur_ms_out to rendered WAV duration in ms.
    bool synthesize(
        const std::string& text,
        const std::string& out_wav_path,
        bool use_verbatim,
        int32_t& dur_ms_out,
        std::string& err_out,
        bool stereo = false
    ) const;

private:
    struct Token {
        std::string word;      // uppercase letters only
        float pause_after_ms;  // 0, 110, or 180
        size_t start;
        size_t end;
    };

    struct PhoneMeta {
        uint32_t word_entry_idx; // index into word_entries_, or UINT32_MAX if none
        uint32_t span_uid;       // global unique corpus WordSpan index, or UINT32_MAX
    };

    struct SelectedUnit {
        uint32_t sid;          // first phone index in phones_
        uint16_t phone_len;    // number of corpus phones in this unit
        uint8_t track_id;
        uint32_t s0;           // sample start in track
        uint32_t s1;           // sample end in track
        float pause_after_ms;  // punctuation pause after this unit (0 if none)
        bool is_verbatim;
        size_t first_token;
        size_t last_token;
    };

    struct Candidate {
        uint16_t t0;           // start index in target_phones
        uint16_t target_len;   // length in target_phones
        uint32_t sid;          // first phone index in phones_
        uint16_t phone_len;    // number of corpus phones
        uint32_t s0;           // sample start in track
        uint32_t s1;           // sample end in track
        float target_cost;
        bool is_verbatim;
    };

    struct DpNode {
        Candidate cand;
        int32_t prev_nid;      // -1 for start
        float total_cost;
    };

    // Packing helper for 1..4 phone n-gram lookup
    static inline uint64_t packNgram(const uint8_t* p, int len) {
        uint64_t key = static_cast<uint64_t>(len) << 32;
        for (int i = 0; i < len; ++i) {
            key |= static_cast<uint64_t>(p[i]) << (i * 8);
        }
        return key;
    }

    bool decodeAdpcmTrack(
        const uint8_t* file_data,
        size_t file_size,
        const TrackDesc& td,
        std::vector<int16_t>& out_pcm,
        std::string& err_out
    ) const;

    std::vector<Token> tokenize(const std::string& text) const;
    void appendWordPhones(const Token& token, std::vector<uint8_t>& out_phones, Trace trace) const;
    void g2pFallback(const std::string& word, std::vector<uint8_t>& out_phones) const;

    int32_t findWordEntry(const std::string& word) const;
    int32_t findLexEntry(const std::string& word) const;

    float contextCost(uint8_t actual, uint8_t expected) const;
    bool isFullWordCheat(
        uint32_t sid,
        uint16_t len,
        const std::vector<int32_t>& target_word_entry_idxs,
        int t0,
        int target_len
    ) const;

    float computeTargetCost(
        uint32_t sid,
        uint16_t phone_len,
        const std::vector<uint8_t>& target_phones,
        const std::vector<int32_t>& target_word_idxs,
        const std::vector<float>& pause_after,
        int t0,
        int target_len,
        bool is_verbatim
    ) const;

    float computeJoinCost(uint32_t prev_end_id, uint32_t cur_start_id) const;

    bool viterbiSelect(
        const std::vector<Token>& tokens,
        bool use_verbatim,
        std::vector<SelectedUnit>& out_units,
        Trace trace
    ) const;

    std::vector<float> renderWaveform(
        const std::vector<SelectedUnit>& units,
        const std::vector<Token>& tokens,
        Trace trace
    ) const;

    bool writeWavAtomic(
        const std::string& out_wav_path,
        const std::vector<float>& samples,
        int32_t& dur_ms_out,
        std::string& err_out,
        bool stereo = false
    ) const;

    bool loaded_ = false;
    JVOXHeader header_{};
    float mfcc_q_scale_ = 1.0f;
    float lmel_q_scale_ = 1.0f;

    std::vector<std::vector<int16_t>> tracks_;
    std::vector<PhoneRec> phones_;
    std::vector<PhoneMeta> phone_meta_;
    std::vector<WordEntry> word_entries_;
    std::vector<WordSpan> word_spans_;
    std::vector<LexEntry> lex_entries_;
    std::vector<uint8_t> strings_;
    std::vector<uint8_t> lex_phones_;

    // Fast n-gram index (length 1..4) -> list of starting phone indices
    std::unordered_map<uint64_t, std::vector<uint32_t>> ngram_index_;
    // Median duration per phone (ms)
    float med_dur_ms_[kNumPhonesTotal]{};
    // Per-phone duration cache for fallback if an n-gram is empty
    std::vector<uint32_t> best_single_phone_;
};

} // namespace vox

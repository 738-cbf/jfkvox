"""
Build and self-verify the JVOX v1 binary speech corpus packer (`docs/vox_corpus.bin`).

Reuses the 8 pure-JFK recordings / 11 verified speech segments, WAV2VEC2_ASR_BASE_960H
forced alignment, DP grapheme-to-phone alignment, and STFT spectral-flux boundary
refinement from approach_c/build_phone_index.py.

Audio conditioning:
  - 22050 Hz mono float
  - DC removal
  - 2nd-order zero-phase Butterworth HP @ 98 Hz + LP @ 4400 Hz
  - -2.5 dBFS peak ceiling
  - Closed-loop standard DVI/IMA-ADPCM (4-bit, low nibble first, high nibble second)

Binary layout (little-endian, #pragma pack(push, 1)):
  - JVOXHeader (128 bytes): <4sIIIIIIIIIIIIIIIff56s
  - TrackDesc  ( 20 bytes): <IIIhBBI
  - ADPCM blob (raw bytes, referenced relative to off_adpcm)
  - PhoneRec   (124 bytes): <BBBBBBHIIffffffff12b12b26b26b
  - WordEntry  ( 12 bytes): <III  (sorted ascending ASCII uppercase)
  - WordSpan   ( 16 bytes): <IHHII
  - LexEntry   ( 12 bytes): <IIHH (sorted ascending ASCII uppercase)
  - Strings    (NUL-terminated ASCII uppercase blob, referenced rel. to off_strings)
  - LexPhones  (uint8 phone IDs 0..38 blob, referenced rel. to off_lex_phones)
"""

import math
import os
import re
import struct
import sys
import time
import wave
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import scipy.fftpack
import scipy.signal as sig
import torch
import torchaudio

# Paths
SRC_DIR = Path(__file__).resolve().parent
OUT_BIN = SRC_DIR.parent / "docs" / "vox_corpus.bin"
APPROACH_C_DIR = Path(os.environ.get("VOX_APPROACH_C_DIR", "approach_c"))
UPLOAD_DIR = Path(os.environ.get("VOX_RECORDINGS_DIR", "recordings"))

sys.path.insert(0, str(SRC_DIR))
sys.path.insert(0, str(APPROACH_C_DIR))
import arpabet_lexicon as ac_lex  # noqa: E402
import curated_lexicon as cur_lex  # noqa: E402

# Binary struct formats & strict size checks
HDR_FMT = "<4sIIIIIIIIIIIIIIIff56s"
TRACK_FMT = "<IIIhBBI"
PHONE_FMT = "<BBBBBBHIIffffffff12b12b26b26b"
WORD_ENTRY_FMT = "<III"
WORD_SPAN_FMT = "<IHHII"
LEX_ENTRY_FMT = "<IIHH"

assert struct.calcsize(HDR_FMT) == 128, f"Header size {struct.calcsize(HDR_FMT)} != 128"
assert struct.calcsize(TRACK_FMT) == 20, f"TrackDesc size {struct.calcsize(TRACK_FMT)} != 20"
assert struct.calcsize(PHONE_FMT) == 124, f"PhoneRec size {struct.calcsize(PHONE_FMT)} != 124"
assert struct.calcsize(WORD_ENTRY_FMT) == 12, f"WordEntry size {struct.calcsize(WORD_ENTRY_FMT)} != 12"
assert struct.calcsize(WORD_SPAN_FMT) == 16, f"WordSpan size {struct.calcsize(WORD_SPAN_FMT)} != 16"
assert struct.calcsize(LEX_ENTRY_FMT) == 12, f"LexEntry size {struct.calcsize(LEX_ENTRY_FMT)} != 12"

# Exact phone ID mapping (0..38 alphabetical, 39 = SIL)
EXPECTED_PHONES = [
    "AA", "AE", "AH", "AO", "AW", "AY",
    "B", "CH", "D", "DH", "EH", "ER", "EY",
    "F", "G", "HH", "IH", "IY", "JH", "K",
    "L", "M", "N", "NG", "OW", "OY", "P",
    "R", "S", "SH", "T", "TH", "UH", "UW",
    "V", "W", "Y", "Z", "ZH",
]
assert cur_lex.ALL_PHONES == EXPECTED_PHONES, "ALL_PHONES order mismatch"
assert sorted(ac_lex.ALL_PHONES) == EXPECTED_PHONES, "approach_c ALL_PHONES order mismatch"
PHONE_TO_ID = cur_lex.PHONE_TO_ID
SIL_ID = 39

# Audio / feature parameters
SR = 22050
HP_HZ = 98.0
LP_HZ = 4400.0
TARGET_PEAK = 10.0 ** (-2.5 / 20.0)  # -2.5 dBFS = 0.749894

STFT_WIN = 441   # 20 ms
STFT_HOP = 110   # ~5 ms
STFT_NFFT = 512
N_MELS = 26
N_MFCC = 13      # C0..C12 (store C1..C12)
SIL_GAP_MS = 50.0  # prev_phone/next_phone = SIL when gap_ms > 50 ms

# Standard DVI/IMA-ADPCM tables
IMA_STEP_TABLE = (
    7, 8, 9, 10, 11, 12, 13, 14, 16, 17,
    19, 21, 23, 25, 28, 31, 34, 37, 41, 45,
    50, 55, 60, 66, 73, 80, 88, 97, 107, 118,
    130, 143, 157, 173, 190, 209, 230, 253, 279, 307,
    337, 371, 408, 449, 494, 544, 598, 658, 724, 796,
    876, 963, 1060, 1166, 1282, 1411, 1552, 1707, 1878, 2066,
    2272, 2499, 2749, 3024, 3327, 3660, 4026, 4428, 4871, 5358,
    5894, 6484, 7132, 7845, 8630, 9493, 10442, 11487, 12635, 13899,
    15289, 16818, 18500, 20350, 22385, 24623, 27086, 29794, 32767,
)
IMA_INDEX_TABLE = (-1, -1, -1, -1, 2, 4, 6, 8, -1, -1, -1, -1, 2, 4, 6, 8)

# Verified verbatim pure-JFK speech segments (strictly skipping uploaded_media_3_1798242353568.wav!)
SEGMENTS = [
    (
        "c0_orig",
        "uploaded_media_1798239242996.wav",
        0.00, 24.60,
        "LET EVERY NATION KNOW WHETHER IT WISHES US WELL OR ILL "
        "THAT WE SHALL PAY ANY PRICE BEAR ANY BURDEN MEET ANY HARDSHIP "
        "SUPPORT ANY FRIEND OPPOSE ANY FOE TO ASSURE THE SURVIVAL AND THE SUCCESS OF LIBERTY",
    ),
    (
        "c1_ask_a",
        "uploaded_media_0_1798242353568.wav",
        0.00, 10.00,
        "SO MY FELLOW AMERICANS ASK NOT WHAT YOUR COUNTRY CAN DO FOR YOU "
        "ASK WHAT YOU CAN DO FOR YOUR COUNTRY",
    ),
    (
        "c1_ask_b",
        "uploaded_media_0_1798242353568.wav",
        17.65, 29.30,
        "MY FELLOW CITIZENS OF THE WORLD ASK NOT WHAT AMERICA WILL DO FOR YOU "
        "BUT WHAT TOGETHER WE CAN DO FOR THE FREEDOM OF MAN",
    ),
    (
        "c2_harm",
        "uploaded_media_1_1798242353568.wav",
        0.00, 18.10,
        "WE ARE ANXIOUS TO LIVE IN HARMONY WITH THE RUSSIAN PEOPLE "
        "BUT WE SEEK NO CONQUESTS NO SATELLITES NO RICHES "
        "BUT WE SEEK ONLY THE DAY WHEN NATION SHALL NOT LIFT UP SWORD "
        "AGAINST NATION NEITHER SHALL THEY LEARN WAR ANYMORE",
    ),
    (
        "c4_moon",
        "uploaded_media_2_1798242353568.wav",
        0.00, 68.55,
        "I BELIEVE THAT THIS NATION SHOULD COMMIT ITSELF TO ACHIEVING THE GOAL "
        "BEFORE THIS DECADE IS OUT OF LANDING A MAN ON THE MOON AND RETURNING HIM SAFELY TO THE EARTH "
        "NO SINGLE SPACE PROJECT IN THIS PERIOD WILL BE MORE IMPRESSIVE TO MANKIND "
        "OR MORE IMPORTANT FOR THE LONG RANGE EXPLORATION OF SPACE "
        "AND NONE WILL BE SO DIFFICULT OR EXPENSIVE TO ACCOMPLISH "
        "WE PROPOSE TO ACCELERATE THE DEVELOPMENT OF THE APPROPRIATE LUNAR SPACECRAFT "
        "WE PROPOSE TO DEVELOP ALTERNATE LIQUID AND SOLID FUEL BOOSTERS "
        "MUCH LARGER THAN ANY NOW BEING DEVELOPED UNTIL CERTAIN WHICH IS SUPERIOR "
        "WE PROPOSE ADDITIONAL FUNDS FOR OTHER ENGINE DEVELOPMENT "
        "AND FOR UNMANNED EXPLORATIONS EXPLORATIONS WHICH ARE PARTICULARLY IMPORTANT "
        "FOR ONE PURPOSE WHICH THIS NATION WILL NEVER OVERLOOK "
        "THE SURVIVAL OF THE MAN WHO FIRST MAKES THIS DARING FLIGHT "
        "BUT IN A VERY REAL SENSE IT WILL NOT BE ONE MAN GOING TO THE MOON "
        "WE MAKE THIS JUDGMENT AFFIRMATIVELY IT WILL BE AN ENTIRE NATION",
    ),
    (
        "c5_srep",
        "uploaded_media_4_1798242353568.wav",
        0.00, 49.30,
        "TO OUR SISTER REPUBLICS SOUTH OF OUR BORDER WE OFFER A SPECIAL PLEDGE "
        "TO CONVERT OUR GOOD WORDS INTO GOOD DEEDS IN A NEW ALLIANCE FOR PROGRESS "
        "TO ASSIST FREE MEN AND FREE GOVERNMENTS IN CASTING OFF THE CHAINS OF POVERTY "
        "BUT THIS PEACEFUL REVOLUTION OF HOPE CANNOT BECOME THE PREY OF HOSTILE POWERS "
        "LET ALL OUR NEIGHBORS KNOW THAT WE SHALL JOIN WITH THEM TO OPPOSE AGGRESSION "
        "OR SUBVERSION ANYWHERE IN THE AMERICAS "
        "AND LET EVERY OTHER POWER KNOW THAT THIS HEMISPHERE INTENDS TO REMAIN "
        "THE MASTER OF ITS OWN HOUSE",
    ),
    (
        "c6_heir",
        "uploaded_media_5_1798242353568.wav",
        0.00, 52.20,
        "WE DARE NOT FORGET TODAY THAT WE ARE THE HEIRS OF THAT FIRST REVOLUTION "
        "LET THE WORD GO FORTH FROM THIS TIME AND PLACE TO FRIEND AND FOE ALIKE "
        "THAT THE TORCH HAS BEEN PASSED TO A NEW GENERATION OF AMERICANS "
        "BORN IN THIS CENTURY TEMPERED BY WAR DISCIPLINED BY A HARD AND BITTER PEACE "
        "PROUD OF OUR ANCIENT HERITAGE AND UNWILLING TO WITNESS OR PERMIT "
        "THE SLOW UNDOING OF THOSE HUMAN RIGHTS TO WHICH THIS NATION HAS ALWAYS BEEN COMMITTED "
        "AND TO WHICH WE ARE COMMITTED TODAY AT HOME AND AROUND THE WORLD",
    ),
    (
        "c7_nego",
        "uploaded_media_6_1798242353568.wav",
        0.00, 5.58,
        "LET US NEVER NEGOTIATE OUT OF FEAR BUT LET US NEVER FEAR TO NEGOTIATE",
    ),
    (
        "c8_hand_a",
        "uploaded_media_7_1798242353568.wav",
        0.00, 87.90,
        "IN YOUR HANDS MY FELLOW CITIZENS MORE THAN MINE WILL REST THE FINAL SUCCESS OR FAILURE OF OUR COURSE "
        "SINCE THIS COUNTRY WAS FOUNDED EACH GENERATION OF AMERICANS HAS BEEN SUMMONED "
        "TO GIVE TESTIMONY TO ITS NATIONAL LOYALTY "
        "THE GRAVES OF YOUNG AMERICANS WHO ANSWERED THE CALL TO SERVICE SURROUND THE GLOBE "
        "NOW THE TRUMPET SUMMONS US AGAIN NOT AS A CALL TO BEAR ARMS THOUGH ARMS WE NEED "
        "NOT AS A CALL TO BATTLE THOUGH EMBATTLED WE ARE "
        "BUT A CALL TO BEAR THE BURDEN OF A LONG TWILIGHT STRUGGLE YEAR IN AND YEAR OUT "
        "REJOICING IN HOPE PATIENT IN TRIBULATION "
        "A STRUGGLE AGAINST THE COMMON ENEMIES OF MAN TYRANNY POVERTY DISEASE AND WAR ITSELF "
        "CAN WE FORGE AGAINST THESE ENEMIES A GRAND AND GLOBAL ALLIANCE "
        "NORTH AND SOUTH EAST AND WEST THAT CAN ASSURE A MORE FRUITFUL LIFE FOR ALL MANKIND "
        "WILL YOU JOIN IN THAT HISTORIC EFFORT",
    ),
    (
        "c8_hand_b",
        "uploaded_media_7_1798242353568.wav",
        94.55, 111.75,
        "IN THE LONG HISTORY OF THE WORLD ONLY A FEW GENERATIONS HAVE BEEN GRANTED "
        "THE ROLE OF DEFENDING FREEDOM IN ITS HOUR OF MAXIMUM DANGER "
        "I DO NOT SHRINK FROM THIS RESPONSIBILITY I WELCOME IT",
    ),
    (
        "c8_hand_c",
        "uploaded_media_7_1798242353568.wav",
        117.05, 142.05,
        "I DO NOT BELIEVE THAT ANY OF US WOULD EXCHANGE PLACES WITH ANY OTHER PEOPLE "
        "OR ANY OTHER GENERATION "
        "THE ENERGY THE FAITH THE DEVOTION WHICH WE BRING TO THIS ENDEAVOR "
        "WILL LIGHT OUR COUNTRY AND ALL WHO SERVE IT "
        "AND THE GLOW FROM THAT FIRE CAN TRULY LIGHT THE WORLD",
    ),
]


def load_raw_mono(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as w:
        sr = w.getframerate()
        sw = w.getsampwidth()
        ch = w.getnchannels()
        raw = w.readframes(w.getnframes())
    if sw == 1:
        x = (np.frombuffer(raw, dtype=np.uint8).astype(np.float64) - 128.0) / 128.0
    elif sw == 2:
        x = np.frombuffer(raw, dtype=np.int16).astype(np.float64) / 32768.0
    else:
        raise ValueError(f"Unsupported sample width={sw}")
    if ch > 1:
        x = x.reshape(-1, ch).mean(axis=1)
    if sr != SR:
        g = math.gcd(sr, SR)
        x = sig.resample_poly(x, SR // g, sr // g)
    return x


def condition_signal(x: np.ndarray, lp_hz: float = LP_HZ) -> np.ndarray:
    y = x - np.mean(x)
    sos_hp = sig.butter(2, HP_HZ, btype="highpass", fs=SR, output="sos")
    sos_lp = sig.butter(2, lp_hz, btype="lowpass", fs=SR, output="sos")
    y = sig.sosfiltfilt(sos_hp, y)
    y = sig.sosfiltfilt(sos_lp, y)
    pk = float(np.max(np.abs(y)) + 1e-12)
    return y * (TARGET_PEAK / pk)


def make_mel_filterbank(
    n_mels: int = N_MELS,
    nfft: int = STFT_NFFT,
    fmin: float = 95.0,
    fmax: float = LP_HZ,
) -> np.ndarray:
    def hz2mel(f):
        return 2595.0 * np.log10(1.0 + f / 700.0)

    def mel2hz(m):
        return 700.0 * (10.0 ** (m / 2595.0) - 1.0)

    mels = np.linspace(hz2mel(fmin), hz2mel(fmax), n_mels + 2)
    hz = mel2hz(mels)
    bins = np.floor((nfft + 1) * hz / SR).astype(int)
    fb = np.zeros((n_mels, nfft // 2 + 1), dtype=np.float64)
    for m in range(1, n_mels + 1):
        f0, f1, f2 = bins[m - 1], bins[m], bins[m + 1]
        if f1 > f0:
            fb[m - 1, f0:f1] = (np.arange(f0, f1) - f0) / (f1 - f0)
        if f2 > f1:
            fb[m - 1, f1:f2] = (f2 - np.arange(f1, f2)) / (f2 - f1)
    area = np.maximum(fb.sum(axis=1, keepdims=True), 1e-8)
    fb /= area
    return fb


MEL_FB = make_mel_filterbank()


def compute_features(x: np.ndarray) -> Dict[str, np.ndarray]:
    n_frames = max(1, (len(x) - STFT_WIN) // STFT_HOP + 1)
    win = np.hanning(STFT_WIN)
    mags = np.empty((n_frames, STFT_NFFT // 2 + 1), dtype=np.float64)
    rms = np.empty(n_frames, dtype=np.float64)
    zcr = np.empty(n_frames, dtype=np.float64)

    for i in range(n_frames):
        s0 = i * STFT_HOP
        fr = x[s0 : s0 + STFT_WIN]
        if len(fr) < STFT_WIN:
            fr = np.pad(fr, (0, STFT_WIN - len(fr)))
        rms[i] = math.sqrt(float(np.mean(fr * fr)) + 1e-18)
        zcr[i] = float(np.mean(np.abs(np.diff(np.signbit(fr)))))
        mags[i] = np.abs(np.fft.rfft(fr * win, n=STFT_NFFT))

    pow_spec = mags * mags
    mel_e = np.maximum(pow_spec @ MEL_FB.T, 1e-12)
    log_mel = np.log(mel_e)
    mfcc_all = scipy.fftpack.dct(log_mel, type=2, axis=1, norm="ortho")
    mfcc = mfcc_all[:, 1:N_MFCC]  # C1..C12

    diff = np.diff(mags, axis=0, prepend=mags[:1])
    flux = np.sqrt(np.sum(diff * diff, axis=1))
    flux = np.convolve(flux, np.array([0.2, 0.6, 0.2]), mode="same")

    lm_diff = np.diff(log_mel, axis=0, prepend=log_mel[:1])
    lm_flux = np.sqrt(np.sum(lm_diff * lm_diff, axis=1))
    lm_flux = np.convolve(lm_flux, np.array([0.2, 0.6, 0.2]), mode="same")

    f0 = np.zeros(n_frames, dtype=np.float64)
    voicing = np.zeros(n_frames, dtype=np.float64)
    f0_win = 620
    lag_min = int(SR / 280.0)
    lag_max = int(SR / 70.0)
    global_rms_thr = max(0.015, float(np.percentile(rms, 30)) * 1.1)

    for i in range(n_frames):
        if rms[i] < global_rms_thr:
            continue
        center = i * STFT_HOP + STFT_WIN // 2
        a0 = max(0, center - f0_win // 2)
        a1 = min(len(x), a0 + f0_win)
        fr = x[a0:a1]
        if len(fr) < lag_max + 20:
            continue
        fr = fr - np.mean(fr)
        nfft_ac = 1024
        sp = np.fft.rfft(fr, n=nfft_ac)
        ac = np.fft.irfft(sp * np.conj(sp), n=nfft_ac)
        ac0 = ac[0]
        if ac0 < 1e-8:
            continue
        ac_norm = ac[lag_min : lag_max + 1] / ac0
        pk_rel = int(np.argmax(ac_norm))
        pk_val = float(ac_norm[pk_rel])
        voicing[i] = pk_val
        if pk_val >= 0.42 and zcr[i] < 0.28:
            lag = lag_min + pk_rel
            if 0 < pk_rel < len(ac_norm) - 1:
                y0, y1, y2 = ac_norm[pk_rel - 1], ac_norm[pk_rel], ac_norm[pk_rel + 1]
                denom = y0 - 2.0 * y1 + y2
                if abs(denom) > 1e-8:
                    lag = lag + 0.5 * (y0 - y2) / denom
            if lag > 0:
                f0[i] = SR / lag

    return {
        "log_mel": log_mel,
        "mfcc": mfcc,
        "flux": flux,
        "lm_flux": lm_flux,
        "rms": rms,
        "zcr": zcr,
        "f0": f0,
        "voicing": voicing,
    }


def sample_to_frame(s: int, n_frames: int) -> int:
    return max(0, min(n_frames - 1, int(round((s - STFT_WIN * 0.5) / STFT_HOP))))


def frame_to_sample(f: int) -> int:
    return int(round(f * STFT_HOP + STFT_WIN * 0.5))


def refine_word_edges(
    x: np.ndarray,
    feats: Dict[str, np.ndarray],
    raw_i0: int,
    raw_i1: int,
    prev_end: int,
    next_start: int,
) -> Tuple[int, int]:
    lead_lim = max(prev_end, raw_i0 - int(SR * 0.045))
    tail_lim = min(next_start, raw_i1 + int(SR * 0.055))
    if raw_i0 > prev_end:
        lead_lim = max((prev_end + raw_i0) // 2, lead_lim)
    if next_start > raw_i1:
        tail_lim = min((raw_i1 + next_start) // 2, tail_lim)
    lead_lim = max(0, lead_lim)
    tail_lim = min(len(x), tail_lim)

    n_f = len(feats["rms"])
    f0 = sample_to_frame(lead_lim, n_f)
    f1 = sample_to_frame(tail_lim, n_f)
    if f1 <= f0 + 2:
        return max(0, raw_i0), min(len(x), raw_i1)

    rms_seg = feats["rms"][f0 : f1 + 1]
    pk = float(np.max(rms_seg))
    if pk < 1e-4:
        return max(0, raw_i0), min(len(x), raw_i1)
    thr = max(0.010, pk * 0.075)
    active = np.where(rms_seg >= thr)[0]
    if len(active) == 0:
        return max(0, raw_i0), min(len(x), raw_i1)

    pad_s = int(SR * 0.010)
    a0 = max(lead_lim, frame_to_sample(f0 + int(active[0])) - pad_s)
    a1 = min(tail_lim, frame_to_sample(f0 + int(active[-1])) + pad_s)
    if a1 - a0 < int(SR * 0.035):
        return max(0, raw_i0), min(len(x), raw_i1)
    return max(0, a0), min(len(x), a1)


def refine_internal_boundaries(
    phones: List[str],
    spans: List[Tuple[int, int]],
    word_a0: int,
    word_a1: int,
    feats: Dict[str, np.ndarray],
    n_seg: int,
) -> List[Tuple[int, int]]:
    n_p = len(phones)
    if n_p == 1:
        return [(word_a0, word_a1)]

    bounds = [word_a0]
    for k in range(n_p - 1):
        bounds.append((spans[k][1] + spans[k + 1][0]) // 2)
    bounds.append(word_a1)

    n_f = len(feats["flux"])
    flux = feats["flux"]
    lm_flux = feats["lm_flux"]
    rms = feats["rms"]
    zcr = feats["zcr"]
    d_rms = np.abs(np.diff(np.log(rms + 1e-4), prepend=np.log(rms[0] + 1e-4)))
    d_zcr = np.abs(np.diff(zcr, prepend=zcr[0]))

    def min_len_s(ph: str) -> int:
        if ph in ac_lex.VOWELS:
            return int(round(0.028 * SR))
        if ph in ac_lex.STOPS:
            return int(round(0.018 * SR))
        return int(round(0.020 * SR))

    for k in range(1, n_p):
        lo = bounds[k - 1] + min_len_s(phones[k - 1])
        hi = bounds[n_p] - sum(min_len_s(p) for p in phones[k:])
        if lo <= hi:
            bounds[k] = max(lo, min(hi, bounds[k]))
        else:
            tot_w = word_a1 - word_a0
            return [
                (word_a0 + int(tot_w * j / n_p), word_a0 + int(tot_w * (j + 1) / n_p))
                for j in range(n_p)
            ]

    win_s = int(round(0.025 * SR))
    for k in range(1, n_p):
        p_l, p_r = phones[k - 1], phones[k]
        lo_s = max(bounds[k - 1] + min_len_s(p_l), bounds[k] - win_s)
        hi_s = min(bounds[k + 1] - min_len_s(p_r), bounds[k] + win_s)
        if hi_s <= lo_s + STFT_HOP:
            continue
        fl = sample_to_frame(lo_s, n_f)
        fh = sample_to_frame(hi_s, n_f)
        if fh <= fl:
            continue

        s_flux = flux[fl : fh + 1] / (float(np.max(flux[fl : fh + 1])) + 1e-8)
        s_lm = lm_flux[fl : fh + 1] / (float(np.max(lm_flux[fl : fh + 1])) + 1e-8)
        s_rms = d_rms[fl : fh + 1] / (float(np.max(d_rms[fl : fh + 1])) + 1e-8)
        s_zcr = d_zcr[fl : fh + 1] / (float(np.max(d_zcr[fl : fh + 1])) + 1e-8)

        orig_f = sample_to_frame(bounds[k], n_f)
        idx_arr = np.arange(fl, fh + 1)
        prior = np.exp(-0.5 * ((idx_arr - orig_f) / 3.5) ** 2)

        l_obs = p_l in (ac_lex.FRICATIVES | ac_lex.STOPS | ac_lex.AFFRICATES)
        r_obs = p_r in (ac_lex.FRICATIVES | ac_lex.STOPS | ac_lex.AFFRICATES)
        if l_obs != r_obs:
            sc = 0.35 * s_flux + 0.35 * s_lm + 0.25 * s_rms + 0.25 * s_zcr + 0.40 * prior
        else:
            sc = 0.40 * s_flux + 0.45 * s_lm + 0.15 * s_zcr + 0.45 * prior

        best_f = fl + int(np.argmax(sc))
        bounds[k] = max(lo_s, min(hi_s, frame_to_sample(best_f)))

    return [(max(0, bounds[k]), min(n_seg, bounds[k + 1])) for k in range(n_p)]


def ima_adpcm_encode(pcm: np.ndarray) -> Tuple[bytes, int, int]:
    """
    Closed-loop standard DVI/IMA-ADPCM encoder.
    pcm[0] = init_predictor; pcm[1..N-1] packed 2 nibbles/byte, low nibble first.
    Returns (encoded_bytes, init_predictor, init_step_index).
    """
    n = len(pcm)
    if n <= 0:
        raise ValueError("Empty PCM track")
    init_pred = int(pcm[0])
    # Pick initial step index matching the opening sample delta so tracks
    # that begin mid-utterance (e.g. c8_hand_c) avoid startup slope overload.
    init_step_idx = 0
    if n > 1:
        d0 = abs(int(pcm[1]) - init_pred)
        while init_step_idx < 88 and IMA_STEP_TABLE[init_step_idx] < d0:
            init_step_idx += 1
    if n == 1:
        return b"", init_pred, init_step_idx

    step_tbl = IMA_STEP_TABLE
    idx_tbl = IMA_INDEX_TABLE
    pred = init_pred
    step_idx = init_step_idx

    out = bytearray(n // 2)
    out_pos = 0
    have_low = False
    cur_byte = 0

    for sample in pcm[1:].tolist():
        diff = sample - pred
        nibble = 0
        if diff < 0:
            nibble = 8
            diff = -diff
        step = step_tbl[step_idx]
        if diff >= step:
            nibble |= 4
            diff -= step
        s2 = step >> 1
        if diff >= s2:
            nibble |= 2
            diff -= s2
        s4 = step >> 2
        if diff >= s4:
            nibble |= 1

        # Closed-loop predictor update (exact match with standard decoder)
        diffq = step >> 3
        if nibble & 4:
            diffq += step
        if nibble & 2:
            diffq += s2
        if nibble & 1:
            diffq += s4
        if nibble & 8:
            pred -= diffq
        else:
            pred += diffq
        if pred > 32767:
            pred = 32767
        elif pred < -32768:
            pred = -32768

        step_idx += idx_tbl[nibble]
        if step_idx < 0:
            step_idx = 0
        elif step_idx > 88:
            step_idx = 88

        if not have_low:
            cur_byte = nibble
            have_low = True
        else:
            out[out_pos] = cur_byte | (nibble << 4)
            out_pos += 1
            have_low = False

    if have_low:
        out[out_pos] = cur_byte
        out_pos += 1

    assert out_pos == len(out)
    return bytes(out), init_pred, init_step_idx


def ima_adpcm_decode(data: bytes, num_samples: int, init_pred: int, init_step_idx: int) -> np.ndarray:
    """Standard DVI/IMA-ADPCM decoder (low nibble first, high nibble second)."""
    out = np.empty(num_samples, dtype=np.int16)
    out[0] = init_pred
    if num_samples == 1:
        return out

    step_tbl = IMA_STEP_TABLE
    idx_tbl = IMA_INDEX_TABLE
    pred = init_pred
    step_idx = init_step_idx
    si = 1

    for b in data:
        # Low nibble
        nibble = b & 0x0F
        step = step_tbl[step_idx]
        diffq = step >> 3
        if nibble & 4:
            diffq += step
        if nibble & 2:
            diffq += step >> 1
        if nibble & 1:
            diffq += step >> 2
        pred = pred - diffq if (nibble & 8) else pred + diffq
        if pred > 32767:
            pred = 32767
        elif pred < -32768:
            pred = -32768
        step_idx += idx_tbl[nibble]
        if step_idx < 0:
            step_idx = 0
        elif step_idx > 88:
            step_idx = 88
        out[si] = pred
        si += 1
        if si >= num_samples:
            break

        # High nibble
        nibble = (b >> 4) & 0x0F
        step = step_tbl[step_idx]
        diffq = step >> 3
        if nibble & 4:
            diffq += step
        if nibble & 2:
            diffq += step >> 1
        if nibble & 1:
            diffq += step >> 2
        pred = pred - diffq if (nibble & 8) else pred + diffq
        if pred > 32767:
            pred = 32767
        elif pred < -32768:
            pred = -32768
        step_idx += idx_tbl[nibble]
        if step_idx < 0:
            step_idx = 0
        elif step_idx > 88:
            step_idx = 88
        out[si] = pred
        si += 1
        if si >= num_samples:
            break

    return out


def compute_snr_db(orig: np.ndarray, decoded: np.ndarray) -> float:
    x = orig.astype(np.float64)
    err = x - decoded.astype(np.float64)
    sig_pow = float(np.mean(x * x))
    err_pow = float(np.mean(err * err))
    if err_pow <= 0.0:
        return 999.0
    return 10.0 * math.log10(sig_pow / err_pow)


def align4(buf: bytearray) -> None:
    rem = len(buf) & 3
    if rem:
        buf.extend(b"\x00" * (4 - rem))


def measure_noise_floor_comparison(raw_cache: Dict[str, np.ndarray]) -> None:
    win = int(0.020 * SR)
    print("\nQuiet-gap noise floor comparison (8 pure-JFK source recordings):")
    for lp in (3600.0, 4000.0, 4400.0):
        p5s, p10s, hiss_s = [], [], []
        sos_bp = sig.butter(4, [3600.0, 4400.0], btype="bandpass", fs=SR, output="sos")
        for r in raw_cache.values():
            y = condition_signal(r, lp_hz=lp)
            nf = len(y) // win
            rms = np.sqrt(np.mean(y[: nf * win].reshape(nf, win) ** 2, axis=1) + 1e-18)
            db = 20.0 * np.log10(rms)
            p5s.append(float(np.percentile(db, 5)))
            p10s.append(float(np.percentile(db, 10)))
            yb = sig.sosfiltfilt(sos_bp, y)
            rmsb = np.sqrt(np.mean(yb[: nf * win].reshape(nf, win) ** 2, axis=1) + 1e-18)
            qmask = rms <= np.percentile(rms, 15)
            hiss_s.append(float(20.0 * np.log10(np.median(rmsb[qmask]) + 1e-18)))
        print(
            f"  LP={lp:4.0f} Hz | quiet p5={np.mean(p5s):6.2f} dBFS | "
            f"p10={np.mean(p10s):6.2f} dBFS | 3.6-4.4k quiet={np.mean(hiss_s):6.2f} dBFS"
        )


def verify_corpus_bin(path: Path, expected_pcms: List[np.ndarray]) -> None:
    print(f"\n=== Self-verifying {path} ===")
    blob = path.read_bytes()
    fsize = len(blob)
    assert fsize >= 128, "File smaller than header"

    hdr = struct.unpack_from(HDR_FMT, blob, 0)
    (
        magic, version, sample_rate,
        num_tracks, num_phones, num_word_entries, num_word_spans, num_lex_entries,
        off_tracks, off_adpcm, off_phones, off_word_entries, off_word_spans,
        off_lex_entries, off_strings, off_lex_phones,
        mfcc_q_scale, lmel_q_scale, reserved,
    ) = hdr

    assert magic == b"JVOX", f"Bad magic: {magic!r}"
    assert version == 1, f"Bad version: {version}"
    assert sample_rate == 22050, f"Bad sample_rate: {sample_rate}"
    assert reserved == b"\x00" * 56, "Header reserved bytes not zero"
    assert num_tracks == len(SEGMENTS) == len(expected_pcms), f"Unexpected track count: {num_tracks}"
    assert mfcc_q_scale > 0.0 and math.isfinite(mfcc_q_scale)
    assert lmel_q_scale > 0.0 and math.isfinite(lmel_q_scale)

    # Check every section lies strictly within file bounds
    assert off_tracks + num_tracks * 20 <= fsize
    assert off_adpcm <= fsize
    assert off_phones + num_phones * 124 <= fsize
    assert off_word_entries + num_word_entries * 12 <= fsize
    assert off_word_spans + num_word_spans * 16 <= fsize
    assert off_lex_entries + num_lex_entries * 12 <= fsize
    assert off_strings <= fsize
    assert off_lex_phones <= fsize

    # Verify Tracks + ADPCM round-trip SNR
    tracks = []
    snrs = []
    adpcm_end_max = 0
    for ti in range(num_tracks):
        t = struct.unpack_from(TRACK_FMT, blob, off_tracks + ti * 20)
        adpcm_off, adpcm_bytes, num_samples, init_pred, init_step_idx, pad, tres = t
        assert pad == 0 and tres == 0
        assert 0 <= init_step_idx <= 88
        abs_start = off_adpcm + adpcm_off
        abs_end = abs_start + adpcm_bytes
        assert abs_end <= fsize
        adpcm_end_max = max(adpcm_end_max, abs_end)
        exp_pcm = expected_pcms[ti]
        assert num_samples == len(exp_pcm)
        assert adpcm_bytes == (num_samples // 2), f"Track {ti} bytes {adpcm_bytes} != {num_samples // 2}"
        decoded = ima_adpcm_decode(blob[abs_start:abs_end], num_samples, init_pred, init_step_idx)
        assert int(decoded[0]) == int(exp_pcm[0]), f"Track {ti} init_predictor mismatch"
        snr = compute_snr_db(exp_pcm, decoded)
        assert snr > 29.0, f"Track {ti} ADPCM SNR too low: {snr:.2f} dB"
        snrs.append(snr)
        tracks.append(t)

    # Verify PhoneRec array
    phone_hist = [0] * 39
    parsed_phones = []
    prev_tid = -1
    prev_s1 = 0
    for pi in range(num_phones):
        rec = struct.unpack_from(PHONE_FMT, blob, off_phones + pi * 124)
        tid, pid, p_prev, p_next, pos_w, len_w, pad, s0, s1 = rec[:9]
        gap_after_ms, conf, rms, rms_l_db, rms_r_db, f0_med, f0_l, f0_r = rec[9:17]
        assert pad == 0
        assert 0 <= tid < num_tracks
        assert 0 <= pid <= 38
        assert 0 <= p_prev <= 39
        assert 0 <= p_next <= 39
        assert pos_w < len_w and len_w > 0
        n_samp = tracks[tid][2]
        assert 0 <= s0 < s1 <= n_samp, f"Phone {pi} bad span {s0}..{s1} / {n_samp}"
        if tid < prev_tid:
            raise AssertionError(f"Non-monotonic track_id at phone {pi}")
        if tid == prev_tid:
            assert s0 >= prev_s1, f"Overlap at phone {pi} (tid={tid}): {s0} < {prev_s1}"
        else:
            prev_tid = tid
        prev_s1 = s1
        assert math.isfinite(gap_after_ms) and gap_after_ms >= 0.0
        assert math.isfinite(conf) and math.isfinite(rms) and rms >= 0.0
        assert math.isfinite(rms_l_db) and math.isfinite(rms_r_db)
        assert math.isfinite(f0_med) and math.isfinite(f0_l) and math.isfinite(f0_r)
        # Quantized vectors clamped in [-127, 127]
        for qv in rec[17:]:
            assert -127 <= qv <= 127
        phone_hist[pid] += 1
        parsed_phones.append((tid, pid, s0, s1, gap_after_ms))

    present = sum(1 for c in phone_hist if c > 0)
    assert present == 39, f"Missing phones in PhoneRec: {present}/39"

    def read_cstr(str_off: int) -> str:
        abs_o = off_strings + str_off
        assert abs_o < fsize
        nul = blob.index(b"\x00", abs_o)
        assert nul <= off_lex_phones or abs_o >= off_lex_phones
        s = blob[abs_o:nul].decode("ascii")
        assert s and s.isalpha() and s == s.upper(), f"Bad string {s!r}"
        return s

    # Verify WordEntry & WordSpan
    prev_w = ""
    total_spans_seen = 0
    for wi in range(num_word_entries):
        str_off, sp_start, sp_count = struct.unpack_from(WORD_ENTRY_FMT, blob, off_word_entries + wi * 12)
        w = read_cstr(str_off)
        if prev_w:
            assert w > prev_w, f"WordEntry not strictly sorted: {prev_w!r} >= {w!r}"
        prev_w = w
        assert sp_count > 0
        assert sp_start + sp_count <= num_word_spans
        for si in range(sp_start, sp_start + sp_count):
            fp_idx, ph_cnt, flags, ws0, ws1 = struct.unpack_from(WORD_SPAN_FMT, blob, off_word_spans + si * 16)
            assert ph_cnt > 0
            assert flags == 0
            assert fp_idx + ph_cnt <= num_phones
            tid0, _p0, ps0, _pe0, _g0 = parsed_phones[fp_idx]
            tid1, _p1, _ps1, pe1, _g1 = parsed_phones[fp_idx + ph_cnt - 1]
            assert tid0 == tid1
            assert 0 <= ws0 < ws1 <= tracks[tid0][2]
            assert ws0 == ps0 and ws1 == pe1
            total_spans_seen += 1
    assert total_spans_seen == num_word_spans

    # Verify LexEntry & LexPhones
    prev_lw = ""
    lex_check = {}
    for li in range(num_lex_entries):
        str_off, ph_off, ph_cnt, pad = struct.unpack_from(LEX_ENTRY_FMT, blob, off_lex_entries + li * 12)
        assert pad == 0
        w = read_cstr(str_off)
        if prev_lw:
            assert w > prev_lw, f"LexEntry not strictly sorted: {prev_lw!r} >= {w!r}"
        prev_lw = w
        assert ph_cnt > 0
        abs_p0 = off_lex_phones + ph_off
        assert abs_p0 + ph_cnt <= fsize
        pbytes = blob[abs_p0 : abs_p0 + ph_cnt]
        for pb in pbytes:
            assert 0 <= pb <= 38, f"Invalid lex phone {pb} in {w}"
        lex_check[w] = [EXPECTED_PHONES[pb] for pb in pbytes]

    # Spot-check key words in binary lexicon
    assert lex_check["HELLO"] == ["HH", "EH", "L", "OW"]
    assert lex_check["AROUND"] == ["AH", "R", "AW", "N", "D"]
    assert lex_check["DONT"] == ["D", "OW", "N", "T"]
    assert lex_check["SMALL"] == ["S", "M", "AO", "L"]
    assert lex_check["SHORE"] == ["SH", "AO", "R"]

    # Check contiguity stats for 1..4 phone units
    adj_le35 = sum(
        1 for i in range(num_phones - 1)
        if parsed_phones[i + 1][0] == parsed_phones[i][0] and parsed_phones[i][4] <= 35.0
    )

    rarest5 = sorted(((EXPECTED_PHONES[i], phone_hist[i]) for i in range(39)), key=lambda kv: kv[1])[:5]
    top5 = sorted(((EXPECTED_PHONES[i], phone_hist[i]) for i in range(39)), key=lambda kv: -kv[1])[:5]

    print(f"  PASS! File size: {fsize:,} bytes ({fsize / (1024 * 1024):.2f} MB)")
    print(f"  Tracks: {num_tracks} | Total samples: {sum(t[2] for t in tracks):,} ({sum(t[2] for t in tracks)/SR:.2f}s)")
    print(f"  ADPCM SNR (dB): min={min(snrs):.2f}  avg={sum(snrs)/len(snrs):.2f}  max={max(snrs):.2f}")
    print(f"  Phones: {num_phones} (39/39 present) | Contiguous joins <=35ms: {adj_le35}")
    print(f"  WordEntry: {num_word_entries} | WordSpan: {num_word_spans}")
    print(f"  LexEntry: {num_lex_entries} | mfcc_q_scale={mfcc_q_scale:.6f} | lmel_q_scale={lmel_q_scale:.6f}")
    print(f"  Sections: tracks@{off_tracks} adpcm@{off_adpcm} phones@{off_phones} "
          f"words@{off_word_entries} spans@{off_word_spans} lex@{off_lex_entries} "
          f"str@{off_strings} lexph@{off_lex_phones}")
    print(f"  Rarest 5 phones: {rarest5}")
    print(f"  Top 5 phones:    {top5}")
    print("  Per-track ADPCM SNR:")
    for ti, (seg_id, _fn, t0, t1, _txt) in enumerate(SEGMENTS):
        t = tracks[ti]
        print(f"    [{ti:2d}] {seg_id:10s} {t[2]/SR:6.2f}s  adpcm={t[1]:7d} B  init_step={t[4]:2d}  SNR={snrs[ti]:5.2f} dB")


def main() -> None:
    t0_all = time.time()
    curated = cur_lex.build_curated_lexicon()
    print(f"Loaded curated lexicon: {len(curated)} words")

    print("Loading cached WAV2VEC2_ASR_BASE_960H model...")
    bundle = torchaudio.pipelines.WAV2VEC2_ASR_BASE_960H
    model = bundle.get_model()
    model.eval()
    labels = bundle.get_labels()
    label2id = {c: i for i, c in enumerate(labels)}

    # Load & condition each of the 8 pure-JFK source recordings once
    raw_cache: Dict[str, np.ndarray] = {}
    cond_cache: Dict[str, np.ndarray] = {}
    used_files = []
    for _sid, fn, _t0, _t1, _txt in SEGMENTS:
        assert fn != "uploaded_media_3_1798242353568.wav", "Clip 3 must be skipped!"
        if fn not in raw_cache:
            raw_cache[fn] = load_raw_mono(UPLOAD_DIR / fn)
            cond_cache[fn] = condition_signal(raw_cache[fn], lp_hz=LP_HZ)
            used_files.append(fn)
            print(f"  Conditioned {fn} ({len(raw_cache[fn]) / SR:.2f}s, HP={HP_HZ}Hz LP={LP_HZ}Hz)")
    assert len(used_files) == 8, f"Expected 8 pure-JFK files, got {len(used_files)}"

    measure_noise_floor_comparison(raw_cache)

    # Process all 11 segments
    track_pcms: List[np.ndarray] = []
    track_descs: List[Tuple[int, int, int, int, int, int, int]] = []
    adpcm_blob = bytearray()

    phone_recs: List[dict] = []
    mfcc_l_list: List[np.ndarray] = []
    mfcc_r_list: List[np.ndarray] = []
    lmel_l_list: List[np.ndarray] = []
    lmel_r_list: List[np.ndarray] = []

    word_spans_by_word: Dict[str, List[Tuple[int, int, int, int, int]]] = {}
    words_kept = 0
    words_dropped = []

    for tid, (seg_id, fn, t0, t1, text) in enumerate(SEGMENTS):
        ts = time.time()
        raw_full = raw_cache[fn]
        cond_full = cond_cache[fn]
        s0_seg = max(0, int(round(t0 * SR)))
        s1_seg = min(len(raw_full), int(round(t1 * SR)))
        raw_seg = raw_full[s0_seg:s1_seg]
        cond_seg = cond_full[s0_seg:s1_seg].copy()
        num_samples = len(cond_seg)

        # Quantize conditioned segment to int16 & encode IMA-ADPCM
        pcm16 = np.round(np.clip(cond_seg, -1.0, 1.0) * 32767.0).astype(np.int16)
        encoded, init_pred, init_step_idx = ima_adpcm_encode(pcm16)
        adpcm_off = len(adpcm_blob)
        adpcm_blob.extend(encoded)
        track_pcms.append(pcm16)
        track_descs.append((adpcm_off, len(encoded), num_samples, init_pred, init_step_idx, 0, 0))

        # Acoustic features (mel fmax = 4400 Hz)
        feats = compute_features(cond_seg)
        n_f = len(feats["rms"])

        # Forced alignment with WAV2VEC2_ASR_BASE_960H
        wf16 = torchaudio.functional.resample(
            torch.from_numpy((raw_seg - raw_seg.mean()).astype(np.float32)).unsqueeze(0),
            SR, 16000,
        )
        with torch.inference_mode():
            emission, _ = model(wf16)
            log_probs = torch.log_softmax(emission, dim=-1)

        clean_text = re.sub(r"[^A-Z ]+", "", text.upper())
        clean_text = re.sub(r"\s+", " ", clean_text).strip()
        target_str = clean_text.replace(" ", "|")
        targets = torch.tensor([[label2id[c] for c in target_str]], dtype=torch.int32)
        aligned_tokens, scores = torchaudio.functional.forced_align(log_probs, targets, blank=0)
        token_spans = torchaudio.functional.merge_tokens(aligned_tokens[0], scores[0])
        dur_s = num_samples / SR
        ratio = dur_s / log_probs.shape[1]

        ctc_words = []
        cur = []
        for sp in token_spans:
            if labels[sp.token] == "|":
                if cur:
                    ctc_words.append(cur)
                    cur = []
            else:
                cur.append(sp)
        if cur:
            ctc_words.append(cur)

        expected_words = clean_text.split(" ")
        assert len(ctc_words) == len(expected_words), f"{seg_id}: {len(ctc_words)} != {len(expected_words)}"

        seg_start_idx = len(phone_recs)
        seg_phones = []
        prev_word_a1 = 0

        for wi, (w_spans, w_str) in enumerate(zip(ctc_words, expected_words)):
            assert w_str in curated, f"JFK corpus word {w_str!r} missing from curated lexicon!"
            raw_i0 = int(round(w_spans[0].start * ratio * SR))
            raw_i1 = int(round(w_spans[-1].end * ratio * SR))
            prev_end = int(round(ctc_words[wi - 1][-1].end * ratio * SR)) if wi > 0 else 0
            next_start = int(round(ctc_words[wi + 1][0].start * ratio * SR)) if wi + 1 < len(ctc_words) else num_samples

            # Skip known small applause pause inside c8_hand_a (73.2-75.5 s)
            abs_t0 = t0 + raw_i0 / SR
            abs_t1 = t0 + raw_i1 / SR
            if seg_id == "c8_hand_a" and abs_t1 > 73.2 and abs_t0 < 75.5:
                continue

            word_a0, word_a1 = refine_word_edges(cond_seg, feats, raw_i0, raw_i1, prev_end, next_start)
            # Enforce strict non-overlap against previous word
            if word_a0 < prev_word_a1:
                word_a0 = prev_word_a1
            word_a0 = max(0, min(num_samples - 1, word_a0))
            word_a1 = max(word_a0 + 1, min(num_samples, word_a1))
            if word_a1 <= word_a0:
                words_dropped.append((seg_id, w_str, "empty_word"))
                continue

            letter_spans = [
                (int(round(sp.start * ratio * SR)), int(round(sp.end * ratio * SR)))
                for sp in w_spans
            ]
            phones = curated[w_str]
            init_spans = ac_lex.align_letters_to_phones(w_str, letter_spans, phones)
            ref_spans = refine_internal_boundaries(phones, init_spans, word_a0, word_a1, feats, num_samples)
            w_conf = float(np.mean([math.exp(float(sp.score)) for sp in w_spans]))

            word_first_idx = seg_start_idx + len(seg_phones)
            emitted_for_word = 0
            cur_prev_s1 = prev_word_a1

            for pi, (ph, (pa0, pa1)) in enumerate(zip(phones, ref_spans)):
                pa0 = max(cur_prev_s1, int(pa0))
                pa1 = min(num_samples, int(pa1))
                if pa1 <= pa0 + 100:
                    continue
                clip = cond_seg[pa0:pa1]
                rms_all = float(np.sqrt(np.mean(clip * clip)) + 1e-12)

                ew = min(int(round(0.015 * SR)), max(1, len(clip) // 2))
                rms_l = float(np.sqrt(np.mean(clip[:ew] ** 2)) + 1e-12)
                rms_r = float(np.sqrt(np.mean(clip[-ew:] ** 2)) + 1e-12)

                fl0 = sample_to_frame(pa0, n_f)
                fl1 = max(fl0, sample_to_frame(pa0 + ew, n_f))
                fr1 = sample_to_frame(pa1, n_f)
                fr0 = min(fr1, sample_to_frame(pa1 - ew, n_f))

                mfcc_l = feats["mfcc"][fl0 : fl1 + 1].mean(axis=0).astype(np.float32)
                mfcc_r = feats["mfcc"][fr0 : fr1 + 1].mean(axis=0).astype(np.float32)
                lmel_l = feats["log_mel"][fl0 : fl1 + 1].mean(axis=0).astype(np.float32)
                lmel_r = feats["log_mel"][fr0 : fr1 + 1].mean(axis=0).astype(np.float32)
                lmel_l = lmel_l - float(np.mean(lmel_l))
                lmel_r = lmel_r - float(np.mean(lmel_r))

                f0_slice = feats["f0"][fl0 : fr1 + 1]
                f0_voiced = f0_slice[f0_slice > 0.0]
                f0_med = float(np.median(f0_voiced)) if len(f0_voiced) > 0 else 0.0

                f0_l_sl = feats["f0"][fl0 : fl1 + 1]
                f0_r_sl = feats["f0"][fr0 : fr1 + 1]
                f0_l = float(np.median(f0_l_sl[f0_l_sl > 0.0])) if np.any(f0_l_sl > 0.0) else 0.0
                f0_r = float(np.median(f0_r_sl[f0_r_sl > 0.0])) if np.any(f0_r_sl > 0.0) else 0.0

                seg_phones.append({
                    "track_id": tid,
                    "phone_id": PHONE_TO_ID[ph],
                    "prev_phone": SIL_ID,
                    "next_phone": SIL_ID,
                    "pos_in_word": pi,
                    "word_len_phones": len(phones),
                    "s0": pa0,
                    "s1": pa1,
                    "gap_after_ms": 999.0,
                    "conf": w_conf,
                    "rms": rms_all,
                    "rms_l_db": 20.0 * math.log10(max(rms_l, 1e-5)),
                    "rms_r_db": 20.0 * math.log10(max(rms_r, 1e-5)),
                    "f0_med": f0_med,
                    "f0_l": f0_l,
                    "f0_r": f0_r,
                })
                mfcc_l_list.append(mfcc_l)
                mfcc_r_list.append(mfcc_r)
                lmel_l_list.append(lmel_l)
                lmel_r_list.append(lmel_r)
                emitted_for_word += 1
                cur_prev_s1 = pa1

            if emitted_for_word > 0:
                prev_word_a1 = cur_prev_s1

            # Clean verbatim full-word span extraction
            if emitted_for_word == len(phones):
                ws0 = seg_phones[word_first_idx - seg_start_idx]["s0"]
                ws1 = seg_phones[word_first_idx - seg_start_idx + emitted_for_word - 1]["s1"]
                w_dur_ms = (ws1 - ws0) * 1000.0 / SR
                w_clip = cond_seg[ws0:ws1]
                w_rms = float(np.sqrt(np.mean(w_clip * w_clip)) + 1e-12)
                if w_conf < 0.05:
                    words_dropped.append((seg_id, w_str, f"low_conf={w_conf:.3f}"))
                elif w_dur_ms < 25.0:
                    words_dropped.append((seg_id, w_str, f"short={w_dur_ms:.1f}ms"))
                elif w_rms < 0.006:
                    words_dropped.append((seg_id, w_str, f"low_rms={w_rms:.4f}"))
                else:
                    word_spans_by_word.setdefault(w_str, []).append(
                        (word_first_idx, emitted_for_word, 0, ws0, ws1)
                    )
                    words_kept += 1
            else:
                words_dropped.append((seg_id, w_str, f"partial={emitted_for_word}/{len(phones)}"))

        # Link prev_phone / next_phone / gap_after_ms within segment (SIL = 39 when gap > 50 ms)
        for k, rec in enumerate(seg_phones):
            if k > 0:
                prev = seg_phones[k - 1]
                gap_ms = max(0.0, (rec["s0"] - prev["s1"]) * 1000.0 / SR)
                rec["prev_phone"] = prev["phone_id"] if gap_ms <= SIL_GAP_MS else SIL_ID
            else:
                rec["prev_phone"] = SIL_ID
            if k + 1 < len(seg_phones):
                nxt = seg_phones[k + 1]
                gap_ms = max(0.0, (nxt["s0"] - rec["s1"]) * 1000.0 / SR)
                rec["gap_after_ms"] = gap_ms
                rec["next_phone"] = nxt["phone_id"] if gap_ms <= SIL_GAP_MS else SIL_ID
            else:
                rec["gap_after_ms"] = 999.0
                rec["next_phone"] = SIL_ID

        phone_recs.extend(seg_phones)
        print(
            f"  Aligned [{tid:2d}:{seg_id:10s}] {dur_s:5.2f}s | {len(expected_words):3d} words | "
            f"{len(seg_phones):4d} phones | adpcm={len(encoded)/1024:6.1f} KB | {time.time()-ts:.1f}s"
        )

    print(f"\nWordSpan filter: kept={words_kept}, dropped={len(words_dropped)}")
    for d in words_dropped[:15]:
        print(f"  dropped: {d}")

    # Standardize MFCC (z-scored C1..C12) and quantize MFCC + mean-centered log-mel to int8
    mfcc_l_arr = np.vstack(mfcc_l_list).astype(np.float32)
    mfcc_r_arr = np.vstack(mfcc_r_list).astype(np.float32)
    lmel_l_arr = np.vstack(lmel_l_list).astype(np.float32)
    lmel_r_arr = np.vstack(lmel_r_list).astype(np.float32)

    mfcc_all = np.vstack([mfcc_l_arr, mfcc_r_arr])
    mfcc_std = np.maximum(np.std(mfcc_all, axis=0), 1e-4).astype(np.float32)
    mfcc_l_z = mfcc_l_arr / mfcc_std
    mfcc_r_z = mfcc_r_arr / mfcc_std

    mfcc_abs_max = float(max(np.max(np.abs(mfcc_l_z)), np.max(np.abs(mfcc_r_z))))
    lmel_abs_max = float(max(np.max(np.abs(lmel_l_arr)), np.max(np.abs(lmel_r_arr))))
    mfcc_q_scale = max(mfcc_abs_max / 127.0, 1e-6)
    lmel_q_scale = max(lmel_abs_max / 127.0, 1e-6)

    mfcc_l_q = np.clip(np.round(mfcc_l_z / mfcc_q_scale), -127, 127).astype(np.int8)
    mfcc_r_q = np.clip(np.round(mfcc_r_z / mfcc_q_scale), -127, 127).astype(np.int8)
    lmel_l_q = np.clip(np.round(lmel_l_arr / lmel_q_scale), -127, 127).astype(np.int8)
    lmel_r_q = np.clip(np.round(lmel_r_arr / lmel_q_scale), -127, 127).astype(np.int8)

    # Build deduplicated NUL-terminated string pool + lex phone pool
    str_blob = bytearray()
    str_offsets: Dict[str, int] = {}

    def intern_str(s: str) -> int:
        off = str_offsets.get(s)
        if off is not None:
            return off
        off = len(str_blob)
        str_blob.extend(s.encode("ascii"))
        str_blob.append(0)
        str_offsets[s] = off
        return off

    # Sorted WordEntry + WordSpan arrays
    word_entries_bytes = bytearray()
    word_spans_bytes = bytearray()
    sorted_words = sorted(word_spans_by_word.keys(), key=lambda w: w.encode("ascii"))
    span_cursor = 0
    for w in sorted_words:
        spans = word_spans_by_word[w]
        word_entries_bytes.extend(struct.pack(WORD_ENTRY_FMT, intern_str(w), span_cursor, len(spans)))
        for fp_idx, ph_cnt, flags, ws0, ws1 in spans:
            word_spans_bytes.extend(struct.pack(WORD_SPAN_FMT, fp_idx, ph_cnt, flags, ws0, ws1))
        span_cursor += len(spans)

    # Sorted LexEntry + LexPhones arrays
    lex_entries_bytes = bytearray()
    lex_phones_blob = bytearray()
    sorted_lex_words = sorted(curated.keys(), key=lambda w: w.encode("ascii"))
    for w in sorted_lex_words:
        phs = curated[w]
        ph_off = len(lex_phones_blob)
        for p in phs:
            lex_phones_blob.append(PHONE_TO_ID[p])
        lex_entries_bytes.extend(struct.pack(LEX_ENTRY_FMT, intern_str(w), ph_off, len(phs), 0))

    # Pack TrackDesc array
    tracks_bytes = bytearray()
    for td in track_descs:
        tracks_bytes.extend(struct.pack(TRACK_FMT, *td))

    # Pack PhoneRec array
    phones_bytes = bytearray()
    for i, rec in enumerate(phone_recs):
        phones_bytes.extend(
            struct.pack(
                PHONE_FMT,
                rec["track_id"], rec["phone_id"], rec["prev_phone"], rec["next_phone"],
                rec["pos_in_word"], rec["word_len_phones"], 0,
                rec["s0"], rec["s1"],
                float(rec["gap_after_ms"]), float(rec["conf"]), float(rec["rms"]),
                float(rec["rms_l_db"]), float(rec["rms_r_db"]),
                float(rec["f0_med"]), float(rec["f0_l"]), float(rec["f0_r"]),
                *mfcc_l_q[i].tolist(),
                *mfcc_r_q[i].tolist(),
                *lmel_l_q[i].tolist(),
                *lmel_r_q[i].tolist(),
            )
        )

    # Assemble binary file with 4-byte aligned section starts
    out = bytearray(128)  # header placeholder

    off_tracks = len(out)
    out.extend(tracks_bytes)
    align4(out)

    off_adpcm = len(out)
    out.extend(adpcm_blob)
    align4(out)

    off_phones = len(out)
    out.extend(phones_bytes)
    align4(out)

    off_word_entries = len(out)
    out.extend(word_entries_bytes)
    align4(out)

    off_word_spans = len(out)
    out.extend(word_spans_bytes)
    align4(out)

    off_lex_entries = len(out)
    out.extend(lex_entries_bytes)
    align4(out)

    off_strings = len(out)
    out.extend(str_blob)
    align4(out)

    off_lex_phones = len(out)
    out.extend(lex_phones_blob)

    header = struct.pack(
        HDR_FMT,
        b"JVOX",
        1,
        SR,
        len(track_descs),
        len(phone_recs),
        len(sorted_words),
        span_cursor,
        len(sorted_lex_words),
        off_tracks,
        off_adpcm,
        off_phones,
        off_word_entries,
        off_word_spans,
        off_lex_entries,
        off_strings,
        off_lex_phones,
        float(mfcc_q_scale),
        float(lmel_q_scale),
        b"\x00" * 56,
    )
    out[:128] = header

    OUT_BIN.parent.mkdir(parents=True, exist_ok=True)
    OUT_BIN.write_bytes(out)
    print(f"\nWrote {OUT_BIN} ({len(out):,} bytes, {len(out)/(1024*1024):.2f} MB) in {time.time() - t0_all:.1f}s")

    # Full disk round-trip verification
    verify_corpus_bin(OUT_BIN, track_pcms)


if __name__ == "__main__":
    main()

/*
 * ESP32-S3 WAV FFT Analyzer
 *
 * SD 카드의 WAV 파일을 분석하여 Serial로 출력:
 *   - 최대 주파수 (Hz)
 *   - 20개 평균 강도 (wave_energy)
 *
 * 알고리즘: analysis.py (Python/scipy) 와 동일
 *
 * -------------------------------------------------------
 *  검증된 조건
 *    WAV  : 8000 Hz, 16-bit PCM, 3초, 모노/스테레오
 *    MCU  : ESP32-S3 (PSRAM 8MB, 240MHz)
 *    IDE  : Arduino IDE
 *
 *  필수 파일 (스케치 폴더에 복사)
 *    KissFFT: kiss_fft.h / kiss_fft.c / _kiss_fft_guts.h
 *    https://github.com/mborgerding/kissfft
 *    → 위 3개 파일을 wav_fft_analyzer 폴더에 붙여넣기
 *
 *  보드 설정
 *    Board    : ESP32S3 Dev Module
 *    PSRAM    : OPI PSRAM  (8MB 탑재 시 활성화)
 *    CPU Speed: 240 MHz
 *
 *  SD 카드 배선 (SDIO 1-bit 모드, CS 핀 없음)
 *    GPIO 38 → SD_CMD
 *    GPIO 39 → SD_CLK
 *    GPIO 40 → SD_DATA0
 * -------------------------------------------------------
 *
 *  FFT 전략 (KissFFT 적용 후)
 *    Python  : fftSize = sample_rate (8000) → 1.000 Hz/bin
 *    여기    : fftSize = sample_rate (8000) → 1.000 Hz/bin  ← 완전 동일
 *              KissFFT 는 2의 거듭제곱이 아닌 크기도 지원
 *
 *  이전 arduinoFFT(zero-padding 8192) 문제점
 *    60Hz 신호 → bin 61.44 (소수점) → 스펙트럼 누설 발생
 *    인접 bin 값이 수십~수백 배 부풀어 평균값 오차 유발
 */

#include <Arduino.h>
#include <SD_MMC.h>

// KissFFT: 스케치 폴더 내 자체 구현
#include "kiss_fft.h"

// ============================================================
//  [필수] 사용자 설정
// ============================================================
#define PIN_SD_CLK   39
#define PIN_SD_CMD   38
#define PIN_SD_DATA0 40

// 파일명 자동 탐색 (특정 파일 지정 시 아래 주석 해제)
// #define WAV_FILE_PATH  "/324152.wav"

// ============================================================
//  알고리즘 상수 — Python analysis.py 와 동일
// ============================================================
#define MAX_ANALYSIS_FREQ_HZ  3000  // Python: tfa_data[0:3000]
#define SKIP_LOW_FREQ_HZ      50    // Python: tfa_data[:50] = 0
#define ENERGY_HALF_WIN       10    // Python: avg[idx-10:idx+10]

// ============================================================
//  WAV 메타데이터 구조체
// ============================================================
struct WavMeta {
    uint16_t audioFormat;
    uint16_t numChannels;
    uint32_t sampleRate;
    uint16_t bitsPerSample;
    uint32_t dataOffset;
    uint32_t dataSize;
};

// ============================================================
//  SD 루트에서 첫 번째 .wav 파일 탐색
// ============================================================
static bool findFirstWav(char *outPath, size_t outSize) {
    File root = SD_MMC.open("/");
    if (!root || !root.isDirectory()) return false;

    File entry;
    while ((entry = root.openNextFile())) {
        if (!entry.isDirectory()) {
            const char *name = entry.name();
            int len = strlen(name);
            if (len > 4 && strcasecmp(name + len - 4, ".wav") == 0) {
                snprintf(outPath, outSize, "/%s", name);
                entry.close();
                root.close();
                return true;
            }
        }
        entry.close();
    }
    root.close();
    return false;
}

// ============================================================
//  WAV 헤더 파싱
// ============================================================
static bool readU16LE(File &f, uint16_t &v) {
    uint8_t b[2];
    if (f.read(b, 2) != 2) return false;
    v = b[0] | ((uint16_t)b[1] << 8);
    return true;
}

static bool readU32LE(File &f, uint32_t &v) {
    uint8_t b[4];
    if (f.read(b, 4) != 4) return false;
    v = b[0] | ((uint32_t)b[1]<<8) | ((uint32_t)b[2]<<16) | ((uint32_t)b[3]<<24);
    return true;
}

static bool parseWavHeader(File &f, WavMeta &m) {
    f.seek(0);
    char buf[4];
    uint32_t u32;
    uint16_t u16;

    if (f.read((uint8_t *)buf, 4) != 4 || memcmp(buf, "RIFF", 4) != 0) return false;
    if (!readU32LE(f, u32)) return false;
    if (f.read((uint8_t *)buf, 4) != 4 || memcmp(buf, "WAVE", 4) != 0) return false;

    memset(&m, 0, sizeof(m));

    while (f.available() >= 8) {
        char id[4];
        uint32_t sz;
        if (f.read((uint8_t *)id, 4) != 4) break;
        if (!readU32LE(f, sz)) break;

        if (memcmp(id, "fmt ", 4) == 0) {
            readU16LE(f, m.audioFormat);
            readU16LE(f, m.numChannels);
            readU32LE(f, m.sampleRate);
            readU32LE(f, u32);
            readU16LE(f, u16);
            readU16LE(f, m.bitsPerSample);
            if (sz > 16) f.seek(f.position() + sz - 16);
        } else if (memcmp(id, "data", 4) == 0) {
            m.dataOffset = f.position();
            m.dataSize   = sz;
            break;
        } else {
            f.seek(f.position() + sz);
        }
        if (sz & 1) f.seek(f.position() + 1);
    }

    return (m.dataOffset > 0 && m.sampleRate > 0 && m.numChannels > 0);
}

// ============================================================
//  PCM 16-bit → float [-1.0, 1.0]
// ============================================================
static bool readPCM16(File &f, const WavMeta &m,
                      uint32_t startFrame, uint32_t count, float *out) {
    const int BPF = m.numChannels * 2;
    if (!f.seek(m.dataOffset + startFrame * (uint32_t)BPF)) return false;

    uint8_t buf[512];
    uint32_t done = 0;

    while (done < count) {
        uint32_t toRead = min((uint32_t)sizeof(buf), (count - done) * (uint32_t)BPF);
        int got = f.read(buf, toRead);
        if (got <= 0) return false;

        int gotFrames = got / BPF;
        for (int j = 0; j < gotFrames && done < count; j++, done++) {
            int32_t sum = 0;
            for (int ch = 0; ch < m.numChannels; ch++) {
                int bi    = j * BPF + ch * 2;
                int16_t s = (int16_t)((uint16_t)buf[bi] | ((uint16_t)buf[bi+1] << 8));
                sum += s;
            }
            out[done] = (float)sum / ((float)m.numChannels * 32768.0f);
        }
    }
    return true;
}

// ============================================================
//  수학 헬퍼
// ============================================================
static float stdAbsFloat(const float *arr, int n) {
    float sum = 0.0f;
    for (int i = 0; i < n; i++) sum += fabsf(arr[i]);
    float mean = sum / (float)n;
    float s = 0.0f;
    for (int i = 0; i < n; i++) {
        float v = fabsf(arr[i]) - mean;
        s += v * v;
    }
    return sqrtf(s / (float)n);
}

// ============================================================
//  메인 분석 함수
// ============================================================
void analyzeWav(const char *path) {
    Serial.printf("\n[WAV Analyzer] %s\n", path);

    File f = SD_MMC.open(path, FILE_READ);
    if (!f) { Serial.println("ERROR: Failed to open file"); return; }

    WavMeta meta;
    if (!parseWavHeader(f, meta)) {
        Serial.println("ERROR: Failed to parse WAV header");
        f.close(); return;
    }
    if (meta.audioFormat != 1 || meta.bitsPerSample != 16) {
        Serial.printf("ERROR: Only 16-bit PCM supported (format=%u, bits=%u)\n",
                      meta.audioFormat, meta.bitsPerSample);
        f.close(); return;
    }

    const int sr      = (int)meta.sampleRate;
    const int BPF     = meta.numChannels * 2;
    const int sec_0_1 = sr / 10;
    const int sec_1   = sr;                  // FFT 크기 = 샘플레이트 (Python 동일)
    const int totalFrames = (int)(meta.dataSize / (uint32_t)BPF);
    const int time_l  = totalFrames / sec_1;
    const int i_time  = (time_l - 1) * 10 - 1;

    // fftSize = sec_1 = sr (KissFFT는 임의 크기 지원 → Python과 완전 동일)
    const int fftSize = sec_1;

    // Python 과 bin 번호 1:1 대응 (1 bin = 1 Hz)
    const int skipBins = SKIP_LOW_FREQ_HZ;          // Python: tfa_data[:50]=0
    const int numBins  = min(MAX_ANALYSIS_FREQ_HZ, fftSize / 2);  // Python: [0:3000]

    Serial.printf("  SR=%u Hz  Channels=%u  Bits=%u\n",
                  meta.sampleRate, meta.numChannels, meta.bitsPerSample);
    Serial.printf("  Total Frames=%d (%.2fs)  Scan Windows=%d\n",
                  totalFrames, (float)totalFrames / sr, i_time);
    Serial.printf("  FFT Size=%d  Resolution=1.000 Hz/bin (same as Python)\n", fftSize);
    Serial.printf("  Analysis Range=%d~%d Hz\n", skipBins, numBins - 1);

    if (i_time <= 0) {
        Serial.println("ERROR: Audio too short (min 2 seconds required)");
        f.close(); return;
    }

    // ================================================================
    //  STEP 1: 표준편차 최소 윈도우 탐색
    // ================================================================
    float *tmpBuf = (float *)ps_malloc((size_t)sec_1 * sizeof(float));
    if (!tmpBuf) tmpBuf = (float *)malloc((size_t)sec_1 * sizeof(float));
    if (!tmpBuf) { Serial.println("ERROR: tmpBuf out of memory"); f.close(); return; }

    Serial.print("  Scanning windows");
    float minStd  = 1e30f;
    int   bestIdx = 0;

    for (int i = 0; i < i_time; i++) {
        uint32_t startFrame = (uint32_t)(i + 1) * sec_0_1;
        if (!readPCM16(f, meta, startFrame, (uint32_t)sec_1, tmpBuf)) {
            Serial.printf("\n  Read error (i=%d)\n", i);
            free(tmpBuf); f.close(); return;
        }
        float s = stdAbsFloat(tmpBuf, sec_1);
        if (s < minStd) { minStd = s; bestIdx = i; }
        if (i % 5 == 0) Serial.print(".");
    }
    free(tmpBuf);
    Serial.println();

    const int a = bestIdx + 1;
    Serial.printf("  Best window: a=%d  std=%.6f  start=%.3fs\n",
                  a, minStd, (float)(a * sec_0_1) / sr);

    // ================================================================
    //  STEP 2: KissFFT — fftSize = sec_1 = 8000 (Python 동일)
    //
    //  Python: tfa_data = abs(fft(data[a*SEC_0_1 : a*SEC_0_1+SEC_1]))
    //
    //  메모리 (8000Hz 기준)
    //    audio  : 8000 × 4  =  32 KB
    //    fft_in : 8000 × 8  =  64 KB  (복소수 float)
    //    fft_out: 8000 × 8  =  64 KB
    //    mag    : 8000 × 4  =  32 KB
    //    합계   :            ~ 192 KB  → PSRAM 사용
    // ================================================================
    float *audioBuf = (float *)ps_malloc((size_t)fftSize * sizeof(float));
    kiss_fft_cpx *fftIn  = (kiss_fft_cpx *)ps_malloc((size_t)fftSize * sizeof(kiss_fft_cpx));
    kiss_fft_cpx *fftOut = (kiss_fft_cpx *)ps_malloc((size_t)fftSize * sizeof(kiss_fft_cpx));
    float *mag           = (float *)ps_malloc((size_t)fftSize * sizeof(float));

    if (!audioBuf) audioBuf = (float *)malloc((size_t)fftSize * sizeof(float));
    if (!fftIn)    fftIn    = (kiss_fft_cpx *)malloc((size_t)fftSize * sizeof(kiss_fft_cpx));
    if (!fftOut)   fftOut   = (kiss_fft_cpx *)malloc((size_t)fftSize * sizeof(kiss_fft_cpx));
    if (!mag)      mag      = (float *)malloc((size_t)fftSize * sizeof(float));

    if (!audioBuf || !fftIn || !fftOut || !mag) {
        Serial.println("ERROR: FFT buffer out of memory");
        free(audioBuf); free(fftIn); free(fftOut); free(mag);
        f.close(); return;
    }

    // 오디오 읽기
    const uint32_t fftStart = (uint32_t)a * sec_0_1;
    if (!readPCM16(f, meta, fftStart, (uint32_t)fftSize, audioBuf)) {
        Serial.println("ERROR: Failed to read FFT window");
        free(audioBuf); free(fftIn); free(fftOut); free(mag);
        f.close(); return;
    }
    f.close();

    // 복소수 입력 구성 (허수부 = 0)
    for (int i = 0; i < fftSize; i++) {
        fftIn[i].r = audioBuf[i];
        fftIn[i].i = 0.0f;
    }
    free(audioBuf);

    // KissFFT 실행 (윈도우 함수 없음 = Python scipy.fftpack.fft 와 동일)
    kiss_fft_cfg cfg = kiss_fft_alloc(fftSize, 0, NULL, NULL);
    if (!cfg) {
        Serial.println("ERROR: Failed to allocate KissFFT cfg");
        free(fftIn); free(fftOut); free(mag); return;
    }
    kiss_fft(cfg, fftIn, fftOut);
    free(cfg);
    free(fftIn);

    // 크기 계산: |FFT[k]| = sqrt(re²+im²)  — Python: abs(fft(...))
    for (int i = 0; i < fftSize; i++) {
        mag[i] = sqrtf(fftOut[i].r * fftOut[i].r + fftOut[i].i * fftOut[i].i);
    }
    free(fftOut);

    // ================================================================
    //  STEP 3: DC·저주파 제거 — Python: tfa_data3000[:50] = 0
    // ================================================================
    for (int i = 0; i < skipBins; i++) mag[i] = 0.0f;

    // ================================================================
    //  STEP 4: 피크 탐색 — Python: idx = np.argmax(tfa_data3000)
    // ================================================================
    int peakBin = skipBins;
    for (int i = skipBins + 1; i < numBins; i++) {
        if (mag[i] > mag[peakBin]) peakBin = i;
    }

    // bin 인덱스 = Hz (fftSize=sr 이므로 1bin=1Hz, Python과 동일)
    const float peakFreqHz = (float)peakBin;

    // ================================================================
    //  STEP 5: 20개 평균 강도 — Python: wave_energy
    // ================================================================
    const int eStart = max(0, peakBin - ENERGY_HALF_WIN);
    const int eStop  = min(numBins, peakBin + ENERGY_HALF_WIN);
    float eSum = 0.0f;
    for (int i = eStart; i < eStop; i++) eSum += mag[i];
    const float waveEnergy = eSum / (float)(eStop - eStart);

    // ================================================================
    //  STEP 6: 표준편차 — Python: np.std(tfa_data)
    // ================================================================
    float magSum = 0.0f;
    for (int i = 0; i < numBins; i++) magSum += mag[i];
    const float magMean = magSum / (float)numBins;
    float varSum = 0.0f;
    for (int i = 0; i < numBins; i++) {
        float d = mag[i] - magMean;
        varSum += d * d;
    }
    const float stdDev = sqrtf(varSum / (float)numBins);

    free(mag);

    // ================================================================
    //  최종 출력
    // ================================================================
    Serial.println();
    Serial.println("========================================");
    Serial.println("            Analysis Result            ");
    Serial.println("========================================");
    Serial.printf(" Peak Frequency   (wave_max_frequency) : %.0f Hz\n",  peakFreqHz);
    Serial.printf(" Avg Energy x20   (wave_energy)        : %.6f\n",     waveEnergy);
    Serial.println("----------------------------------------");
    Serial.printf(" Std Deviation    (std_deviation)      : %.6f\n",     stdDev);
    Serial.printf(" Peak Bin Index                        : %d\n",       peakBin);
    Serial.printf(" Peak Range (±10 bin)                  : %d ~ %d Hz\n",
                  eStart, eStop - 1);
    Serial.println("========================================");

    Serial.printf("\n[Memory] Free Heap=%.1fKB  Free PSRAM=%.1fKB\n",
                  ESP.getFreeHeap() / 1024.0f,
                  ESP.getFreePsram() / 1024.0f);
}

// ============================================================
//  Arduino 진입점
// ============================================================
void setup() {
    Serial.begin(115200);
    delay(2000);

    Serial.println("=== ESP32-S3 WAV FFT Analyzer (KissFFT) ===");
    Serial.printf("PSRAM  : %s  (%.1f MB)\n",
                  psramFound() ? "Found" : "Not found",
                  ESP.getFreePsram() / 1048576.0f);
    Serial.printf("Heap   : %.1f KB\n", ESP.getFreeHeap() / 1024.0f);

    SD_MMC.setPins(PIN_SD_CLK, PIN_SD_CMD, PIN_SD_DATA0);
    if (!SD_MMC.begin("/sdcard", true)) {
        Serial.println("ERROR: SD card init failed (CLK=39, CMD=38, DATA0=40)");
        return;
    }
    Serial.println("SD Card: OK\n");

    char wavPath[64] = "";
#ifdef WAV_FILE_PATH
    strncpy(wavPath, WAV_FILE_PATH, sizeof(wavPath) - 1);
    Serial.printf("Specified file: %s\n", wavPath);
#else
    if (!findFirstWav(wavPath, sizeof(wavPath))) {
        Serial.println("ERROR: No .wav file found in SD card root.");
        return;
    }
    Serial.printf("Found file: %s\n", wavPath);
#endif

    analyzeWav(wavPath);
}

void loop() {
    delay(60000);
}

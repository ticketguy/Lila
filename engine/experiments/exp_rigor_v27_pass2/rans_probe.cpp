#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <numeric>
#include <omp.h>
#include <string>
#include <time.h>
#include <vector>

#pragma pack(push, 1)
struct AsiV2Header {
    uint32_t magic;
    uint32_t version;
    uint32_t arch_id;
    uint32_t flags;
    uint32_t n_sections;
    uint32_t reserved;
    uint64_t total_size;
    uint64_t section_table_offset;
    uint8_t  identity_hash[24];
};
struct AsiV2SectionEntry {
    uint32_t type;
    uint32_t flags;
    uint64_t offset;
    uint64_t size;
    uint64_t checksum;
};
struct AsiV2WeightsHeader {
    uint32_t n_tensors;
    uint32_t reserved;
    uint64_t data_offset;
};
struct AsiV2TensorEntry {
    char     name[40];
    uint32_t quant_type;
    uint32_t layout_flags;
    uint64_t shape[2];
    uint64_t data_offset;
    uint64_t data_size;
};
#pragma pack(pop)

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static const uint32_t RANS_BITS = 12u;
static const uint32_t RANS_M = 1u << RANS_BITS;       /* 4096 */
static const uint32_t RANS_L = 1u << 16;              /* 65536 */

struct RansTable {
    uint16_t freq[16];
    uint16_t cum[17];
    uint8_t  sym_lut[RANS_M]; /* 4 KiB L1-resident LUT */
};

static void build_rans_table(const uint64_t hist[16], RansTable &rt) {
    uint64_t tot = 0;
    for (int s = 0; s < 16; ++s) tot += hist[s];
    if (tot == 0) {
        for (int s = 0; s < 16; ++s) rt.freq[s] = 256;
    } else {
        uint32_t sum = 0;
        int max_s = 0;
        for (int s = 0; s < 16; ++s) {
            if (hist[s] == 0) {
                rt.freq[s] = 1;
            } else {
                uint32_t f = (uint32_t)std::llround((double)hist[s] * (double)RANS_M / (double)tot);
                rt.freq[s] = (uint16_t)(f < 1u ? 1u : f);
            }
            sum += rt.freq[s];
            if (hist[s] > hist[max_s]) max_s = s;
        }
        while (sum > RANS_M) {
            int best = -1;
            for (int s = 0; s < 16; ++s) {
                if (rt.freq[s] > 1 && (best < 0 || rt.freq[s] > rt.freq[best])) best = s;
            }
            rt.freq[best]--;
            sum--;
        }
        while (sum < RANS_M) {
            rt.freq[max_s]++;
            sum++;
        }
    }
    rt.cum[0] = 0;
    for (int s = 0; s < 16; ++s) {
        rt.cum[s + 1] = rt.cum[s] + rt.freq[s];
        for (uint16_t v = rt.cum[s]; v < rt.cum[s + 1]; ++v) {
            rt.sym_lut[v] = (uint8_t)s;
        }
    }
}

/* 4-way interleaved 32-bit rANS with 16-bit renormalization */
static size_t rans4_encode_tile(const uint8_t *syms, size_t n_syms, const RansTable &rt,
                                uint16_t *words_out, uint32_t final_states[4]) {
    uint32_t x[4] = {RANS_L, RANS_L, RANS_L, RANS_L};
    size_t nw = 0;
    /* Encode backwards in chunks of 4 */
    for (size_t idx = n_syms; idx > 0; idx -= 4) {
        for (int lane = 3; lane >= 0; --lane) {
            uint8_t s = syms[idx - 4 + (size_t)lane];
            uint32_t f = rt.freq[s];
            uint32_t c = rt.cum[s];
            uint32_t x_max = ((RANS_L >> RANS_BITS) << 16) * f;
            while (x[lane] >= x_max) {
                words_out[nw++] = (uint16_t)(x[lane] & 0xFFFFu);
                x[lane] >>= 16;
            }
            x[lane] = ((x[lane] / f) << RANS_BITS) + (x[lane] % f) + c;
        }
    }
    for (int lane = 0; lane < 4; ++lane) final_states[lane] = x[lane];
    return nw;
}

static inline void rans4_decode_tile(const uint16_t *words_rev, size_t nw, const uint32_t init_states[4],
                                     const RansTable &rt, size_t n_syms, uint8_t *out_syms) {
    uint32_t x[4] = {init_states[0], init_states[1], init_states[2], init_states[3]};
    size_t pos = nw;
    for (size_t idx = 0; idx < n_syms; idx += 4) {
        for (int lane = 0; lane < 4; ++lane) {
            uint32_t cf = x[lane] & (RANS_M - 1u);
            uint8_t s = rt.sym_lut[cf];
            out_syms[idx + (size_t)lane] = s;
            uint32_t f = rt.freq[s];
            uint32_t c = rt.cum[s];
            x[lane] = f * (x[lane] >> RANS_BITS) + cf - c;
            if (x[lane] < RANS_L) {
                x[lane] = (x[lane] << 16) | words_rev[--pos];
            }
        }
    }
}

static std::string classify_tensor(const std::string &name) {
    if (name.find("ffn_down") != std::string::npos) return "ffn_down";
    if (name.find("ffn_gate") != std::string::npos || name.find("ffn_up") != std::string::npos) return "ffn_gate_up";
    if (name.find("ssm_out") != std::string::npos) return "ssm_out";
    if (name.find("attn_qkv") != std::string::npos || name.find("attn_gate") != std::string::npos) return "dn_proj";
    if (name.find("attn_") != std::string::npos) return "fa_attn";
    return "other";
}

int main(int argc, char **argv) {
    const char *asi_path = "/home/ticket/workspaces/lila/source/engine/experiments/exp_v27_stack/models/qwen38_27b_v27_r4.asi";
    int max_layers = 16;
    if (argc > 1) asi_path = argv[1];
    if (argc > 2) max_layers = std::atoi(argv[2]);

    FILE *f = std::fopen(asi_path, "rb");
    if (!f) { std::perror("fopen"); return 1; }
    AsiV2Header hdr{};
    if (std::fread(&hdr, sizeof(hdr), 1, f) != 1 || hdr.magic != 0x41534921u) {
        std::fprintf(stderr, "Invalid ASI v2 header\n"); return 1;
    }
    std::vector<AsiV2SectionEntry> secs(hdr.n_sections);
    fseeko(f, (off_t)hdr.section_table_offset, SEEK_SET);
    if (std::fread(secs.data(), sizeof(AsiV2SectionEntry), hdr.n_sections, f) != hdr.n_sections) return 1;

    uint64_t w_off = 0;
    for (const auto &s : secs) {
        if (s.type == 0x02u) { w_off = s.offset; break; }
    }
    AsiV2WeightsHeader wh{};
    fseeko(f, (off_t)w_off, SEEK_SET);
    if (std::fread(&wh, sizeof(wh), 1, f) != 1) return 1;
    std::vector<AsiV2TensorEntry> ts(wh.n_tensors);
    if (std::fread(ts.data(), sizeof(AsiV2TensorEntry), wh.n_tensors, f) != wh.n_tensors) return 1;

    uint64_t total_hist[16]{};
    std::map<std::string, std::vector<uint64_t>> fam_hist;
    std::vector<uint8_t> sample_nibbles;
    uint64_t total_q4_bytes = 0;
    uint64_t total_weights = 0;
    uint64_t sample_cap = 256ull * 1024ull * 1024ull; /* 256M weights (128 MiB nibbles) for speed/round-trip bench */

    std::vector<uint8_t> buf;
    for (const auto &t : ts) {
        if (t.quant_type != 100u || t.shape[1] <= 1u) continue;
        std::string nm(t.name);
        if (nm.rfind("blk.", 0) != 0) continue;
        int il = std::atoi(nm.c_str() + 4);
        if (il < 0 || il >= max_layers) continue;

        buf.resize((size_t)t.data_size);
        fseeko(f, (off_t)(w_off + wh.data_offset + t.data_offset), SEEK_SET);
        if (std::fread(buf.data(), 1, (size_t)t.data_size, f) != (size_t)t.data_size) {
            std::fprintf(stderr, "Read error on %s\n", t.name); return 1;
        }
        total_q4_bytes += t.data_size;
        uint64_t n_blocks = t.data_size / 34u;
        total_weights += n_blocks * 64u;
        std::string fam = classify_tensor(nm);
        auto &fh = fam_hist[fam];
        if (fh.empty()) fh.assign(16, 0);

        for (uint64_t b = 0; b < n_blocks; ++b) {
            const uint8_t *qs = buf.data() + b * 34u + 2u;
            for (int l = 0; l < 32; ++l) {
                uint8_t byte = qs[l];
                uint8_t n0 = byte & 0x0Fu;
                uint8_t n1 = byte >> 4;
                total_hist[n0]++;
                total_hist[n1]++;
                fh[n0]++;
                fh[n1]++;
                if (sample_nibbles.size() < sample_cap) {
                    sample_nibbles.push_back(n0);
                }
            }
            if (sample_nibbles.size() < sample_cap) {
                for (int l = 0; l < 32; ++l) {
                    if (sample_nibbles.size() < sample_cap)
                        sample_nibbles.push_back(buf[b * 34u + 2u + l] >> 4);
                }
            }
        }
    }
    std::fclose(f);

    auto calc_entropy = [](const uint64_t h[16]) -> double {
        double tot = 0.0;
        for (int s = 0; s < 16; ++s) tot += (double)h[s];
        double H = 0.0;
        for (int s = 0; s < 16; ++s) {
            if (h[s] > 0) {
                double p = (double)h[s] / tot;
                H -= p * std::log2(p);
            }
        }
        return H;
    };

    double overall_H = calc_entropy(total_hist);
    std::printf("=== Phase 2: 27B Q4_REPACK Entropy & Lossless rANS Probe ===\n");
    std::printf("Sampled layers: 0..%d | Q4_REPACK bytes: %.2f GiB | Weights: %.2f B\n",
                max_layers - 1, (double)total_q4_bytes / (1024.0 * 1024.0 * 1024.0), (double)total_weights / 1e9);
    std::printf("Raw Q4_REPACK rate: 4.250 bpw (4.000 nibble + 0.250 fp16 scale)\n");
    std::printf("Overall nibble Shannon entropy: %.4f bpw (+ 0.250 scale = %.4f bpw => theoretical ratio %.2fx, %.1f%% reduction)\n",
                overall_H, overall_H + 0.25, 4.25 / (overall_H + 0.25), 100.0 * (1.0 - (overall_H + 0.25) / 4.25));
    for (const auto &kv : fam_hist) {
        double h = calc_entropy(kv.second.data());
        std::printf("  Family %-12s: H=%.4f bpw (+0.25=%.4f bpw, theo %.1f%% cut)\n",
                    kv.first.c_str(), h, h + 0.25, 100.0 * (1.0 - (h + 0.25) / 4.25));
    }

    RansTable rt{};
    build_rans_table(total_hist, rt);

    for (size_t tile_w : {256u, 512u, 1024u}) {
        size_t n_tiles = sample_nibbles.size() / tile_w;
        struct EncTile {
            uint32_t init_states[4];
            uint32_t n_words;
            std::vector<uint16_t> words;
        };
        std::vector<EncTile> tiles(n_tiles);
        std::vector<uint16_t> tmp(tile_w * 2u);
        uint64_t comp_nibble_bytes = 0;

        for (size_t ti = 0; ti < n_tiles; ++ti) {
            size_t nw = rans4_encode_tile(sample_nibbles.data() + ti * tile_w, tile_w, rt, tmp.data(), tiles[ti].init_states);
            tiles[ti].n_words = (uint32_t)nw;
            tiles[ti].words.assign(tmp.begin(), tmp.begin() + nw);
            /* Overhead per tile: 16B (4 states) + 2B (len) = 18B; shared 32B table amortizes across tensor */
            comp_nibble_bytes += nw * 2u + 18u;
        }

        /* 100% lossless round-trip verification */
        std::vector<uint8_t> dec(tile_w);
        uint64_t mismatches = 0;
        for (size_t ti = 0; ti < n_tiles; ++ti) {
            rans4_decode_tile(tiles[ti].words.data(), tiles[ti].n_words, tiles[ti].init_states, rt, tile_w, dec.data());
            if (std::memcmp(dec.data(), sample_nibbles.data() + ti * tile_w, tile_w) != 0) {
                mismatches++;
            }
        }

        /* Benchmark 2-core Broadwell decode speed (N=5 reps) */
        std::vector<double> mbps_reps;
        double uncomp_q4_mb = (double)(n_tiles * tile_w / 64u * 34u) / 1e6;
        for (int rep = 0; rep < 5; ++rep) {
            double t0 = now_s();
            #pragma omp parallel num_threads(2)
            {
                std::vector<uint8_t> local_dec(tile_w);
                #pragma omp for schedule(static)
                for (size_t ti = 0; ti < n_tiles; ++ti) {
                    rans4_decode_tile(tiles[ti].words.data(), tiles[ti].n_words, tiles[ti].init_states, rt, tile_w, local_dec.data());
                }
            }
            double dt = now_s() - t0;
            mbps_reps.push_back(uncomp_q4_mb / dt);
        }
        std::sort(mbps_reps.begin(), mbps_reps.end());
        double med_mbps = mbps_reps[2];
        double iqr_mbps = mbps_reps[3] - mbps_reps[1];

        double raw_nibble_bytes = (double)(n_tiles * tile_w) * 0.5;
        double scale_bytes = (double)(n_tiles * tile_w / 64u) * 2.0;
        double raw_q4_total = raw_nibble_bytes + scale_bytes;
        double comp_q4_total = (double)comp_nibble_bytes + scale_bytes;
        double pct_cut = 100.0 * (1.0 - comp_q4_total / raw_q4_total);
        double proj_27b_gb = 15.95 * (comp_q4_total / raw_q4_total);
        const char *verdict = (pct_cut >= 20.0 && med_mbps >= 600.0 && mismatches == 0) ? "PASS" : "FAIL";

        std::printf("Tile=%4zu w | roundtrip_err=%llu | raw=%.1f MB -> comp=%.1f MB (cut=%.2f%%, proj_27B=%.2f GB) | 2T_decode_med=%.1f MB/s (iqr=%.1f) | GATE=%s\n",
                    tile_w, (unsigned long long)mismatches,
                    raw_q4_total / 1e6, comp_q4_total / 1e6, pct_cut, proj_27b_gb,
                    med_mbps, iqr_mbps, verdict);
    }
    return 0;
}

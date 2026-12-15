#define _FILE_OFFSET_BITS 64
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

static inline float fp16_to_fp32(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t out;
    if (exp == 0) {
        if (mant == 0) {
            out = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400u) == 0) { mant <<= 1; exp--; }
            mant &= 0x03FFu;
            out = sign | ((exp + 112u) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        out = sign | 0x7F800000u | (mant << 13);
    } else {
        out = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f;
    std::memcpy(&f, &out, 4);
    return f;
}

static inline uint16_t fp32_to_fp16(float f) {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t  exp  = (int32_t)((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x007FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        mant = (mant | 0x00800000u) >> (1 - exp);
        return (uint16_t)(sign | ((mant + 0x00001000u) >> 13));
    } else if (exp >= 31) {
        return (uint16_t)(sign | 0x7C00u);
    }
    uint32_t res = sign | ((uint32_t)exp << 10) | (mant >> 13);
    if (mant & 0x00001000u) res++;
    return (uint16_t)res;
}

static inline void get_scale_min_k4(int j, const uint8_t *q, uint8_t *d, uint8_t *m) {
    if (j < 4) {
        *d = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *d = (uint8_t)((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4));
        *m = (uint8_t)((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
    }
}

static void dequant_q5k_block(float *out, const uint8_t *block) {
    uint16_t d_raw, dmin_raw;
    std::memcpy(&d_raw, block, 2);
    std::memcpy(&dmin_raw, block + 2, 2);
    float d = fp16_to_fp32(d_raw);
    float mn = fp16_to_fp32(dmin_raw);
    const uint8_t *sc_p = block + 4;
    const uint8_t *qh = block + 16;
    const uint8_t *ql = block + 48;
    int is = 0;
    uint8_t u1 = 1u, u2 = 2u;
    float *y = out;
    for (int j = 0; j < 256; j += 64) {
        uint8_t sc, m;
        get_scale_min_k4(is + 0, sc_p, &sc, &m);
        float d1 = d * sc, m1 = mn * m;
        get_scale_min_k4(is + 1, sc_p, &sc, &m);
        float d2 = d * sc, m2 = mn * m;
        for (int l = 0; l < 32; ++l) *y++ = d1 * (float)((ql[l] & 0xF) + ((qh[l] & u1) ? 16 : 0)) - m1;
        for (int l = 0; l < 32; ++l) *y++ = d2 * (float)((ql[l] >> 4) + ((qh[l] & u2) ? 16 : 0)) - m2;
        ql += 32;
        is += 2;
        u1 <<= 2;
        u2 <<= 2;
    }
}

static void quant_group64_q4r(const float *w, int avail, int search_steps, uint8_t *blk_out) {
    float buf[64]{};
    float amax = 0.0f;
    for (int i = 0; i < avail; ++i) {
        buf[i] = w[i];
        amax = std::max(amax, std::fabs(w[i]));
    }
    if (amax == 0.0f) {
        std::memset(blk_out, 0, 2);
        std::memset(blk_out + 2, 0x88, 32);
        return;
    }
    int best_q[64]{};
    uint16_t best_d = 0;
    double best_err = 1e300;
    float s0 = amax / 7.5f;
    int steps = std::max(1, search_steps);
    for (int si = 0; si < steps; ++si) {
        float mul = (steps == 1) ? 1.0f : (0.72f + 0.32f * (float)si / (float)(steps - 1));
        float s_try = s0 * mul;
        float inv_s = (s_try > 0.0f) ? (1.0f / s_try) : 0.0f;
        int q_cur[64]{};
        double num = 0.0, den = 0.0;
        for (int i = 0; i < avail; ++i) {
            int q = (int)std::lrintf(buf[i] * inv_s);
            q = std::max(-8, std::min(7, q));
            q_cur[i] = q;
            num += (double)buf[i] * (double)q;
            den += (double)q * (double)q;
        }
        float s_opt = (steps > 1 && den > 0.0) ? (float)(num / den) : s_try;
        if (s_opt <= 0.0f) s_opt = s_try;
        uint16_t d16 = fp32_to_fp16(s_opt);
        float d_val = fp16_to_fp32(d16);
        if (steps > 1 && d_val > 0.0f) {
            float inv_dv = 1.0f / d_val;
            for (int i = 0; i < avail; ++i) {
                int q = (int)std::lrintf(buf[i] * inv_dv);
                q_cur[i] = std::max(-8, std::min(7, q));
            }
        }
        double err = 0.0;
        for (int i = 0; i < avail; ++i) {
            double diff = (double)buf[i] - (double)d_val * (double)q_cur[i];
            err += diff * diff;
        }
        if (err < best_err) {
            best_err = err;
            best_d = d16;
            std::memcpy(best_q, q_cur, sizeof(best_q));
        }
    }
    std::memcpy(blk_out, &best_d, 2);
    for (int l = 0; l < 32; ++l) {
        uint8_t u0 = (uint8_t)(best_q[l] + 8);
        uint8_t u1 = (uint8_t)(best_q[l + 32] + 8);
        blk_out[2 + l] = (uint8_t)((u0 & 0x0Fu) | ((u1 & 0x0Fu) << 4));
    }
}

static void quant_row_q4_repack(const float *src, uint8_t *dst, uint64_t cols) {
    uint64_t nb = (cols + 63u) / 64u;
    for (uint64_t b = 0; b < nb; ++b) {
        uint64_t base = b * 64u;
        int avail = (int)std::min<uint64_t>(64u, cols - base);
        quant_group64_q4r(src + base, avail, 12, dst + b * 34u);
    }
}

struct GgufTensor {
    std::string name;
    uint32_t ndim;
    uint64_t dims[4];
    uint32_t ttype;
    uint64_t offset;
};

static std::string read_gguf_str(FILE *f) {
    uint64_t len = 0;
    if (std::fread(&len, 8, 1, f) != 1) return "";
    std::string s(len, '\0');
    if (len > 0 && std::fread(&s[0], 1, len, f) != len) return "";
    return s;
}

static void skip_gguf_val(FILE *f, uint32_t t) {
    switch (t) {
        case 0: case 1: case 7: std::fseek(f, 1, SEEK_CUR); break;
        case 2: case 3: std::fseek(f, 2, SEEK_CUR); break;
        case 4: case 5: case 6: std::fseek(f, 4, SEEK_CUR); break;
        case 10: case 11: case 12: std::fseek(f, 8, SEEK_CUR); break;
        case 8: { uint64_t l = 0; if (std::fread(&l, 8, 1, f) == 1) std::fseek(f, (long)l, SEEK_CUR); break; }
        case 9: {
            uint32_t et = 0; uint64_t cnt = 0;
            if (std::fread(&et, 4, 1, f) == 1 && std::fread(&cnt, 8, 1, f) == 1) {
                for (uint64_t i = 0; i < cnt; ++i) skip_gguf_val(f, et);
            }
            break;
        }
        default: break;
    }
}

#pragma pack(push, 1)
struct MtpSidecarHeader {
    char     magic[8];     /* "MTPB64R1" */
    uint32_t n_tensors;    /* 15 */
    uint32_t reserved;
    uint32_t hidden_size;  /* 5120 */
    uint32_t n_heads;      /* 24 */
    uint32_t n_kv_heads;   /* 4 */
    uint32_t head_dim;     /* 256 */
    uint32_t rope_dim;     /* 64 */
    uint32_t ffn_dim;      /* 17408 */
    float    rope_theta;   /* 1e7 */
    float    rms_eps;      /* 1e-6 */
};

struct MtpTensorDesc {
    char     name[64];
    uint32_t rows;
    uint32_t cols;
    uint32_t dtype;        /* 0 = F32, 100 = Q4_REPACK */
    uint32_t reserved;
    uint64_t data_offset;
    uint64_t data_bytes;
};
#pragma pack(pop)

int main(int argc, char **argv) {
    const char *gguf_path = (argc > 1) ? argv[1] :
        "/mnt/c/Workstation/AI-Models/Language/Qwen/AtomicChat-Qwen3.8-27B-Uncensored/Qwen3.8-27B-Uncensored-Q8_0.gguf";
    const char *out_path = (argc > 2) ? argv[2] : "mtp_blk64_q4r.bin";

    FILE *f = std::fopen(gguf_path, "rb");
    if (!f) { std::perror("fopen gguf"); return 1; }

    uint32_t magic = 0, ver = 0;
    uint64_t n_tensors = 0, n_kv = 0;
    if (std::fread(&magic, 4, 1, f) != 1 || std::fread(&ver, 4, 1, f) != 1 ||
        std::fread(&n_tensors, 8, 1, f) != 1 || std::fread(&n_kv, 8, 1, f) != 1) {
        std::fprintf(stderr, "Failed to read GGUF header\n");
        return 1;
    }

    uint64_t alignment = 32;
    for (uint64_t i = 0; i < n_kv; ++i) {
        std::string k = read_gguf_str(f);
        uint32_t t = 0;
        if (std::fread(&t, 4, 1, f) != 1) return 1;
        if (k == "general.alignment" && t == 4) {
            uint32_t a = 32;
            std::fread(&a, 4, 1, f);
            alignment = a;
        } else {
            skip_gguf_val(f, t);
        }
    }

    std::vector<GgufTensor> targets;
    for (uint64_t i = 0; i < n_tensors; ++i) {
        GgufTensor gt{};
        gt.name = read_gguf_str(f);
        std::fread(&gt.ndim, 4, 1, f);
        for (uint32_t d = 0; d < gt.ndim; ++d) std::fread(&gt.dims[d], 8, 1, f);
        std::fread(&gt.ttype, 4, 1, f);
        std::fread(&gt.offset, 8, 1, f);
        if (gt.name.rfind("blk.64.", 0) == 0) {
            targets.push_back(gt);
        }
    }

    uint64_t cur_pos = (uint64_t)std::ftell(f);
    uint64_t data_start = (cur_pos + alignment - 1u) / alignment * alignment;
    std::printf("Found %zu blk.64.* tensors (data_start=%llu, alignment=%llu)\n",
                targets.size(), (unsigned long long)data_start, (unsigned long long)alignment);

    if (targets.size() != 15) {
        std::fprintf(stderr, "Expected 15 blk.64 tensors, got %zu\n", targets.size());
        return 1;
    }

    MtpSidecarHeader hdr{};
    std::memcpy(hdr.magic, "MTPB64R1", 8);
    hdr.n_tensors   = (uint32_t)targets.size();
    hdr.hidden_size = 5120u;
    hdr.n_heads     = 24u;
    hdr.n_kv_heads  = 4u;
    hdr.head_dim    = 256u;
    hdr.rope_dim    = 64u;
    hdr.ffn_dim     = 17408u;
    hdr.rope_theta  = 10000000.0f;
    hdr.rms_eps     = 1e-6f;

    std::vector<MtpTensorDesc> descs(targets.size());
    std::vector<std::vector<uint8_t>> payloads(targets.size());

    uint64_t cur_off = sizeof(MtpSidecarHeader) + targets.size() * sizeof(MtpTensorDesc);
    cur_off = (cur_off + 63u) / 64u * 64u;

    for (size_t i = 0; i < targets.size(); ++i) {
        const auto &gt = targets[i];
        auto &desc = descs[i];
        std::memset(&desc, 0, sizeof(desc));
        std::snprintf(desc.name, sizeof(desc.name), "%s", gt.name.c_str());

        uint32_t cols = (uint32_t)gt.dims[0];
        uint32_t rows = (gt.ndim >= 2) ? (uint32_t)gt.dims[1] : 1u;
        desc.rows = rows;
        desc.cols = cols;

        if (gt.ttype == 0) {
            /* F32 */
            desc.dtype = 0u;
            uint64_t bytes = (uint64_t)rows * cols * 4u;
            payloads[i].resize(bytes);
            fseeko(f, (off_t)(data_start + gt.offset), SEEK_SET);
            if (std::fread(payloads[i].data(), 1, bytes, f) != bytes) {
                std::fprintf(stderr, "Read error on %s\n", gt.name.c_str());
                return 1;
            }
            desc.data_offset = cur_off;
            desc.data_bytes  = bytes;
        } else if (gt.ttype == 13) {
            /* Q5_K -> Q4_REPACK */
            desc.dtype = 100u;
            uint64_t src_row_bytes = ((cols + 255u) / 256u) * 176u;
            uint64_t src_bytes = (uint64_t)rows * src_row_bytes;
            std::vector<uint8_t> src_buf(src_bytes);
            fseeko(f, (off_t)(data_start + gt.offset), SEEK_SET);
            if (std::fread(src_buf.data(), 1, src_bytes, f) != src_bytes) {
                std::fprintf(stderr, "Read error on %s\n", gt.name.c_str());
                return 1;
            }
            uint64_t dst_row_bytes = ((cols + 63u) / 64u) * 34u;
            uint64_t dst_bytes = (uint64_t)rows * dst_row_bytes;
            payloads[i].resize(dst_bytes);

            #pragma omp parallel for schedule(static)
            for (uint32_t r = 0; r < rows; ++r) {
                std::vector<float> frow(cols);
                const uint8_t *srow = src_buf.data() + (size_t)r * src_row_bytes;
                uint64_t nb5 = (cols + 255u) / 256u;
                float tmp[256];
                for (uint64_t b = 0; b < nb5; ++b) {
                    dequant_q5k_block(tmp, srow + b * 176u);
                    uint64_t base = b * 256u;
                    uint64_t n = std::min<uint64_t>(256u, cols - base);
                    std::memcpy(frow.data() + base, tmp, n * sizeof(float));
                }
                quant_row_q4_repack(frow.data(), payloads[i].data() + (size_t)r * dst_row_bytes, cols);
            }
            desc.data_offset = cur_off;
            desc.data_bytes  = dst_bytes;
        } else {
            std::fprintf(stderr, "Unexpected dtype %u for %s\n", gt.ttype, gt.name.c_str());
            return 1;
        }
        std::printf("  %-36s [%5u x %5u] dtype=%3u -> %7.2f MiB\n",
                    desc.name, desc.rows, desc.cols, desc.dtype, (double)desc.data_bytes / (1024.0 * 1024.0));
        cur_off += desc.data_bytes;
        cur_off = (cur_off + 63u) / 64u * 64u;
    }
    std::fclose(f);

    FILE *out = std::fopen(out_path, "wb");
    if (!out) { std::perror("fopen out"); return 1; }
    std::fwrite(&hdr, sizeof(hdr), 1, out);
    std::fwrite(descs.data(), sizeof(MtpTensorDesc), descs.size(), out);
    for (size_t i = 0; i < payloads.size(); ++i) {
        uint64_t pos = (uint64_t)std::ftell(out);
        while (pos < descs[i].data_offset) {
            uint8_t z = 0;
            std::fwrite(&z, 1, 1, out);
            pos++;
        }
        std::fwrite(payloads[i].data(), 1, payloads[i].size(), out);
    }
    std::fclose(out);
    std::printf("Wrote %s (%.2f MiB total)\n", out_path, (double)cur_off / (1024.0 * 1024.0));
    return 0;
}

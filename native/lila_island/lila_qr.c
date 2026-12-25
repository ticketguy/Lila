#include "lila_qr.h"
#include <string.h>

#define QR_DATA_CW 80
#define QR_EC_CW   20
#define QR_TOT_CW  (QR_DATA_CW + QR_EC_CW)

static uint8_t gf_mul(uint8_t x, uint8_t y) {
    uint8_t r = 0;
    for (int i = 0; i < 8; ++i) {
        if (y & 1) r ^= x;
        int hi = (x & 0x80) != 0;
        x <<= 1;
        if (hi) x ^= 0x1D; /* 0x11D mod 256 */
        y >>= 1;
    }
    return r;
}

static void rs_compute_ec(const uint8_t *data, int data_len, uint8_t *ec, int ec_len) {
    /* Build generator polynomial of degree ec_len */
    uint8_t gen[QR_EC_CW + 1];
    memset(gen, 0, sizeof(gen));
    gen[0] = 1;
    uint8_t root = 1;
    for (int i = 0; i < ec_len; ++i) {
        for (int j = i + 1; j >= 1; --j) {
            gen[j] = (uint8_t)(gen[j] ^ gf_mul(gen[j - 1], root));
        }
        /* root *= 2 in GF(256) */
        int hi = (root & 0x80) != 0;
        root <<= 1;
        if (hi) root ^= 0x1D;
    }

    memset(ec, 0, (size_t)ec_len);
    for (int i = 0; i < data_len; ++i) {
        uint8_t factor = (uint8_t)(data[i] ^ ec[0]);
        memmove(ec, ec + 1, (size_t)(ec_len - 1));
        ec[ec_len - 1] = 0;
        for (int j = 0; j < ec_len; ++j) {
            ec[j] ^= gf_mul(gen[j + 1], factor);
        }
    }
}

static void set_func(uint8_t *mod, uint8_t *is_fn, int x, int y, int val) {
    if (x < 0 || x >= LILA_QR_SIZE || y < 0 || y >= LILA_QR_SIZE) return;
    int idx = y * LILA_QR_SIZE + x;
    mod[idx] = (uint8_t)(val ? 1 : 0);
    is_fn[idx] = 1;
}

static void draw_finder(uint8_t *mod, uint8_t *is_fn, int ox, int oy) {
    for (int dy = -1; dy <= 7; ++dy) {
        for (int dx = -1; dx <= 7; ++dx) {
            int x = ox + dx, y = oy + dy;
            if (x < 0 || x >= LILA_QR_SIZE || y < 0 || y >= LILA_QR_SIZE) continue;
            int dark = 0;
            if (dx >= 0 && dx <= 6 && dy >= 0 && dy <= 6) {
                if (dx == 0 || dx == 6 || dy == 0 || dy == 6 ||
                    (dx >= 2 && dx <= 4 && dy >= 2 && dy <= 4)) {
                    dark = 1;
                }
            }
            set_func(mod, is_fn, x, y, dark);
        }
    }
}

static void draw_alignment(uint8_t *mod, uint8_t *is_fn, int cx, int cy) {
    for (int dy = -2; dy <= 2; ++dy) {
        for (int dx = -2; dx <= 2; ++dx) {
            int adx = dx < 0 ? -dx : dx;
            int ady = dy < 0 ? -dy : dy;
            int d = adx > ady ? adx : ady;
            set_func(mod, is_fn, cx + dx, cy + dy, (d == 0 || d == 2) ? 1 : 0);
        }
    }
}

static void draw_format_bits(uint8_t *mod, uint8_t *is_fn, int mask) {
    /* EC level L = 01 (binary) */
    int data = (1 << 3) | (mask & 7);
    int rem = data;
    for (int i = 0; i < 10; ++i) {
        rem = (rem << 1) ^ (((rem >> 9) & 1) * 0x537);
    }
    int bits = ((data << 10) | rem) ^ 0x5412;

    /* Copy 1: around top-left finder */
    for (int i = 0; i <= 5; ++i) set_func(mod, is_fn, 8, i, (bits >> i) & 1);
    set_func(mod, is_fn, 8, 7, (bits >> 6) & 1);
    set_func(mod, is_fn, 8, 8, (bits >> 7) & 1);
    set_func(mod, is_fn, 7, 8, (bits >> 8) & 1);
    for (int i = 9; i < 15; ++i) set_func(mod, is_fn, 14 - i, 8, (bits >> i) & 1);

    /* Copy 2: bottom-left & top-right */
    for (int i = 0; i < 8; ++i) set_func(mod, is_fn, LILA_QR_SIZE - 1 - i, 8, (bits >> i) & 1);
    for (int i = 8; i < 15; ++i) set_func(mod, is_fn, 8, LILA_QR_SIZE - 15 + i, (bits >> i) & 1);
    set_func(mod, is_fn, 8, LILA_QR_SIZE - 8, 1); /* Dark module */
}

static int mask_bit(int mask, int x, int y) {
    switch (mask) {
    case 0: return ((x + y) % 2) == 0;
    case 1: return (y % 2) == 0;
    case 2: return (x % 3) == 0;
    case 3: return ((x + y) % 3) == 0;
    case 4: return (((y / 2) + (x / 3)) % 2) == 0;
    case 5: return (((x * y) % 2) + ((x * y) % 3)) == 0;
    case 6: return ((((x * y) % 2) + ((x * y) % 3)) % 2) == 0;
    case 7: return ((((x + y) % 2) + ((x * y) % 3)) % 2) == 0;
    default: return 0;
    }
}

static int eval_penalty(const uint8_t *m) {
    int pen = 0;
    /* Rule 1: 5+ consecutive same-color modules in rows and cols */
    for (int y = 0; y < LILA_QR_SIZE; ++y) {
        int run = 1;
        for (int x = 1; x < LILA_QR_SIZE; ++x) {
            if (m[y * LILA_QR_SIZE + x] == m[y * LILA_QR_SIZE + x - 1]) {
                ++run;
                if (run == 5) pen += 3;
                else if (run > 5) pen += 1;
            } else {
                run = 1;
            }
        }
    }
    for (int x = 0; x < LILA_QR_SIZE; ++x) {
        int run = 1;
        for (int y = 1; y < LILA_QR_SIZE; ++y) {
            if (m[y * LILA_QR_SIZE + x] == m[(y - 1) * LILA_QR_SIZE + x]) {
                ++run;
                if (run == 5) pen += 3;
                else if (run > 5) pen += 1;
            } else {
                run = 1;
            }
        }
    }
    /* Rule 2: 2x2 blocks */
    for (int y = 0; y < LILA_QR_SIZE - 1; ++y) {
        for (int x = 0; x < LILA_QR_SIZE - 1; ++x) {
            uint8_t c = m[y * LILA_QR_SIZE + x];
            if (c == m[y * LILA_QR_SIZE + x + 1] &&
                c == m[(y + 1) * LILA_QR_SIZE + x] &&
                c == m[(y + 1) * LILA_QR_SIZE + x + 1]) {
                pen += 3;
            }
        }
    }
    /* Rule 4: dark ratio */
    int dark = 0;
    for (int i = 0; i < LILA_QR_SIZE * LILA_QR_SIZE; ++i) dark += m[i];
    int total = LILA_QR_SIZE * LILA_QR_SIZE;
    int pct = (dark * 100) / total;
    int diff = pct - 50;
    if (diff < 0) diff = -diff;
    pen += (diff / 5) * 10;
    return pen;
}

int lila_qr_encode(const char *text, uint8_t modules[LILA_QR_SIZE * LILA_QR_SIZE]) {
    if (!text || !modules) return -1;
    size_t len = strlen(text);
    if (len == 0 || len > LILA_QR_MAX_BYTES) return -1;

    uint8_t cw[QR_TOT_CW];
    memset(cw, 0, sizeof(cw));

    /* Bitstream: 4-bit mode (0100 = Byte), 8-bit length, payload, 4-bit terminator */
    int bit_pos = 0;
    #define PUSH_BITS(val, nbits) do { \
        for (int _b = (nbits) - 1; _b >= 0; --_b) { \
            if (((val) >> _b) & 1) cw[bit_pos >> 3] |= (uint8_t)(1u << (7 - (bit_pos & 7))); \
            ++bit_pos; \
        } \
    } while (0)

    PUSH_BITS(0x4, 4);
    PUSH_BITS((int)len, 8);
    for (size_t i = 0; i < len; ++i) {
        PUSH_BITS((uint8_t)text[i], 8);
    }
    int rem_bits = QR_DATA_CW * 8 - bit_pos;
    int term = rem_bits < 4 ? rem_bits : 4;
    if (term > 0) PUSH_BITS(0, term);
    while (bit_pos & 7) PUSH_BITS(0, 1);

    int byte_pos = bit_pos >> 3;
    uint8_t pad[2] = { 0xEC, 0x11 };
    int pi = 0;
    while (byte_pos < QR_DATA_CW) {
        cw[byte_pos++] = pad[pi];
        pi ^= 1;
    }
    #undef PUSH_BITS

    rs_compute_ec(cw, QR_DATA_CW, cw + QR_DATA_CW, QR_EC_CW);

    uint8_t base_mod[LILA_QR_SIZE * LILA_QR_SIZE];
    uint8_t is_fn[LILA_QR_SIZE * LILA_QR_SIZE];
    memset(base_mod, 0, sizeof(base_mod));
    memset(is_fn, 0, sizeof(is_fn));

    draw_finder(base_mod, is_fn, 0, 0);
    draw_finder(base_mod, is_fn, LILA_QR_SIZE - 7, 0);
    draw_finder(base_mod, is_fn, 0, LILA_QR_SIZE - 7);
    draw_alignment(base_mod, is_fn, 26, 26);

    for (int i = 8; i < LILA_QR_SIZE - 8; ++i) {
        if (!is_fn[6 * LILA_QR_SIZE + i]) set_func(base_mod, is_fn, i, 6, (i % 2) == 0);
        if (!is_fn[i * LILA_QR_SIZE + 6]) set_func(base_mod, is_fn, 6, i, (i % 2) == 0);
    }
    draw_format_bits(base_mod, is_fn, 0); /* reserve format cells */

    /* Place codewords in standard zigzag */
    int bit_idx = 0;
    int total_bits = QR_TOT_CW * 8;
    int dir_up = 1;
    for (int right = LILA_QR_SIZE - 1; right >= 1; right -= 2) {
        if (right == 6) right = 5;
        for (int step = 0; step < LILA_QR_SIZE; ++step) {
            int y = dir_up ? (LILA_QR_SIZE - 1 - step) : step;
            for (int dx = 0; dx < 2; ++dx) {
                int x = right - dx;
                int idx = y * LILA_QR_SIZE + x;
                if (is_fn[idx]) continue;
                int bit = 0;
                if (bit_idx < total_bits) {
                    bit = (cw[bit_idx >> 3] >> (7 - (bit_idx & 7))) & 1;
                    ++bit_idx;
                }
                base_mod[idx] = (uint8_t)bit;
            }
        }
        dir_up = !dir_up;
    }

    int best_mask = 0;
    int best_pen = 0x7FFFFFFF;
    uint8_t cand[LILA_QR_SIZE * LILA_QR_SIZE];
    for (int mask = 0; mask < 8; ++mask) {
        memcpy(cand, base_mod, sizeof(cand));
        for (int y = 0; y < LILA_QR_SIZE; ++y) {
            for (int x = 0; x < LILA_QR_SIZE; ++x) {
                int idx = y * LILA_QR_SIZE + x;
                if (!is_fn[idx] && mask_bit(mask, x, y)) {
                    cand[idx] ^= 1;
                }
            }
        }
        draw_format_bits(cand, is_fn, mask);
        int pen = eval_penalty(cand);
        if (pen < best_pen) {
            best_pen = pen;
            best_mask = mask;
            memcpy(modules, cand, sizeof(cand));
        }
    }
    (void)best_mask;
    return 0;
}

/*
 * asi_uefi_boot.c — Bare-Metal x86-64 UEFI ASI Inference Application
 *
 * Pure freestanding C11, zero OS/glibc/heap dependencies.
 * Links ../../asi/asi_mcu.c directly and embeds a valid .asi v2 cartridge in .rodata.
 */

#include <stddef.h>
#include <stdint.h>

#include "../../asi/asi_mcu.h"
#include "asi_embed_cart.h"

#if defined(__x86_64__)
#define EFIAPI __attribute__((ms_abi))
#else
#define EFIAPI
#endif

typedef uintptr_t EFI_STATUS;
typedef void     *EFI_HANDLE;
typedef uint16_t  CHAR16;

#define EFI_SUCCESS 0u

typedef struct {
    uint64_t Signature;
    uint32_t Revision;
    uint32_t HeaderSize;
    uint32_t CRC32;
    uint32_t Reserved;
} EFI_TABLE_HEADER;

typedef struct EFI_SIMPLE_TEXT_OUTPUT_PROTOCOL EFI_SIMPLE_TEXT_OUTPUT_PROTOCOL;

typedef EFI_STATUS (EFIAPI *EFI_TEXT_RESET)(
    EFI_SIMPLE_TEXT_OUTPUT_PROTOCOL *This,
    uint8_t ExtendedVerification);

typedef EFI_STATUS (EFIAPI *EFI_TEXT_STRING)(
    EFI_SIMPLE_TEXT_OUTPUT_PROTOCOL *This,
    const CHAR16 *String);

struct EFI_SIMPLE_TEXT_OUTPUT_PROTOCOL {
    EFI_TEXT_RESET  Reset;
    EFI_TEXT_STRING OutputString;
    void           *TestString;
    void           *QueryMode;
    void           *SetMode;
    void           *SetAttribute;
    void           *ClearScreen;
    void           *SetCursorPosition;
    void           *EnableCursor;
    void           *Mode;
};

typedef struct {
    EFI_TABLE_HEADER                Hdr;
    CHAR16                         *FirmwareVendor;
    uint32_t                        FirmwareRevision;
    EFI_HANDLE                      ConsoleInHandle;
    void                           *ConIn;
    EFI_HANDLE                      ConsoleOutHandle;
    EFI_SIMPLE_TEXT_OUTPUT_PROTOCOL *ConOut;
    EFI_HANDLE                      StandardErrorHandle;
    EFI_SIMPLE_TEXT_OUTPUT_PROTOCOL *StdErr;
    void                           *RuntimeServices;
    void                           *BootServices;
    size_t                          NumberOfTableEntries;
    void                           *ConfigurationTable;
} EFI_SYSTEM_TABLE;

static inline uint64_t rdtsc_read(void)
{
    uint32_t lo, hi;
    __asm__ volatile ("rdtsc" : "=a"(lo), "=d"(hi));
    return ((uint64_t)hi << 32) | (uint64_t)lo;
}

static void uefi_puts(EFI_SIMPLE_TEXT_OUTPUT_PROTOCOL *con, const char *s)
{
    CHAR16 buf[128];
    size_t idx = 0u;
    if (!con || !con->OutputString || !s) return;
    while (*s) {
        if (*s == '\n') {
            if (idx + 2u >= 127u) {
                buf[idx] = 0u;
                con->OutputString(con, buf);
                idx = 0u;
            }
            buf[idx++] = (CHAR16)'\r';
            buf[idx++] = (CHAR16)'\n';
        } else {
            if (idx + 1u >= 127u) {
                buf[idx] = 0u;
                con->OutputString(con, buf);
                idx = 0u;
            }
            buf[idx++] = (CHAR16)(uint8_t)(*s);
        }
        s++;
    }
    if (idx > 0u) {
        buf[idx] = 0u;
        con->OutputString(con, buf);
    }
}

static void uefi_put_u64(EFI_SIMPLE_TEXT_OUTPUT_PROTOCOL *con, uint64_t v)
{
    char tmp[24];
    int p = 23;
    tmp[p--] = '\0';
    if (v == 0u) {
        tmp[p--] = '0';
    } else {
        while (v > 0u && p >= 0) {
            tmp[p--] = (char)('0' + (v % 10u));
            v /= 10u;
        }
    }
    uefi_puts(con, &tmp[p + 1]);
}

static void uefi_put_hex64(EFI_SIMPLE_TEXT_OUTPUT_PROTOCOL *con, uint64_t v)
{
    static const char hex[] = "0123456789abcdef";
    char buf[19];
    buf[0] = '0';
    buf[1] = 'x';
    for (int i = 0; i < 16; i++) {
        buf[2 + i] = hex[(v >> ((15 - i) * 4)) & 0xFu];
    }
    buf[18] = '\0';
    uefi_puts(con, buf);
}

static void uefi_put_f32(EFI_SIMPLE_TEXT_OUTPUT_PROTOCOL *con, float x)
{
    if (x < 0.0f) {
        uefi_puts(con, "-");
        x = -x;
    }
    uint64_t scaled = (uint64_t)(x * 10000.0f + 0.5f);
    uint64_t whole = scaled / 10000u;
    uint64_t frac = scaled % 10000u;
    uefi_put_u64(con, whole);
    uefi_puts(con, ".");
    char fbuf[5];
    fbuf[0] = (char)('0' + (frac / 1000u) % 10u);
    fbuf[1] = (char)('0' + (frac / 100u) % 10u);
    fbuf[2] = (char)('0' + (frac / 10u) % 10u);
    fbuf[3] = (char)('0' + (frac % 10u));
    fbuf[4] = '\0';
    uefi_puts(con, fbuf);
}

static uint8_t g_static_arena_mem[4096];

/* Required by MSVC/COFF x86_64 ABI when floating-point is used with -nostdlib */
int _fltused = 0;

EFI_STATUS EFIAPI efi_main(EFI_HANDLE ImageHandle, EFI_SYSTEM_TABLE *SystemTable)
{
    (void)ImageHandle;
    if (!SystemTable || !SystemTable->ConOut) return EFI_SUCCESS;
    EFI_SIMPLE_TEXT_OUTPUT_PROTOCOL *con = SystemTable->ConOut;

    uefi_puts(con, "[ASI-UEFI] Bare-Metal x86-64 Inference Boot\n");

    AsiMcuCart cart;
    int rc = asi_mcu_cart_open_mem(e09_asi_cart, E09_CART_SIZE, 1, &cart);
    if (rc != 0) {
        uefi_puts(con, "[ASI-UEFI] ERROR: cart_open_mem failed rc=");
        uefi_put_u64(con, (uint64_t)(rc < 0 ? -rc : rc));
        uefi_puts(con, "\n");
        return EFI_SUCCESS;
    }

    AsiMcuWeights weights;
    if (asi_mcu_weights_open(&cart, &weights) != 0) {
        uefi_puts(con, "[ASI-UEFI] ERROR: weights_open failed\n");
        return EFI_SUCCESS;
    }

    uefi_puts(con, "[ASI-UEFI] CRC-64 verified: ");
    uefi_put_hex64(con, E09_CART_WEIGHTS_CRC64);
    uefi_puts(con, " | tensors=");
    uefi_put_u64(con, weights.n_tensors);
    uefi_puts(con, "\n");

    AsiMcuArena arena;
    asi_mcu_arena_init(&arena, g_static_arena_mem, sizeof(g_static_arena_mem));

    static const float in_vec[8] = {
        0.25f, -0.50f, 0.75f, 0.10f, -0.20f, 0.40f, 0.60f, -0.15f
    };
    float out_vec[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    uint64_t t0 = rdtsc_read();
    rc = asi_mcu_eval_mlp_cart(&weights, &arena, in_vec, 8u, 2u,
                               ASI_MCU_ACT_RELU, 1u, out_vec, 4u);
    uint64_t t1 = rdtsc_read();

    if (rc != 0) {
        uefi_puts(con, "[ASI-UEFI] ERROR: eval_mlp_cart failed\n");
        return EFI_SUCCESS;
    }

    uint32_t argmax = 0u;
    for (uint32_t i = 1u; i < 4u; i++) {
        if (out_vec[i] > out_vec[argmax]) argmax = i;
    }

    uefi_puts(con, "[ASI-UEFI] Forward OK | cycles=");
    uefi_put_u64(con, t1 - t0);
    uefi_puts(con, " | arena_peak=");
    uefi_put_u64(con, (uint64_t)asi_mcu_arena_peak(&arena));
    uefi_puts(con, "B | probs=[");
    for (uint32_t i = 0u; i < 4u; i++) {
        if (i > 0u) uefi_puts(con, ", ");
        uefi_put_f32(con, out_vec[i]);
    }
    uefi_puts(con, "] | argmax=");
    uefi_put_u64(con, argmax);
    uefi_puts(con, "\n");

    return EFI_SUCCESS;
}

EFI_STATUS EFIAPI EfiMain(EFI_HANDLE ImageHandle, EFI_SYSTEM_TABLE *SystemTable)
{
    return efi_main(ImageHandle, SystemTable);
}

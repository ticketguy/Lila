/*
 * asi_multiboot2.c — Bare-Metal x86-64 Multiboot2 ELF64 ASI Inference Kernel
 *
 * Pure freestanding C11 (-target x86_64-freestanding-none -ffreestanding -nostdlib).
 * Zero OS/glibc/heap dependencies. Outputs over COM1 serial (0x3F8).
 */

#include <stddef.h>
#include <stdint.h>

#include "../../asi/asi_mcu.h"
#include "asi_embed_cart.h"

#define MULTIBOOT2_HEADER_MAGIC 0xE85250D6u
#define MULTIBOOT2_ARCH_I386    0u

typedef struct __attribute__((packed, aligned(8))) {
    uint32_t magic;
    uint32_t architecture;
    uint32_t header_length;
    uint32_t checksum;
    uint16_t end_type;
    uint16_t end_flags;
    uint32_t end_size;
} Multiboot2Header;

__attribute__((section(".multiboot2"), used))
const Multiboot2Header g_mb2_header = {
    MULTIBOOT2_HEADER_MAGIC,
    MULTIBOOT2_ARCH_I386,
    sizeof(Multiboot2Header),
    (uint32_t)(0u - (MULTIBOOT2_HEADER_MAGIC + MULTIBOOT2_ARCH_I386 + (uint32_t)sizeof(Multiboot2Header))),
    0u,
    0u,
    8u
};

#define COM1_PORT 0x3F8u

static inline void outb(uint16_t port, uint8_t val)
{
    __asm__ volatile ("outb %0, %1" : : "a"(val), "Nd"(port));
}

static inline uint8_t inb(uint16_t port)
{
    uint8_t ret;
    __asm__ volatile ("inb %1, %0" : "=a"(ret) : "Nd"(port));
    return ret;
}

static inline uint64_t rdtsc_read(void)
{
    uint32_t lo, hi;
    __asm__ volatile ("rdtsc" : "=a"(lo), "=d"(hi));
    return ((uint64_t)hi << 32) | (uint64_t)lo;
}

static void serial_init(void)
{
    outb(COM1_PORT + 1u, 0x00u); /* Disable interrupts */
    outb(COM1_PORT + 3u, 0x80u); /* Enable DLAB */
    outb(COM1_PORT + 0u, 0x01u); /* 115200 baud (divisor = 1) */
    outb(COM1_PORT + 1u, 0x00u);
    outb(COM1_PORT + 3u, 0x03u); /* 8N1 */
    outb(COM1_PORT + 2u, 0xC7u); /* Enable FIFO */
    outb(COM1_PORT + 4u, 0x0Bu); /* IRQs enabled, RTS/DSR set */
}

static void serial_putc(char c)
{
    if (c == '\n') {
        while ((inb(COM1_PORT + 5u) & 0x20u) == 0u) {}
        outb(COM1_PORT, '\r');
    }
    while ((inb(COM1_PORT + 5u) & 0x20u) == 0u) {}
    outb(COM1_PORT, (uint8_t)c);
}

static void serial_puts(const char *s)
{
    while (s && *s) {
        serial_putc(*s++);
    }
}

static void serial_put_u64(uint64_t v)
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
    serial_puts(&tmp[p + 1]);
}

static void serial_put_hex64(uint64_t v)
{
    static const char hex[] = "0123456789abcdef";
    serial_puts("0x");
    for (int i = 15; i >= 0; i--) {
        serial_putc(hex[(v >> (i * 4)) & 0xFu]);
    }
}

static void serial_put_f32(float x)
{
    if (x < 0.0f) {
        serial_putc('-');
        x = -x;
    }
    uint64_t scaled = (uint64_t)(x * 10000.0f + 0.5f);
    uint64_t whole = scaled / 10000u;
    uint64_t frac = scaled % 10000u;
    serial_put_u64(whole);
    serial_putc('.');
    serial_putc((char)('0' + (frac / 1000u) % 10u));
    serial_putc((char)('0' + (frac / 100u) % 10u));
    serial_putc((char)('0' + (frac / 10u) % 10u));
    serial_putc((char)('0' + (frac % 10u)));
}

static uint8_t g_static_arena_mem[4096];
__attribute__((aligned(16))) uint8_t g_boot_stack[16384];

void kmain(void)
{
    serial_init();
    serial_puts("[ASI-MB2] Bare-Metal x86-64 ELF64 Inference Kernel\n");

    AsiMcuCart cart;
    int rc = asi_mcu_cart_open_mem(e09_asi_cart, E09_CART_SIZE, 1, &cart);
    if (rc != 0) {
        serial_puts("[ASI-MB2] ERROR: cart_open_mem failed\n");
        goto halt;
    }

    AsiMcuWeights weights;
    if (asi_mcu_weights_open(&cart, &weights) != 0) {
        serial_puts("[ASI-MB2] ERROR: weights_open failed\n");
        goto halt;
    }

    serial_puts("[ASI-MB2] CRC-64 verified: ");
    serial_put_hex64(E09_CART_WEIGHTS_CRC64);
    serial_puts(" | tensors=");
    serial_put_u64(weights.n_tensors);
    serial_puts("\n");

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
        serial_puts("[ASI-MB2] ERROR: eval_mlp_cart failed\n");
        goto halt;
    }

    uint32_t argmax = 0u;
    for (uint32_t i = 1u; i < 4u; i++) {
        if (out_vec[i] > out_vec[argmax]) argmax = i;
    }

    serial_puts("[ASI-MB2] Forward OK | cycles=");
    serial_put_u64(t1 - t0);
    serial_puts(" | arena_peak=");
    serial_put_u64((uint64_t)asi_mcu_arena_peak(&arena));
    serial_puts("B | probs=[");
    for (uint32_t i = 0u; i < 4u; i++) {
        if (i > 0u) serial_puts(", ");
        serial_put_f32(out_vec[i]);
    }
    serial_puts("] | argmax=");
    serial_put_u64(argmax);
    serial_puts("\n");

halt:
    for (;;) {
        __asm__ volatile ("cli; hlt");
    }
}

__attribute__((naked)) void _start(void)
{
    __asm__ volatile (
        "cld\n\t"
        "lea g_boot_stack(%rip), %rsp\n\t"
        "add $16384, %rsp\n\t"
        "and $-16, %rsp\n\t"
        "mov %cr0, %rax\n\t"
        "and $~(1 << 2), %rax\n\t"
        "or $(1 << 1), %rax\n\t"
        "mov %rax, %cr0\n\t"
        "mov %cr4, %rax\n\t"
        "or $((1 << 9) | (1 << 10)), %rax\n\t"
        "mov %rax, %cr4\n\t"
        "call kmain\n\t"
        "1: cli\n\t"
        "hlt\n\t"
        "jmp 1b\n\t"
    );
}

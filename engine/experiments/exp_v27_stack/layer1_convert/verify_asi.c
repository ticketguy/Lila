#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "asi_v2.h"
#include "../include/asi_graph_v2.h"

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "Usage: %s <model.asi>\n", argv[0]);
        return 2;
    }
    setenv("LILA_ASI_VERIFY_CRC", "1", 1);

    AsiV2Cartridge cart;
    char err[512] = {0};
    if (asi_v2_open(argv[1], &cart, err, sizeof(err)) != 0) {
        fprintf(stderr, "FAIL asi_v2_open(%s): %s\n", argv[1], err);
        return 1;
    }

    printf("OK: asi_v2_open(%s) passed (LILA_ASI_VERIFY_CRC=1)\n", argv[1]);
    printf("  arch_id=%u (%s) n_layers=%u hidden=%u inter=%u heads=%u kv=%u head_dim=%u vocab=%u\n",
           cart.config.arch_id, asi_v2_arch_name(cart.config.arch_id),
           cart.config.n_layers, cart.config.hidden_size, cart.config.intermediate_size,
           cart.config.n_heads, cart.config.n_kv_heads, cart.config.head_dim, cart.config.vocab_size);
    printf("  file_size=%zu bytes (%.2f MiB), n_sections=%u, n_tensors=%u\n",
           cart.file_size, (double)cart.file_size / (1024.0 * 1024.0),
           cart.header.n_sections, cart.n_tensors);

    for (uint32_t i = 0; i < cart.header.n_sections; ++i) {
        const AsiV2SectionEntry *s = &cart.sections[i];
        printf("  sec[%u] type=0x%02x offset=%llu size=%llu crc64=0x%016llx\n",
               i, s->type, (unsigned long long)s->offset, (unsigned long long)s->size,
               (unsigned long long)s->checksum);
    }

    const AsiV2SectionEntry *w_sec = asi_v2_find_section(&cart, ASI_SEC_WEIGHTS);
    if (w_sec) {
        uintptr_t w_file_off = (uintptr_t)(cart.weights_data - cart.base);
        uint32_t unaligned_256k = 0;
        for (uint32_t i = 0; i < cart.n_tensors; ++i) {
            if (((w_file_off + cart.tensors[i].data_offset) % ASI_WAFER_ALIGN) != 0) {
                unaligned_256k++;
            }
        }
        printf("  weights_data_file_off=%zu (mod 262144 = %zu), unaligned_256k_tensors=%u/%u\n",
               (size_t)w_file_off, (size_t)(w_file_off % ASI_WAFER_ALIGN), unaligned_256k, cart.n_tensors);
    }

    const AsiV2SectionEntry *g_sec = asi_v2_find_section(&cart, ASI_SEC_GRAPH);
    if (g_sec && g_sec->size >= sizeof(AsiGraphV2Header)) {
        AsiGraphV2Header gh;
        memcpy(&gh, cart.base + g_sec->offset, sizeof(gh));
        printf("  ASIG0002: magic=%.8s ver=%u n_slots=%u n_nodes=%u n_state_slots=%u flags=0x%x\n",
               gh.magic, gh.format_version, gh.n_slots, gh.n_nodes, gh.n_state_slots, gh.flags);
    }

    const AsiV2SectionEntry *s_sec = asi_v2_find_section(&cart, ASI_SEC_SIEVE_SKETCH);
    if (s_sec && s_sec->size >= sizeof(AsiSieveSketchHeader)) {
        AsiSieveSketchHeader sh;
        memcpy(&sh, cart.base + s_sec->offset, sizeof(sh));
        printf("  ASISV01: magic=%.8s mode=%u vocab=%u hidden=%u n_tiles=%u quant=%u is_repack=%u\n",
               sh.magic, sh.mode, sh.vocab_size, sh.hidden_size, sh.n_tiles, sh.quant_type, sh.is_repacked);
    }

    asi_v2_close(&cart);
    return 0;
}

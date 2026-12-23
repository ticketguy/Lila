#ifndef LILA_QR_H
#define LILA_QR_H

#include <stdint.h>

/* ISO/IEC 18004 QR Code Version 4-L: 33x33 modules, up to 78 UTF-8/ASCII bytes */
#define LILA_QR_SIZE 33
#define LILA_QR_MAX_BYTES 78

/*
 * Encodes `text` into `modules` (row-major 33x33 array: 1 = dark, 0 = light).
 * Returns 0 on success, -1 if `text` is NULL/empty or longer than 78 bytes.
 */
int lila_qr_encode(const char *text, uint8_t modules[LILA_QR_SIZE * LILA_QR_SIZE]);

#endif /* LILA_QR_H */

#ifndef LILA_NATIVE_BENCH_H
#define LILA_NATIVE_BENCH_H

#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32)
#define LILA_BENCH_API __declspec(dllexport)
#else
#define LILA_BENCH_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* Stable C ABI for the native benchmark driver. No model weights are changed.
 * Requests are UTF-8 JSON objects with op="info", "tokenize", or "trial".
 * On success, response_json is allocated by the library and must be released
 * with lila_bench_free_string. On failure it is NULL and error contains a
 * bounded diagnostic. Exceptions never cross the C ABI.
 * Each trial owns its model and context; callers must serialize measurements.
 */
LILA_BENCH_API uint32_t lila_bench_abi_version(void);
LILA_BENCH_API int lila_bench_execute(const char *request_json,
                                    char **response_json,
                                    char *error,
                                    size_t error_capacity);
LILA_BENCH_API void lila_bench_free_string(char *response_json);

#ifdef __cplusplus
}
#endif

#endif

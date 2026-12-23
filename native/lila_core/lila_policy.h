/*
 * lila_policy.h — Pure C11 Harness Permission Policy & Sensitive-Arg Redactor
 *
 * Zero OS headers, zero malloc, exact parity with `src/harness/permissions.py`.
 * Runs identically on Windows, Linux, macOS, Mobile, and Bare-Metal MCUs.
 */

#ifndef LILA_POLICY_H
#define LILA_POLICY_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum LilaRiskLevel {
    LILA_RISK_LOW      = 0,
    LILA_RISK_MODERATE = 1,
    LILA_RISK_HIGH     = 2
} LilaRiskLevel;

typedef enum LilaPolicyMode {
    LILA_POLICY_AUTO     = 0, /* automatically allowed */
    LILA_POLICY_APPROVAL = 1, /* requires verified Owner Identity (OIA) approval */
    LILA_POLICY_DISABLED = 2  /* blocked / unknown tool fails closed */
} LilaPolicyMode;

typedef struct LilaPolicyDecision {
    LilaRiskLevel  risk;
    LilaPolicyMode mode;
    int            known_tool; /* 1 if explicitly registered, 0 if fail-closed unknown */
} LilaPolicyDecision;

/* Deterministic, zero-allocation policy lookup (unknown tools fail closed -> HIGH + APPROVAL) */
LilaPolicyDecision lila_policy_for(const char *tool_name);

/* Returns 1 if an argument key name is sensitive (password/token/secret/cookie/etc.) */
int lila_policy_is_sensitive_arg(const char *arg_name);

/* Redact sensitive value into out_buf (always NUL-terminated) */
void lila_policy_redact_arg(const char *arg_name, const char *raw_val, char *out_buf, size_t out_cap);

const char *lila_risk_str(LilaRiskLevel r);
const char *lila_mode_str(LilaPolicyMode m);

#ifdef __cplusplus
}
#endif

#endif /* LILA_POLICY_H */

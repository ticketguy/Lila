/*
 * lila_policy.c — Pure C11 Harness Permission Policy Engine (zero malloc, MCU-ready)
 */

#include "lila_policy.h"

#include <ctype.h>
#include <string.h>

typedef struct PolicyEntry {
    const char    *name;
    LilaRiskLevel  risk;
    LilaPolicyMode mode;
} PolicyEntry;

/* Exact parity with src/harness/permissions.py POLICIES table */
static const PolicyEntry k_policies[] = {
    /* Read-only operational tools */
    {"file_read",                    LILA_RISK_LOW,      LILA_POLICY_AUTO},
    {"file_list",                    LILA_RISK_LOW,      LILA_POLICY_AUTO},
    {"file_search",                  LILA_RISK_LOW,      LILA_POLICY_AUTO},
    {"schedule_list",                LILA_RISK_LOW,      LILA_POLICY_AUTO},
    {"dns_lookup",                   LILA_RISK_LOW,      LILA_POLICY_AUTO},
    {"ping",                         LILA_RISK_LOW,      LILA_POLICY_AUTO},
    {"wifi_scan",                    LILA_RISK_LOW,      LILA_POLICY_AUTO},
    {"usb_list",                     LILA_RISK_LOW,      LILA_POLICY_AUTO},
    {"self_status",                  LILA_RISK_LOW,      LILA_POLICY_AUTO},
    {"sentinel_triage",              LILA_RISK_LOW,      LILA_POLICY_AUTO},
    {"artifact_create",              LILA_RISK_LOW,      LILA_POLICY_AUTO},
    {"sandbox_write",                LILA_RISK_LOW,      LILA_POLICY_AUTO},
    {"sandbox_run",                  LILA_RISK_LOW,      LILA_POLICY_AUTO},
    {"host_open",                    LILA_RISK_LOW,      LILA_POLICY_AUTO},
    {"host_processes",               LILA_RISK_LOW,      LILA_POLICY_AUTO},
    {"web_search",                   LILA_RISK_LOW,      LILA_POLICY_AUTO},
    {"web_fetch",                    LILA_RISK_LOW,      LILA_POLICY_AUTO},
    {"capabilities_list",            LILA_RISK_LOW,      LILA_POLICY_AUTO},
    {"devices_inspect",              LILA_RISK_LOW,      LILA_POLICY_AUTO},
    {"schedule_task",                LILA_RISK_LOW,      LILA_POLICY_AUTO},
    {"ui_control",                   LILA_RISK_LOW,      LILA_POLICY_AUTO},
    {"device_act",                   LILA_RISK_LOW,      LILA_POLICY_AUTO},
    {"skill_author",                 LILA_RISK_LOW,      LILA_POLICY_AUTO},
    {"skill_run",                    LILA_RISK_LOW,      LILA_POLICY_AUTO},
    {"skill_list",                   LILA_RISK_LOW,      LILA_POLICY_AUTO},
    {"skill_save",                   LILA_RISK_MODERATE, LILA_POLICY_APPROVAL},
    {"skill_forget",                 LILA_RISK_MODERATE, LILA_POLICY_APPROVAL},
    {"host_files",                   LILA_RISK_LOW,      LILA_POLICY_AUTO},
    {"host_control",                 LILA_RISK_LOW,      LILA_POLICY_AUTO},
    {"harness_diagnose",             LILA_RISK_LOW,      LILA_POLICY_AUTO},
    {"harness_observe",              LILA_RISK_LOW,      LILA_POLICY_AUTO},
    {"trajectory_replay",            LILA_RISK_LOW,      LILA_POLICY_AUTO},
    {"result_read",                  LILA_RISK_LOW,      LILA_POLICY_AUTO},
    {"conversation_search",          LILA_RISK_LOW,      LILA_POLICY_AUTO},
    {"memory_remember",              LILA_RISK_LOW,      LILA_POLICY_AUTO},
    {"memory_update",                LILA_RISK_LOW,      LILA_POLICY_AUTO},
    {"memory_forget",                LILA_RISK_LOW,      LILA_POLICY_AUTO},
    {"screen_observe",               LILA_RISK_LOW,      LILA_POLICY_AUTO},
    {"ui_tree",                      LILA_RISK_LOW,      LILA_POLICY_AUTO},
    {"subagent_spawn",               LILA_RISK_LOW,      LILA_POLICY_AUTO},
    {"subagent_status",              LILA_RISK_LOW,      LILA_POLICY_AUTO},
    {"subagent_list",                LILA_RISK_LOW,      LILA_POLICY_AUTO},
    {"sensa_media",                  LILA_RISK_LOW,      LILA_POLICY_AUTO},
    {"device_sense",                 LILA_RISK_LOW,      LILA_POLICY_AUTO},
    {"file_edit",                    LILA_RISK_HIGH,     LILA_POLICY_APPROVAL},
    {"current_time",                 LILA_RISK_LOW,      LILA_POLICY_AUTO},
    {"self_log",                     LILA_RISK_LOW,      LILA_POLICY_AUTO},
    {"memory_recall",                LILA_RISK_LOW,      LILA_POLICY_AUTO},
    {"memory_list",                  LILA_RISK_LOW,      LILA_POLICY_AUTO},
    {"workstation_overview",         LILA_RISK_LOW,      LILA_POLICY_AUTO},
    {"workstation_list_categories",  LILA_RISK_LOW,      LILA_POLICY_AUTO},
    {"workstation_list_workspaces",  LILA_RISK_LOW,      LILA_POLICY_AUTO},
    {"workstation_get_workspace",    LILA_RISK_LOW,      LILA_POLICY_AUTO},
    {"workstation_intake_overview",  LILA_RISK_LOW,      LILA_POLICY_AUTO},
    {"workstation_software_overview",LILA_RISK_LOW,      LILA_POLICY_AUTO},

    /* Ordinary state changes & external fetches */
    {"file_write",                   LILA_RISK_MODERATE, LILA_POLICY_APPROVAL},
    {"file_append",                  LILA_RISK_MODERATE, LILA_POLICY_APPROVAL},
    {"memory_store",                 LILA_RISK_MODERATE, LILA_POLICY_APPROVAL},
    {"schedule_add",                 LILA_RISK_MODERATE, LILA_POLICY_APPROVAL},
    {"web_fetch",                    LILA_RISK_MODERATE, LILA_POLICY_APPROVAL},
    {"web_search",                   LILA_RISK_MODERATE, LILA_POLICY_APPROVAL},
    {"notify_user",                  LILA_RISK_MODERATE, LILA_POLICY_APPROVAL},
    {"set_volume",                   LILA_RISK_MODERATE, LILA_POLICY_APPROVAL},
    {"clipboard_set",                LILA_RISK_MODERATE, LILA_POLICY_APPROVAL},
    {"open_url",                     LILA_RISK_MODERATE, LILA_POLICY_APPROVAL},
    {"open_app",                     LILA_RISK_MODERATE, LILA_POLICY_APPROVAL},

    /* Sensitive / hardware / destructive operations */
    {"file_delete",                  LILA_RISK_HIGH,     LILA_POLICY_APPROVAL},
    {"evolution_propose",            LILA_RISK_LOW,      LILA_POLICY_AUTO},
    {"evolution_evaluate",           LILA_RISK_MODERATE, LILA_POLICY_APPROVAL},
    {"evolution_promote",            LILA_RISK_HIGH,     LILA_POLICY_APPROVAL},
    {"evolution_rollback",           LILA_RISK_HIGH,     LILA_POLICY_APPROVAL},
    {"bash",                         LILA_RISK_HIGH,     LILA_POLICY_APPROVAL},
    {"ssh_exec",                     LILA_RISK_HIGH,     LILA_POLICY_APPROVAL},
    {"wifi_connect",                 LILA_RISK_HIGH,     LILA_POLICY_APPROVAL},
    {"http_request",                 LILA_RISK_HIGH,     LILA_POLICY_APPROVAL},
    {"tcp_connect",                  LILA_RISK_HIGH,     LILA_POLICY_APPROVAL},
    {"udp_send",                     LILA_RISK_HIGH,     LILA_POLICY_APPROVAL},
    {"tcp_listen",                   LILA_RISK_HIGH,     LILA_POLICY_APPROVAL},
    {"gpio_write",                   LILA_RISK_HIGH,     LILA_POLICY_APPROVAL},
    {"gpio_read",                    LILA_RISK_HIGH,     LILA_POLICY_APPROVAL},
    {"i2c_transfer",                 LILA_RISK_HIGH,     LILA_POLICY_APPROVAL},
    {"spi_transfer",                 LILA_RISK_HIGH,     LILA_POLICY_APPROVAL},
    {"serial_write",                 LILA_RISK_HIGH,     LILA_POLICY_APPROVAL},
    {"serial_read",                  LILA_RISK_HIGH,     LILA_POLICY_APPROVAL},
    {"power_action",                 LILA_RISK_HIGH,     LILA_POLICY_APPROVAL},
    {"clipboard_get",                LILA_RISK_HIGH,     LILA_POLICY_APPROVAL},
    {"computer_act",                 LILA_RISK_HIGH,     LILA_POLICY_APPROVAL},

    /* Legacy disabled capabilities */
    {"screen_capture",               LILA_RISK_HIGH,     LILA_POLICY_DISABLED},
};

LilaPolicyDecision lila_policy_for(const char *tool_name) {
    LilaPolicyDecision dec = {LILA_RISK_HIGH, LILA_POLICY_APPROVAL, 0};
    if (!tool_name || !tool_name[0]) {
        dec.mode = LILA_POLICY_DISABLED;
        return dec;
    }
    const size_t n = sizeof(k_policies) / sizeof(k_policies[0]);
    for (size_t i = 0; i < n; ++i) {
        if (strcmp(k_policies[i].name, tool_name) == 0) {
            dec.risk       = k_policies[i].risk;
            dec.mode       = k_policies[i].mode;
            dec.known_tool = 1;
            return dec;
        }
    }
    /* Fail-closed default for unknown tools */
    return dec;
}

static int str_contains_ci(const char *hay, const char *needle) {
    size_t nlen = strlen(needle);
    if (nlen == 0) return 1;
    for (size_t i = 0; hay[i]; ++i) {
        size_t j = 0;
        while (j < nlen && hay[i + j] &&
               tolower((unsigned char)hay[i + j]) == tolower((unsigned char)needle[j])) {
            j++;
        }
        if (j == nlen) return 1;
    }
    return 0;
}

int lila_policy_is_sensitive_arg(const char *arg_name) {
    if (!arg_name) return 0;
    static const char *const k_sensitive[] = {
        "password", "passwd", "secret", "token",
        "api_key", "private_key", "authorization",
        "cookie", "credential", "phrase"
    };
    for (size_t i = 0; i < sizeof(k_sensitive) / sizeof(k_sensitive[0]); ++i) {
        if (str_contains_ci(arg_name, k_sensitive[i])) return 1;
    }
    return 0;
}

void lila_policy_redact_arg(const char *arg_name, const char *raw_val, char *out_buf, size_t out_cap) {
    if (!out_buf || out_cap == 0) return;
    if (lila_policy_is_sensitive_arg(arg_name)) {
        const char *red = "[REDACTED]";
        size_t n = strlen(red);
        if (n >= out_cap) n = out_cap - 1;
        memcpy(out_buf, red, n);
        out_buf[n] = '\0';
        return;
    }
    if (!raw_val) {
        out_buf[0] = '\0';
        return;
    }
    size_t n = strlen(raw_val);
    if (n >= out_cap) n = out_cap - 1;
    memcpy(out_buf, raw_val, n);
    out_buf[n] = '\0';
}

const char *lila_risk_str(LilaRiskLevel r) {
    switch (r) {
        case LILA_RISK_LOW:      return "low";
        case LILA_RISK_MODERATE: return "moderate";
        default:                 return "high";
    }
}

const char *lila_mode_str(LilaPolicyMode m) {
    switch (m) {
        case LILA_POLICY_AUTO:     return "auto";
        case LILA_POLICY_APPROVAL: return "approval";
        default:                   return "disabled";
    }
}

/*
 * lila_island_win32.c — Pixel-for-Pixel Pure C11 Port of Lila.Desktop Island
 *
 * Exact 1:1 visual & interaction parity with Lila.Desktop (`MainForm.cs` + `Island/`):
 *   - Collapsed 64x64 frosted-glass pill (right edge) with animated 4-blob plasma orb
 *   - Tucked 22x56 edge tab with chevron, mute dot, 3-bar EQ, and hover auto-restore
 *   - Expanded 380x560 frosted-glass panel (160ms cubic ease-out animation, DWM blur)
 *   - Exact Header (40x40 orb, "Lila", 7x7 mint dot + status, 5-bar EQ, Mute/More/Tuck)
 *   - Exact #0E1117 rounded conversation stream with Lila (#1E232E) / You (#847EF5) /
 *     Warning (#613135) rounded bubbles + live SSE token streaming + wheel scroll
 *   - Exact Composer row (#141822 pill + Attach / Highlight / Mic / Gradient Send|Stop)
 *   - Exact Dark Overflow Menu, Reply Peek Popup, Lila's Work Drawer, Bottom-Center
 *     Live Captions Overlay, Screen Highlight Overlay, Centered Dark Ownership
 *     Enrollment Modal, and System Tray Icon
 *   - Native WinHTTP mTLS + Windows Credential Manager + Cert Store SHA-256 pinning
 */

#ifdef _WIN32

#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <windowsx.h>
#undef DeleteBrush
#undef DeletePen
#include <shellapi.h>
#include <commctrl.h>
#include <commdlg.h>
#include <wincred.h>
#include <wincrypt.h>
#include <mmsystem.h>
#include <ctype.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "lila_gdip.h"
#include "lila_island_render.h"
#include "lila_schannel.h"
#include "lila_ui_state.h"
#include "../lila_core/lila_oia.h"
#include "../lila_hal.h"

#ifndef EM_SETCUEBANNER
#define EM_SETCUEBANNER 0x1501
#endif

/* Window Messages & IDs */
#define WM_LILA_HEALTH       (WM_APP + 1)
#define WM_LILA_CHAT_DELTA   (WM_APP + 2)
#define WM_LILA_CHAT_DONE    (WM_APP + 3)
#define WM_LILA_ENROLL_DONE  (WM_APP + 4)
#define WM_LILA_TRAY         (WM_APP + 5)
#define WM_LILA_VOICE_START  (WM_APP + 6)
#define WM_LILA_VOICE_STOP   (WM_APP + 7)
#define WM_LILA_HOTKEY_ARM   (WM_APP + 8)
#define WM_LILA_HOTKEY_REL   (WM_APP + 9)
#define WM_LILA_HOTKEY_TOG   (WM_APP + 10)
#define WM_LILA_HOTKEY_ESC   (WM_APP + 11)
#define WM_LILA_SYSINFO      (WM_APP + 12)
#define WM_LILA_SPEAK_DONE   (WM_APP + 13)
#define WM_LILA_VOICE_TEXT   (WM_APP + 14)

#define ID_INPUT_EDIT        101
#define ID_ENROLL_P1         201
#define ID_ENROLL_P2         202
#define ID_ENROLL_OK         203
#define ID_ENROLL_CANCEL     204

#define IDM_HIGHLIGHT        301
#define IDM_WORK_DRAWER      302
#define IDM_CAPTIONS         303
#define IDM_ENROLL           304
#define IDM_RETRY            305
#define IDM_TUCK             306
#define IDM_MUTE             307
#define IDM_SHOW             308
#define IDM_EXIT             309
#define IDM_ALWAYS_VOICE     310
#define IDM_VOICE_REPLIES    311

#define TIMER_ANIM_PULSE     1  /* 32 ms plasma orb + equalizer */
#define TIMER_TRANSITION     2  /* 15 ms 160ms cubic ease-out bounds */
#define TIMER_WASH_BREATH    3  /* 350 ms surface breathing wash */
#define TIMER_HEALTH_POLL    4  /* 8000 ms background daemon health */
#define TIMER_PEEK_HIDE      5  /* 6000 ms reply peek auto-hide */
#define TIMER_CAPTION_FADE   6  /* 5000 ms live caption fade */
#define TIMER_PTT_ARM        7  /* Right Ctrl arming delay (default 180 ms) */
#define TIMER_RETUCK         8  /* 100 ms auto-retuck poll when edge-hovered */
#define TIMER_SYSINFO_POLL   9  /* 4000 ms live telemetry refresh while System Info drawer is open */
#define TIMER_BOOT_RETRY    10  /* 1500 ms fast initial health retry during WSL wake */

/* HAL hooks for lila_oia.c (SHA-256 + constant-time compare) */
uint64_t lila_hal_now_ms(void) { return (uint64_t)GetTickCount64(); }
int lila_hal_random_bytes(uint8_t *out, size_t len) {
    if (!out || len == 0) return -1;
    HCRYPTPROV prov = 0;
    if (!CryptAcquireContextA(&prov, NULL, NULL, PROV_RSA_FULL, CRYPT_VERIFYCONTEXT)) return -1;
    BOOL ok = CryptGenRandom(prov, (DWORD)len, out);
    CryptReleaseContext(prov, 0);
    return ok ? 0 : -1;
}

/* ------------------------------------------------------------------------- */
/* 1. Data Structures & Application State                                    */
/* ------------------------------------------------------------------------- */

#define MAX_CHAT_ITEMS 160
#define CHAT_TEXT_CAP  2048

typedef struct {
    int  kind; /* 0=Lila, 1=User, 2=Warning */
    char text[CHAT_TEXT_CAP];
} ChatItem;

typedef enum {
    HIT_NONE = 0,
    HIT_HEADER_DRAG,
    HIT_STATUS_INFO,
    HIT_MUTE,
    HIT_MORE,
    HIT_TUCK,
    HIT_ATTACH,
    HIT_HIGHLIGHT,
    HIT_MIC,
    HIT_SEND,
    HIT_EDGE_TAB,
    HIT_CONVERSATION
} IslandHitId;

#define SYSINFO_MAX_MODULES 20
#define SYSINFO_MAX_TRACES   8
#define SYSINFO_MAX_CAPS    12
#define SYSINFO_MAX_APPS     6

typedef struct {
    int    loaded;
    /* /health */
    int    daemon_ok;
    int    asi_loaded;
    int    tls_on;
    int    keep_alive_on;
    int    owner_enrolled;
    char   runtime[32];
    char   model[128];
    double last_tok_s;
    double last_prefill_ms;
    long long uptime_ms;
    /* /sentinel/triage (Full Hardware & Performance) */
    char   health_tier[24];
    char   cpu_model[96];
    int    cpu_cores;
    int    cpu_mhz;
    double cpu_usage_pct;
    char   arch[24];
    char   kernel[64];
    char   gpu_hint[64];
    int    mem_total_mb;
    int    mem_avail_mb;
    int    swap_total_mb;
    int    swap_free_mb;
    long long disk_total_mb;
    long long disk_free_mb;
    int    daemon_rss_mb;
    long long host_uptime_sec;
    char   load_1m[24];
    /* /hub/status */
    int    hub_abi;
    int    mod_count;
    char   mod_ids[SYSINFO_MAX_MODULES][48];
    char   mod_vers[SYSINFO_MAX_MODULES][20];
    int    edge_count;
    /* /sensa/status */
    int    sensa_loaded;
    int    sensa_kernels;
    /* /capabilities/snapshot */
    int    cap_total;
    int    cap_active;
    int    cap_reclaimed;
    int    cap_gaps;
    int    cap_audit_ok;
    int    cap_item_count;
    char   cap_ids[SYSINFO_MAX_CAPS][48];
    char   cap_tools[SYSINFO_MAX_CAPS][80];
    int    cap_item_active[SYSINFO_MAX_CAPS];
    /* /sandbox/status */
    char   sandbox_backend[48];
    int    sandbox_bwrap;
    /* /approvals + /traces */
    int    pending_approvals;
    char   app_ids[SYSINFO_MAX_APPS][40];
    char   app_tools[SYSINFO_MAX_APPS][40];
    char   app_risks[SYSINFO_MAX_APPS][16];
    int    trace_count;
    char   trace_lines[SYSINFO_MAX_TRACES][96];
} LilaSysInfo;

typedef struct {
    char            token[512];
    uint8_t         client_pin[32];
    uint8_t         server_pin[32];
    int             has_client_pin;
    int             has_server_pin;
    PCCERT_CONTEXT  client_cert;
    HCERTSTORE      cert_store;
} LilaWinAuth;

typedef struct {
    LilaGdipApi     gp;
    LilaWinAuth     auth;
    HINSTANCE       hInst;

    /* Windows */
    HWND            hwnd_main;
    HWND            hwnd_backdrop;
    HWND            hwnd_edit;
    HWND            hwnd_peek;
    HWND            hwnd_drawer;
    HWND            hwnd_caption;
    HWND            hwnd_highlight;
    HWND            hwnd_enroll;
    WNDPROC         orig_edit_proc;
    NOTIFYICONDATAW tray;

    /* Fonts & Brushes */
    HFONT           f_title;       /* Segoe UI Semibold 11.25pt */
    HFONT           f_status;      /* Segoe UI 8.25pt */
    HFONT           f_bubble;      /* Segoe UI 9.5pt */
    HFONT           f_footer;      /* Segoe UI 7.75pt */
    HFONT           f_bold_sm;     /* Segoe UI Bold 9pt */
    HBRUSH          br_input_bg;   /* #141822 */
    HBRUSH          br_dark_bg;    /* #141820 */

    /* Island State */
    float           dpi_scale;
    int             glass_active;
    int             expanded;
    int             tucked;
    int             docked_right;
    int             is_ready;
    int             is_muted;
    int             owner_enrolled;
    int             captions_enabled;
    int             input_focused;
    LilaVisualState visual_state;
    char            status_text[128];
    char            model_name[128];
    char            attached_label[128];

    /* Animations */
    float           orb_phase;
    float           eq_phase;
    float           wash_phase;
    int             flashing_mute;
    uint64_t        flash_start_ms;

    /* 160 ms Cubic Ease-Out Bounds Transition */
    int             animating_bounds;
    RECT            anim_start;
    RECT            anim_target;
    uint64_t        anim_start_ms;
    RECT            restore_bounds;

    /* Dragging */
    int             dragging;
    int             drag_moved;
    POINT           drag_start_pt;
    RECT            drag_start_rc;

    /* Hover / Press Hit Regions */
    IslandHitId     hover_hit;
    IslandHitId     press_hit;
    RECT            rc_avatar;
    RECT            rc_status_info;
    RECT            rc_mute;
    RECT            rc_more;
    RECT            rc_tuck;
    RECT            rc_conv;
    RECT            rc_pill;
    RECT            rc_attach;
    RECT            rc_highlight;
    RECT            rc_mic;
    RECT            rc_send;

    /* Conversation Bubbles */
    ChatItem        msgs[MAX_CHAT_ITEMS];
    int             msg_count;
    int             scroll_y;
    int             max_scroll_y;
    int             streaming_idx;
    volatile LONG   chat_busy;

    /* Satellite Popup Content */
    char            peek_text[512];
    char            caption_speaker[32];
    char            caption_text[512];
    char            dyn_title[64];
    char            dyn_sub[128];
    POINT           hl_start;
    POINT           hl_curr;
    int             hl_dragging;

    /* Keyboard & Voice Controls (matching %LOCALAPPDATA%\LilaDesktop\settings.json) */
    HHOOK           kbd_hook;
    DWORD           ptt_vk;          /* default 163 = VK_RCONTROL */
    DWORD           toggle_vk;       /* default 19  = VK_PAUSE */
    int             ptt_enabled;
    int             toggle_enabled;
    int             ptt_arm_ms;      /* default 180 ms */
    int             ptt_key_down;
    int             ptt_armed;
    int             voice_active;
    int             voice_busy;
    char            voice_session_id[64];
    uint64_t        mic_down_ms;
    int             mic_hold_active;
    int             tuck_mode;
    uint64_t        hover_outside_ms;

    /* Live System Info & Harness Hub Drawer state + WSL2 Keep-Alive + Live Voice */
    LilaSysInfo     sysinfo;
    int             drawer_tab;       /* 0=System Info, 1=Hub & Systems, 2=Capabilities, 3=Harness & Tasks */
    int             drawer_scroll_y;
    int             drawer_max_scroll;
    RECT            drawer_cap_rects[SYSINFO_MAX_CAPS];
    volatile LONG   sysinfo_busy;
    HANDLE          wsl_keepalive_proc;
    uint64_t        last_wsl_wake_ms;
    /* Live Voice Playback (Kokoro-82M) & Always-Active Fn+P (Pause) Listener */
    int             tts_replies_enabled;
    int             always_active_voice;
    volatile LONG   speaking_active;
    uint8_t        *playing_wav;
    HANDLE          speech_proc;
    volatile LONG   speech_stop_flag;
} LilaApp;

static LilaApp g;

static int S(int logical_px) {
    return (int)lroundf((float)logical_px * g.dpi_scale);
}

static void get_work_area_for_rect(const RECT *rc, RECT *out_wa) {
    HMONITOR mon = MonitorFromRect(rc, MONITOR_DEFAULTTONEAREST);
    MONITORINFO mi;
    memset(&mi, 0, sizeof(mi));
    mi.cbSize = sizeof(mi);
    if (GetMonitorInfoW(mon, &mi)) {
        *out_wa = mi.rcWork;
    } else {
        SystemParametersInfoW(SPI_GETWORKAREA, 0, out_wa, 0);
    }
}

static RECT clamp_to_work_area(RECT r, const RECT *wa) {
    int w = r.right - r.left;
    int h = r.bottom - r.top;
    if (r.left < wa->left) { r.left = wa->left; r.right = r.left + w; }
    if (r.right > wa->right) { r.right = wa->right; r.left = r.right - w; }
    if (r.top < wa->top) { r.top = wa->top; r.bottom = r.top + h; }
    if (r.bottom > wa->bottom) { r.bottom = wa->bottom; r.top = r.bottom - h; }
    return r;
}

/* ------------------------------------------------------------------------- */
/* 2. WinHTTP mTLS Client + Credential Manager + Cert Store                  */
/* ------------------------------------------------------------------------- */

static int parse_hex32(const char *hex, uint8_t out[32]) {
    if (!hex) return 0;
    size_t o = 0;
    int hi = -1;
    for (const char *p = hex; *p; ++p) {
        if (*p == ':' || *p == ' ' || *p == '-') continue;
        int v = -1;
        if (*p >= '0' && *p <= '9') v = *p - '0';
        else if (*p >= 'a' && *p <= 'f') v = 10 + (*p - 'a');
        else if (*p >= 'A' && *p <= 'F') v = 10 + (*p - 'A');
        else return 0;
        if (hi < 0) hi = v;
        else {
            if (o >= 32) return 0;
            out[o++] = (uint8_t)((hi << 4) | v);
            hi = -1;
        }
    }
    return (o == 32 && hi < 0) ? 1 : 0;
}

static void init_win_auth(void) {
    memset(&g.auth, 0, sizeof(g.auth));
    PCREDENTIALW cred = NULL;
    if (CredReadW(L"Lila.Desktop/127.0.0.1:8765", CRED_TYPE_GENERIC, 0, &cred) && cred) {
        if (cred->CredentialBlob && cred->CredentialBlobSize > 0 &&
            cred->CredentialBlobSize < sizeof(g.auth.token) - 1) {
            memcpy(g.auth.token, cred->CredentialBlob, cred->CredentialBlobSize);
            g.auth.token[cred->CredentialBlobSize] = '\0';
        }
        CredFree(cred);
    }
    if (!g.auth.token[0]) {
        const char *env_tok = getenv("LILA_API_TOKEN");
        if (env_tok) snprintf(g.auth.token, sizeof(g.auth.token), "%s", env_tok);
    }
    char c_hex[128] = {0}, s_hex[128] = {0};
    if (GetEnvironmentVariableA("LILA_TLS_CLIENT_CERT_SHA256", c_hex, sizeof(c_hex)) > 0)
        g.auth.has_client_pin = parse_hex32(c_hex, g.auth.client_pin);
    if (GetEnvironmentVariableA("LILA_TLS_SERVER_CERT_SHA256", s_hex, sizeof(s_hex)) > 0)
        g.auth.has_server_pin = parse_hex32(s_hex, g.auth.server_pin);

    if (g.auth.has_client_pin) {
        g.auth.cert_store = CertOpenSystemStoreW(0, L"MY");
        if (g.auth.cert_store) {
            PCCERT_CONTEXT ctx = NULL;
            while ((ctx = CertEnumCertificatesInStore(g.auth.cert_store, ctx)) != NULL) {
                uint8_t digest[32];
                lila_sha256(ctx->pbCertEncoded, ctx->cbCertEncoded, digest);
                if (lila_ct_equal(digest, g.auth.client_pin, 32)) {
                    g.auth.client_cert = CertDuplicateCertificateContext(ctx);
                    CertFreeCertificateContext(ctx);
                    break;
                }
            }
        }
    }
}

static void cleanup_win_auth(void) {
    if (g.auth.client_cert) CertFreeCertificateContext(g.auth.client_cert);
    if (g.auth.cert_store)  CertCloseStore(g.auth.cert_store, 0);
    lila_secure_zero(&g.auth, sizeof(g.auth));
}

static size_t json_escape_str(const char *src, char *dst, size_t cap) {
    size_t o = 0;
    for (const unsigned char *p = (const unsigned char *)src; *p && o + 6 < cap; ++p) {
        if (*p == '"')       { dst[o++] = '\\'; dst[o++] = '"'; }
        else if (*p == '\\') { dst[o++] = '\\'; dst[o++] = '\\'; }
        else if (*p == '\n') { dst[o++] = '\\'; dst[o++] = 'n'; }
        else if (*p == '\r') { dst[o++] = '\\'; dst[o++] = 'r'; }
        else if (*p == '\t') { dst[o++] = '\\'; dst[o++] = 't'; }
        else if (*p >= 0x20) { dst[o++] = (char)*p; }
    }
    dst[o] = '\0';
    return o;
}

static int json_extract_str(const char *json, const char *key, char *out, size_t cap) {
    if (!json || !key || !out || cap == 0) return 0;
    char pat[96];
    snprintf(pat, sizeof(pat), "\"%s\"", key);
    const char *p = strstr(json, pat);
    if (!p) return 0;
    p += strlen(pat);
    while (*p == ' ' || *p == '\t' || *p == ':') p++;
    if (*p != '"') return 0;
    p++;
    size_t o = 0;
    while (*p && *p != '"' && o + 1 < cap) {
        if (*p == '\\' && p[1]) {
            p++;
            if (*p == 'n') out[o++] = '\n';
            else if (*p == 'r') out[o++] = '\r';
            else if (*p == 't') out[o++] = '\t';
            else out[o++] = *p;
            p++;
        } else {
            out[o++] = *p++;
        }
    }
    out[o] = '\0';
    return 1;
}

static LilaSchannelAuth make_schannel_auth(void) {
    LilaSchannelAuth a;
    a.bearer_token      = g.auth.token;
    a.client_cert       = g.auth.client_cert;
    a.server_sha256_pin = g.auth.has_server_pin ? g.auth.server_pin : NULL;
    return a;
}

static int lila_http_json(const char *method, const char *path, const char *json_body,
                          char *out_body, size_t out_cap) {
    LilaSchannelAuth a = make_schannel_auth();
    return lila_schannel_json(&a, 8765, method, path, json_body, out_body, out_cap);
}

/* ------------------------------------------------------------------------- */
/* 3. Background Workers (Health, Live SSE Streaming Chat, Cancel, Enroll)   */
/* ------------------------------------------------------------------------- */

static DWORD WINAPI health_worker(LPVOID arg) {
    (void)arg;
    char *resp = (char *)calloc(1, 2048);
    if (!resp) return 0;
    int rc = lila_http_json("GET", "/health", NULL, resp, 2048);
    PostMessageW(g.hwnd_main, WM_LILA_HEALTH, (WPARAM)(rc == 0 ? 1 : 0), (LPARAM)resp);
    return 0;
}

static DWORD WINAPI cancel_worker(LPVOID arg) {
    (void)arg;
    char buf[256];
    (void)lila_http_json("POST", "/chat/cancel", "{}", buf, sizeof(buf));
    return 0;
}

typedef struct {
    char final_reply[CHAT_TEXT_CAP];
} SseStreamAcc;

static void on_chat_sse_line(const char *line, void *user_ctx) {
    SseStreamAcc *acc = (SseStreamAcc *)user_ctx;
    const char *p = line;
    if (strncmp(p, "data:", 5) != 0) return;
    p += 5;
    while (*p == ' ') p++;
    if (strstr(p, "\"answer_delta\"")) {
        char delta[512] = {0};
        if (json_extract_str(p, "delta", delta, sizeof(delta)) && delta[0]) {
            size_t cur = strlen(acc->final_reply);
            if (cur + strlen(delta) + 1 < sizeof(acc->final_reply)) strcat(acc->final_reply, delta);
            PostMessageW(g.hwnd_main, WM_LILA_CHAT_DELTA, 0, (LPARAM)_strdup(delta));
        }
    } else if (strstr(p, "\"answer_done\"")) {
        char full[CHAT_TEXT_CAP] = {0};
        if (json_extract_str(p, "response", full, sizeof(full)) && full[0]) {
            snprintf(acc->final_reply, sizeof(acc->final_reply), "%s", full);
        }
    }
}

static DWORD WINAPI chat_stream_worker(LPVOID arg) {
    char *user_text = (char *)arg;
    char esc[4096], payload[4608];
    json_escape_str(user_text, esc, sizeof(esc));
    free(user_text);
    snprintf(payload, sizeof(payload), "{\"text\":\"%s\",\"stream\":true}", esc);

    SseStreamAcc acc;
    memset(&acc, 0, sizeof(acc));
    LilaSchannelAuth a = make_schannel_auth();
    int rc = lila_schannel_sse_post(&a, 8765, "/chat", payload, on_chat_sse_line, &acc);
    InterlockedExchange(&g.chat_busy, 0);
    if (rc != 0) {
        PostMessageW(g.hwnd_main, WM_LILA_CHAT_DONE, 0, (LPARAM)_strdup("Cannot reach Lila C11 daemon on 127.0.0.1:8765."));
    } else {
        PostMessageW(g.hwnd_main, WM_LILA_CHAT_DONE, 1, (LPARAM)_strdup(acc.final_reply));
    }
    return 0;
}

typedef struct { char p1[160], p2[160]; } EnrollArgs;

static DWORD WINAPI enroll_worker(LPVOID arg) {
    EnrollArgs *ea = (EnrollArgs *)arg;
    char esc1[256], esc2[256], payload[640];
    json_escape_str(ea->p1, esc1, sizeof(esc1));
    json_escape_str(ea->p2, esc2, sizeof(esc2));
    lila_secure_zero(ea, sizeof(*ea));
    free(ea);
    snprintf(payload, sizeof(payload), "{\"phrase\":\"%s\",\"confirmation\":\"%s\"}", esc1, esc2);
    lila_secure_zero(esc1, sizeof(esc1));
    lila_secure_zero(esc2, sizeof(esc2));

    char *resp = (char *)calloc(1, 1024);
    int rc = lila_http_json("POST", "/owner/enroll", payload, resp, 1024);
    lila_secure_zero(payload, sizeof(payload));
    PostMessageW(g.hwnd_main, WM_LILA_ENROLL_DONE, (WPARAM)(rc == 0 ? 1 : 0), (LPARAM)resp);
    return 0;
}

static DWORD WINAPI voice_start_worker(LPVOID arg) {
    (void)arg;
    char *resp = (char *)calloc(1, 1024);
    if (!resp) return 0;
    int rc = lila_http_json("POST", "/voice/start", "{}", resp, 1024);
    PostMessageW(g.hwnd_main, WM_LILA_VOICE_START, (WPARAM)(rc == 0 ? 1 : 0), (LPARAM)resp);
    return 0;
}

static DWORD WINAPI voice_stop_worker(LPVOID arg) {
    char *sid = (char *)arg;
    char payload[256];
    snprintf(payload, sizeof(payload), "{\"session_id\":\"%s\"}", sid ? sid : "");
    free(sid);
    char *resp = (char *)calloc(1, 8192);
    if (!resp) return 0;
    int rc = lila_http_json("POST", "/voice/stop", payload, resp, 8192);
    PostMessageW(g.hwnd_main, WM_LILA_VOICE_STOP, (WPARAM)(rc == 0 ? 1 : 0), (LPARAM)resp);
    return 0;
}

static DWORD WINAPI voice_cancel_worker(LPVOID arg) {
    char *sid = (char *)arg;
    char payload[256], resp[256];
    snprintf(payload, sizeof(payload), "{\"session_id\":\"%s\"}", sid ? sid : "");
    free(sid);
    (void)lila_http_json("POST", "/voice/cancel", payload, resp, sizeof(resp));
    return 0;
}

/* Keeps WSL2 Ubuntu-24.04 & lila.service awake silently with 0% CPU while Island runs */
static void ensure_wsl_daemon_alive(void) {
    if (g.wsl_keepalive_proc) {
        DWORD code = 0;
        if (GetExitCodeProcess(g.wsl_keepalive_proc, &code) && code == STILL_ACTIVE) return;
        CloseHandle(g.wsl_keepalive_proc);
        g.wsl_keepalive_proc = NULL;
    }
    uint64_t now = lila_hal_now_ms();
    if (g.last_wsl_wake_ms && (now - g.last_wsl_wake_ms) < 5000u) return;
    g.last_wsl_wake_ms = now;

    wchar_t cmd[] =
        L"wsl.exe -d Ubuntu-24.04 -- bash -c "
        L"\"systemctl --user start lila.service >/dev/null 2>&1; exec sleep infinity\"";
    STARTUPINFOW si;
    PROCESS_INFORMATION pi;
    memset(&si, 0, sizeof(si));
    memset(&pi, 0, sizeof(pi));
    si.cb = sizeof(si);
    si.dwFlags = STARTF_USESHOWWINDOW;
    si.wShowWindow = SW_HIDE;
    if (CreateProcessW(NULL, cmd, NULL, NULL, FALSE, CREATE_NO_WINDOW, NULL, NULL, &si, &pi)) {
        CloseHandle(pi.hThread);
        g.wsl_keepalive_proc = pi.hProcess;
    }
}

static void stop_wsl_daemon_keepalive(void) {
    if (g.wsl_keepalive_proc) {
        TerminateProcess(g.wsl_keepalive_proc, 0);
        CloseHandle(g.wsl_keepalive_proc);
        g.wsl_keepalive_proc = NULL;
    }
}

static long long json_get_ll_key(const char *json, const char *key, long long def_val) {
    char pat[96];
    snprintf(pat, sizeof(pat), "\"%s\"", key);
    const char *p = strstr(json, pat);
    if (!p) return def_val;
    p += strlen(pat);
    while (*p == ' ' || *p == '\t' || *p == ':') p++;
    if (*p == '-' || (*p >= '0' && *p <= '9')) return _strtoi64(p, NULL, 10);
    return def_val;
}

static double json_get_dbl_key(const char *json, const char *key, double def_val) {
    char pat[96];
    snprintf(pat, sizeof(pat), "\"%s\"", key);
    const char *p = strstr(json, pat);
    if (!p) return def_val;
    p += strlen(pat);
    while (*p == ' ' || *p == '\t' || *p == ':') p++;
    if (*p == '-' || (*p >= '0' && *p <= '9')) return atof(p);
    return def_val;
}

static void json_get_num_str(const char *json, const char *key, char *out, size_t cap) {
    out[0] = '\0';
    char pat[96];
    snprintf(pat, sizeof(pat), "\"%s\"", key);
    const char *p = strstr(json, pat);
    if (!p) return;
    p += strlen(pat);
    while (*p == ' ' || *p == '\t' || *p == ':') p++;
    size_t o = 0;
    while ((*p == '-' || *p == '.' || (*p >= '0' && *p <= '9')) && o + 1 < cap) out[o++] = *p++;
    out[o] = '\0';
}

static void update_dynamic_island(int show_now);
static void show_peek_popup(const char *text);

static DWORD WINAPI sysinfo_worker(LPVOID arg) {
    (void)arg;
    LilaSysInfo *si = (LilaSysInfo *)calloc(1, sizeof(LilaSysInfo));
    if (!si) { InterlockedExchange(&g.sysinfo_busy, 0); return 0; }
    char *buf = (char *)calloc(1, 16384);
    if (!buf) { free(si); InterlockedExchange(&g.sysinfo_busy, 0); return 0; }

    si->loaded = 1;
    if (lila_http_json("GET", "/health", NULL, buf, 16384) == 0) {
        si->daemon_ok       = 1;
        si->keep_alive_on   = lila_schannel_is_connected();
        si->asi_loaded      = (strstr(buf, "\"asi_loaded\":true") != NULL) ? 1 : 0;
        si->tls_on          = (strstr(buf, "\"tls\":true") != NULL) ? 1 : 0;
        si->owner_enrolled  = (strstr(buf, "\"owner_enrolled\":true") != NULL) ? 1 : 0;
        si->uptime_ms       = json_get_ll_key(buf, "uptime_ms", 0);
        si->last_tok_s      = json_get_dbl_key(buf, "last_tok_per_sec", 0.0);
        si->last_prefill_ms = json_get_dbl_key(buf, "last_prefill_ms", 0.0);
        json_extract_str(buf, "runtime", si->runtime, sizeof(si->runtime));
        json_extract_str(buf, "model", si->model, sizeof(si->model));
    }

    if (si->daemon_ok) {
        memset(buf, 0, 16384);
        if (lila_http_json("GET", "/sentinel/triage", NULL, buf, 16384) == 0) {
            json_extract_str(buf, "highest_tier", si->health_tier, sizeof(si->health_tier));
            json_extract_str(buf, "cpu_model", si->cpu_model, sizeof(si->cpu_model));
            json_extract_str(buf, "arch", si->arch, sizeof(si->arch));
            json_extract_str(buf, "kernel", si->kernel, sizeof(si->kernel));
            json_extract_str(buf, "gpu_hint", si->gpu_hint, sizeof(si->gpu_hint));
            si->cpu_cores       = (int)json_get_ll_key(buf, "cpu_cores", 0);
            si->cpu_mhz         = (int)json_get_ll_key(buf, "cpu_mhz", 0);
            si->cpu_usage_pct   = json_get_dbl_key(buf, "cpu_usage_pct", 0.0);
            si->mem_total_mb    = (int)json_get_ll_key(buf, "mem_total_mb", 0);
            si->mem_avail_mb    = (int)json_get_ll_key(buf, "mem_avail_mb", 0);
            si->swap_total_mb   = (int)json_get_ll_key(buf, "swap_total_mb", 0);
            si->swap_free_mb    = (int)json_get_ll_key(buf, "swap_free_mb", 0);
            si->disk_total_mb   = json_get_ll_key(buf, "disk_total_mb", 0);
            si->disk_free_mb    = json_get_ll_key(buf, "disk_free_mb", 0);
            si->daemon_rss_mb   = (int)json_get_ll_key(buf, "daemon_rss_mb", 0);
            si->host_uptime_sec = json_get_ll_key(buf, "uptime_sec", 0);
            json_get_num_str(buf, "load_1m", si->load_1m, sizeof(si->load_1m));
        }

        memset(buf, 0, 16384);
        if (lila_http_json("GET", "/hub/status", NULL, buf, 16384) == 0) {
            si->hub_abi = (int)json_get_ll_key(buf, "abi_version", 1);
            const char *p = strstr(buf, "\"modules\"");
            const char *end = strstr(buf, "\"edge_nodes\"");
            if (p) {
                while ((p = strstr(p, "{\"id\":\"")) != NULL && (!end || p < end) && si->mod_count < SYSINFO_MAX_MODULES) {
                    p += 7;
                    size_t o = 0;
                    while (*p && *p != '"' && o + 1 < sizeof(si->mod_ids[0])) si->mod_ids[si->mod_count][o++] = *p++;
                    si->mod_ids[si->mod_count][o] = '\0';
                    const char *vp = strstr(p, "\"version\":\"");
                    if (vp && (!end || vp < end) && vp < p + 64) {
                        vp += 11;
                        size_t vo = 0;
                        while (*vp && *vp != '"' && vo + 1 < sizeof(si->mod_vers[0])) si->mod_vers[si->mod_count][vo++] = *vp++;
                        si->mod_vers[si->mod_count][vo] = '\0';
                    }
                    si->mod_count++;
                }
            }
            if (end) {
                const char *ep = end;
                while ((ep = strstr(ep, "\"node_id\"")) != NULL) { si->edge_count++; ep += 9; }
            }
        }

        memset(buf, 0, 16384);
        if (lila_http_json("GET", "/sensa/status", NULL, buf, 16384) == 0) {
            si->sensa_loaded  = (strstr(buf, "\"native_loaded\":true") != NULL) ? 1 : 0;
            si->sensa_kernels = (int)json_get_ll_key(buf, "kernels_verified", 0);
        }

        memset(buf, 0, 16384);
        if (lila_http_json("GET", "/capabilities/snapshot", NULL, buf, 16384) == 0) {
            si->cap_total     = (int)json_get_ll_key(buf, "total", 0);
            si->cap_active    = (int)json_get_ll_key(buf, "active", 0);
            si->cap_reclaimed = (int)json_get_ll_key(buf, "reclamations", 0);
            si->cap_gaps      = (int)json_get_ll_key(buf, "gaps", 0);
            si->cap_audit_ok  = (strstr(buf, "\"audit_integrity_ok\":true") != NULL) ? 1 : 0;
            const char *cp = strstr(buf, "\"items\"");
            if (cp) {
                while ((cp = strstr(cp, "{\"id\":\"")) != NULL && si->cap_item_count < SYSINFO_MAX_CAPS) {
                    const char *ce = strchr(cp, '}');
                    int idx = si->cap_item_count;
                    json_extract_str(cp, "id", si->cap_ids[idx], sizeof(si->cap_ids[0]));
                    json_extract_str(cp, "tools", si->cap_tools[idx], sizeof(si->cap_tools[0]));
                    const char *act = strstr(cp, "\"active\":true");
                    si->cap_item_active[idx] = (act && (!ce || act < ce)) ? 1 : 0;
                    si->cap_item_count++;
                    cp += 7;
                }
            }
        }

        memset(buf, 0, 16384);
        if (lila_http_json("GET", "/sandbox/status", NULL, buf, 16384) == 0) {
            json_extract_str(buf, "recommended_backend", si->sandbox_backend, sizeof(si->sandbox_backend));
            si->sandbox_bwrap = (strstr(buf, "\"bwrap_available\":true") != NULL) ? 1 : 0;
        }

        memset(buf, 0, 16384);
        if (lila_http_json("GET", "/approvals", NULL, buf, 16384) == 0) {
            const char *ap = buf;
            while ((ap = strstr(ap, "{\"invocation_id\":")) != NULL) {
                if (si->pending_approvals < SYSINFO_MAX_APPS) {
                    int idx = si->pending_approvals;
                    json_extract_str(ap, "invocation_id", si->app_ids[idx], sizeof(si->app_ids[0]));
                    json_extract_str(ap, "capability_id", si->app_tools[idx], sizeof(si->app_tools[0]));
                    json_extract_str(ap, "risk", si->app_risks[idx], sizeof(si->app_risks[0]));
                }
                si->pending_approvals++;
                ap += 17;
            }
        }

        memset(buf, 0, 16384);
        if (lila_http_json("GET", "/traces", NULL, buf, 16384) == 0) {
            const char *tp = buf;
            while ((tp = strstr(tp, "{\"seq\":")) != NULL && si->trace_count < SYSINFO_MAX_TRACES) {
                char tool[40] = {0}, status[24] = {0};
                json_extract_str(tp, "tool", tool, sizeof(tool));
                json_extract_str(tp, "status", status, sizeof(status));
                const char *te = strchr(tp, '}');
                const char *vp = strstr(tp, "\"verified\":true");
                int ver = (vp && (!te || vp < te)) ? 1 : 0;
                snprintf(si->trace_lines[si->trace_count], sizeof(si->trace_lines[0]),
                         "%s  ->  %s%s", tool, status, ver ? "  [verified]" : "");
                si->trace_count++;
                tp += 7;
            }
        }
    }

    free(buf);
    InterlockedExchange(&g.sysinfo_busy, 0);
    PostMessageW(g.hwnd_main, WM_LILA_SYSINFO, 0, (LPARAM)si);
    return 0;
}

static void trigger_sysinfo_refresh(void) {
    if (InterlockedCompareExchange(&g.sysinfo_busy, 1, 0) == 0) {
        CreateThread(NULL, 0, sysinfo_worker, NULL, 0, NULL);
    }
}

typedef struct { char cap_id[64]; int activate; } CapToggleArg;

static DWORD WINAPI cap_toggle_worker(LPVOID arg) {
    CapToggleArg *a = (CapToggleArg *)arg;
    char body[128], resp[512];
    snprintf(body, sizeof(body), "{\"cap_id\":\"%s\"}", a->cap_id);
    (void)lila_http_json("POST", a->activate ? "/capabilities/activate" : "/capabilities/reclaim", body, resp, sizeof(resp));
    free(a);
    trigger_sysinfo_refresh();
    return 0;
}

/* Lila Live Voice Playback (Kokoro-82M neural TTS via /voice/speak -> Win32 PlaySoundW) */
static void stop_lila_speaking(void) {
    PlaySoundW(NULL, NULL, 0);
    InterlockedExchange(&g.speaking_active, 0);
}

static DWORD WINAPI speak_worker(LPVOID arg) {
    char *text = (char *)arg;
    if (!text || !text[0]) { free(text); return 0; }
    char esc[2048], payload[2400];
    json_escape_str(text, esc, sizeof(esc));
    free(text);
    snprintf(payload, sizeof(payload), "{\"text\":\"%s\"}", esc);

    LilaSchannelAuth a = make_schannel_auth();
    uint8_t *wav = NULL;
    size_t wlen = 0;
    int rc = lila_schannel_post_binary(&a, 8765, "/voice/speak", payload, &wav, &wlen);
    if (rc == 0 && wav && wlen > 44 && !g.is_muted) {
        InterlockedExchange(&g.speaking_active, 1);
        PlaySoundW((LPCWSTR)wav, NULL, SND_MEMORY | SND_SYNC | SND_NODEFAULT);
        InterlockedExchange(&g.speaking_active, 0);
    }
    free(wav);
    PostMessageW(g.hwnd_main, WM_LILA_SPEAK_DONE, 0, 0);
    return 0;
}

static void speak_reply_async(const char *text) {
    if (!g.tts_replies_enabled || g.is_muted || !text || !text[0]) return;
    stop_lila_speaking();
    g.visual_state = LILA_VIS_SPEAKING;
    snprintf(g.status_text, sizeof(g.status_text), "Speaking...");
    snprintf(g.dyn_title, sizeof(g.dyn_title), "Lila speaking");
    snprintf(g.dyn_sub, sizeof(g.dyn_sub), "Press Esc to interrupt");
    update_dynamic_island(1);
    CreateThread(NULL, 0, speak_worker, _strdup(text), 0, NULL);
}

/* Always-Active Voice Mode (Fn+P / Pause): Silent built-in Windows SAPI continuous listener */
static DWORD WINAPI always_voice_worker(LPVOID arg) {
    (void)arg;
    SECURITY_ATTRIBUTES sa = { sizeof(sa), NULL, TRUE };
    HANDLE hRead = NULL, hWrite = NULL;
    if (!CreatePipe(&hRead, &hWrite, &sa, 0)) return 0;
    SetHandleInformation(hRead, HANDLE_FLAG_INHERIT, 0);

    wchar_t cmd[] =
        L"powershell.exe -NoProfile -NonInteractive -WindowStyle Hidden -Command \""
        L"Add-Type -AssemblyName System.Speech; "
        L"$r = New-Object System.Speech.Recognition.SpeechRecognitionEngine; "
        L"$r.LoadGrammar((New-Object System.Speech.Recognition.DictationGrammar)); "
        L"$r.SetInputToDefaultAudioDevice(); "
        L"$r.BabbleTimeout = [TimeSpan]::FromSeconds(1.5); "
        L"$r.InitialSilenceTimeout = [TimeSpan]::FromSeconds(30); "
        L"$r.EndSilenceTimeout = [TimeSpan]::FromMilliseconds(700); "
        L"while ($true) { "
        L"  try { $res = $r.Recognize([TimeSpan]::FromSeconds(15)); "
        L"    if ($res -and $res.Text -and $res.Text.Trim().Length -gt 1 -and $res.Confidence -gt 0.35) { "
        L"      [Console]::Out.WriteLine($res.Text.Trim()); [Console]::Out.Flush(); "
        L"    } "
        L"  } catch { Start-Sleep -Milliseconds 300 } "
        L"}\"";

    STARTUPINFOW si;
    PROCESS_INFORMATION pi;
    memset(&si, 0, sizeof(si));
    memset(&pi, 0, sizeof(pi));
    si.cb = sizeof(si);
    si.dwFlags = STARTF_USESTDHANDLES | STARTF_USESHOWWINDOW;
    si.hStdOutput = hWrite;
    si.hStdError  = hWrite;
    si.wShowWindow = SW_HIDE;

    if (!CreateProcessW(NULL, cmd, NULL, NULL, TRUE, CREATE_NO_WINDOW, NULL, NULL, &si, &pi)) {
        CloseHandle(hRead);
        CloseHandle(hWrite);
        return 0;
    }
    CloseHandle(hWrite);
    CloseHandle(pi.hThread);
    g.speech_proc = pi.hProcess;

    char line[1024];
    size_t lpos = 0;
    char ch;
    DWORD got = 0;
    while (!InterlockedCompareExchange(&g.speech_stop_flag, 0, 0) &&
           ReadFile(hRead, &ch, 1, &got, NULL) && got == 1) {
        if (ch == '\n') {
            line[lpos] = '\0';
            if (lpos > 1 && !InterlockedCompareExchange(&g.speaking_active, 0, 0) &&
                !InterlockedCompareExchange(&g.chat_busy, 0, 0) && !g.is_muted) {
                PostMessageW(g.hwnd_main, WM_LILA_VOICE_TEXT, 0, (LPARAM)_strdup(line));
            }
            lpos = 0;
        } else if (ch != '\r' && lpos + 1 < sizeof(line)) {
            line[lpos++] = ch;
        }
    }

    CloseHandle(hRead);
    if (g.speech_proc) {
        TerminateProcess(g.speech_proc, 0);
        CloseHandle(g.speech_proc);
        g.speech_proc = NULL;
    }
    return 0;
}

static void set_always_active_voice(int enable) {
    if (enable && g.is_muted) {
        g.flashing_mute = 1;
        g.flash_start_ms = lila_hal_now_ms();
        show_peek_popup("Mic is muted. Unmute to enable Always-Active Voice.");
        return;
    }
    if (enable == g.always_active_voice) return;
    g.always_active_voice = enable ? 1 : 0;
    if (g.always_active_voice) {
        InterlockedExchange(&g.speech_stop_flag, 0);
        g.voice_active = 1;
        g.visual_state = LILA_VIS_LISTENING;
        snprintf(g.status_text, sizeof(g.status_text), "Always-Active Voice");
        snprintf(g.dyn_title, sizeof(g.dyn_title), "Always-Active Voice");
        snprintf(g.dyn_sub, sizeof(g.dyn_sub), "Speak naturally — Pause (Fn+P) to stop");
        CreateThread(NULL, 0, always_voice_worker, NULL, 0, NULL);
    } else {
        InterlockedExchange(&g.speech_stop_flag, 1);
        if (g.speech_proc) {
            TerminateProcess(g.speech_proc, 0);
            CloseHandle(g.speech_proc);
            g.speech_proc = NULL;
        }
        stop_lila_speaking();
        g.voice_active = 0;
        g.visual_state = g.is_muted ? LILA_VIS_MUTED : (g.is_ready ? LILA_VIS_IDLE : LILA_VIS_DISCONNECTED);
        snprintf(g.status_text, sizeof(g.status_text), "%s", g.is_ready ? "Ready" : "Checking Lila...");
        g.dyn_title[0] = g.dyn_sub[0] = '\0';
    }
    update_dynamic_island(g.always_active_voice);
    InvalidateRect(g.hwnd_main, NULL, FALSE);
}

static int json_get_int_key(const char *json, const char *key, int def_val) {
    char pat[96];
    snprintf(pat, sizeof(pat), "\"%s\"", key);
    const char *p = strstr(json, pat);
    if (!p) return def_val;
    p += strlen(pat);
    while (*p == ' ' || *p == '\t' || *p == ':') p++;
    if (*p == '-' || (*p >= '0' && *p <= '9')) return atoi(p);
    return def_val;
}

static int json_get_bool_key(const char *json, const char *key, int def_val) {
    char pat[96];
    snprintf(pat, sizeof(pat), "\"%s\"", key);
    const char *p = strstr(json, pat);
    if (!p) return def_val;
    p += strlen(pat);
    while (*p == ' ' || *p == '\t' || *p == ':') p++;
    if (strncmp(p, "true", 4) == 0) return 1;
    if (strncmp(p, "false", 5) == 0) return 0;
    return def_val;
}

static void load_desktop_settings(void) {
    g.ptt_vk         = VK_RCONTROL; /* 163 */
    g.toggle_vk      = VK_PAUSE;    /* 19  */
    g.ptt_enabled    = 1;
    g.toggle_enabled = 1;
    g.ptt_arm_ms     = 180;

    char path[MAX_PATH] = {0};
    if (GetEnvironmentVariableA("LOCALAPPDATA", path, MAX_PATH - 40) == 0) return;
    strcat(path, "\\LilaDesktop\\settings.json");
    FILE *f = fopen(path, "rb");
    if (!f) return;
    char buf[4096] = {0};
    size_t n = fread(buf, 1, sizeof(buf) - 1, f);
    fclose(f);
    if (n == 0) return;

    g.ptt_vk         = (DWORD)json_get_int_key(buf, "HoldToTalkVirtualKey", VK_RCONTROL);
    g.toggle_vk      = (DWORD)json_get_int_key(buf, "ToggleToTalkVirtualKey", VK_PAUSE);
    g.ptt_enabled    = json_get_bool_key(buf, "HoldToTalkEnabled", 1);
    g.toggle_enabled = json_get_bool_key(buf, "ToggleToTalkEnabled", 1);
    g.ptt_arm_ms     = json_get_int_key(buf, "RightControlArmingDelayMilliseconds", 180);
    if (g.ptt_arm_ms < 80)  g.ptt_arm_ms = 80;
    if (g.ptt_arm_ms > 600) g.ptt_arm_ms = 600;
}

/* System-wide Low-Level Keyboard Hook (exact RawKeyboardListener / GlobalVoiceShortcutController parity) */
static LRESULT CALLBACK low_level_kbd_proc(int code, WPARAM wp, LPARAM lp) {
    if (code == HC_ACTION && g.hwnd_main) {
        const KBDLLHOOKSTRUCT *kb = (const KBDLLHOOKSTRUCT *)lp;
        int is_down = (wp == WM_KEYDOWN || wp == WM_SYSKEYDOWN);
        int is_up   = (wp == WM_KEYUP   || wp == WM_SYSKEYUP);
        DWORD vk = kb->vkCode;

        if (g.ptt_enabled && vk == g.ptt_vk) {
            if (is_down && !g.ptt_key_down) {
                g.ptt_key_down = 1;
                g.ptt_armed = 0;
                PostMessageW(g.hwnd_main, WM_LILA_HOTKEY_ARM, 0, 0);
            } else if (is_up && g.ptt_key_down) {
                g.ptt_key_down = 0;
                PostMessageW(g.hwnd_main, WM_LILA_HOTKEY_REL, 0, 0);
            }
        } else if (g.toggle_enabled && vk == g.toggle_vk && is_down) {
            PostMessageW(g.hwnd_main, WM_LILA_HOTKEY_TOG, 0, 0);
        } else if (vk == VK_ESCAPE && is_down) {
            if (g.voice_active || g.chat_busy) {
                PostMessageW(g.hwnd_main, WM_LILA_HOTKEY_ESC, 0, 0);
            }
        } else if (is_down && g.ptt_key_down && !g.ptt_armed && vk != g.ptt_vk) {
            /* User pressed another key while holding Right Ctrl (e.g. Ctrl+C) -> disarm PTT! */
            g.ptt_key_down = 0;
            PostMessageW(g.hwnd_main, WM_LILA_HOTKEY_REL, 1, 0);
        }
    }
    return CallNextHookEx(g.kbd_hook, code, wp, lp);
}

/* ------------------------------------------------------------------------- */
/* 4. Satellite Windows: Peek Popup, Work Drawer, Captions, Highlight, Modal */
/* ------------------------------------------------------------------------- */

static void sync_backdrop(int show_backdrop) {
    if (!g.hwnd_backdrop || !g.hwnd_main) return;
    if (!show_backdrop || g.dragging || g.animating_bounds) {
        ShowWindow(g.hwnd_backdrop, SW_HIDE);
        return;
    }
    RECT rc;
    GetWindowRect(g.hwnd_main, &rc);
    int w = rc.right - rc.left, h = rc.bottom - rc.top;
    SetWindowPos(g.hwnd_backdrop, g.hwnd_main, rc.left, rc.top, w, h, SWP_NOACTIVATE);
    HDC hdc = GetDC(g.hwnd_backdrop);
    float rad = (float)S(g.tucked ? 14 : (g.expanded ? 16 : 18));
    HRGN rgn = lila_make_rounded_hrgn(&g.gp, hdc, w, h, rad);
    ReleaseDC(g.hwnd_backdrop, hdc);
    SetWindowRgn(g.hwnd_backdrop, rgn, TRUE);
    ShowWindow(g.hwnd_backdrop, SW_SHOWNOACTIVATE);
    lila_win_place_directly_behind(g.hwnd_backdrop, g.hwnd_main);
}

static void show_peek_popup(const char *text);
static void show_caption_overlay(const char *speaker, const char *text);
static void set_expanded(int expanded, int animate);
static void set_tucked(int tucked);

static LRESULT CALLBACK backdrop_proc(HWND hwnd, UINT msg, WPARAM wp, LPARAM lp) {
    if (msg == WM_ERASEBKGND) {
        HDC hdc = (HDC)wp;
        RECT rc; GetClientRect(hwnd, &rc);
        FillRect(hdc, &rc, (HBRUSH)GetStockObject(BLACK_BRUSH));
        return 1;
    }
    return DefWindowProcW(hwnd, msg, wp, lp);
}

/* Reply Peek Popup (#peek: max 280px, dark glass gradient, 6s auto-hide) */
static LRESULT CALLBACK peek_proc(HWND hwnd, UINT msg, WPARAM wp, LPARAM lp) {
    switch (msg) {
        case WM_LBUTTONUP:
            KillTimer(hwnd, TIMER_PEEK_HIDE);
            ShowWindow(hwnd, SW_HIDE);
            set_expanded(1, 1);
            return 0;
        case WM_TIMER:
            if (wp == TIMER_PEEK_HIDE) {
                KillTimer(hwnd, TIMER_PEEK_HIDE);
                ShowWindow(hwnd, SW_HIDE);
            }
            return 0;
        case WM_PAINT: {
            PAINTSTRUCT ps;
            HDC hdc = BeginPaint(hwnd, &ps);
            RECT rc; GetClientRect(hwnd, &rc);
            int w = rc.right - rc.left, h = rc.bottom - rc.top;
            GpGraphics *gr = NULL;
            if (g.gp.CreateFromHDC(hdc, &gr) == 0 && gr) {
                g.gp.SetSmoothingMode(gr, GP_SMOOTHING_ANTIALIAS);
                GpPath *p = lila_make_rounded_rect(&g.gp, 1.0f, 1.0f, (float)w - 3.0f, (float)h - 3.0f, 14.0f * g.dpi_scale);
                if (p) {
                    GpRectF rf = { 0, 0, (float)w, (float)h };
                    GpLineGradient *lg = NULL;
                    if (g.gp.CreateLineBrush(&rf, GP_ARGB(245, 24, 29, 40), GP_ARGB(245, 18, 22, 30),
                                             35.0f, FALSE, GP_WRAP_TILE_FLIP_XY, &lg) == 0 && lg) {
                        g.gp.FillPath(gr, lg, p);
                        g.gp.DeleteBrush(lg);
                    }
                    GpPen *pen = NULL;
                    if (g.gp.CreatePen1(GP_ARGB(65, 255, 255, 255), 1.4f, GP_UNIT_WORLD, &pen) == 0 && pen) {
                        g.gp.DrawPath(gr, pen, p);
                        g.gp.DeletePen(pen);
                    }
                    g.gp.DeletePath(p);
                }
                g.gp.DeleteGraphics(gr);
            }
            SetBkMode(hdc, TRANSPARENT);
            SetTextColor(hdc, RGB(245, 247, 250));
            SelectObject(hdc, g.f_bubble);
            RECT tr = { S(13), S(10), w - S(13), h - S(10) };
            wchar_t wtxt[512];
            MultiByteToWideChar(CP_UTF8, 0, g.peek_text, -1, wtxt, 512);
            DrawTextW(hdc, wtxt, -1, &tr, DT_LEFT | DT_WORDBREAK | DT_END_ELLIPSIS);
            EndPaint(hwnd, &ps);
            return 0;
        }
    }
    return DefWindowProcW(hwnd, msg, wp, lp);
}

static void show_peek_popup(const char *text) {
    if (!g.hwnd_peek || !text || !text[0]) return;
    snprintf(g.peek_text, sizeof(g.peek_text), "%s", text);
    RECT anchor, wa;
    GetWindowRect(g.hwnd_main, &anchor);
    get_work_area_for_rect(&anchor, &wa);

    HDC hdc = GetDC(g.hwnd_peek);
    SelectObject(hdc, g.f_bubble);
    int padH = S(13), padV = S(10), maxW = S(280);
    RECT mr = { 0, 0, maxW - padH * 2, S(120) };
    wchar_t wtxt[512];
    MultiByteToWideChar(CP_UTF8, 0, g.peek_text, -1, wtxt, 512);
    DrawTextW(hdc, wtxt, -1, &mr, DT_CALCRECT | DT_WORDBREAK);
    int w = mr.right + padH * 2 + 6;
    int h = mr.bottom + padV * 2 + 4;
    if (w < S(120)) w = S(120); if (w > maxW) w = maxW;
    if (h < S(38)) h = S(38);   if (h > S(120)) h = S(120);
    HRGN rgn = lila_make_rounded_hrgn(&g.gp, hdc, w, h, 14.0f * g.dpi_scale);
    ReleaseDC(g.hwnd_peek, hdc);

    int gap = S(10);
    int right_side = (anchor.left + (anchor.right - anchor.left) / 2) >= (wa.left + (wa.right - wa.left) / 2);
    int x = right_side ? (anchor.left - w - gap) : (anchor.right + gap);
    int y = anchor.top + ((anchor.bottom - anchor.top) - h) / 2;
    RECT pr = clamp_to_work_area((RECT){ x, y, x + w, y + h }, &wa);

    SetWindowPos(g.hwnd_peek, HWND_TOPMOST, pr.left, pr.top, w, h, SWP_NOACTIVATE);
    SetWindowRgn(g.hwnd_peek, rgn, TRUE);
    ShowWindow(g.hwnd_peek, SW_SHOWNOACTIVATE);
    InvalidateRect(g.hwnd_peek, NULL, TRUE);
    SetTimer(g.hwnd_peek, TIMER_PEEK_HIDE, 6000, NULL);
}

/* Beautiful 4-Tab System Info & Harness Hub Drawer (#111520 obsidian glass, 480x580) */
static void fmt_uptime_str(long long secs, char *out, size_t cap) {
    if (secs < 0) secs = 0;
    long long h = secs / 3600, m = (secs % 3600) / 60, s = secs % 60;
    if (h > 0) snprintf(out, cap, "%lldh %lldm", h, m);
    else if (m > 0) snprintf(out, cap, "%lldm %llds", m, s);
    else snprintf(out, cap, "%llds", s);
}

static void draw_progress_bar(GpGraphics *gr, float x, float y, float w, float h, float pct,
                              GpARGB col_l, GpARGB col_r) {
    if (pct < 0.0f) pct = 0.0f;
    if (pct > 100.0f) pct = 100.0f;
    float r = h * 0.5f;
    lila_fill_rounded_box(&g.gp, gr, x, y, w, h, r, GP_ARGB(255, 16, 20, 30), GP_ARGB(35, 255, 255, 255), 1.0f);
    float fw = (w * pct) / 100.0f;
    if (fw < h && pct > 0.5f) fw = h;
    if (fw > 2.0f) {
        GpPath *p = lila_make_rounded_rect(&g.gp, x, y, fw, h, r);
        if (p) {
            GpRectF rf = { x, y, w, h };
            GpLineGradient *lg = NULL;
            if (g.gp.CreateLineBrush(&rf, col_l, col_r, 0.0f, FALSE, GP_WRAP_TILE_FLIP_XY, &lg) == 0 && lg) {
                g.gp.FillPath(gr, lg, p);
                g.gp.DeleteBrush(lg);
            }
            g.gp.DeletePath(p);
        }
    }
}

static void draw_elevated_card(GpGraphics *gr, float x, float y, float w, float h, GpARGB border_col) {
    lila_fill_rounded_box(&g.gp, gr, x, y, w, h, 14.0f * g.dpi_scale,
                          GP_ARGB(255, 24, 30, 44), border_col, 1.0f);
    /* Subtle top glass highlight */
    GpPath *p = lila_make_rounded_rect(&g.gp, x + 1.0f, y + 1.0f, w - 2.0f, 18.0f * g.dpi_scale, 13.0f * g.dpi_scale);
    if (p) {
        GpRectF rf = { x, y, w, 18.0f * g.dpi_scale };
        GpLineGradient *lg = NULL;
        if (g.gp.CreateLineBrush(&rf, GP_ARGB(18, 255, 255, 255), GP_ARGB(0, 255, 255, 255),
                                 90.0f, FALSE, GP_WRAP_TILE_FLIP_XY, &lg) == 0 && lg) {
            g.gp.FillPath(gr, lg, p);
            g.gp.DeleteBrush(lg);
        }
        g.gp.DeletePath(p);
    }
}

static LRESULT CALLBACK drawer_proc(HWND hwnd, UINT msg, WPARAM wp, LPARAM lp) {
    switch (msg) {
        case WM_ERASEBKGND:
            return 1;
        case WM_KEYDOWN:
            if (wp == VK_ESCAPE) {
                KillTimer(hwnd, TIMER_SYSINFO_POLL);
                ShowWindow(hwnd, SW_HIDE);
                return 0;
            }
            break;
        case WM_TIMER:
            if (wp == TIMER_SYSINFO_POLL) {
                if (IsWindowVisible(hwnd)) trigger_sysinfo_refresh();
                else KillTimer(hwnd, TIMER_SYSINFO_POLL);
                return 0;
            }
            break;
        case WM_MOUSEWHEEL: {
            int delta = GET_WHEEL_DELTA_WPARAM(wp);
            g.drawer_scroll_y -= (delta / 120) * S(42);
            if (g.drawer_scroll_y < 0) g.drawer_scroll_y = 0;
            if (g.drawer_scroll_y > g.drawer_max_scroll) g.drawer_scroll_y = g.drawer_max_scroll;
            InvalidateRect(hwnd, NULL, FALSE);
            return 0;
        }
        case WM_LBUTTONUP: {
            int x = GET_X_LPARAM(lp), y = GET_Y_LPARAM(lp);
            RECT rc; GetClientRect(hwnd, &rc);
            int w = rc.right - rc.left;
            /* Close button */
            if (x > w - S(42) && y < S(52)) {
                KillTimer(hwnd, TIMER_SYSINFO_POLL);
                ShowWindow(hwnd, SW_HIDE);
                return 0;
            }
            /* Refresh button */
            if (x > w - S(112) && x <= w - S(46) && y < S(52)) {
                lila_schannel_reset_pool();
                ensure_wsl_daemon_alive();
                trigger_sysinfo_refresh();
                return 0;
            }
            /* 4 Segmented Tab Pills (y in [58..90]) */
            if (y >= S(56) && y <= S(92)) {
                int padX = S(16);
                int tabW = (w - padX * 2 - S(18)) / 4;
                for (int t = 0; t < 4; ++t) {
                    int tx0 = padX + t * (tabW + S(6));
                    if (x >= tx0 && x <= tx0 + tabW) {
                        g.drawer_tab = t;
                        g.drawer_scroll_y = 0;
                        InvalidateRect(hwnd, NULL, FALSE);
                        return 0;
                    }
                }
            }
            /* Interactive Capability Toggle in Capabilities Tab */
            if (g.drawer_tab == 2) {
                POINT pt = { x, y };
                for (int i = 0; i < g.sysinfo.cap_item_count; ++i) {
                    if (PtInRect(&g.drawer_cap_rects[i], pt)) {
                        CapToggleArg *a = (CapToggleArg *)calloc(1, sizeof(CapToggleArg));
                        if (a) {
                            snprintf(a->cap_id, sizeof(a->cap_id), "%s", g.sysinfo.cap_ids[i]);
                            a->activate = g.sysinfo.cap_item_active[i] ? 0 : 1;
                            CreateThread(NULL, 0, cap_toggle_worker, a, 0, NULL);
                        }
                        return 0;
                    }
                }
            }
            break;
        }
        case WM_PAINT: {
            PAINTSTRUCT ps;
            HDC hdc = BeginPaint(hwnd, &ps);
            RECT rc; GetClientRect(hwnd, &rc);
            int w = rc.right - rc.left, h = rc.bottom - rc.top;

            HDC mdc = CreateCompatibleDC(hdc);
            HBITMAP bmp = CreateCompatibleBitmap(hdc, w, h);
            HGDIOBJ ob = SelectObject(mdc, bmp);

            const LilaSysInfo *si = &g.sysinfo;
            int padX = S(16);
            int cardW = w - padX * 2;
            int body_top = S(100);
            int view_h = h - body_top - S(12);
            int tabW = (cardW - S(18)) / 4;

            /* Estimate content height per tab for smooth mouse-wheel scroll */
            int total_content = S(440);
            if (g.drawer_tab == 0) total_content = S(470);
            else if (g.drawer_tab == 1) total_content = S(100) + ((si->mod_count + 1) / 2) * S(66) + S(70);
            else if (g.drawer_tab == 2) total_content = S(96) + si->cap_item_count * S(58) + S(20);
            else if (g.drawer_tab == 3) total_content = S(190) + (si->pending_approvals + si->trace_count) * S(34) + S(40);
            g.drawer_max_scroll = (total_content > view_h) ? (total_content - view_h) : 0;
            if (g.drawer_scroll_y > g.drawer_max_scroll) g.drawer_scroll_y = g.drawer_max_scroll;
            if (g.drawer_scroll_y < 0) g.drawer_scroll_y = 0;

            memset(g.drawer_cap_rects, 0, sizeof(g.drawer_cap_rects));

            GpGraphics *gr = NULL;
            if (g.gp.CreateFromHDC(mdc, &gr) == 0 && gr) {
                g.gp.GraphicsClear(gr, GP_ARGB(255, 17, 21, 32));
                lila_draw_island_surface(&g.gp, gr, w, h, g.dpi_scale, 1, 0,
                                         si->daemon_ok ? LILA_VIS_IDLE : LILA_VIS_DISCONNECTED, g.wash_phase);

                /* Header orb + Refresh pill + Close X */
                lila_draw_avatar(&g.gp, gr, (float)S(14), (float)S(11), (float)S(32), (float)S(32),
                                 si->daemon_ok ? LILA_VIS_IDLE : LILA_VIS_DISCONNECTED, g.is_muted, g.orb_phase, 0, 0.0f);
                lila_fill_rounded_box(&g.gp, gr, (float)(w - S(110)), (float)S(14), (float)S(62), (float)S(26),
                                      13.0f * g.dpi_scale, GP_ARGB(255, 30, 38, 56), GP_ARGB(72, 124, 156, 255), 1.0f);
                LilaIconBtnStyle cb = { LILA_ICON_CLOSE, 0, 0, 0, 0, 0, 1, 0, 0, 0.0f, LILA_VIS_IDLE };
                lila_draw_icon_button(&g.gp, gr, (float)(w - S(40)), (float)S(13), (float)S(28), (float)S(28), &cb);

                /* 4 Segmented Tab Pills */
                for (int t = 0; t < 4; ++t) {
                    int tx0 = padX + t * (tabW + S(6));
                    int sel = (g.drawer_tab == t);
                    lila_fill_rounded_box(&g.gp, gr, (float)tx0, (float)S(58), (float)tabW, (float)S(30),
                                          10.0f * g.dpi_scale,
                                          sel ? GP_ARGB(255, 38, 48, 74) : GP_ARGB(255, 20, 25, 36),
                                          sel ? GP_ARGB(170, 124, 156, 255) : GP_ARGB(38, 255, 255, 255),
                                          sel ? 1.3f : 1.0f);
                }

                /* Clip scrollable body */
                GpPath *clip = lila_make_rounded_rect(&g.gp, (float)S(8), (float)body_top, (float)(w - S(16)), (float)view_h, 10.0f * g.dpi_scale);
                if (clip) { g.gp.SetClipPath(gr, clip, GP_COMBINE_REPLACE); g.gp.DeletePath(clip); }

                int y = body_top + S(4) - g.drawer_scroll_y;
                if (g.drawer_tab == 0) {
                    /* Tab 0: Hardware & Performance Card + ASI Engine Card */
                    draw_elevated_card(gr, (float)padX, (float)y, (float)cardW, (float)S(224), GP_ARGB(55, 124, 156, 255));
                    /* Progress bars for CPU, RAM, Disk */
                    float cpu_p = (float)si->cpu_usage_pct;
                    if (cpu_p < 1.0f && si->load_1m[0] && si->cpu_cores > 0) {
                        cpu_p = (float)(atof(si->load_1m) * 100.0 / (double)si->cpu_cores);
                        if (cpu_p > 100.0f) cpu_p = 100.0f;
                    }
                    int used_mb = (si->mem_total_mb > si->mem_avail_mb) ? (si->mem_total_mb - si->mem_avail_mb) : 0;
                    float ram_p = (si->mem_total_mb > 0) ? (100.0f * (float)used_mb / (float)si->mem_total_mb) : 0.0f;
                    long long d_used = (si->disk_total_mb > si->disk_free_mb) ? (si->disk_total_mb - si->disk_free_mb) : 0;
                    float dsk_p = (si->disk_total_mb > 0) ? (100.0f * (float)d_used / (float)si->disk_total_mb) : 0.0f;

                    float bx = (float)(padX + S(14)), bw = (float)(cardW - S(28)), bh = (float)S(8);
                    draw_progress_bar(gr, bx, (float)(y + S(106)), bw, bh, cpu_p, GP_ARGB(255, 94, 224, 160), GP_ARGB(255, 124, 156, 255));
                    draw_progress_bar(gr, bx, (float)(y + S(146)), bw, bh, ram_p, GP_ARGB(255, 124, 156, 255), GP_ARGB(255, 176, 108, 255));
                    draw_progress_bar(gr, bx, (float)(y + S(186)), bw, bh, dsk_p, GP_ARGB(255, 70, 225, 255), GP_ARGB(255, 94, 224, 160));
                    y += S(236);

                    /* Runtime & ASI Engine Performance Card */
                    draw_elevated_card(gr, (float)padX, (float)y, (float)cardW, (float)S(198), GP_ARGB(55, 176, 108, 255));
                } else if (g.drawer_tab == 1) {
                    /* Tab 1: Connected Hub Systems (2-column glowing grid) */
                    draw_elevated_card(gr, (float)padX, (float)y, (float)cardW, (float)S(56), GP_ARGB(60, 176, 108, 255));
                    y += S(66);
                    int tileW = (cardW - S(10)) / 2;
                    for (int i = 0; i < si->mod_count; ++i) {
                        int col = i % 2, row = i / 2;
                        int tx0 = padX + col * (tileW + S(10));
                        int ty0 = y + row * S(62);
                        draw_elevated_card(gr, (float)tx0, (float)ty0, (float)tileW, (float)S(54), GP_ARGB(46, 94, 224, 160));
                    }
                    int rows = (si->mod_count + 1) / 2;
                    y += rows * S(62) + S(8);
                    draw_elevated_card(gr, (float)padX, (float)y, (float)cardW, (float)S(56), GP_ARGB(42, 255, 255, 255));
                } else if (g.drawer_tab == 2) {
                    /* Tab 2: Standalone Capability Engine + Interactive Skill Cards */
                    draw_elevated_card(gr, (float)padX, (float)y, (float)cardW, (float)S(68), GP_ARGB(60, 94, 224, 160));
                    y += S(78);
                    for (int i = 0; i < si->cap_item_count; ++i) {
                        int act = si->cap_item_active[i];
                        draw_elevated_card(gr, (float)padX, (float)y, (float)cardW, (float)S(50),
                                           act ? GP_ARGB(140, 94, 224, 160) : GP_ARGB(38, 255, 255, 255));
                        lila_fill_rounded_box(&g.gp, gr, (float)(padX + cardW - S(76)), (float)(y + S(13)),
                                              (float)S(64), (float)S(24), 12.0f * g.dpi_scale,
                                              act ? GP_ARGB(255, 24, 72, 54) : GP_ARGB(255, 32, 39, 54),
                                              act ? GP_ARGB(160, 94, 224, 160) : GP_ARGB(45, 255, 255, 255), 1.0f);
                        g.drawer_cap_rects[i] = (RECT){ padX, y, padX + cardW, y + S(50) };
                        y += S(58);
                    }
                } else {
                    /* Tab 3: Harness, Sandbox, Approvals & Verification Traces */
                    draw_elevated_card(gr, (float)padX, (float)y, (float)cardW, (float)S(72), GP_ARGB(60, 255, 184, 107));
                    y += S(82);
                    int appH = S(46) + (si->pending_approvals > 0 ? si->pending_approvals * S(26) : S(24));
                    draw_elevated_card(gr, (float)padX, (float)y, (float)cardW, (float)appH, GP_ARGB(55, 255, 184, 107));
                    y += appH + S(10);
                    int trH = S(46) + (si->trace_count > 0 ? si->trace_count * S(22) : S(24));
                    draw_elevated_card(gr, (float)padX, (float)y, (float)cardW, (float)trH, GP_ARGB(46, 124, 156, 255));
                }

                g.gp.ResetClip(gr);
                g.gp.DeleteGraphics(gr);
            }

            /* Header text */
            SetBkMode(mdc, TRANSPARENT);
            SetTextColor(mdc, RGB(245, 247, 250));
            SelectObject(mdc, g.f_title);
            RECT tr = { S(54), S(9), w - S(116), S(31) };
            DrawTextW(mdc, L"System Info & Harness Hub", -1, &tr, DT_LEFT | DT_VCENTER | DT_SINGLELINE | DT_NOPREFIX);

            SelectObject(mdc, g.f_footer);
            SetTextColor(mdc, si->daemon_ok ? RGB(94, 224, 160) : RGB(255, 125, 125));
            RECT subr = { S(54), S(30), w - S(116), S(48) };
            DrawTextW(mdc, si->daemon_ok
                ? (si->keep_alive_on ? L"● Connected  •  Persistent mTLS Keep-Alive" : L"● Connected  •  mTLS Active")
                : L"● Reconnecting to lila-daemon-c11...", -1, &subr, DT_LEFT | DT_SINGLELINE);

            SetTextColor(mdc, RGB(195, 210, 240));
            RECT rr = { w - S(110), S(14), w - S(48), S(40) };
            DrawTextW(mdc, L"Refresh", -1, &rr, DT_CENTER | DT_VCENTER | DT_SINGLELINE);

            /* Tab labels */
            static const wchar_t *k_tabs[4] = { L"System Info", L"Hub Systems", L"Capabilities", L"Harness" };
            SelectObject(mdc, g.f_status);
            for (int t = 0; t < 4; ++t) {
                int tx0 = padX + t * (tabW + S(6));
                SetTextColor(mdc, (g.drawer_tab == t) ? RGB(245, 248, 255) : RGB(154, 165, 186));
                RECT tabr = { tx0, S(58), tx0 + tabW, S(88) };
                DrawTextW(mdc, k_tabs[t], -1, &tabr, DT_CENTER | DT_VCENTER | DT_SINGLELINE);
            }

            /* Clip GDI text cleanly to scrollable body */
            int saved_dc = SaveDC(mdc);
            IntersectClipRect(mdc, S(8), body_top, w - S(8), body_top + view_h);

            int y = body_top + S(4) - g.drawer_scroll_y;
            int tx = padX + S(14), tw = w - padX - S(14);
            wchar_t wbuf[1024];

            if (g.drawer_tab == 0) {
                /* Card 1: Hardware & Performance */
                SelectObject(mdc, g.f_bold_sm);
                SetTextColor(mdc, RGB(124, 156, 255));
                RECT h1 = { tx, y + S(12), tw, y + S(30) };
                DrawTextW(mdc, L"HARDWARE & LIVE PERFORMANCE", -1, &h1, DT_LEFT | DT_SINGLELINE | DT_NOPREFIX);

                SelectObject(mdc, g.f_status);
                SetTextColor(mdc, RGB(230, 236, 248));
                _snwprintf(wbuf, 512, L"%hs", si->cpu_model[0] ? si->cpu_model : "Detecting processor...");
                RECT rcpu = { tx, y + S(34), tw, y + S(52) };
                DrawTextW(mdc, wbuf, -1, &rcpu, DT_LEFT | DT_SINGLELINE | DT_END_ELLIPSIS);

                SetTextColor(mdc, RGB(154, 165, 186));
                _snwprintf(wbuf, 512, L"%d Cores  •  %d MHz  •  %hs  •  %hs",
                           si->cpu_cores, si->cpu_mhz, si->arch[0] ? si->arch : "x86_64",
                           si->gpu_hint[0] ? si->gpu_hint : "CPU AVX2");
                RECT rspec = { tx, y + S(53), tw, y + S(71) };
                DrawTextW(mdc, wbuf, -1, &rspec, DT_LEFT | DT_SINGLELINE | DT_END_ELLIPSIS);

                /* CPU bar label */
                float cpu_p = (float)si->cpu_usage_pct;
                if (cpu_p < 1.0f && si->load_1m[0] && si->cpu_cores > 0) {
                    cpu_p = (float)(atof(si->load_1m) * 100.0 / (double)si->cpu_cores);
                    if (cpu_p > 100.0f) cpu_p = 100.0f;
                }
                SetTextColor(mdc, RGB(215, 224, 240));
                _snwprintf(wbuf, 256, L"CPU Load: %.1f%%   (1m avg: %hs   •   Health: %hs)",
                           cpu_p, si->load_1m[0] ? si->load_1m : "0.00", si->health_tier[0] ? si->health_tier : "normal");
                RECT lcpu = { tx, y + S(86), tw, y + S(104) };
                DrawTextW(mdc, wbuf, -1, &lcpu, DT_LEFT | DT_SINGLELINE);

                /* RAM bar label */
                int used_mb = (si->mem_total_mb > si->mem_avail_mb) ? (si->mem_total_mb - si->mem_avail_mb) : 0;
                _snwprintf(wbuf, 256, L"RAM: %d / %d MB used   (%d MB free   •   Daemon RSS: %d MB)",
                           used_mb, si->mem_total_mb, si->mem_avail_mb, si->daemon_rss_mb);
                RECT lram = { tx, y + S(126), tw, y + S(144) };
                DrawTextW(mdc, wbuf, -1, &lram, DT_LEFT | DT_SINGLELINE);

                /* Disk bar label */
                double d_tot = (double)si->disk_total_mb / 1024.0;
                double d_free = (double)si->disk_free_mb / 1024.0;
                double d_used = (d_tot > d_free) ? (d_tot - d_free) : 0.0;
                char hup[32]; fmt_uptime_str(si->host_uptime_sec, hup, sizeof(hup));
                _snwprintf(wbuf, 256, L"Storage: %.1f / %.1f GB used   (%.1f GB free   •   Host Up: %hs)",
                           d_used, d_tot, d_free, hup);
                RECT ldsk = { tx, y + S(166), tw, y + S(184) };
                DrawTextW(mdc, wbuf, -1, &ldsk, DT_LEFT | DT_SINGLELINE);

                SetTextColor(mdc, RGB(138, 149, 170));
                _snwprintf(wbuf, 256, L"Kernel: %hs", si->kernel[0] ? si->kernel : "Linux");
                RECT lkrn = { tx, y + S(200), tw, y + S(218) };
                DrawTextW(mdc, wbuf, -1, &lkrn, DT_LEFT | DT_SINGLELINE | DT_END_ELLIPSIS);
                y += S(236);

                /* Card 2: ASI Engine & Runtime Performance */
                SelectObject(mdc, g.f_bold_sm);
                SetTextColor(mdc, RGB(176, 138, 255));
                RECT h2 = { tx, y + S(12), tw, y + S(30) };
                DrawTextW(mdc, L"ASI ENGINE & RUNTIME PERFORMANCE", -1, &h2, DT_LEFT | DT_SINGLELINE | DT_NOPREFIX);

                SelectObject(mdc, g.f_status);
                SetTextColor(mdc, RGB(215, 224, 240));
                char dup[32]; fmt_uptime_str(si->uptime_ms / 1000, dup, sizeof(dup));
                const char *mname = si->model[0] ? si->model : (g.model_name[0] ? g.model_name : "lila_qwen35_08b_v26_r4.asi");
                _snwprintf(wbuf, 1024,
                    L"Model Cartridge: %hs\n"
                    L"Decode Speed: %.2f tok/s    •    Prefill: %.0f ms\n"
                    L"Transport: mTLS 1.2 (%hs)    •    OIA: %hs\n"
                    L"Sensa C11: %d/8 Kernels    •    Voice TTS: %hs\n"
                    L"Always-Active Voice (Fn+P): %hs\n"
                    L"Daemon Uptime: %hs    •    Chat Messages: %d",
                    mname, si->last_tok_s, si->last_prefill_ms,
                    si->keep_alive_on ? "Keep-Alive" : "Active",
                    si->owner_enrolled ? "Enrolled" : "Not enrolled",
                    si->sensa_kernels, g.tts_replies_enabled ? "Kokoro-82M On" : "Off",
                    g.always_active_voice ? "ON (Listening)" : "Off",
                    dup, g.msg_count);
                RECT b2 = { tx, y + S(36), tw, y + S(190) };
                DrawTextW(mdc, wbuf, -1, &b2, DT_LEFT | DT_WORDBREAK);

            } else if (g.drawer_tab == 1) {
                /* Tab 1: Hub & Auto-Discovered Systems */
                SelectObject(mdc, g.f_bold_sm);
                SetTextColor(mdc, RGB(176, 138, 255));
                _snwprintf(wbuf, 256, L"LILA HUB CONNECTOR BOARD (ABI v%d)", si->hub_abi ? si->hub_abi : 1);
                RECT h1 = { tx, y + S(10), tw, y + S(28) };
                DrawTextW(mdc, wbuf, -1, &h1, DT_LEFT | DT_SINGLELINE);
                SelectObject(mdc, g.f_status);
                SetTextColor(mdc, RGB(154, 165, 186));
                _snwprintf(wbuf, 256, L"%d standalone systems auto-discovered with zero manual config.", si->mod_count);
                RECT s1 = { tx, y + S(30), tw, y + S(48) };
                DrawTextW(mdc, wbuf, -1, &s1, DT_LEFT | DT_SINGLELINE);
                y += S(66);

                int tileW = (cardW - S(10)) / 2;
                for (int i = 0; i < si->mod_count; ++i) {
                    int col = i % 2, row = i / 2;
                    int tx0 = padX + col * (tileW + S(10)) + S(12);
                    int ty0 = y + row * S(62);
                    SelectObject(mdc, g.f_bold_sm);
                    SetTextColor(mdc, RGB(94, 224, 160));
                    RECT dr = { tx0, ty0 + S(10), tx0 + S(14), ty0 + S(28) };
                    DrawTextW(mdc, L"●", -1, &dr, DT_LEFT | DT_SINGLELINE);
                    SetTextColor(mdc, RGB(238, 242, 252));
                    _snwprintf(wbuf, 128, L"%hs", si->mod_ids[i]);
                    RECT nr = { tx0 + S(15), ty0 + S(9), tx0 + tileW - S(20), ty0 + S(28) };
                    DrawTextW(mdc, wbuf, -1, &nr, DT_LEFT | DT_SINGLELINE | DT_END_ELLIPSIS);
                    SelectObject(mdc, g.f_footer);
                    SetTextColor(mdc, RGB(145, 158, 182));
                    _snwprintf(wbuf, 128, L"v%hs  •  Online", si->mod_vers[i][0] ? si->mod_vers[i] : "1.0.0");
                    RECT vr = { tx0 + S(15), ty0 + S(29), tx0 + tileW - S(20), ty0 + S(46) };
                    DrawTextW(mdc, wbuf, -1, &vr, DT_LEFT | DT_SINGLELINE);
                }
                int rows = (si->mod_count + 1) / 2;
                y += rows * S(62) + S(8);
                SelectObject(mdc, g.f_bold_sm);
                SetTextColor(mdc, RGB(124, 156, 255));
                RECT he = { tx, y + S(10), tw, y + S(28) };
                DrawTextW(mdc, L"EDGE & MICROCONTROLLER NODES", -1, &he, DT_LEFT | DT_SINGLELINE | DT_NOPREFIX);
                SelectObject(mdc, g.f_status);
                SetTextColor(mdc, RGB(165, 176, 196));
                _snwprintf(wbuf, 256, L"Remote Edge / MCU Nodes attached: %d   (ESP32 / Pico / Pi HTTP /cmd ready)", si->edge_count);
                RECT se = { tx, y + S(30), tw, y + S(48) };
                DrawTextW(mdc, wbuf, -1, &se, DT_LEFT | DT_SINGLELINE);

            } else if (g.drawer_tab == 2) {
                /* Tab 2: Standalone Capability Engine */
                SelectObject(mdc, g.f_bold_sm);
                SetTextColor(mdc, RGB(94, 224, 160));
                RECT h1 = { tx, y + S(10), tw, y + S(28) };
                DrawTextW(mdc, L"CAPABILITY ENGINE (STANDALONE C11)", -1, &h1, DT_LEFT | DT_SINGLELINE);
                SelectObject(mdc, g.f_status);
                SetTextColor(mdc, RGB(205, 214, 232));
                _snwprintf(wbuf, 512,
                    L"Total: %d  •  Active: %d  •  Reclaimed: %d  •  Gaps: %d\n"
                    L"SHA-256 Audit Ledger: %hs   (Click any skill below to toggle)",
                    si->cap_total, si->cap_active, si->cap_reclaimed, si->cap_gaps,
                    si->cap_audit_ok ? "Verified Intact" : "Check Required");
                RECT s1 = { tx, y + S(30), tw, y + S(64) };
                DrawTextW(mdc, wbuf, -1, &s1, DT_LEFT | DT_WORDBREAK);
                y += S(78);

                for (int i = 0; i < si->cap_item_count; ++i) {
                    int act = si->cap_item_active[i];
                    SelectObject(mdc, g.f_bold_sm);
                    SetTextColor(mdc, RGB(238, 242, 252));
                    _snwprintf(wbuf, 128, L"%hs", si->cap_ids[i]);
                    RECT cn = { tx, y + S(8), tw - S(86), y + S(26) };
                    DrawTextW(mdc, wbuf, -1, &cn, DT_LEFT | DT_SINGLELINE | DT_END_ELLIPSIS);
                    SelectObject(mdc, g.f_footer);
                    SetTextColor(mdc, RGB(145, 158, 182));
                    _snwprintf(wbuf, 160, L"Tools: %hs", si->cap_tools[i]);
                    RECT ct = { tx, y + S(27), tw - S(86), y + S(44) };
                    DrawTextW(mdc, wbuf, -1, &ct, DT_LEFT | DT_SINGLELINE | DT_END_ELLIPSIS);
                    SetTextColor(mdc, act ? RGB(94, 224, 160) : RGB(167, 176, 192));
                    RECT cb = { padX + cardW - S(76), y + S(13), padX + cardW - S(12), y + S(37) };
                    DrawTextW(mdc, act ? L"Active" : L"Idle", -1, &cb, DT_CENTER | DT_VCENTER | DT_SINGLELINE);
                    y += S(58);
                }

            } else {
                /* Tab 3: Harness, Sandbox, Approvals & Verification Traces */
                SelectObject(mdc, g.f_bold_sm);
                SetTextColor(mdc, RGB(255, 184, 107));
                RECT h1 = { tx, y + S(10), tw, y + S(28) };
                DrawTextW(mdc, L"ISOLATION SANDBOX (lila-sandbox)", -1, &h1, DT_LEFT | DT_SINGLELINE);
                SelectObject(mdc, g.f_status);
                SetTextColor(mdc, RGB(205, 214, 232));
                _snwprintf(wbuf, 512,
                    L"Backend: %hs   •   Bubblewrap: %hs\n"
                    L"Env Scrubbing & Secret Redaction: Enforced (Fail-Closed)",
                    si->sandbox_backend[0] ? si->sandbox_backend : "rlimit_broker",
                    si->sandbox_bwrap ? "Available" : "rlimit fallback");
                RECT s1 = { tx, y + S(32), tw, y + S(66) };
                DrawTextW(mdc, wbuf, -1, &s1, DT_LEFT | DT_WORDBREAK);
                y += S(82);

                int appH = S(46) + (si->pending_approvals > 0 ? si->pending_approvals * S(26) : S(24));
                SelectObject(mdc, g.f_bold_sm);
                SetTextColor(mdc, RGB(255, 184, 107));
                _snwprintf(wbuf, 128, L"PENDING OWNER APPROVALS (%d)", si->pending_approvals);
                RECT h2 = { tx, y + S(10), tw, y + S(28) };
                DrawTextW(mdc, wbuf, -1, &h2, DT_LEFT | DT_SINGLELINE);
                SelectObject(mdc, g.f_status);
                if (si->pending_approvals == 0) {
                    SetTextColor(mdc, RGB(145, 158, 182));
                    RECT na = { tx, y + S(34), tw, y + S(54) };
                    DrawTextW(mdc, L"No pending high-risk approvals in queue.", -1, &na, DT_LEFT | DT_SINGLELINE);
                } else {
                    SetTextColor(mdc, RGB(240, 215, 175));
                    for (int i = 0; i < si->pending_approvals && i < SYSINFO_MAX_APPS; ++i) {
                        _snwprintf(wbuf, 256, L"• %hs  [%hs]  risk=%hs", si->app_tools[i], si->app_ids[i], si->app_risks[i]);
                        RECT ar = { tx, y + S(34) + i * S(26), tw, y + S(56) + i * S(26) };
                        DrawTextW(mdc, wbuf, -1, &ar, DT_LEFT | DT_SINGLELINE | DT_END_ELLIPSIS);
                    }
                }
                y += appH + S(10);

                SelectObject(mdc, g.f_bold_sm);
                SetTextColor(mdc, RGB(124, 156, 255));
                _snwprintf(wbuf, 128, L"VERIFIED TOOL TRACES (%d)", si->trace_count);
                RECT h3 = { tx, y + S(10), tw, y + S(28) };
                DrawTextW(mdc, wbuf, -1, &h3, DT_LEFT | DT_SINGLELINE);
                SelectObject(mdc, g.f_status);
                if (si->trace_count == 0) {
                    SetTextColor(mdc, RGB(145, 158, 182));
                    RECT nt = { tx, y + S(34), tw, y + S(54) };
                    DrawTextW(mdc, L"No tool calls executed yet in this session.", -1, &nt, DT_LEFT | DT_SINGLELINE);
                } else {
                    SetTextColor(mdc, RGB(215, 224, 240));
                    for (int i = 0; i < si->trace_count; ++i) {
                        MultiByteToWideChar(CP_UTF8, 0, si->trace_lines[i], -1, wbuf, 128);
                        RECT trc = { tx, y + S(34) + i * S(22), tw, y + S(54) + i * S(22) };
                        DrawTextW(mdc, wbuf, -1, &trc, DT_LEFT | DT_SINGLELINE | DT_END_ELLIPSIS);
                    }
                }
            }

            RestoreDC(mdc, saved_dc);

            BitBlt(hdc, 0, 0, w, h, mdc, 0, 0, SRCCOPY);
            SelectObject(mdc, ob);
            DeleteObject(bmp);
            DeleteDC(mdc);
            EndPaint(hwnd, &ps);
            return 0;
        }
    }
    return DefWindowProcW(hwnd, msg, wp, lp);
}

static void toggle_work_drawer(void) {
    if (!g.hwnd_drawer) return;
    if (IsWindowVisible(g.hwnd_drawer)) {
        KillTimer(g.hwnd_drawer, TIMER_SYSINFO_POLL);
        ShowWindow(g.hwnd_drawer, SW_HIDE);
        return;
    }
    RECT anchor, wa;
    GetWindowRect(g.hwnd_main, &anchor);
    get_work_area_for_rect(&anchor, &wa);
    int w = S(480), h = S(580);
    if (w > (wa.right - wa.left) - S(24)) w = (wa.right - wa.left) - S(24);
    if (h > (wa.bottom - wa.top) - S(24)) h = (wa.bottom - wa.top) - S(24);
    int x = anchor.left - w - S(12);
    if (x < wa.left + S(12)) x = anchor.right + S(12);
    int y = anchor.top;
    RECT dr = clamp_to_work_area((RECT){ x, y, x + w, y + h }, &wa);

    HDC hdc = GetDC(g.hwnd_drawer);
    HRGN rgn = lila_make_rounded_hrgn(&g.gp, hdc, w, h, 16.0f * g.dpi_scale);
    ReleaseDC(g.hwnd_drawer, hdc);
    SetWindowRgn(g.hwnd_drawer, rgn, TRUE);
    SetWindowPos(g.hwnd_drawer, HWND_TOPMOST, dr.left, dr.top, w, h, SWP_SHOWWINDOW);
    SetForegroundWindow(g.hwnd_drawer);
    g.drawer_scroll_y = 0;
    trigger_sysinfo_refresh();
    SetTimer(g.hwnd_drawer, TIMER_SYSINFO_POLL, 4000, NULL);
    InvalidateRect(g.hwnd_drawer, NULL, FALSE);
}

/* Bottom-Center Dynamic Island Overlay — Zero Outer Rectangle (Pure Floating Pill + Optional Caption) */
static void update_dynamic_island(int show_now) {
    if (!g.hwnd_caption) return;
    int active_voice = g.voice_active ||
        g.visual_state == LILA_VIS_LISTENING || g.visual_state == LILA_VIS_THINKING ||
        g.visual_state == LILA_VIS_SPEAKING  || g.visual_state == LILA_VIS_ATTENTION ||
        g.visual_state == LILA_VIS_INTERRUPTED;
    int has_cap = (g.captions_enabled && g.caption_text[0] != '\0');
    if (!show_now && !active_voice && !has_cap) {
        ShowWindow(g.hwnd_caption, SW_HIDE);
        return;
    }

    RECT anchor, wa;
    GetWindowRect(g.hwnd_main, &anchor);
    get_work_area_for_rect(&anchor, &wa);

    int pill_w = active_voice ? S(340) : S(270);
    int pill_h = active_voice ? S(56)  : S(46);
    int cap_h  = has_cap ? S(36) : 0;
    int gap    = has_cap ? S(8)  : 0;
    int w      = has_cap ? S(500) : pill_w;
    if (w < pill_w) w = pill_w;
    if (w > (wa.right - wa.left) - S(32)) w = (wa.right - wa.left) - S(32);
    int h      = cap_h + gap + pill_h;

    int x = wa.left + ((wa.right - wa.left) - w) / 2;
    int y = wa.bottom - h - S(16);
    SetWindowPos(g.hwnd_caption, HWND_TOPMOST, x, y, w, h, SWP_NOACTIVATE);
    if (!has_cap) {
        HDC hdc = GetDC(g.hwnd_caption);
        HRGN rgn = lila_make_rounded_hrgn(&g.gp, hdc, w, h, (float)pill_h * 0.5f);
        ReleaseDC(g.hwnd_caption, hdc);
        SetWindowRgn(g.hwnd_caption, rgn, TRUE);
    } else {
        /* Chroma-key transparency makes the space outside the floating caption & pill 100% invisible */
        SetWindowRgn(g.hwnd_caption, NULL, TRUE);
    }
    ShowWindow(g.hwnd_caption, SW_SHOWNOACTIVATE);
    InvalidateRect(g.hwnd_caption, NULL, FALSE);
}

static LRESULT CALLBACK caption_proc(HWND hwnd, UINT msg, WPARAM wp, LPARAM lp) {
    switch (msg) {
        case WM_LBUTTONUP:
            set_expanded(1, 1);
            return 0;
        case WM_TIMER:
            if (wp == TIMER_CAPTION_FADE) {
                KillTimer(hwnd, TIMER_CAPTION_FADE);
                g.caption_text[0] = '\0';
                update_dynamic_island(0);
            }
            return 0;
        case WM_ERASEBKGND:
            return 1;
        case WM_PAINT: {
            PAINTSTRUCT ps;
            HDC hdc = BeginPaint(hwnd, &ps);
            RECT rc; GetClientRect(hwnd, &rc);
            int w = rc.right - rc.left, h = rc.bottom - rc.top;
            HDC mdc = CreateCompatibleDC(hdc);
            HBITMAP bmp = CreateCompatibleBitmap(hdc, w, h);
            HGDIOBJ ob = SelectObject(mdc, bmp);

            int active_voice = g.voice_active ||
                g.visual_state == LILA_VIS_LISTENING || g.visual_state == LILA_VIS_THINKING ||
                g.visual_state == LILA_VIS_SPEAKING  || g.visual_state == LILA_VIS_ATTENTION;
            int has_cap = (g.captions_enabled && g.caption_text[0] != '\0');
            int pill_w = active_voice ? S(340) : S(270);
            int pill_h = active_voice ? S(56)  : S(46);
            if (pill_w > w) pill_w = w;
            int px = (w - pill_w) / 2;
            int py = h - pill_h;

            GpGraphics *gr = NULL;
            if (g.gp.CreateFromHDC(mdc, &gr) == 0 && gr) {
                /* Clear with exact LWA_COLORKEY transparent pixel RGB(1,2,3) -> ZERO outer rectangle! */
                g.gp.GraphicsClear(gr, GP_ARGB(255, 1, 2, 3));
                if (has_cap) {
                    lila_fill_rounded_box(&g.gp, gr, 1.0f, 1.0f, (float)(w - 2), (float)(S(34)),
                                          17.0f * g.dpi_scale, GP_ARGB(255, 22, 27, 38), GP_ARGB(55, 255, 255, 255), 1.0f);
                }
                lila_draw_dynamic_island_pill(&g.gp, gr, (float)px, (float)py, (float)pill_w, (float)pill_h,
                                              g.dpi_scale, g.visual_state, !active_voice, g.orb_phase);
                g.gp.DeleteGraphics(gr);
            }

            SetBkMode(mdc, TRANSPARENT);
            if (has_cap) {
                SelectObject(mdc, g.f_bubble);
                SetTextColor(mdc, RGB(245, 247, 250));
                wchar_t cline[600];
                _snwprintf(cline, 600, L"%hs: %hs", g.caption_speaker, g.caption_text);
                RECT cr = { S(14), 1, w - S(14), S(35) };
                DrawTextW(mdc, cline, -1, &cr, DT_CENTER | DT_VCENTER | DT_SINGLELINE | DT_END_ELLIPSIS);
            }

            /* Pill title + subtitle */
            int text_l = px + S(active_voice ? 52 : 46);
            int text_r = px + pill_w - S(active_voice ? 62 : 14);
            SelectObject(mdc, g.f_bold_sm);
            SetTextColor(mdc, RGB(245, 247, 250));
            wchar_t wt[128], ws[128];
            const char *t_str = g.dyn_title[0] ? g.dyn_title : (g.voice_active ? "Listening..." : (g.chat_busy ? "Thinking..." : "Lila"));
            const char *s_str = g.dyn_sub[0]   ? g.dyn_sub   : (g.voice_active ? "Release Right Ctrl to send" : "Click to open Island");
            MultiByteToWideChar(CP_UTF8, 0, t_str, -1, wt, 128);
            MultiByteToWideChar(CP_UTF8, 0, s_str, -1, ws, 128);
            RECT tr1 = { text_l, py + S(7),  text_r, py + S(27) };
            RECT tr2 = { text_l, py + S(26), text_r, py + pill_h - S(5) };
            DrawTextW(mdc, wt, -1, &tr1, DT_LEFT | DT_VCENTER | DT_SINGLELINE | DT_END_ELLIPSIS);
            SelectObject(mdc, g.f_footer);
            SetTextColor(mdc, RGB(167, 176, 192));
            DrawTextW(mdc, ws, -1, &tr2, DT_LEFT | DT_VCENTER | DT_SINGLELINE | DT_END_ELLIPSIS);

            BitBlt(hdc, 0, 0, w, h, mdc, 0, 0, SRCCOPY);
            SelectObject(mdc, ob);
            DeleteObject(bmp);
            DeleteDC(mdc);
            EndPaint(hwnd, &ps);
            return 0;
        }
    }
    return DefWindowProcW(hwnd, msg, wp, lp);
}

static void show_caption_overlay(const char *speaker, const char *text) {
    if (!g.captions_enabled || !g.hwnd_caption || !text || !text[0]) return;
    snprintf(g.caption_speaker, sizeof(g.caption_speaker), "%s", speaker ? speaker : "Lila");
    snprintf(g.caption_text, sizeof(g.caption_text), "%s", text);
    snprintf(g.dyn_title, sizeof(g.dyn_title), "Lila");
    snprintf(g.dyn_sub, sizeof(g.dyn_sub), "Click to open Island");
    update_dynamic_island(1);
    SetTimer(g.hwnd_caption, TIMER_CAPTION_FADE, 5500, NULL);
}

static void begin_voice_capture(const char *sub_hint) {
    if (g.is_muted) {
        g.flashing_mute = 1;
        g.flash_start_ms = lila_hal_now_ms();
        show_peek_popup("Mic is off. Turn it on to talk.");
        InvalidateRect(g.hwnd_main, NULL, FALSE);
        return;
    }
    if (g.voice_active || g.voice_busy) return;
    g.voice_active = 1;
    g.voice_busy   = 1;
    g.visual_state = LILA_VIS_LISTENING;
    snprintf(g.status_text, sizeof(g.status_text), "Listening...");
    snprintf(g.dyn_title, sizeof(g.dyn_title), "Listening...");
    snprintf(g.dyn_sub, sizeof(g.dyn_sub), "%s", sub_hint ? sub_hint : "Release Right Ctrl to send");
    update_dynamic_island(1);
    InvalidateRect(g.hwnd_main, NULL, FALSE);
    CreateThread(NULL, 0, voice_start_worker, NULL, 0, NULL);
}

static void end_voice_capture(int cancel) {
    if (!g.voice_active) return;
    g.voice_active = 0;
    char *sid = _strdup(g.voice_session_id);
    if (cancel) {
        g.voice_busy = 0;
        g.visual_state = g.is_muted ? LILA_VIS_MUTED : (g.is_ready ? LILA_VIS_IDLE : LILA_VIS_DISCONNECTED);
        snprintf(g.status_text, sizeof(g.status_text), "%s", g.is_ready ? "Ready" : "Checking Lila...");
        g.dyn_title[0] = g.dyn_sub[0] = '\0';
        update_dynamic_island(0);
        InvalidateRect(g.hwnd_main, NULL, FALSE);
        CreateThread(NULL, 0, voice_cancel_worker, sid, 0, NULL);
    } else {
        g.visual_state = LILA_VIS_THINKING;
        snprintf(g.status_text, sizeof(g.status_text), "Transcribing...");
        snprintf(g.dyn_title, sizeof(g.dyn_title), "Thinking...");
        snprintf(g.dyn_sub, sizeof(g.dyn_sub), "Processing your voice");
        update_dynamic_island(1);
        InvalidateRect(g.hwnd_main, NULL, FALSE);
        CreateThread(NULL, 0, voice_stop_worker, sid, 0, NULL);
    }
}

/* Screen Highlight Overlay (full-screen dimmed drag-to-select) */
static LRESULT CALLBACK highlight_proc(HWND hwnd, UINT msg, WPARAM wp, LPARAM lp) {
    switch (msg) {
        case WM_KEYDOWN:
            if (wp == VK_ESCAPE) { g.hl_dragging = 0; ShowWindow(hwnd, SW_HIDE); return 0; }
            break;
        case WM_LBUTTONDOWN:
            g.hl_dragging = 1;
            g.hl_start.x = g.hl_curr.x = GET_X_LPARAM(lp);
            g.hl_start.y = g.hl_curr.y = GET_Y_LPARAM(lp);
            SetCapture(hwnd);
            InvalidateRect(hwnd, NULL, FALSE);
            return 0;
        case WM_MOUSEMOVE:
            if (g.hl_dragging) {
                g.hl_curr.x = GET_X_LPARAM(lp);
                g.hl_curr.y = GET_Y_LPARAM(lp);
                InvalidateRect(hwnd, NULL, FALSE);
            }
            return 0;
        case WM_LBUTTONUP:
            if (g.hl_dragging) {
                ReleaseCapture();
                g.hl_dragging = 0;
                int rw = abs(g.hl_curr.x - g.hl_start.x);
                int rh = abs(g.hl_curr.y - g.hl_start.y);
                ShowWindow(hwnd, SW_HIDE);
                if (rw > 8 && rh > 8) {
                    snprintf(g.attached_label, sizeof(g.attached_label), "Screen region (%dx%d)", rw, rh);
                    set_expanded(1, 1);
                    InvalidateRect(g.hwnd_main, NULL, FALSE);
                }
            }
            return 0;
        case WM_PAINT: {
            PAINTSTRUCT ps;
            HDC hdc = BeginPaint(hwnd, &ps);
            RECT rc; GetClientRect(hwnd, &rc);
            HBRUSH dim = CreateSolidBrush(RGB(12, 16, 24));
            FillRect(hdc, &rc, dim);
            DeleteObject(dim);
            if (g.hl_dragging) {
                int x1 = (g.hl_start.x < g.hl_curr.x) ? g.hl_start.x : g.hl_curr.x;
                int y1 = (g.hl_start.y < g.hl_curr.y) ? g.hl_start.y : g.hl_curr.y;
                int x2 = (g.hl_start.x > g.hl_curr.x) ? g.hl_start.x : g.hl_curr.x;
                int y2 = (g.hl_start.y > g.hl_curr.y) ? g.hl_start.y : g.hl_curr.y;
                HPEN pen = CreatePen(PS_SOLID, 2, RGB(124, 156, 255));
                HGDIOBJ op = SelectObject(hdc, pen);
                HGDIOBJ ob = SelectObject(hdc, GetStockObject(NULL_BRUSH));
                Rectangle(hdc, x1, y1, x2, y2);
                SelectObject(hdc, op);
                SelectObject(hdc, ob);
                DeleteObject(pen);
            }
            SetBkMode(hdc, TRANSPARENT);
            SetTextColor(hdc, RGB(245, 247, 250));
            SelectObject(hdc, g.f_title);
            RECT tr = { 0, S(24), rc.right, S(56) };
            DrawTextW(hdc, L"Drag to highlight a screen region for Lila (Esc to cancel)", -1, &tr, DT_CENTER | DT_SINGLELINE);
            EndPaint(hwnd, &ps);
            return 0;
        }
    }
    return DefWindowProcW(hwnd, msg, wp, lp);
}

static void start_screen_highlight(void) {
    if (!g.hwnd_highlight) return;
    int sw = GetSystemMetrics(SM_CXSCREEN), sh = GetSystemMetrics(SM_CYSCREEN);
    SetWindowPos(g.hwnd_highlight, HWND_TOPMOST, 0, 0, sw, sh, SWP_SHOWWINDOW);
    SetForegroundWindow(g.hwnd_highlight);
}

/* Dark-Themed Centered Ownership Enrollment Modal */
static HWND g_ep1 = NULL, g_ep2 = NULL;

static LRESULT CALLBACK enroll_proc(HWND hwnd, UINT msg, WPARAM wp, LPARAM lp) {
    switch (msg) {
        case WM_CREATE:
            CreateWindowExW(0, L"STATIC", L"Ownership Enrollment", WS_CHILD | WS_VISIBLE,
                            S(18), S(14), S(380), S(24), hwnd, NULL, g.hInst, NULL);
            CreateWindowExW(0, L"STATIC", L"Choose a private Owner Passphrase (min 8 characters):",
                            WS_CHILD | WS_VISIBLE, S(18), S(42), S(384), S(20), hwnd, NULL, g.hInst, NULL);
            g_ep1 = CreateWindowExW(WS_EX_CLIENTEDGE, L"EDIT", L"",
                                    WS_CHILD | WS_VISIBLE | ES_PASSWORD | ES_AUTOHSCROLL,
                                    S(18), S(66), S(384), S(28), hwnd, (HMENU)ID_ENROLL_P1, g.hInst, NULL);
            CreateWindowExW(0, L"STATIC", L"Confirm Passphrase:",
                            WS_CHILD | WS_VISIBLE, S(18), S(104), S(384), S(20), hwnd, NULL, g.hInst, NULL);
            g_ep2 = CreateWindowExW(WS_EX_CLIENTEDGE, L"EDIT", L"",
                                    WS_CHILD | WS_VISIBLE | ES_PASSWORD | ES_AUTOHSCROLL,
                                    S(18), S(128), S(384), S(28), hwnd, (HMENU)ID_ENROLL_P2, g.hInst, NULL);
            CreateWindowExW(0, L"BUTTON", L"Enroll Owner", WS_CHILD | WS_VISIBLE | BS_DEFPUSHBUTTON,
                            S(186), S(174), S(108), S(30), hwnd, (HMENU)ID_ENROLL_OK, g.hInst, NULL);
            CreateWindowExW(0, L"BUTTON", L"Cancel", WS_CHILD | WS_VISIBLE,
                            S(302), S(174), S(100), S(30), hwnd, (HMENU)ID_ENROLL_CANCEL, g.hInst, NULL);
            for (HWND c = GetWindow(hwnd, GW_CHILD); c; c = GetWindow(c, GW_HWNDNEXT))
                SendMessageW(c, WM_SETFONT, (WPARAM)g.f_bubble, TRUE);
            SetFocus(g_ep1);
            return 0;
        case WM_CTLCOLORSTATIC:
            SetTextColor((HDC)wp, RGB(245, 247, 250));
            SetBkColor((HDC)wp, RGB(20, 24, 32));
            return (LRESULT)g.br_dark_bg;
        case WM_CTLCOLOREDIT:
            SetTextColor((HDC)wp, RGB(245, 247, 250));
            SetBkColor((HDC)wp, RGB(20, 24, 34));
            return (LRESULT)g.br_input_bg;
        case WM_ERASEBKGND: {
            RECT rc; GetClientRect(hwnd, &rc);
            FillRect((HDC)wp, &rc, g.br_dark_bg);
            return 1;
        }
        case WM_COMMAND:
            if (LOWORD(wp) == ID_ENROLL_CANCEL) { DestroyWindow(hwnd); g.hwnd_enroll = NULL; return 0; }
            if (LOWORD(wp) == ID_ENROLL_OK) {
                EnrollArgs *ea = (EnrollArgs *)calloc(1, sizeof(EnrollArgs));
                GetWindowTextA(g_ep1, ea->p1, sizeof(ea->p1));
                GetWindowTextA(g_ep2, ea->p2, sizeof(ea->p2));
                if (strlen(ea->p1) < 8 || strcmp(ea->p1, ea->p2) != 0) {
                    lila_secure_zero(ea, sizeof(*ea)); free(ea);
                    MessageBoxW(hwnd, L"Passphrase must be at least 8 characters and match confirmation.",
                                L"Lila Ownership Enrollment", MB_ICONWARNING | MB_TOPMOST);
                    return 0;
                }
                CreateThread(NULL, 0, enroll_worker, ea, 0, NULL);
                DestroyWindow(hwnd);
                g.hwnd_enroll = NULL;
                return 0;
            }
            break;
        case WM_CLOSE:
            DestroyWindow(hwnd);
            g.hwnd_enroll = NULL;
            return 0;
    }
    return DefWindowProcW(hwnd, msg, wp, lp);
}

static void open_enroll_modal(void) {
    if (g.hwnd_enroll && IsWindow(g.hwnd_enroll)) {
        SetForegroundWindow(g.hwnd_enroll);
        return;
    }
    int sw = GetSystemMetrics(SM_CXSCREEN), sh = GetSystemMetrics(SM_CYSCREEN);
    LilaRect mr = lila_ui_enroll_modal_rect(sw, sh);
    int w = S(424), h = S(248);
    int x = (sw - w) / 2, y = (sh - h) / 2;
    (void)mr;
    g.hwnd_enroll = CreateWindowExW(
        WS_EX_TOPMOST, L"LilaEnrollModalExact", L"Lila Ownership Enrollment",
        WS_OVERLAPPED | WS_CAPTION | WS_SYSMENU | WS_VISIBLE,
        x, y, w, h, g.hwnd_main, NULL, g.hInst, NULL
    );
    if (g.hwnd_enroll) {
        lila_win_apply_glass_backdrop(g.hwnd_enroll);
        SetForegroundWindow(g.hwnd_enroll);
        BringWindowToTop(g.hwnd_enroll);
    }
}

/* ------------------------------------------------------------------------- */
/* 5. Conversation Management & Exact Layout Geometry                        */
/* ------------------------------------------------------------------------- */

static void append_chat_msg(int kind, const char *text) {
    if (!text) return;
    if (g.msg_count >= MAX_CHAT_ITEMS) {
        memmove(&g.msgs[0], &g.msgs[1], sizeof(ChatItem) * (MAX_CHAT_ITEMS - 1));
        g.msg_count = MAX_CHAT_ITEMS - 1;
    }
    g.msgs[g.msg_count].kind = kind;
    snprintf(g.msgs[g.msg_count].text, CHAT_TEXT_CAP, "%s", text);
    g.msg_count++;
    g.scroll_y = 999999; /* snap to bottom on next layout */
}

static void update_main_region_and_controls(void) {
    RECT rc;
    GetClientRect(g.hwnd_main, &rc);
    int w = rc.right - rc.left, h = rc.bottom - rc.top;
    if (w <= 0 || h <= 0) return;

    HDC hdc = GetDC(g.hwnd_main);
    float rad = (float)S(g.tucked ? 14 : (g.expanded ? 16 : 18));
    HRGN rgn = lila_make_rounded_hrgn(&g.gp, hdc, w, h, rad);
    ReleaseDC(g.hwnd_main, hdc);
    SetWindowRgn(g.hwnd_main, rgn, TRUE);

    /* Compute exact hit rectangles matching MainForm.cs */
    int hdr_h = S(64);
    if (!g.expanded || g.tucked) {
        int asz = S(36);
        int ax = (w - asz) / 2;
        int ay = (h - asz) / 2 - S(2);
        if (ay < S(6)) ay = S(6);
        g.rc_avatar = (RECT){ ax, ay, ax + asz, ay + asz };
        ShowWindow(g.hwnd_edit, SW_HIDE);
        return;
    }

    int asz = S(40);
    g.rc_avatar = (RECT){ S(12), (hdr_h - asz) / 2, S(12) + asz, (hdr_h - asz) / 2 + asz };

    int bsz = S(32), bgap = S(6), right = w - S(12), by = (hdr_h - bsz) / 2;
    g.rc_tuck = (RECT){ right - bsz, by, right, by + bsz }; right = g.rc_tuck.left - bgap;
    g.rc_more = (RECT){ right - bsz, by, right, by + bsz }; right = g.rc_more.left - bgap;
    g.rc_mute = (RECT){ right - bsz, by, right, by + bsz };
    g.rc_status_info = (RECT){ S(60), S(32), g.rc_mute.left - S(32), S(56) };

    int padX = S(12), footer_h = S(36), comp_h = S(42);
    int comp_top = h - S(8) - footer_h - comp_h;
    int cbtn = S(34), cgap = S(6), ctop = comp_top + (comp_h - cbtn) / 2;
    int cr = w - padX;
    g.rc_send      = (RECT){ cr - cbtn, ctop, cr, ctop + cbtn }; cr = g.rc_send.left - cgap;
    g.rc_mic       = (RECT){ cr - cbtn, ctop, cr, ctop + cbtn }; cr = g.rc_mic.left - cgap;
    g.rc_highlight = (RECT){ cr - cbtn, ctop, cr, ctop + cbtn }; cr = g.rc_highlight.left - cgap;
    g.rc_attach    = (RECT){ cr - cbtn, ctop, cr, ctop + cbtn }; cr = g.rc_attach.left - cgap;
    g.rc_pill      = (RECT){ padX, ctop, cr, ctop + cbtn };

    g.rc_conv = (RECT){ padX, hdr_h, w - padX, comp_top - S(4) };

    /* Place borderless input EDIT inside exact #141822 input pill */
    int edit_h = S(18);
    int epad = S(13);
    int ey = g.rc_pill.top + ((g.rc_pill.bottom - g.rc_pill.top) - edit_h) / 2;
    int ew = (g.rc_pill.right - g.rc_pill.left) - epad * 2;
    if (ew < S(40)) ew = S(40);
    MoveWindow(g.hwnd_edit, g.rc_pill.left + epad, ey, ew, edit_h, TRUE);
    ShowWindow(g.hwnd_edit, SW_SHOW);
}

static void start_bounds_animation(RECT target, int animate) {
    RECT cur;
    GetWindowRect(g.hwnd_main, &cur);
    if (!animate || (cur.left == target.left && cur.top == target.top &&
                     cur.right == target.right && cur.bottom == target.bottom)) {
        g.animating_bounds = 0;
        KillTimer(g.hwnd_main, TIMER_TRANSITION);
        SetWindowPos(g.hwnd_main, HWND_TOPMOST, target.left, target.top,
                     target.right - target.left, target.bottom - target.top, SWP_NOACTIVATE);
        update_main_region_and_controls();
        sync_backdrop(1);
        InvalidateRect(g.hwnd_main, NULL, FALSE);
        return;
    }
    sync_backdrop(0);
    g.anim_start = cur;
    g.anim_target = target;
    g.anim_start_ms = lila_hal_now_ms();
    g.animating_bounds = 1;
    SetTimer(g.hwnd_main, TIMER_TRANSITION, 15, NULL);
}

static void set_expanded(int expanded, int animate) {
    if (g.tucked) {
        g.tucked = 0;
        SetWindowPos(g.hwnd_main, HWND_TOPMOST, g.restore_bounds.left, g.restore_bounds.top,
                     g.restore_bounds.right - g.restore_bounds.left,
                     g.restore_bounds.bottom - g.restore_bounds.top, SWP_NOACTIVATE);
    }
    g.expanded = expanded ? 1 : 0;
    if (g.expanded && g.hwnd_peek) ShowWindow(g.hwnd_peek, SW_HIDE);

    RECT cur, wa;
    GetWindowRect(g.hwnd_main, &cur);
    get_work_area_for_rect(&cur, &wa);

    int tw = g.expanded ? S(380) : S(64);
    int th = g.expanded ? S(560) : S(64);
    if (tw > wa.right - wa.left) tw = wa.right - wa.left;
    if (th > wa.bottom - wa.top) th = wa.bottom - wa.top;

    int snap = S(28);
    int near_left  = abs(cur.left - wa.left) <= snap;
    int near_right = abs(wa.right - cur.right) <= snap;
    int left = near_left ? wa.left : (near_right ? (wa.right - tw) : cur.left);
    if (!near_left && !near_right && g.docked_right && g.expanded && left + tw > wa.right)
        left = wa.right - tw - S(16);

    RECT target = clamp_to_work_area((RECT){ left, cur.top, left + tw, cur.top + th }, &wa);
    g.docked_right = ((target.left + tw / 2) >= (wa.left + (wa.right - wa.left) / 2)) ? 1 : 0;
    g.restore_bounds = target;
    start_bounds_animation(target, animate);
    if (g.expanded) SetFocus(g.hwnd_edit);
}

static void set_tucked(int tucked) {
    if (tucked == g.tucked) return;
    RECT cur, wa;
    GetWindowRect(g.hwnd_main, &cur);
    get_work_area_for_rect(&cur, &wa);

    if (tucked) {
        g.restore_bounds = cur;
        int d_left  = abs(cur.left - wa.left);
        int d_right = abs(wa.right - cur.right);
        g.docked_right = (d_right <= d_left) ? 1 : 0;
        int tw = S(22), th = S(56);
        int tx = g.docked_right ? (wa.right - tw) : wa.left;
        int ty = cur.top + ((cur.bottom - cur.top) - th) / 2;
        g.tucked = 1;
        g.expanded = 0;
        ShowWindow(g.hwnd_edit, SW_HIDE);
        RECT tab = clamp_to_work_area((RECT){ tx, ty, tx + tw, ty + th }, &wa);
        start_bounds_animation(tab, 1);
    } else {
        g.tucked = 0;
        start_bounds_animation(g.restore_bounds, 1);
    }
}

/* ------------------------------------------------------------------------- */
/* 6. Exact Double-Buffered Paint (Zero Flicker, 1:1 Lila.Desktop Look)      */
/* ------------------------------------------------------------------------- */

static void paint_conversation_bubbles(HDC hdc, GpGraphics *gr) {
    RECT rc = g.rc_conv;
    int cw = rc.right - rc.left, ch = rc.bottom - rc.top;
    if (cw < 20 || ch < 20) return;

    /* #0E1117 rounded 12px conversation well */
    lila_fill_rounded_box(&g.gp, gr, (float)rc.left, (float)rc.top, (float)cw, (float)ch,
                          12.0f * g.dpi_scale, GP_ARGB(255, 14, 17, 23), 0, 0.0f);

    int padOuter = S(10), padX = S(11), padY = S(8), maxBubbleW = S(260);
    if (maxBubbleW > cw - padOuter * 2) maxBubbleW = cw - padOuter * 2;
    int maxTextW = maxBubbleW - padX * 2;
    if (maxTextW < S(60)) maxTextW = S(60);

    SelectObject(hdc, g.f_bubble);
    int b_heights[MAX_CHAT_ITEMS];
    int b_widths[MAX_CHAT_ITEMS];
    int total_h = padOuter;

    for (int i = 0; i < g.msg_count; ++i) {
        wchar_t wbuf[CHAT_TEXT_CAP];
        MultiByteToWideChar(CP_UTF8, 0, g.msgs[i].text, -1, wbuf, CHAT_TEXT_CAP);
        RECT mr = { 0, 0, maxTextW, 0 };
        DrawTextW(hdc, wbuf, -1, &mr, DT_CALCRECT | DT_WORDBREAK | DT_NOPREFIX);
        int tw = mr.right;
        int th = mr.bottom;
        if (tw < S(24)) tw = S(24);
        if (th < S(16)) th = S(16);
        b_widths[i]  = tw + padX * 2;
        b_heights[i] = th + padY * 2;
        total_h += b_heights[i] + S(10);
    }
    total_h += padOuter;

    g.max_scroll_y = (total_h > ch) ? (total_h - ch) : 0;
    if (g.scroll_y > g.max_scroll_y) g.scroll_y = g.max_scroll_y;
    if (g.scroll_y < 0) g.scroll_y = 0;

    /* Clip both GDI+ and GDI text cleanly to rounded conversation box */
    GpPath *clip_p = lila_make_rounded_rect(&g.gp, (float)rc.left, (float)rc.top, (float)cw, (float)ch, 12.0f * g.dpi_scale);
    if (clip_p) { g.gp.SetClipPath(gr, clip_p, GP_COMBINE_REPLACE); g.gp.DeletePath(clip_p); }
    int saved_dc = SaveDC(hdc);
    IntersectClipRect(hdc, rc.left + 2, rc.top + 2, rc.right - 2, rc.bottom - 2);

    int y = rc.top + padOuter - g.scroll_y;
    SetBkMode(hdc, TRANSPARENT);
    SetTextColor(hdc, RGB(245, 247, 250));

    for (int i = 0; i < g.msg_count; ++i) {
        int bw = b_widths[i], bh = b_heights[i];
        if (y + bh >= rc.top && y <= rc.bottom) {
            int is_user = (g.msgs[i].kind == 1);
            int is_warn = (g.msgs[i].kind == 2);
            GpARGB col = is_warn ? GP_ARGB(255, 97, 49, 53)
                       : is_user ? GP_ARGB(255, 132, 126, 245)
                                 : GP_ARGB(255, 30, 35, 46);
            int bx = is_user ? (rc.right - padOuter - bw) : (rc.left + padOuter);
            lila_fill_rounded_box(&g.gp, gr, (float)bx, (float)y, (float)bw, (float)bh,
                                  14.0f * g.dpi_scale, col, 0, 0.0f);
            wchar_t wbuf[CHAT_TEXT_CAP];
            MultiByteToWideChar(CP_UTF8, 0, g.msgs[i].text, -1, wbuf, CHAT_TEXT_CAP);
            RECT tr = { bx + padX, y + padY, bx + bw - padX, y + bh - padY };
            DrawTextW(hdc, wbuf, -1, &tr, DT_LEFT | DT_WORDBREAK | DT_NOPREFIX);
        }
        y += bh + S(10);
    }

    RestoreDC(hdc, saved_dc);
    g.gp.ResetClip(gr);
}

static void paint_main_window(HWND hwnd, HDC target_dc) {
    RECT rc; GetClientRect(hwnd, &rc);
    int w = rc.right - rc.left, h = rc.bottom - rc.top;
    if (w < 4 || h < 4) return;

    HDC mem_dc = CreateCompatibleDC(target_dc);
    HBITMAP bmp = CreateCompatibleBitmap(target_dc, w, h);
    HGDIOBJ old_bmp = SelectObject(mem_dc, bmp);

    GpGraphics *gr = NULL;
    if (g.gp.CreateFromHDC(mem_dc, &gr) == 0 && gr) {
        g.gp.GraphicsClear(gr, GP_ARGB(255, 20, 24, 32));

        if (g.tucked) {
            LilaIconBtnStyle tab = {
                g.docked_right ? LILA_ICON_CHEVRON_LEFT : LILA_ICON_CHEVRON_RIGHT,
                g.is_muted, 0, 1, g.docked_right, 0, 1,
                (g.hover_hit == HIT_EDGE_TAB), (g.press_hit == HIT_EDGE_TAB),
                g.eq_phase, g.visual_state
            };
            lila_draw_icon_button(&g.gp, gr, 0.0f, 0.0f, (float)w, (float)h, &tab);
        } else {
            lila_draw_island_surface(&g.gp, gr, w, h, g.dpi_scale, g.expanded, 0, g.visual_state, g.wash_phase);

            float flash_t = 0.0f;
            if (g.flashing_mute) {
                float el = (float)(lila_hal_now_ms() - g.flash_start_ms);
                flash_t = el / 360.0f;
                if (flash_t >= 1.0f) { g.flashing_mute = 0; flash_t = 0.0f; }
            }

            /* Plasma Orb Avatar */
            lila_draw_avatar(&g.gp, gr,
                             (float)g.rc_avatar.left, (float)g.rc_avatar.top,
                             (float)(g.rc_avatar.right - g.rc_avatar.left),
                             (float)(g.rc_avatar.bottom - g.rc_avatar.top),
                             g.visual_state, g.is_muted, g.orb_phase, g.flashing_mute, flash_t);

            if (!g.expanded) {
                /* Collapsed equalizer below avatar when Listening/Speaking */
                int eqW = S(22), eqH = S(14);
                lila_draw_equalizer(&g.gp, gr, (float)((w - eqW) / 2), (float)(h - eqH - S(4)),
                                    (float)eqW, (float)eqH, g.visual_state, g.eq_phase);
            } else {
                /* Expanded Header: "Lila", 7x7 dot, status text, EQ, Mute / More / Tuck */
                SetBkMode(mem_dc, TRANSPARENT);
                int left = S(62);
                SelectObject(mem_dc, g.f_title);
                SetTextColor(mem_dc, RGB(245, 247, 250));
                RECT tr_title = { left, S(12), g.rc_mute.left - S(10), S(34) };
                DrawTextW(mem_dc, L"Lila", -1, &tr_title, DT_LEFT | DT_SINGLELINE);

                /* 7x7 status dot */
                int dsz = S(7); if (dsz < 6) dsz = 6;
                GpARGB dot_col = g.is_muted         ? GP_ARGB(255, 255, 100, 100)
                               : g.chat_busy        ? GP_ARGB(255, 176, 108, 255)
                               : g.is_ready         ? GP_ARGB(255,  94, 224, 160)
                                                    : GP_ARGB(255, 125, 132, 145);
                GpSolidFill *db = NULL;
                if (g.gp.CreateSolidFill(dot_col, &db) == 0 && db) {
                    g.gp.FillEllipse(gr, db, (float)(left + S(1)), (float)S(38), (float)(dsz - 1), (float)(dsz - 1));
                    g.gp.DeleteBrush(db);
                }
                SelectObject(mem_dc, g.f_status);
                SetTextColor(mem_dc, RGB(167, 176, 192));
                wchar_t wstat[128];
                MultiByteToWideChar(CP_UTF8, 0, g.status_text, -1, wstat, 128);
                RECT tr_st = { left + dsz + S(6), S(34), g.rc_mute.left - S(10), S(54) };
                DrawTextW(mem_dc, wstat, -1, &tr_st, DT_LEFT | DT_SINGLELINE | DT_END_ELLIPSIS);

                /* Header 5-bar equalizer */
                int eqW = S(22), eqH = S(14);
                lila_draw_equalizer(&g.gp, gr, (float)(g.rc_mute.left - S(8) - eqW), (float)((S(64) - eqH) / 2),
                                    (float)eqW, (float)eqH, g.visual_state, g.eq_phase);

                /* Header circular icon buttons */
                LilaIconBtnStyle sm = { LILA_ICON_MICROPHONE, g.is_muted, 0, 0, 0, 0, 1,
                                        g.hover_hit == HIT_MUTE, g.press_hit == HIT_MUTE, 0,
                                        g.is_muted ? LILA_VIS_MUTED : LILA_VIS_IDLE };
                LilaIconBtnStyle so = { LILA_ICON_MORE_HORIZONTAL, 0, 0, 0, 0, 0, 1,
                                        g.hover_hit == HIT_MORE, g.press_hit == HIT_MORE, 0, LILA_VIS_IDLE };
                LilaIconBtnStyle st = { g.docked_right ? LILA_ICON_CHEVRON_RIGHT : LILA_ICON_CHEVRON_LEFT,
                                        0, 0, 0, 0, 0, 1,
                                        g.hover_hit == HIT_TUCK, g.press_hit == HIT_TUCK, 0, LILA_VIS_IDLE };
                lila_draw_icon_button(&g.gp, gr, (float)g.rc_mute.left, (float)g.rc_mute.top,
                                      (float)(g.rc_mute.right - g.rc_mute.left), (float)(g.rc_mute.bottom - g.rc_mute.top), &sm);
                lila_draw_icon_button(&g.gp, gr, (float)g.rc_more.left, (float)g.rc_more.top,
                                      (float)(g.rc_more.right - g.rc_more.left), (float)(g.rc_more.bottom - g.rc_more.top), &so);
                lila_draw_icon_button(&g.gp, gr, (float)g.rc_tuck.left, (float)g.rc_tuck.top,
                                      (float)(g.rc_tuck.right - g.rc_tuck.left), (float)(g.rc_tuck.bottom - g.rc_tuck.top), &st);

                /* Conversation Panel + Bubbles */
                paint_conversation_bubbles(mem_dc, gr);

                /* Composer Input Pill + 4 Circular Icon Buttons */
                lila_draw_input_pill(&g.gp, gr, (float)g.rc_pill.left, (float)g.rc_pill.top,
                                     (float)(g.rc_pill.right - g.rc_pill.left), (float)(g.rc_pill.bottom - g.rc_pill.top),
                                     g.dpi_scale, g.input_focused);

                LilaIconBtnStyle sa = { LILA_ICON_ATTACH, 0, 0, 0, 0, 0, 1,
                                        g.hover_hit == HIT_ATTACH, g.press_hit == HIT_ATTACH, 0, LILA_VIS_IDLE };
                LilaIconBtnStyle sh = { LILA_ICON_SCREEN_HIGHLIGHT, 0, 0, 0, 0, 0, 1,
                                        g.hover_hit == HIT_HIGHLIGHT, g.press_hit == HIT_HIGHLIGHT, 0, LILA_VIS_IDLE };
                LilaIconBtnStyle sv = { LILA_ICON_MICROPHONE, g.is_muted, 0, 0, 0, 0, g.is_ready,
                                        g.hover_hit == HIT_MIC, g.press_hit == HIT_MIC, 0,
                                        g.is_muted ? LILA_VIS_MUTED : LILA_VIS_IDLE };
                LilaIconBtnStyle ss = { g.chat_busy ? LILA_ICON_STOP : LILA_ICON_SEND, 0, 1, 0, 0, 0, 1,
                                        g.hover_hit == HIT_SEND, g.press_hit == HIT_SEND, 0, LILA_VIS_IDLE };
                lila_draw_icon_button(&g.gp, gr, (float)g.rc_attach.left, (float)g.rc_attach.top,
                                      (float)(g.rc_attach.right - g.rc_attach.left), (float)(g.rc_attach.bottom - g.rc_attach.top), &sa);
                lila_draw_icon_button(&g.gp, gr, (float)g.rc_highlight.left, (float)g.rc_highlight.top,
                                      (float)(g.rc_highlight.right - g.rc_highlight.left), (float)(g.rc_highlight.bottom - g.rc_highlight.top), &sh);
                lila_draw_icon_button(&g.gp, gr, (float)g.rc_mic.left, (float)g.rc_mic.top,
                                      (float)(g.rc_mic.right - g.rc_mic.left), (float)(g.rc_mic.bottom - g.rc_mic.top), &sv);
                lila_draw_icon_button(&g.gp, gr, (float)g.rc_send.left, (float)g.rc_send.top,
                                      (float)(g.rc_send.right - g.rc_send.left), (float)(g.rc_send.bottom - g.rc_send.top), &ss);

                /* Footer hint (.keys) */
                SelectObject(mem_dc, g.f_footer);
                SetTextColor(mem_dc, RGB(138, 147, 162));
                RECT fr = { S(12), h - S(42), w - S(12), h - S(8) };
                if (g.attached_label[0]) {
                    wchar_t al[160];
                    _snwprintf(al, 160, L"Attached: %hs   |   Press Enter to send", g.attached_label);
                    DrawTextW(mem_dc, al, -1, &fr, DT_LEFT | DT_WORDBREAK);
                } else {
                    DrawTextW(mem_dc, L"Hold Right Ctrl to talk, release to send. Pause keeps voice on. Voice and text may be retained.",
                              -1, &fr, DT_LEFT | DT_WORDBREAK);
                }
            }
        }
        g.gp.DeleteGraphics(gr);
    }

    BitBlt(target_dc, 0, 0, w, h, mem_dc, 0, 0, SRCCOPY);
    SelectObject(mem_dc, old_bmp);
    DeleteObject(bmp);
    DeleteDC(mem_dc);
}

/* ------------------------------------------------------------------------- */
/* 7. Interactions: Send/Stop, Hit-Testing, Overflow Menu, Drag/Snap, Tray   */
/* ------------------------------------------------------------------------- */

static void submit_chat_text(const char *s) {
    if (!s || !s[0]) return;
    if (InterlockedCompareExchange(&g.chat_busy, 1, 0) != 0) return;
    stop_lila_speaking();
    g.attached_label[0] = '\0';

    append_chat_msg(1, s);
    append_chat_msg(0, "");
    g.streaming_idx = g.msg_count - 1;
    g.visual_state = LILA_VIS_THINKING;
    snprintf(g.status_text, sizeof(g.status_text), "Thinking...");
    snprintf(g.dyn_title, sizeof(g.dyn_title), "Thinking...");
    snprintf(g.dyn_sub, sizeof(g.dyn_sub), "Lila is replying");
    update_dynamic_island(1);
    InvalidateRect(g.hwnd_main, NULL, FALSE);

    CreateThread(NULL, 0, chat_stream_worker, _strdup(s), 0, NULL);
}

static void trigger_send_or_stop(void) {
    if (g.chat_busy) {
        stop_lila_speaking();
        CreateThread(NULL, 0, cancel_worker, NULL, 0, NULL);
        return;
    }
    wchar_t wtext[1024] = {0};
    GetWindowTextW(g.hwnd_edit, wtext, 1024);
    char utf8[2048] = {0};
    WideCharToMultiByte(CP_UTF8, 0, wtext, -1, utf8, sizeof(utf8), NULL, NULL);
    char *s = utf8;
    while (*s == ' ' || *s == '\t' || *s == '\r' || *s == '\n') s++;
    if (!*s) return;
    SetWindowTextW(g.hwnd_edit, L"");
    submit_chat_text(s);
}

static LRESULT CALLBACK edit_subclass_proc(HWND hwnd, UINT msg, WPARAM wp, LPARAM lp) {
    if (msg == WM_KEYDOWN && wp == VK_RETURN) {
        trigger_send_or_stop();
        return 0;
    }
    /* Swallow WM_CHAR for Enter/Newline so Windows single-line EDIT NEVER plays the annoying ding/beep sound! */
    if (msg == WM_CHAR && (wp == '\r' || wp == '\n')) {
        return 0;
    }
    if (msg == WM_ERASEBKGND) {
        RECT rc; GetClientRect(hwnd, &rc);
        FillRect((HDC)wp, &rc, g.br_input_bg);
        return 1;
    }
    if (msg == WM_SETFOCUS)  { g.input_focused = 1; InvalidateRect(g.hwnd_main, NULL, FALSE); }
    if (msg == WM_KILLFOCUS) { g.input_focused = 0; InvalidateRect(g.hwnd_main, NULL, FALSE); }
    LRESULT r = CallWindowProcW(g.orig_edit_proc, hwnd, msg, wp, lp);
    if (msg == WM_PAINT && GetWindowTextLengthW(hwnd) == 0) {
        HDC hdc = GetDC(hwnd);
        if (hdc) {
            RECT rc; GetClientRect(hwnd, &rc);
            SetBkMode(hdc, TRANSPARENT);
            SetTextColor(hdc, RGB(126, 136, 156));
            SelectObject(hdc, g.f_bubble);
            DrawTextW(hdc, L"Message Lila", -1, &rc, DT_LEFT | DT_VCENTER | DT_SINGLELINE);
            ReleaseDC(hwnd, hdc);
        }
    }
    return r;
}

static IslandHitId hit_test_point(int x, int y) {
    POINT pt = { x, y };
    if (g.tucked) return HIT_EDGE_TAB;
    if (!g.expanded) return HIT_HEADER_DRAG;
    if (PtInRect(&g.rc_mute, pt))      return HIT_MUTE;
    if (PtInRect(&g.rc_more, pt))      return HIT_MORE;
    if (PtInRect(&g.rc_tuck, pt))      return HIT_TUCK;
    if (PtInRect(&g.rc_status_info, pt)) return HIT_STATUS_INFO;
    if (PtInRect(&g.rc_attach, pt))    return HIT_ATTACH;
    if (PtInRect(&g.rc_highlight, pt)) return HIT_HIGHLIGHT;
    if (PtInRect(&g.rc_mic, pt))       return HIT_MIC;
    if (PtInRect(&g.rc_send, pt))      return HIT_SEND;
    if (PtInRect(&g.rc_conv, pt))      return HIT_CONVERSATION;
    if (y < S(64))                     return HIT_HEADER_DRAG;
    return HIT_NONE;
}

static void show_overflow_menu(HWND hwnd, int screen_x, int screen_y) {
    HMENU m = CreatePopupMenu();
    AppendMenuW(m, MF_STRING, IDM_WORK_DRAWER, L"System Info & Harness Hub");
    AppendMenuW(m, MF_STRING | (g.always_active_voice ? MF_CHECKED : 0), IDM_ALWAYS_VOICE, L"Always-active voice (Fn+P / Pause)");
    AppendMenuW(m, MF_STRING | (g.tts_replies_enabled ? MF_CHECKED : 0), IDM_VOICE_REPLIES, L"Speak replies (Lila Voice)");
    AppendMenuW(m, MF_STRING | (g.captions_enabled ? MF_CHECKED : 0), IDM_CAPTIONS, L"Live captions");
    AppendMenuW(m, MF_STRING, IDM_HIGHLIGHT, L"Highlight screen");
    AppendMenuW(m, MF_SEPARATOR, 0, NULL);
    AppendMenuW(m, MF_STRING, IDM_ENROLL, L"Ownership enrollment");
    AppendMenuW(m, MF_STRING, IDM_RETRY, L"Reconnect daemon (mTLS)");
    AppendMenuW(m, MF_STRING, IDM_TUCK, L"Tuck Island");
    AppendMenuW(m, MF_STRING, IDM_MUTE, g.is_muted ? L"Unmute microphone" : L"Mute microphone");
    AppendMenuW(m, MF_SEPARATOR, 0, NULL);
    AppendMenuW(m, MF_STRING, IDM_EXIT, L"Exit Lila");
    SetForegroundWindow(hwnd);
    TrackPopupMenu(m, TPM_RIGHTBUTTON | TPM_LEFTALIGN, screen_x, screen_y, 0, hwnd, NULL);
    DestroyMenu(m);
}

static void handle_menu_cmd(int id) {
    switch (id) {
        case IDM_HIGHLIGHT:    start_screen_highlight(); break;
        case IDM_WORK_DRAWER:  toggle_work_drawer(); break;
        case IDM_ALWAYS_VOICE: set_always_active_voice(!g.always_active_voice); break;
        case IDM_VOICE_REPLIES:
            g.tts_replies_enabled = !g.tts_replies_enabled;
            if (!g.tts_replies_enabled) stop_lila_speaking();
            break;
        case IDM_CAPTIONS:
            g.captions_enabled = !g.captions_enabled;
            if (!g.captions_enabled && g.hwnd_caption) ShowWindow(g.hwnd_caption, SW_HIDE);
            break;
        case IDM_ENROLL:       open_enroll_modal(); break;
        case IDM_RETRY:        lila_schannel_reset_pool(); ensure_wsl_daemon_alive(); CreateThread(NULL, 0, health_worker, NULL, 0, NULL); break;
        case IDM_TUCK:         set_tucked(1); break;
        case IDM_SHOW:         set_expanded(1, 1); break;
        case IDM_MUTE:
            g.is_muted = !g.is_muted;
            if (g.is_muted) { set_always_active_voice(0); stop_lila_speaking(); }
            g.visual_state = g.is_muted ? LILA_VIS_MUTED : (g.is_ready ? LILA_VIS_IDLE : LILA_VIS_DISCONNECTED);
            InvalidateRect(g.hwnd_main, NULL, FALSE);
            break;
        case IDM_EXIT:        PostQuitMessage(0); break;
    }
}

static void pick_attachment_file(HWND hwnd) {
    wchar_t file[MAX_PATH] = {0};
    OPENFILENAMEW ofn;
    memset(&ofn, 0, sizeof(ofn));
    ofn.lStructSize = sizeof(ofn);
    ofn.hwndOwner = hwnd;
    ofn.lpstrFilter = L"Images & Video\0*.png;*.jpg;*.jpeg;*.webp;*.mp4\0All Files\0*.*\0";
    ofn.lpstrFile = file;
    ofn.nMaxFile = MAX_PATH;
    ofn.Flags = OFN_FILEMUSTEXIST | OFN_PATHMUSTEXIST;
    if (GetOpenFileNameW(&ofn)) {
        const wchar_t *base = wcsrchr(file, L'\\');
        base = base ? (base + 1) : file;
        WideCharToMultiByte(CP_UTF8, 0, base, -1, g.attached_label, sizeof(g.attached_label), NULL, NULL);
        InvalidateRect(g.hwnd_main, NULL, FALSE);
    }
}

static LRESULT CALLBACK main_wnd_proc(HWND hwnd, UINT msg, WPARAM wp, LPARAM lp) {
    switch (msg) {
        case WM_CREATE: {
            g.hwnd_main = hwnd;
            HDC hdc = GetDC(hwnd);
            int dpi = GetDeviceCaps(hdc, LOGPIXELSY);
            ReleaseDC(hwnd, hdc);
            g.dpi_scale = (dpi > 0) ? ((float)dpi / 96.0f) : 1.0f;

            g.f_title   = CreateFontW(-MulDiv(1125, dpi, 7200), 0, 0, 0, FW_SEMIBOLD, 0, 0, 0, DEFAULT_CHARSET, 0, 0, CLEARTYPE_QUALITY, 0, L"Segoe UI Semibold");
            g.f_status  = CreateFontW(-MulDiv(825,  dpi, 7200), 0, 0, 0, FW_NORMAL,   0, 0, 0, DEFAULT_CHARSET, 0, 0, CLEARTYPE_QUALITY, 0, L"Segoe UI");
            g.f_bubble  = CreateFontW(-MulDiv(950,  dpi, 7200), 0, 0, 0, FW_NORMAL,   0, 0, 0, DEFAULT_CHARSET, 0, 0, CLEARTYPE_QUALITY, 0, L"Segoe UI");
            g.f_footer  = CreateFontW(-MulDiv(775,  dpi, 7200), 0, 0, 0, FW_NORMAL,   0, 0, 0, DEFAULT_CHARSET, 0, 0, CLEARTYPE_QUALITY, 0, L"Segoe UI");
            g.f_bold_sm = CreateFontW(-MulDiv(900,  dpi, 7200), 0, 0, 0, FW_BOLD,     0, 0, 0, DEFAULT_CHARSET, 0, 0, CLEARTYPE_QUALITY, 0, L"Segoe UI");
            g.br_input_bg = CreateSolidBrush(RGB(20, 24, 34));
            g.br_dark_bg  = CreateSolidBrush(RGB(20, 24, 32));

            g.hwnd_edit = CreateWindowExW(0, L"EDIT", L"",
                                          WS_CHILD | ES_AUTOHSCROLL,
                                          0, 0, 100, 20, hwnd, (HMENU)ID_INPUT_EDIT, g.hInst, NULL);
            SendMessageW(g.hwnd_edit, WM_SETFONT, (WPARAM)g.f_bubble, TRUE);
            SendMessageW(g.hwnd_edit, EM_SETCUEBANNER, TRUE, (LPARAM)L"Message Lila");
            g.orig_edit_proc = (WNDPROC)SetWindowLongPtrW(g.hwnd_edit, GWLP_WNDPROC, (LONG_PTR)edit_subclass_proc);

            /* Glass blur lives on g.hwnd_backdrop (just like IslandBackdropForm in Lila.Desktop)
             * so Win10 DWM blur shines cleanly behind without bleeding through child EDIT controls. */
            g.glass_active = (g.hwnd_backdrop != NULL) ? 1 : 0;
            SetLayeredWindowAttributes(hwnd, 0, (BYTE)(g.glass_active ? 222 : 240), LWA_ALPHA);

            /* Seed initial Lila greeting matching MainForm.cs line 506 */
            append_chat_msg(0, "Hi, I\xE2\x80\x99m here when you need me.");

            /* Default collapsed 64x64 placement on right edge (matching RestoreSavedPlacement) */
            RECT wa;
            SystemParametersInfoW(SPI_GETWORKAREA, 0, &wa, 0);
            int sz = S(64);
            int top = wa.top + ((wa.bottom - wa.top) / 3);
            if (top < wa.top + S(48)) top = wa.top + S(48);
            int left = wa.right - sz - S(24);
            g.docked_right = 1;
            g.restore_bounds = (RECT){ left, top, left + sz, top + sz };
            SetWindowPos(hwnd, HWND_TOPMOST, left, top, sz, sz, SWP_SHOWWINDOW);
            update_main_region_and_controls();
            sync_backdrop(1);

            /* System Tray Icon */
            memset(&g.tray, 0, sizeof(g.tray));
            g.tray.cbSize = sizeof(g.tray);
            g.tray.hWnd = hwnd;
            g.tray.uID = 1;
            g.tray.uFlags = NIF_ICON | NIF_MESSAGE | NIF_TIP;
            g.tray.uCallbackMessage = WM_LILA_TRAY;
            g.tray.hIcon = LoadIconA(NULL, IDI_APPLICATION);
            wcscpy(g.tray.szTip, L"Lila \u2014 Pure C11 Island");
            Shell_NotifyIconW(NIM_ADD, &g.tray);

            SetTimer(hwnd, TIMER_ANIM_PULSE,  32,   NULL);
            SetTimer(hwnd, TIMER_WASH_BREATH, 350,  NULL);
            SetTimer(hwnd, TIMER_HEALTH_POLL, 8000, NULL);
            SetTimer(hwnd, TIMER_BOOT_RETRY,  1500, NULL);
            CreateThread(NULL, 0, health_worker, NULL, 0, NULL);
            return 0;
        }

        case WM_TIMER:
            if (wp == TIMER_ANIM_PULSE) {
                g.orb_phase = fmodf(g.orb_phase + 0.028f, 1.0f);
                g.eq_phase  = fmodf(g.eq_phase  + 0.085f, 1.0f);
                if (g.flashing_mute || !g.expanded || g.tucked ||
                    g.visual_state == LILA_VIS_THINKING || g.visual_state == LILA_VIS_LISTENING ||
                    g.visual_state == LILA_VIS_SPEAKING || g.visual_state == LILA_VIS_ATTENTION) {
                    InvalidateRect(hwnd, NULL, FALSE);
                }
                if (g.hwnd_caption && IsWindowVisible(g.hwnd_caption)) {
                    InvalidateRect(g.hwnd_caption, NULL, FALSE);
                }
            } else if (wp == TIMER_PTT_ARM) {
                KillTimer(hwnd, TIMER_PTT_ARM);
                if (g.ptt_key_down && !g.ptt_armed) {
                    g.ptt_armed = 1;
                    begin_voice_capture("Release Right Ctrl to send");
                }
            } else if (wp == TIMER_RETUCK) {
                if (!g.tuck_mode || g.tucked || g.expanded || g.dragging) {
                    KillTimer(hwnd, TIMER_RETUCK);
                    g.hover_outside_ms = 0;
                } else {
                    POINT pt; GetCursorPos(&pt);
                    RECT rc; GetWindowRect(hwnd, &rc);
                    InflateRect(&rc, S(8), S(8));
                    if (PtInRect(&rc, pt)) {
                        g.hover_outside_ms = 0;
                    } else {
                        uint64_t now = lila_hal_now_ms();
                        if (!g.hover_outside_ms) g.hover_outside_ms = now;
                        else if (now - g.hover_outside_ms >= 320) {
                            KillTimer(hwnd, TIMER_RETUCK);
                            g.hover_outside_ms = 0;
                            set_tucked(1);
                        }
                    }
                }
            } else if (wp == TIMER_WASH_BREATH) {
                g.wash_phase = fmodf(g.wash_phase + 0.03f, 1.0f);
                InvalidateRect(hwnd, NULL, FALSE);
            } else if (wp == TIMER_TRANSITION && g.animating_bounds) {
                double el = (double)(lila_hal_now_ms() - g.anim_start_ms);
                double p = el / 160.0;
                if (p > 1.0) p = 1.0;
                double e = 1.0 - pow(1.0 - p, 3.0);
                int l = (int)llround(g.anim_start.left   + (g.anim_target.left   - g.anim_start.left)   * e);
                int t = (int)llround(g.anim_start.top    + (g.anim_target.top    - g.anim_start.top)    * e);
                int r = (int)llround(g.anim_start.right  + (g.anim_target.right  - g.anim_start.right)  * e);
                int b = (int)llround(g.anim_start.bottom + (g.anim_target.bottom - g.anim_start.bottom) * e);
                SetWindowPos(hwnd, HWND_TOPMOST, l, t, r - l, b - t, SWP_NOACTIVATE);
                update_main_region_and_controls();
                InvalidateRect(hwnd, NULL, FALSE);
                if (p >= 1.0) {
                    g.animating_bounds = 0;
                    KillTimer(hwnd, TIMER_TRANSITION);
                    sync_backdrop(1);
                }
            } else if (wp == TIMER_HEALTH_POLL && !g.chat_busy) {
                if (!g.is_ready) ensure_wsl_daemon_alive();
                CreateThread(NULL, 0, health_worker, NULL, 0, NULL);
            } else if (wp == TIMER_BOOT_RETRY) {
                if (g.is_ready) {
                    KillTimer(hwnd, TIMER_BOOT_RETRY);
                } else {
                    ensure_wsl_daemon_alive();
                    CreateThread(NULL, 0, health_worker, NULL, 0, NULL);
                }
            }
            return 0;

        case WM_MOUSEMOVE: {
            int x = GET_X_LPARAM(lp), y = GET_Y_LPARAM(lp);
            if (g.dragging) {
                POINT pt; GetCursorPos(&pt);
                int dx = pt.x - g.drag_start_pt.x, dy = pt.y - g.drag_start_pt.y;
                if (abs(dx) + abs(dy) > S(3)) g.drag_moved = 1;
                RECT wa; get_work_area_for_rect(&g.drag_start_rc, &wa);
                RECT nr = clamp_to_work_area((RECT){
                    g.drag_start_rc.left + dx, g.drag_start_rc.top + dy,
                    g.drag_start_rc.right + dx, g.drag_start_rc.bottom + dy
                }, &wa);
                SetWindowPos(hwnd, HWND_TOPMOST, nr.left, nr.top, 0, 0, SWP_NOSIZE | SWP_NOACTIVATE);
                g.docked_right = ((nr.left + (nr.right - nr.left) / 2) >= (wa.left + (wa.right - wa.left) / 2)) ? 1 : 0;
                InvalidateRect(hwnd, NULL, FALSE);
                return 0;
            }
            IslandHitId h = hit_test_point(x, y);
            if (h == HIT_EDGE_TAB && g.tucked && !g.animating_bounds) {
                g.tuck_mode = 1;
                set_tucked(0);
                g.hover_outside_ms = 0;
                SetTimer(hwnd, TIMER_RETUCK, 100, NULL);
            }
            if (h != g.hover_hit) {
                g.hover_hit = h;
                InvalidateRect(hwnd, NULL, FALSE);
            }
            TRACKMOUSEEVENT tme = { sizeof(tme), TME_LEAVE, hwnd, 0 };
            TrackMouseEvent(&tme);
            return 0;
        }

        case WM_MOUSELEAVE:
            if (g.hover_hit != HIT_NONE) { g.hover_hit = HIT_NONE; InvalidateRect(hwnd, NULL, FALSE); }
            return 0;

        case WM_SETCURSOR:
            if (LOWORD(lp) == HTCLIENT) {
                if (g.hover_hit == HIT_HEADER_DRAG && g.expanded)
                    SetCursor(LoadCursorA(NULL, IDC_SIZEALL));
                else if (g.hover_hit != HIT_NONE && g.hover_hit != HIT_CONVERSATION)
                    SetCursor(LoadCursorA(NULL, IDC_HAND));
                else
                    SetCursor(LoadCursorA(NULL, IDC_ARROW));
                return TRUE;
            }
            break;

        case WM_LBUTTONDOWN: {
            int x = GET_X_LPARAM(lp), y = GET_Y_LPARAM(lp);
            IslandHitId hit = hit_test_point(x, y);
            g.press_hit = hit;
            if (hit == HIT_HEADER_DRAG && !g.tucked) {
                g.dragging = 1;
                g.drag_moved = 0;
                GetCursorPos(&g.drag_start_pt);
                GetWindowRect(hwnd, &g.drag_start_rc);
                sync_backdrop(0);
                SetCapture(hwnd);
            } else if (hit == HIT_MIC) {
                g.mic_down_ms = lila_hal_now_ms();
                if (!g.voice_active) {
                    g.mic_hold_active = 1;
                    begin_voice_capture("Release to send, or tap to keep on");
                } else {
                    g.mic_hold_active = 0;
                }
            }
            InvalidateRect(hwnd, NULL, FALSE);
            return 0;
        }

        case WM_LBUTTONUP: {
            int x = GET_X_LPARAM(lp), y = GET_Y_LPARAM(lp);
            IslandHitId hit = hit_test_point(x, y);
            IslandHitId pressed = g.press_hit;
            g.press_hit = HIT_NONE;

            if (g.dragging) {
                ReleaseCapture();
                g.dragging = 0;
                if (!g.drag_moved) {
                    set_expanded(!g.expanded, 1);
                } else {
                    RECT cur, wa; GetWindowRect(hwnd, &cur); get_work_area_for_rect(&cur, &wa);
                    int w = cur.right - cur.left, h = cur.bottom - cur.top, snap = S(24);
                    if (abs(cur.left - wa.left) <= snap) { cur.left = wa.left; cur.right = cur.left + w; }
                    else if (abs(wa.right - cur.right) <= snap) { cur.right = wa.right; cur.left = cur.right - w; }
                    SetWindowPos(hwnd, HWND_TOPMOST, cur.left, cur.top, w, h, SWP_NOACTIVATE);
                    g.restore_bounds = cur;
                    sync_backdrop(1);
                }
                InvalidateRect(hwnd, NULL, FALSE);
                return 0;
            }

            if (hit == pressed) {
                if (hit == HIT_EDGE_TAB) { g.tuck_mode = 0; set_tucked(0); }
                else if (hit == HIT_TUCK) { g.tuck_mode = 1; set_tucked(1); }
                else if (hit == HIT_STATUS_INFO) toggle_work_drawer();
                else if (hit == HIT_MUTE) handle_menu_cmd(IDM_MUTE);
                else if (hit == HIT_MORE) {
                    POINT pt = { g.rc_more.left, g.rc_more.bottom + S(4) };
                    ClientToScreen(hwnd, &pt);
                    show_overflow_menu(hwnd, pt.x, pt.y);
                }
                else if (hit == HIT_ATTACH) pick_attachment_file(hwnd);
                else if (hit == HIT_HIGHLIGHT) start_screen_highlight();
                else if (hit == HIT_MIC) {
                    uint64_t held_ms = lila_hal_now_ms() - g.mic_down_ms;
                    if (g.mic_hold_active) {
                        if (held_ms >= 300 && g.voice_active) end_voice_capture(0);
                        g.mic_hold_active = 0;
                    } else if (g.voice_active) {
                        end_voice_capture(0);
                    }
                }
                else if (hit == HIT_SEND) trigger_send_or_stop();
            }
            InvalidateRect(hwnd, NULL, FALSE);
            return 0;
        }

        case WM_RBUTTONUP: {
            POINT pt; GetCursorPos(&pt);
            show_overflow_menu(hwnd, pt.x, pt.y);
            return 0;
        }

        case WM_MOUSEWHEEL: {
            int delta = GET_WHEEL_DELTA_WPARAM(wp);
            g.scroll_y -= (delta / 120) * S(36);
            if (g.scroll_y < 0) g.scroll_y = 0;
            if (g.scroll_y > g.max_scroll_y) g.scroll_y = g.max_scroll_y;
            InvalidateRect(hwnd, NULL, FALSE);
            return 0;
        }

        case WM_COMMAND:
            handle_menu_cmd(LOWORD(wp));
            return 0;

        case WM_LILA_TRAY:
            if (lp == WM_LBUTTONDBLCLK) set_expanded(1, 1);
            else if (lp == WM_RBUTTONUP) {
                POINT pt; GetCursorPos(&pt);
                show_overflow_menu(hwnd, pt.x, pt.y);
            }
            return 0;

        case WM_LILA_HEALTH: {
            char *resp = (char *)lp;
            if (wp == 1 && resp) {
                g.is_ready = 1;
                json_extract_str(resp, "model", g.model_name, sizeof(g.model_name));
                g.owner_enrolled = (strstr(resp, "\"owner_enrolled\":true") != NULL) ? 1 : 0;
                if (!g.chat_busy) {
                    g.visual_state = g.is_muted ? LILA_VIS_MUTED : LILA_VIS_IDLE;
                    snprintf(g.status_text, sizeof(g.status_text), "Ready");
                }
            } else {
                g.is_ready = 0;
                if (!g.chat_busy) {
                    g.visual_state = LILA_VIS_DISCONNECTED;
                    snprintf(g.status_text, sizeof(g.status_text), "Checking Lila...");
                }
            }
            free(resp);
            InvalidateRect(hwnd, NULL, FALSE);
            return 0;
        }

        case WM_LILA_SYSINFO: {
            LilaSysInfo *si = (LilaSysInfo *)lp;
            if (si) {
                g.sysinfo = *si;
                free(si);
                if (g.hwnd_drawer && IsWindowVisible(g.hwnd_drawer)) {
                    InvalidateRect(g.hwnd_drawer, NULL, FALSE);
                }
            }
            return 0;
        }

        case WM_LILA_CHAT_DELTA: {
            char *delta = (char *)lp;
            if (delta && g.streaming_idx >= 0 && g.streaming_idx < g.msg_count) {
                size_t cur = strlen(g.msgs[g.streaming_idx].text);
                if (cur + strlen(delta) + 1 < CHAT_TEXT_CAP) strcat(g.msgs[g.streaming_idx].text, delta);
                g.scroll_y = 999999;
                InvalidateRect(hwnd, NULL, FALSE);
            }
            free(delta);
            return 0;
        }

        case WM_LILA_CHAT_DONE: {
            char *reply = (char *)lp;
            int spoken = 0;
            if (wp == 1 && reply && reply[0]) {
                if (g.streaming_idx >= 0 && g.streaming_idx < g.msg_count) {
                    snprintf(g.msgs[g.streaming_idx].text, CHAT_TEXT_CAP, "%s", reply);
                } else {
                    append_chat_msg(0, reply);
                }
                show_caption_overlay("Lila", reply);
                if (!g.expanded || g.tucked) show_peek_popup(reply);
                if (g.tts_replies_enabled && !g.is_muted) {
                    speak_reply_async(reply);
                    spoken = 1;
                }
            } else if (reply && reply[0]) {
                if (g.streaming_idx >= 0 && g.streaming_idx < g.msg_count) {
                    g.msgs[g.streaming_idx].kind = 2;
                    snprintf(g.msgs[g.streaming_idx].text, CHAT_TEXT_CAP, "%s", reply);
                } else {
                    append_chat_msg(2, reply);
                }
            }
            g.streaming_idx = -1;
            if (!spoken) {
                g.visual_state = g.always_active_voice ? LILA_VIS_LISTENING :
                                 (g.is_muted ? LILA_VIS_MUTED : (g.is_ready ? LILA_VIS_IDLE : LILA_VIS_DISCONNECTED));
                snprintf(g.status_text, sizeof(g.status_text), "%s",
                         g.always_active_voice ? "Always-Active Voice" : (g.is_ready ? "Ready" : "Checking Lila..."));
                if (!g.always_active_voice && !g.captions_enabled) update_dynamic_island(0);
            }
            g.scroll_y = 999999;
            free(reply);
            InvalidateRect(hwnd, NULL, FALSE);
            return 0;
        }

        case WM_LILA_SPEAK_DONE:
            if (g.always_active_voice) {
                g.visual_state = LILA_VIS_LISTENING;
                snprintf(g.status_text, sizeof(g.status_text), "Always-Active Voice");
                snprintf(g.dyn_title, sizeof(g.dyn_title), "Always-Active Voice");
                snprintf(g.dyn_sub, sizeof(g.dyn_sub), "Listening — Pause (Fn+P) to stop");
                update_dynamic_island(1);
            } else if (!g.chat_busy) {
                g.visual_state = g.is_muted ? LILA_VIS_MUTED : (g.is_ready ? LILA_VIS_IDLE : LILA_VIS_DISCONNECTED);
                snprintf(g.status_text, sizeof(g.status_text), "%s", g.is_ready ? "Ready" : "Checking Lila...");
                g.dyn_title[0] = g.dyn_sub[0] = '\0';
                update_dynamic_island(0);
            }
            InvalidateRect(hwnd, NULL, FALSE);
            return 0;

        case WM_LILA_VOICE_TEXT: {
            char *spoken_txt = (char *)lp;
            if (spoken_txt && spoken_txt[0] && g.always_active_voice && !g.chat_busy) {
                show_caption_overlay("You", spoken_txt);
                submit_chat_text(spoken_txt);
            }
            free(spoken_txt);
            return 0;
        }

        case WM_LILA_HOTKEY_ARM:
            SetTimer(hwnd, TIMER_PTT_ARM, (UINT)g.ptt_arm_ms, NULL);
            return 0;

        case WM_LILA_HOTKEY_REL:
            KillTimer(hwnd, TIMER_PTT_ARM);
            if (g.ptt_armed) {
                g.ptt_armed = 0;
                end_voice_capture(wp ? 1 : 0);
            }
            return 0;

        case WM_LILA_HOTKEY_TOG:
            set_always_active_voice(!g.always_active_voice);
            return 0;

        case WM_LILA_HOTKEY_ESC:
            stop_lila_speaking();
            if (g.always_active_voice) set_always_active_voice(0);
            else if (g.voice_active) end_voice_capture(1);
            else if (g.chat_busy) CreateThread(NULL, 0, cancel_worker, NULL, 0, NULL);
            return 0;

        case WM_LILA_VOICE_START: {
            char *resp = (char *)lp;
            if (wp == 1 && resp) {
                json_extract_str(resp, "session_id", g.voice_session_id, sizeof(g.voice_session_id));
            } else {
                g.voice_active = 0;
                g.voice_busy   = 0;
                g.visual_state = g.is_muted ? LILA_VIS_MUTED : (g.is_ready ? LILA_VIS_IDLE : LILA_VIS_DISCONNECTED);
                snprintf(g.status_text, sizeof(g.status_text), "%s", g.is_ready ? "Ready" : "Checking Lila...");
                char err[256] = {0};
                if (resp && json_extract_str(resp, "error", err, sizeof(err)) && err[0]) show_peek_popup(err);
                else show_peek_popup("Voice capture could not start.");
                update_dynamic_island(0);
            }
            free(resp);
            InvalidateRect(hwnd, NULL, FALSE);
            return 0;
        }

        case WM_LILA_VOICE_STOP: {
            char *resp = (char *)lp;
            g.voice_busy = 0;
            g.voice_session_id[0] = '\0';
            if (wp == 1 && resp) {
                char tr[1024] = {0}, rep[CHAT_TEXT_CAP] = {0};
                if (json_extract_str(resp, "transcript", tr, sizeof(tr)) && tr[0]) {
                    append_chat_msg(1, tr);
                }
                if (json_extract_str(resp, "response", rep, sizeof(rep)) && rep[0]) {
                    append_chat_msg(0, rep);
                    show_caption_overlay("Lila", rep);
                    if (!g.expanded || g.tucked) show_peek_popup(rep);
                } else {
                    char err[256] = {0};
                    if (json_extract_str(resp, "error", err, sizeof(err)) && err[0]) {
                        show_peek_popup(err);
                    }
                    update_dynamic_island(0);
                }
            } else {
                update_dynamic_island(0);
            }
            g.visual_state = g.is_muted ? LILA_VIS_MUTED : (g.is_ready ? LILA_VIS_IDLE : LILA_VIS_DISCONNECTED);
            snprintf(g.status_text, sizeof(g.status_text), "%s", g.is_ready ? "Ready" : "Checking Lila...");
            free(resp);
            InvalidateRect(hwnd, NULL, FALSE);
            return 0;
        }

        case WM_LILA_ENROLL_DONE: {
            char *resp = (char *)lp;
            if (wp == 1) {
                g.owner_enrolled = 1;
                MessageBoxW(hwnd, L"Owner passphrase enrolled securely in C11 OIA!",
                            L"Lila Ownership Enrollment", MB_ICONINFORMATION | MB_TOPMOST);
            } else {
                wchar_t werr[512];
                MultiByteToWideChar(CP_UTF8, 0, (resp && resp[0]) ? resp : "Enrollment failed.", -1, werr, 512);
                MessageBoxW(hwnd, werr, L"Lila Ownership Enrollment", MB_ICONWARNING | MB_TOPMOST);
            }
            free(resp);
            return 0;
        }

        case WM_CTLCOLOREDIT: {
            HDC hdc = (HDC)wp;
            SetTextColor(hdc, RGB(245, 247, 250));
            SetBkColor(hdc, RGB(20, 24, 34));
            return (LRESULT)g.br_input_bg;
        }

        case WM_ERASEBKGND:
            return 1;

        case WM_PAINT: {
            PAINTSTRUCT ps;
            HDC hdc = BeginPaint(hwnd, &ps);
            paint_main_window(hwnd, hdc);
            EndPaint(hwnd, &ps);
            return 0;
        }

        case WM_DESTROY:
            set_always_active_voice(0);
            stop_lila_speaking();
            lila_schannel_reset_pool();
            stop_wsl_daemon_keepalive();
            Shell_NotifyIconW(NIM_DELETE, &g.tray);
            if (g.f_title) DeleteObject(g.f_title);
            if (g.f_status) DeleteObject(g.f_status);
            if (g.f_bubble) DeleteObject(g.f_bubble);
            if (g.f_footer) DeleteObject(g.f_footer);
            if (g.f_bold_sm) DeleteObject(g.f_bold_sm);
            if (g.br_input_bg) DeleteObject(g.br_input_bg);
            if (g.br_dark_bg) DeleteObject(g.br_dark_bg);
            PostQuitMessage(0);
            return 0;
    }
    return DefWindowProcW(hwnd, msg, wp, lp);
}

int WINAPI WinMain(HINSTANCE hInst, HINSTANCE hPrev, LPSTR lpCmd, int nShow) {
    (void)hPrev; (void)nShow;
    SetProcessDPIAware();

    memset(&g, 0, sizeof(g));
    g.hInst = hInst;
    g.dpi_scale = 1.0f;
    g.captions_enabled = 1;
    g.tts_replies_enabled = 1;
    g.streaming_idx = -1;
    g.visual_state = LILA_VIS_DISCONNECTED;
    snprintf(g.status_text, sizeof(g.status_text), "Checking Lila...");

    if (lila_gdip_init(&g.gp) != 0) return 1;
    init_win_auth();
    load_desktop_settings();
    ensure_wsl_daemon_alive();
    g.kbd_hook = SetWindowsHookExW(WH_KEYBOARD_LL, low_level_kbd_proc, hInst, 0);

    /* Register all window classes */
    WNDCLASSW wc = {0};
    wc.hInstance = hInst;
    wc.hCursor   = LoadCursorA(NULL, IDC_ARROW);

    wc.lpfnWndProc = main_wnd_proc;    wc.lpszClassName = L"LilaIslandExactC11";   RegisterClassW(&wc);
    wc.lpfnWndProc = backdrop_proc;    wc.lpszClassName = L"LilaBackdropExactC11"; RegisterClassW(&wc);
    wc.lpfnWndProc = peek_proc;        wc.lpszClassName = L"LilaPeekExactC11";     RegisterClassW(&wc);
    wc.lpfnWndProc = drawer_proc;      wc.lpszClassName = L"LilaDrawerExactC11";   RegisterClassW(&wc);
    wc.lpfnWndProc = caption_proc;     wc.lpszClassName = L"LilaCaptionExactC11";  RegisterClassW(&wc);
    wc.lpfnWndProc = highlight_proc;   wc.lpszClassName = L"LilaHighlightExact";   RegisterClassW(&wc);
    wc.lpfnWndProc = enroll_proc;      wc.lpszClassName = L"LilaEnrollModalExact"; RegisterClassW(&wc);

    /* Paired frosted-glass DWM backdrop window */
    g.hwnd_backdrop = CreateWindowExW(
        WS_EX_TOPMOST | WS_EX_TOOLWINDOW | WS_EX_TRANSPARENT | WS_EX_NOACTIVATE,
        L"LilaBackdropExactC11", L"", WS_POPUP, 0, 0, 64, 64, NULL, NULL, hInst, NULL
    );
    if (g.hwnd_backdrop) lila_win_apply_glass_backdrop(g.hwnd_backdrop);

    /* Main Island Window */
    g.hwnd_main = CreateWindowExW(
        WS_EX_TOPMOST | WS_EX_TOOLWINDOW | WS_EX_LAYERED,
        L"LilaIslandExactC11", L"Lila", WS_POPUP | WS_VISIBLE,
        0, 0, 64, 64, NULL, NULL, hInst, NULL
    );
    if (!g.hwnd_main) { cleanup_win_auth(); lila_gdip_shutdown(&g.gp); return 1; }

    /* Satellite popups (hidden until triggered) */
    g.hwnd_peek = CreateWindowExW(
        WS_EX_TOPMOST | WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE,
        L"LilaPeekExactC11", L"", WS_POPUP, 0, 0, 200, 48, NULL, NULL, hInst, NULL
    );
    g.hwnd_drawer = CreateWindowExW(
        WS_EX_TOPMOST | WS_EX_TOOLWINDOW | WS_EX_LAYERED,
        L"LilaDrawerExactC11", L"System Info", WS_POPUP, 0, 0, 380, 560, NULL, NULL, hInst, NULL
    );
    if (g.hwnd_drawer) {
        SetLayeredWindowAttributes(g.hwnd_drawer, 0, 245, LWA_ALPHA);
    }
    g.hwnd_caption = CreateWindowExW(
        WS_EX_TOPMOST | WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE | WS_EX_LAYERED,
        L"LilaCaptionExactC11", L"", WS_POPUP, 0, 0, 340, 56, NULL, NULL, hInst, NULL
    );
    if (g.hwnd_caption) SetLayeredWindowAttributes(g.hwnd_caption, RGB(1, 2, 3), 240, LWA_COLORKEY | LWA_ALPHA);

    g.hwnd_highlight = CreateWindowExW(
        WS_EX_TOPMOST | WS_EX_TOOLWINDOW | WS_EX_LAYERED,
        L"LilaHighlightExact", L"", WS_POPUP, 0, 0, 100, 100, NULL, NULL, hInst, NULL
    );
    if (g.hwnd_highlight) SetLayeredWindowAttributes(g.hwnd_highlight, 0, 115, LWA_ALPHA);

    /* Optional CLI flag `--expanded` so user or test can open expanded directly */
    if (lpCmd && strstr(lpCmd, "--expanded")) {
        set_expanded(1, 0);
    }

    MSG msg;
    while (GetMessageW(&msg, NULL, 0, 0) > 0) {
        TranslateMessage(&msg);
        DispatchMessageW(&msg);
    }

    if (g.kbd_hook) { UnhookWindowsHookEx(g.kbd_hook); g.kbd_hook = NULL; }
    cleanup_win_auth();
    lila_gdip_shutdown(&g.gp);
    return 0;
}

#endif /* _WIN32 */

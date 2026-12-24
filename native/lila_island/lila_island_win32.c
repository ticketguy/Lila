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

#define SECURITY_WIN32
#define WIN32_LEAN_AND_MEAN
#define COBJMACROS
#include <winsock2.h>
#include <ws2tcpip.h>
#include <windows.h>
#include <windowsx.h>
#include <objbase.h>
#include <uiautomation.h>
#undef DeleteBrush
#undef DeletePen
#include <security.h>
#include <schannel.h>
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
#include "lila_qr.h"
#include "lila_companion_srv.h"
#include "../lila_core/lila_oia.h"
#include "../lila_core/lila_act.h"
#include "../lila_hal.h"

#ifndef EM_SETCUEBANNER
#define EM_SETCUEBANNER 0x1501
#endif
#ifndef WM_DPICHANGED
#define WM_DPICHANGED 0x02E0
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
#define WM_LILA_ARTIFACT     (WM_APP + 15)
#define WM_LILA_HISTORY      (WM_APP + 16)
#define WM_LILA_PTT_PARTIAL  (WM_APP + 17)
#define WM_LILA_PTT_FINAL    (WM_APP + 18)
#define WM_LILA_TOOL_EVENT   (WM_APP + 19)
#define WM_LILA_APPROVAL     (WM_APP + 20)
#define WM_LILA_BG_EVENT       (WM_APP + 21)
#define WM_LILA_THOUGHT        (WM_APP + 22)
#define WM_LILA_COMPANION_SYNC (WM_APP + 23)
#define WM_LILA_CURSOR_FX      (WM_APP + 24)
#define WM_LILA_DUPLEX_UI      (WM_APP + 25)

#define ID_INPUT_EDIT        101
#define ID_ENROLL_P1         201
#define ID_ENROLL_P2         202
#define ID_ENROLL_OK         203
#define ID_ENROLL_CANCEL     204
#define ID_PAIR_ID           210
#define ID_PAIR_TYPE         211
#define ID_PAIR_LHOST        212
#define ID_PAIR_LPORT        213
#define ID_PAIR_RHOST        214
#define ID_PAIR_RPORT        215
#define ID_PAIR_OK           216
#define ID_PAIR_CANCEL       217
#define ID_PAIR_NAME         218
#define ID_PAIR_MED          219
#define ID_PAIR_FREQ         223
#define ID_PAIR_DET          224
#define ID_APP_P1            220
#define ID_APP_OK            221
#define ID_APP_CANCEL        222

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
#define IDM_BUBBLE_COPY      320
#define IDM_BUBBLE_REPLY     321
#define IDM_BUBBLE_FORWARD   322
#define IDM_BUBBLE_HIGHLIGHT 323
#define IDM_BUBBLE_SEND_PHONE 324
#define IDM_NEW_CHAT         325
#define IDM_THEME_AUTO       330
#define IDM_THEME_DARK       331
#define IDM_THEME_LIGHT      332
#define IDM_PAL_BASE         340 /* 340..345 */
#define IDM_SEND_FILE_PHONE  350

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
#define TIMER_CURSOR_FX     11  /* 1200 ms / 3500 ms visible cursor & annotation auto-hide */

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
#define CHAT_TEXT_CAP  16384

typedef struct {
    char tool[40];
    char target[80];
    char status[16];
    char result[512];
    int  result_open;
    RECT row_rect;
} ChatActionItem;

typedef struct {
    int  kind; /* 0=Lila, 1=User, 2=Warning */
    int  highlighted;
    int  is_thinking;
    uint64_t think_start_ms;
    int  think_secs;
    RECT bubble_rect;
    RECT artifact_rect;
    RECT thought_rect;
    RECT approve_rect;
    RECT deny_rect;
    char artifact_name[128];
    char artifact_winpath[512];
    char thought[16384];
    int  thought_open;
    ChatActionItem actions[8];
    int  action_count;
    char tool_steps[256];
    char approval_id[48];
    char approval_tool[64];
    char approval_target[128];
    int  approval_state; /* 0=pending, 1=approved, -1=denied */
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
#define SYSINFO_MAX_TASKS    16

typedef struct {
    char id[24];
    char kind[24];
    int  interval_sec;
    char message[160];
} LilaTaskInfo;
#define SYSINFO_MAX_CAPS    12
#define SYSINFO_MAX_APPS     6
#define SYSINFO_MAX_DEVICES 16

typedef struct {
    char   node_id[64];
    char   device_type[32];
    char   local_host[64];
    int    local_port;
    char   relay_host[64];
    int    relay_port;
    char   transport_mode[24];
    char   active_route[24];
    int    last_rtt_ms;
    char   device_name[64];
    char   device_details[128];
    char   link_medium[32];
    char   link_freq[32];
} LilaDeviceInfo;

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
    char   engine_version[16];
    int    cartridge_version;
    int    n_layers;
    int    hidden_size;
    long long model_size_mb;
    int    prefix_cache_ready;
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
    /* /hub/devices */
    int    device_count;
    LilaDeviceInfo devices[SYSINFO_MAX_DEVICES];
    /* /tasks */
    int          task_count;
    LilaTaskInfo tasks[SYSINFO_MAX_TASKS];
    /* /subagents */
    int          subagent_active;
    int          subagent_count;
    struct {
        char id[24];
        char role[48];
        char status[16];
        char question[160];
        char preview[160];
    } subagents[12];
    /* /harness/evolve */
    int    evolve_total_proposals;
    int    evolve_pending;
    int    evolve_candidates;
    int    evolve_reviews;
    int    evolve_prop_count;
    struct {
        char id[24];
        char cluster[64];
        char component[48];
        char hypothesis[192];
        char status[16];
    } evolve_props[8];
    int    evolve_rev_count;
    struct {
        char id[24];
        char outcome[16];
        int  rounds;
        int  max_rounds;
        char summary[160];
    } evolve_revs[6];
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
    HWND            hwnd_cursor_fx;
    HWND            hwnd_enroll;
    HWND            hwnd_plus_menu;
    int             plus_hover;
    HWND            hwnd_ovf_menu;
    int             ovf_hover;
    int             ovf_page; /* 0=Main, 1=Appearance */

    /* Theme & 6 Room Palettes */
    int             theme_mode;   /* 0=auto, 1=dark (super black), 2=light */
    int             palette_idx;  /* 0..5 */
    int             is_light_eff; /* 1 when effective theme is light */
    COLORREF        col_bg;
    COLORREF        col_well;
    COLORREF        col_pill;
    COLORREF        col_text;
    COLORREF        col_mute;
    COLORREF        col_accent;
    COLORREF        col_accent2;
    COLORREF        col_me_text;
    COLORREF        col_chip_bg;
    GpARGB          gp_bg;
    GpARGB          gp_well;
    GpARGB          gp_pill;
    GpARGB          gp_accent;
    GpARGB          gp_border;
    GpARGB          gp_chip_bg;
    GpARGB          gp_pal_glow;
    GpARGB          gp_pal_border;
    GpARGB          gp_pal_tint;
    WNDPROC         orig_edit_proc;
    NOTIFYICONDATAW tray;
    HICON           app_icon;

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
    int             ulw_mode;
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
    RECT            rc_scroll_down;
    RECT            rc_pill;
    RECT            rc_attach;
    RECT            rc_highlight;
    RECT            rc_mic;
    RECT            rc_send;
    RECT            rc_sugg[3];

    /* Conversation Bubbles */
    ChatItem        msgs[MAX_CHAT_ITEMS];
    int             msg_count;
    int             scroll_y;
    int             max_scroll_y;
    int             streaming_idx;
    volatile LONG   chat_busy;

    /* Satellite Popup Content */
    char            peek_text[512];
    char            peek_action[32];
    char            last_seen_proposal_id[32];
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
    int             drawer_tab;       /* 0=System, 1=Hub, 2=Devices, 3=Caps, 4=Harness, 5=Tasks, 6=Evolve */
    int             drawer_scroll_y;
    int             drawer_max_scroll;
    RECT            drawer_cap_rects[SYSINFO_MAX_CAPS];
    RECT            drawer_dev_probe_rect;
    RECT            drawer_dev_pair_rect;
    RECT            drawer_dev_copy_rect;
    RECT            drawer_dev_ip_rect;
    RECT            drawer_dev_new_rect;
    RECT            drawer_dev_ping_rects[SYSINFO_MAX_DEVICES];
    RECT            drawer_dev_rm_rects[SYSINFO_MAX_DEVICES];
    RECT            drawer_ev_approve_rects[8];
    RECT            drawer_ev_reject_rects[8];
    char            qr_url[160];
    char            qr_masked_url[160];
    uint8_t         qr_mat[LILA_QR_SIZE * LILA_QR_SIZE];
    int             qr_ready;
    uint64_t        qr_copied_until_ms;
    HWND            hwnd_pair;
    volatile LONG   sysinfo_busy;
    HANDLE          wsl_keepalive_proc;
    uint64_t        last_wsl_wake_ms;
    /* History & Bubble Context + Vision + Approvals + Events */
    int             history_loaded;
    int             ctx_msg_idx;
    char           *attached_image_b64;
    uint64_t        last_event_cursor;
    uint64_t        last_executed_seq;
    HANDLE          ev_poll_thread;
    HANDLE          dhash_thread;
    HANDLE          duplex_thread;
    SOCKET          duplex_sock;
    CRITICAL_SECTION duplex_lock;
    volatile LONG   duplex_connected;
    volatile LONG   ev_poll_stop;
    uint64_t        last_esc_ms;
    uint64_t        last_human_input_ms;
    uint64_t        last_frame_push_ms;
    uint64_t        last_action_ms;
    volatile LONG   act_killed;
    uint64_t        last_frame_hash;
    HWND            hwnd_approve;
    int             pending_app_msg_idx;
    char            pending_app_id[48];
    /* Live Voice Playback (Kokoro-82M Clause Queue) & Always-Active / PTT Listener */
    int             tts_replies_enabled;
    int             always_active_voice;
    volatile LONG   speaking_active;
    uint8_t        *playing_wav;
    HANDLE          speech_proc;
    volatile LONG   speech_stop_flag;
    HANDLE          ptt_proc;
    volatile LONG   ptt_stop_flag;
    char            speak_accum[1024];
    int             clauses_queued_this_turn;
    int             speak_in_code_block;
    int             speak_in_tool_tag;
    int             speak_tick_run;
    char            speak_tag_buf[32];
    int             speak_filtered_any;
} LilaApp;

static LilaApp g;

typedef struct UiElemCacheEntry {
    uint64_t obs_id;
    HWND     hwnd;
    char     id[16];
    int      left, top, right, bottom;
    int      cx, cy;
    int      interactive;
    LONG     runtime_id[16];
    int      runtime_id_count;
    int      invoke_available;
    int      scroll_available;
} UiElemCacheEntry;

static UiElemCacheEntry g_ui_cache[128];
static int              g_ui_cache_count = 0;
static uint64_t         g_ui_obs_seq = 0;
static HWND             g_ui_obs_hwnd = NULL;
static CRITICAL_SECTION g_ui_cache_cs;
static volatile LONG    g_ui_cache_cs_init = 0;

static void show_cursor_fx(int x, int y, int w, int h, const char *label, int is_annotate);
static void show_peek_popup(const char *text);
static int  win32_exec_host_control(const char *action, const char *val, char *out_ev, size_t ev_cap);
static int  win32_exec_os_act(const char *action, const char *detail, char *out_ev, size_t ev_cap);
static int  capture_screen_jpeg_b64(char *out, size_t cap);
static void push_screen_frame_now(const char *reason);
static void push_screen_frame_async(const char *reason);
static size_t json_escape_str(const char *src, char *dst, size_t cap);
static void get_win_title_u8(HWND h, char *out, size_t cap);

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

static void refresh_companion_qr(void) {
    lila_companion_get_url(g.qr_url, sizeof(g.qr_url));
    lila_companion_get_masked_url(g.qr_masked_url, sizeof(g.qr_masked_url));
    g.qr_ready = (lila_qr_encode(g.qr_url, g.qr_mat) == 0) ? 1 : 0;
}

static void copy_text_to_clipboard(HWND owner, const char *txt) {
    if (!txt || !txt[0]) return;
    if (!OpenClipboard(owner)) return;
    EmptyClipboard();
    size_t len = strlen(txt) + 1;
    HGLOBAL hg = GlobalAlloc(GMEM_MOVEABLE, len);
    if (hg) {
        void *p = GlobalLock(hg);
        if (p) {
            memcpy(p, txt, len);
            GlobalUnlock(hg);
            SetClipboardData(CF_TEXT, hg);
        } else {
            GlobalFree(hg);
        }
    }
    CloseClipboard();
}

static int capture_screen_region_b64(int x1, int y1, int rw, int rh) {
    if (rw <= 8 || rh <= 8) return -1;
    HDC scr = GetDC(NULL);
    HDC mem = CreateCompatibleDC(scr);
    HBITMAP hbm = CreateCompatibleBitmap(scr, rw, rh);
    HGDIOBJ ob = SelectObject(mem, hbm);
    BitBlt(mem, 0, 0, rw, rh, scr, x1, y1, SRCCOPY | CAPTUREBLT);
    SelectObject(mem, ob);
    DeleteDC(mem);
    ReleaseDC(NULL, scr);

    int ok = -1;
    GpImage *gimg = NULL;
    if (g.gp.CreateBitmapFromHBITMAP && g.gp.CreateBitmapFromHBITMAP(hbm, NULL, &gimg) == 0 && gimg) {
        static const GUID png_clsid = { 0x557cf406, 0x1a04, 0x11d3, { 0x9a, 0x73, 0x00, 0x00, 0xf8, 0x1e, 0xf3, 0x2e } };
        wchar_t tdir[MAX_PATH], tpath[MAX_PATH];
        GetTempPathW(MAX_PATH, tdir);
        _snwprintf(tpath, MAX_PATH, L"%slila_hl.png", tdir);
        if (g.gp.SaveImageToFile(gimg, tpath, &png_clsid, NULL) == 0) {
            FILE *pf = _wfopen(tpath, L"rb");
            if (pf) {
                fseek(pf, 0, SEEK_END);
                long sz = ftell(pf);
                fseek(pf, 0, SEEK_SET);
                if (sz > 0 && sz < 750000) {
                    uint8_t *raw = (uint8_t *)malloc((size_t)sz);
                    if (raw && fread(raw, 1, (size_t)sz, pf) == (size_t)sz) {
                        static const char b64[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
                        size_t out_len = ((size_t)sz + 2) / 3 * 4;
                        char *enc = (char *)malloc(out_len + 1);
                        if (enc) {
                            size_t j = 0;
                            for (long k = 0; k < sz; k += 3) {
                                uint32_t v = ((uint32_t)raw[k] << 16) |
                                             ((k + 1 < sz) ? ((uint32_t)raw[k + 1] << 8) : 0u) |
                                             ((k + 2 < sz) ? (uint32_t)raw[k + 2] : 0u);
                                enc[j++] = b64[(v >> 18) & 63];
                                enc[j++] = b64[(v >> 12) & 63];
                                enc[j++] = (k + 1 < sz) ? b64[(v >> 6) & 63] : '=';
                                enc[j++] = (k + 2 < sz) ? b64[v & 63] : '=';
                            }
                            enc[j] = '\0';
                            free(g.attached_image_b64);
                            g.attached_image_b64 = enc;
                            ok = 0;
                        }
                    }
                    free(raw);
                }
                fclose(pf);
            }
        }
        g.gp.DisposeImage(gimg);
    }
    DeleteObject(hbm);
    if (ok == 0) {
        snprintf(g.attached_label, sizeof(g.attached_label), "Screen PNG (%dx%d)", rw, rh);
    }
    return ok;
}

static char *capture_scaled_screen_b64(int x1, int y1, int rw, int rh, int max_w, int max_h, int *out_w, int *out_h) {
    if (rw <= 8 || rh <= 8) return NULL;
    int dw = rw, dh = rh;
    if (dw > max_w) { dh = (dh * max_w) / dw; dw = max_w; }
    if (dh > max_h) { dw = (dw * max_h) / dh; dh = max_h; }
    if (dw < 16) dw = 16;
    if (dh < 16) dh = 16;
    if (out_w) *out_w = dw;
    if (out_h) *out_h = dh;

    HDC scr = GetDC(NULL);
    HDC mem = CreateCompatibleDC(scr);
    HBITMAP hbm = CreateCompatibleBitmap(scr, dw, dh);
    HGDIOBJ ob = SelectObject(mem, hbm);
    SetStretchBltMode(mem, HALFTONE);
    StretchBlt(mem, 0, 0, dw, dh, scr, x1, y1, rw, rh, SRCCOPY | CAPTUREBLT);
    SelectObject(mem, ob);
    DeleteDC(mem);
    ReleaseDC(NULL, scr);

    char *enc = NULL;
    GpImage *gimg = NULL;
    if (g.gp.CreateBitmapFromHBITMAP && g.gp.CreateBitmapFromHBITMAP(hbm, NULL, &gimg) == 0 && gimg) {
        static const GUID jpg_clsid = { 0x557cf401, 0x1a04, 0x11d3, { 0x9a, 0x73, 0x00, 0x00, 0xf8, 0x1e, 0xf3, 0x2e } };
        wchar_t tdir[MAX_PATH], tpath[MAX_PATH];
        GetTempPathW(MAX_PATH, tdir);
        _snwprintf(tpath, MAX_PATH, L"%slila_obs.jpg", tdir);
        if (g.gp.SaveImageToFile(gimg, tpath, &jpg_clsid, NULL) == 0) {
            FILE *pf = _wfopen(tpath, L"rb");
            if (pf) {
                fseek(pf, 0, SEEK_END);
                long sz = ftell(pf);
                fseek(pf, 0, SEEK_SET);
                if (sz > 0 && sz < 750000) {
                    uint8_t *raw = (uint8_t *)malloc((size_t)sz);
                    if (raw && fread(raw, 1, (size_t)sz, pf) == (size_t)sz) {
                        static const char b64[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
                        size_t out_len = ((size_t)sz + 2) / 3 * 4;
                        enc = (char *)malloc(out_len + 1);
                        if (enc) {
                            size_t j = 0;
                            for (long k = 0; k < sz; k += 3) {
                                uint32_t v = ((uint32_t)raw[k] << 16) |
                                             ((k + 1 < sz) ? ((uint32_t)raw[k + 1] << 8) : 0u) |
                                             ((k + 2 < sz) ? (uint32_t)raw[k + 2] : 0u);
                                enc[j++] = b64[(v >> 18) & 63];
                                enc[j++] = b64[(v >> 12) & 63];
                                enc[j++] = (k + 1 < sz) ? b64[(v >> 6) & 63] : '=';
                                enc[j++] = (k + 2 < sz) ? b64[v & 63] : '=';
                            }
                            enc[j] = '\0';
                        }
                    }
                    free(raw);
                }
                fclose(pf);
            }
        }
        g.gp.DisposeImage(gimg);
        DeleteFileW(tpath);
    }
    DeleteObject(hbm);
    return enc;
}

typedef struct {
    int      width;
    int      height;
    int      dpi;
    uint64_t dhash64;
    char     fg_window[192];
} LilaCaptureMeta;

static uint64_t compute_memdc_dhash64(HDC src_dc, int sw, int sh) {
    if (!src_dc || sw <= 0 || sh <= 0) return 0;
    HDC tiny_dc = CreateCompatibleDC(src_dc);
    if (!tiny_dc) return 0;
    BITMAPINFO bmi;
    memset(&bmi, 0, sizeof(bmi));
    bmi.bmiHeader.biSize = sizeof(BITMAPINFOHEADER);
    bmi.bmiHeader.biWidth = 9;
    bmi.bmiHeader.biHeight = -8; /* top-down */
    bmi.bmiHeader.biPlanes = 1;
    bmi.bmiHeader.biBitCount = 32;
    bmi.bmiHeader.biCompression = BI_RGB;
    uint32_t px[9 * 8];
    void *bits = NULL;
    HBITMAP hbm = CreateDIBSection(src_dc, &bmi, DIB_RGB_COLORS, &bits, NULL, 0);
    if (!hbm || !bits) {
        if (hbm) DeleteObject(hbm);
        DeleteDC(tiny_dc);
        return 0;
    }
    HGDIOBJ old = SelectObject(tiny_dc, hbm);
    SetStretchBltMode(tiny_dc, HALFTONE);
    StretchBlt(tiny_dc, 0, 0, 9, 8, src_dc, 0, 0, sw, sh, SRCCOPY);
    GdiFlush();
    memcpy(px, bits, sizeof(px));
    SelectObject(tiny_dc, old);
    DeleteObject(hbm);
    DeleteDC(tiny_dc);

    uint64_t hash = 0;
    int bit = 0;
    for (int y = 0; y < 8; ++y) {
        for (int x = 0; x < 8; ++x) {
            uint32_t c0 = px[y * 9 + x];
            uint32_t c1 = px[y * 9 + x + 1];
            uint32_t l0 = (((c0 >> 16) & 0xFFu) * 77u + ((c0 >> 8) & 0xFFu) * 150u + (c0 & 0xFFu) * 29u) >> 8;
            uint32_t l1 = (((c1 >> 16) & 0xFFu) * 77u + ((c1 >> 8) & 0xFFu) * 150u + (c1 & 0xFFu) * 29u) >> 8;
            if (l0 < l1) hash |= (1ULL << bit);
            bit++;
        }
    }
    return hash;
}

static int capture_screen_jpeg_b64_ex(char *out, size_t cap, LilaCaptureMeta *meta) {
    if (!out || cap < 64) return -1;
    out[0] = '\0';
    if (meta) memset(meta, 0, sizeof(*meta));
    int sw = GetSystemMetrics(SM_CXSCREEN);
    int sh = GetSystemMetrics(SM_CYSCREEN);
    if (sw <= 8 || sh <= 8) return -1;
    int dw = sw, dh = sh;

    HDC scr = GetDC(NULL);
    if (!scr) return -1;
    int sys_dpi = GetDeviceCaps(scr, LOGPIXELSY);
    HDC mem = CreateCompatibleDC(scr);
    HBITMAP hbm = CreateCompatibleBitmap(scr, dw, dh);
    if (!mem || !hbm) {
        if (hbm) DeleteObject(hbm);
        if (mem) DeleteDC(mem);
        ReleaseDC(NULL, scr);
        return -1;
    }
    HGDIOBJ ob = SelectObject(mem, hbm);
    BitBlt(mem, 0, 0, dw, dh, scr, 0, 0, SRCCOPY | CAPTUREBLT);

    if (meta) {
        meta->width = dw;
        meta->height = dh;
        meta->dpi = sys_dpi > 0 ? sys_dpi : 96;
        /* Compute perceptual dHash on the clean desktop BEFORE cursor and Set-of-Mark overlays */
        meta->dhash64 = compute_memdc_dhash64(mem, dw, dh);
        HWND fg_cap = GetForegroundWindow();
        if (fg_cap) {
            get_win_title_u8(fg_cap, meta->fg_window, sizeof(meta->fg_window));
            HMODULE u32 = GetModuleHandleA("user32.dll");
            if (u32) {
                typedef UINT (WINAPI *GetDpiForWinFn)(HWND);
                GetDpiForWinFn pfn = (GetDpiForWinFn)(void *)GetProcAddress(u32, "GetDpiForWindow");
                if (pfn) {
                    UINT wd = pfn(fg_cap);
                    if (wd > 0) meta->dpi = (int)wd;
                }
            }
        }
    }

    /* Draw live mouse cursor onto capture */
    {
        CURSORINFO ci;
        memset(&ci, 0, sizeof(ci));
        ci.cbSize = sizeof(ci);
        if (GetCursorInfo(&ci) && (ci.flags & CURSOR_SHOWING) && ci.hCursor) {
            ICONINFO ii;
            memset(&ii, 0, sizeof(ii));
            if (GetIconInfo(ci.hCursor, &ii)) {
                DrawIconEx(mem, ci.ptScreenPos.x - (int)ii.xHotspot,
                           ci.ptScreenPos.y - (int)ii.yHotspot,
                           ci.hCursor, 0, 0, 0, NULL, DI_NORMAL);
                if (ii.hbmMask) DeleteObject(ii.hbmMask);
                if (ii.hbmColor) DeleteObject(ii.hbmColor);
            }
        }
    }

    /* Draw Set-of-Mark numbered boxes for cached interactive elements on current foreground window */
    {
        HWND fg_som = GetForegroundWindow();
        if (fg_som && fg_som == g_ui_obs_hwnd && g_ui_cache_count > 0) {
            HBRUSH br_box = CreateSolidBrush(RGB(255, 200, 40));
            HBRUSH br_tag = CreateSolidBrush(RGB(20, 18, 28));
            HFONT hf = CreateFontA(13, 0, 0, 0, FW_BOLD, FALSE, FALSE, FALSE,
                                   DEFAULT_CHARSET, OUT_DEFAULT_PRECIS, CLIP_DEFAULT_PRECIS,
                                   CLEARTYPE_QUALITY, DEFAULT_PITCH | FF_SWISS, "Segoe UI");
            HGDIOBJ old_f = hf ? SelectObject(mem, hf) : NULL;
            SetBkMode(mem, TRANSPARENT);
            SetTextColor(mem, RGB(255, 220, 80));
            int drawn = 0;
            EnterCriticalSection(&g_ui_cache_cs);
            for (int i = 0; i < g_ui_cache_count && drawn < 40; ++i) {
                if (!g_ui_cache[i].interactive) continue;
                RECT er = { g_ui_cache[i].left, g_ui_cache[i].top, g_ui_cache[i].right, g_ui_cache[i].bottom };
                if (er.right <= 0 || er.bottom <= 0 || er.left >= dw || er.top >= dh) continue;
                if (er.right - er.left < 6 || er.bottom - er.top < 6) continue;
                if (br_box) FrameRect(mem, &er, br_box);
                RECT tr = { er.left, er.top > 15 ? er.top - 15 : er.top, er.left + 40, (er.top > 15 ? er.top : er.top + 15) };
                if (br_tag) FillRect(mem, &tr, br_tag);
                DrawTextA(mem, g_ui_cache[i].id, -1, &tr, DT_CENTER | DT_VCENTER | DT_SINGLELINE | DT_NOPREFIX);
                drawn++;
            }
            LeaveCriticalSection(&g_ui_cache_cs);
            if (old_f) SelectObject(mem, old_f);
            if (hf) DeleteObject(hf);
            if (br_tag) DeleteObject(br_tag);
            if (br_box) DeleteObject(br_box);
        }
    }

    SelectObject(mem, ob);
    DeleteDC(mem);
    ReleaseDC(NULL, scr);

    int rc = -1;
    GpImage *gimg = NULL;
    if (g.gp.CreateBitmapFromHBITMAP && g.gp.CreateBitmapFromHBITMAP(hbm, NULL, &gimg) == 0 && gimg) {
        static const GUID jpg_clsid = { 0x557cf401, 0x1a04, 0x11d3, { 0x9a, 0x73, 0x00, 0x00, 0xf8, 0x1e, 0xf3, 0x2e } };
        static const GUID enc_quality = { 0x1d5be4b5, 0xfa4a, 0x452d, { 0x9c, 0xdd, 0x5d, 0xb3, 0x51, 0x05, 0xe7, 0xeb } };
        wchar_t tdir[MAX_PATH], tpath[MAX_PATH];
        GetTempPathW(MAX_PATH, tdir);
        _snwprintf(tpath, MAX_PATH, L"%slila_obs.jpg", tdir);

        typedef struct {
            GUID  Guid;
            ULONG NumberOfValues;
            ULONG Type;
            void *Value;
        } GdipEncParam;
        typedef struct {
            UINT Count;
            GdipEncParam Parameter[1];
        } GdipEncParams;

        static const ULONG qualities[3] = { 75, 55, 38 };
        for (int qi = 0; qi < 3 && rc != 0; ++qi) {
            ULONG qval = qualities[qi];
            GdipEncParams ep;
            ep.Count = 1;
            ep.Parameter[0].Guid = enc_quality;
            ep.Parameter[0].NumberOfValues = 1;
            ep.Parameter[0].Type = 4; /* EncoderParameterValueTypeLong */
            ep.Parameter[0].Value = &qval;
            if (g.gp.SaveImageToFile(gimg, tpath, &jpg_clsid, &ep) == 0) {
                FILE *pf = _wfopen(tpath, L"rb");
                if (pf) {
                    fseek(pf, 0, SEEK_END);
                    long sz = ftell(pf);
                    fseek(pf, 0, SEEK_SET);
                    if (sz > 0 && sz < 720000) {
                        size_t out_len = ((size_t)sz + 2) / 3 * 4;
                        if (out_len + 1 <= cap) {
                            uint8_t *raw = (uint8_t *)malloc((size_t)sz);
                            if (raw && fread(raw, 1, (size_t)sz, pf) == (size_t)sz) {
                                static const char b64[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
                                size_t j = 0;
                                for (long k = 0; k < sz; k += 3) {
                                    uint32_t v = ((uint32_t)raw[k] << 16) |
                                                 ((k + 1 < sz) ? ((uint32_t)raw[k + 1] << 8) : 0u) |
                                                 ((k + 2 < sz) ? (uint32_t)raw[k + 2] : 0u);
                                    out[j++] = b64[(v >> 18) & 63];
                                    out[j++] = b64[(v >> 12) & 63];
                                    out[j++] = (k + 1 < sz) ? b64[(v >> 6) & 63] : '=';
                                    out[j++] = (k + 2 < sz) ? b64[v & 63] : '=';
                                }
                                out[j] = '\0';
                                rc = 0;
                            }
                            free(raw);
                        }
                    }
                    fclose(pf);
                }
                DeleteFileW(tpath);
            }
        }
        g.gp.DisposeImage(gimg);
    }
    DeleteObject(hbm);
    return rc;
}

static int capture_screen_jpeg_b64(char *out, size_t cap) {
    return capture_screen_jpeg_b64_ex(out, cap, NULL);
}

static int duplex_send_raw(const char *buf, size_t len) {
    if (!buf || len == 0) return -1;
    int rc = -1;
    EnterCriticalSection(&g.duplex_lock);
    if (g.duplex_sock != INVALID_SOCKET && InterlockedCompareExchange(&g.duplex_connected, 1, 1) == 1) {
        size_t off = 0;
        rc = 0;
        while (off < len) {
            int n = send(g.duplex_sock, buf + off, (int)(len - off), 0);
            if (n <= 0) {
                rc = -1;
                break;
            }
            off += (size_t)n;
        }
    }
    LeaveCriticalSection(&g.duplex_lock);
    return rc;
}

static int duplex_send_frame(const char *b64) {
    if (!b64 || !b64[0]) return -1;
    if (InterlockedCompareExchange(&g.duplex_connected, 1, 1) != 1) return -1;
    size_t blen = strlen(b64);
    char *line = (char *)malloc(blen + 16);
    if (!line) return -1;
    int n = snprintf(line, blen + 16, "FRAME %s\n", b64);
    int rc = (n > 0) ? duplex_send_raw(line, (size_t)n) : -1;
    free(line);
    return rc;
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
    if (rc == 0) {
        char epath[64];
        snprintf(epath, sizeof(epath), "/events?since=%llu", (unsigned long long)g.last_event_cursor);
        char *ev_resp = (char *)calloc(1, 4096);
        if (ev_resp) {
            if (lila_http_json("GET", epath, NULL, ev_resp, 4096) == 0 && strstr(ev_resp, "\"seq\":")) {
                PostMessageW(g.hwnd_main, WM_LILA_BG_EVENT, 0, (LPARAM)ev_resp);
            } else {
                free(ev_resp);
            }
        }
    }
    return 0;
}

typedef struct {
    uint64_t seq;
    int      ok;
    char     evidence[512];
} AckWorkerArg;

static DWORD WINAPI ack_worker_fn(LPVOID arg) {
    AckWorkerArg *a = (AckWorkerArg *)arg;
    if (a) {
        char eev[768] = {0};
        size_t o = 0;
        for (size_t i = 0; a->evidence[i] && o + 2 < sizeof(eev); ++i) {
            unsigned char c = (unsigned char)a->evidence[i];
            if (c == '"' || c == '\\') { eev[o++] = '\\'; eev[o++] = (char)c; }
            else if (c >= 0x20) eev[o++] = (char)c;
        }
        eev[o] = '\0';
        char body[1024], resp[256];
        snprintf(body, sizeof(body), "{\"seq\":%llu,\"ok\":%s,\"evidence\":\"%s\"}",
                 (unsigned long long)a->seq, a->ok ? "true" : "false", eev);
        (void)lila_http_json("POST", "/events/ack", body, resp, sizeof(resp));
        free(a);
    }
    return 0;
}

static void post_event_ack(uint64_t seq, int ok, const char *evidence) {
    if (seq == 0) return;
    AckWorkerArg *a = (AckWorkerArg *)calloc(1, sizeof(AckWorkerArg));
    if (!a) return;
    a->seq = seq;
    a->ok = ok ? 1 : 0;
    snprintf(a->evidence, sizeof(a->evidence), "%s", evidence ? evidence : "");
    HANDLE th = CreateThread(NULL, 0, ack_worker_fn, a, 0, NULL);
    if (th) CloseHandle(th);
    else free(a);
}

static void push_screen_frame_now(const char *reason) {
    char *b64 = (char *)malloc(1048576);
    if (!b64) return;
    LilaCaptureMeta meta;
    if (capture_screen_jpeg_b64_ex(b64, 1048576, &meta) == 0) {
        g.last_frame_push_ms = lila_hal_now_ms();
        char esc_fg[512] = {0};
        json_escape_str(meta.fg_window, esc_fg, sizeof(esc_fg));
        if (duplex_send_frame(b64) != 0) {
            char raw_ev[256] = {0}, esc_ev[512] = {0};
            snprintf(raw_ev, sizeof(raw_ev), "%s:%s", reason ? reason : "frame_push", meta.fg_window);
            json_escape_str(raw_ev, esc_ev, sizeof(esc_ev));
            size_t blen = strlen(b64);
            char *body = (char *)calloc(1, blen + 1536);
            if (body) {
                snprintf(body, blen + 1536,
                         "{\"seq\":0,\"image_base64\":\"%s\",\"evidence\":\"%s\","
                         "\"width\":%d,\"height\":%d,\"dpi\":%d,\"dhash64\":\"%016llx\",\"fg_window\":\"%s\"}",
                         b64, esc_ev, meta.width, meta.height, meta.dpi,
                         (unsigned long long)meta.dhash64, esc_fg);
                char resp[256];
                (void)lila_http_json("POST", "/screen/frame", body, resp, sizeof(resp));
                free(body);
            }
        } else {
            char mbody[1024];
            snprintf(mbody, sizeof(mbody),
                     "{\"meta_only\":true,\"width\":%d,\"height\":%d,\"dpi\":%d,"
                     "\"dhash64\":\"%016llx\",\"fg_window\":\"%s\"}",
                     meta.width, meta.height, meta.dpi,
                     (unsigned long long)meta.dhash64, esc_fg);
            char resp[128];
            (void)lila_http_json("POST", "/screen/frame", mbody, resp, sizeof(resp));
        }
    }
    free(b64);
}

static DWORD WINAPI push_screen_frame_worker(LPVOID arg) {
    char *reason = (char *)arg;
    push_screen_frame_now(reason ? reason : "post_act");
    free(reason);
    return 0;
}

static void push_screen_frame_async(const char *reason) {
    char *arg = _strdup(reason ? reason : "post_act");
    HANDLE th = CreateThread(NULL, 0, push_screen_frame_worker, arg, 0, NULL);
    if (th) CloseHandle(th);
    else free(arg);
}

typedef struct {
    uint64_t seq;
    char    *b64;
    char     evidence[512];
} ScreenFrameArg;

typedef struct {
    uint64_t seq;
} WebcamArg;

static DWORD WINAPI webcam_capture_worker_fn(LPVOID arg) {
    WebcamArg *wa = (WebcamArg *)arg;
    uint64_t seq = wa ? wa->seq : 0;
    free(wa);

    HMODULE hAvi = LoadLibraryW(L"avicap32.dll");
    if (!hAvi) {
        post_event_ack(seq, 0, "avicap32_unavailable");
        return 0;
    }
    typedef HWND (WINAPI *CapCreateFn)(LPCWSTR, DWORD, int, int, int, int, HWND, int);
    CapCreateFn pCapCreate = (CapCreateFn)(void *)GetProcAddress(hAvi, "capCreateCaptureWindowW");
    if (!pCapCreate) {
        FreeLibrary(hAvi);
        post_event_ack(seq, 0, "capCreateCaptureWindowW_missing");
        return 0;
    }

    HWND hCap = pCapCreate(L"LilaCam", WS_POPUP, 0, 0, 640, 480, NULL, 0);
    if (!hCap) {
        FreeLibrary(hAvi);
        post_event_ack(seq, 0, "webcam_window_failed");
        return 0;
    }

    int captured = 0;
    if (SendMessageW(hCap, WM_USER + 10 /* WM_CAP_DRIVER_CONNECT */, 0, 0)) {
        wchar_t tdir[MAX_PATH], bmp_path[MAX_PATH], jpg_path[MAX_PATH];
        GetTempPathW(MAX_PATH, tdir);
        _snwprintf(bmp_path, MAX_PATH, L"%slila_cam.bmp", tdir);
        _snwprintf(jpg_path, MAX_PATH, L"%slila_cam.jpg", tdir);
        DeleteFileW(bmp_path);
        DeleteFileW(jpg_path);
        (void)SendMessageW(hCap, WM_USER + 60 /* WM_CAP_GRAB_FRAME */, 0, 0);
        if (SendMessageW(hCap, WM_USER + 25 /* WM_CAP_SAVEDIB */, 0, (LPARAM)bmp_path)) {
            HBITMAP hbm = (HBITMAP)LoadImageW(NULL, bmp_path, IMAGE_BITMAP, 640, 480, LR_LOADFROMFILE);
            if (hbm) {
                GpImage *gimg = NULL;
                if (g.gp.CreateBitmapFromHBITMAP && g.gp.CreateBitmapFromHBITMAP(hbm, NULL, &gimg) == 0 && gimg) {
                    static const GUID jpg_clsid = { 0x557cf401, 0x1a04, 0x11d3, { 0x9a, 0x73, 0x00, 0x00, 0xf8, 0x1e, 0xf3, 0x2e } };
                    if (g.gp.SaveImageToFile(gimg, jpg_path, &jpg_clsid, NULL) == 0) {
                        FILE *jf = _wfopen(jpg_path, L"rb");
                        if (jf) {
                            fseek(jf, 0, SEEK_END);
                            long sz = ftell(jf);
                            fseek(jf, 0, SEEK_SET);
                            if (sz > 0 && sz < 220000) {
                                uint8_t *raw = (uint8_t *)malloc((size_t)sz);
                                if (raw && fread(raw, 1, (size_t)sz, jf) == (size_t)sz) {
                                    static const char b64[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
                                    size_t out_len = ((size_t)sz + 2) / 3 * 4;
                                    char *enc = (char *)malloc(out_len + 1);
                                    if (enc) {
                                        size_t j = 0;
                                        for (long k = 0; k < sz; k += 3) {
                                            uint32_t v = ((uint32_t)raw[k] << 16) |
                                                         ((k + 1 < sz) ? ((uint32_t)raw[k + 1] << 8) : 0u) |
                                                         ((k + 2 < sz) ? (uint32_t)raw[k + 2] : 0u);
                                            enc[j++] = b64[(v >> 18) & 63];
                                            enc[j++] = b64[(v >> 12) & 63];
                                            enc[j++] = (k + 1 < sz) ? b64[(v >> 6) & 63] : '=';
                                            enc[j++] = (k + 2 < sz) ? b64[v & 63] : '=';
                                        }
                                        enc[j] = '\0';
                                        char *body = (char *)calloc(1, j + 512);
                                        if (body) {
                                            snprintf(body, j + 512,
                                                     "{\"seq\":%llu,\"image_base64\":\"%s\",\"evidence\":\"local_webcam_external_eye\"}",
                                                     (unsigned long long)seq, enc);
                                            char resp[256] = {0};
                                            if (lila_http_json("POST", "/screen/frame", body, resp, sizeof(resp)) == 0) {
                                                captured = 1;
                                            }
                                            free(body);
                                        }
                                        free(enc);
                                    }
                                }
                                free(raw);
                            }
                            fclose(jf);
                        }
                        DeleteFileW(jpg_path);
                    }
                    g.gp.DisposeImage(gimg);
                }
                DeleteObject(hbm);
            }
            DeleteFileW(bmp_path);
        }
        (void)SendMessageW(hCap, WM_USER + 11 /* WM_CAP_DRIVER_DISCONNECT */, 0, 0);
    }
    DestroyWindow(hCap);
    FreeLibrary(hAvi);
    post_event_ack(seq, captured, captured ? "local_webcam_captured" : "no_local_webcam_detected");
    return 0;
}

static DWORD WINAPI screen_frame_worker_fn(LPVOID arg) {
    ScreenFrameArg *a = (ScreenFrameArg *)arg;
    if (a) {
        size_t blen = a->b64 ? strlen(a->b64) : 0;
        char *body = (char *)calloc(1, blen + 1024);
        if (body) {
            snprintf(body, blen + 1024,
                     "{\"seq\":%llu,\"image_base64\":\"%s\",\"evidence\":\"%s\"}",
                     (unsigned long long)a->seq, a->b64 ? a->b64 : "", a->evidence);
            char resp[256];
            (void)lila_http_json("POST", "/screen/frame", body, resp, sizeof(resp));
            free(body);
        }
        free(a->b64);
        free(a);
    }
    return 0;
}

typedef struct {
    uint64_t seq;
    char     target[128];
} UiTreeArg;

typedef struct {
    char  *buf;
    size_t cap;
    size_t len;
    int    count;
} Win32TreeCtx;

static BOOL CALLBACK win32_ui_tree_enum_cb(HWND hwnd, LPARAM lp) {
    Win32TreeCtx *ctx = (Win32TreeCtx *)lp;
    if (!ctx || ctx->len + 320 >= ctx->cap || ctx->count >= 48) return FALSE;
    if (!IsWindowVisible(hwnd)) return TRUE;

    wchar_t wtext[128] = {0}, wcls[64] = {0};
    GetWindowTextW(hwnd, wtext, 128);
    GetClassNameW(hwnd, wcls, 64);
    if (!wtext[0] && !wcls[0]) return TRUE;

    RECT rc;
    if (!GetWindowRect(hwnd, &rc)) return TRUE;
    int w = rc.right - rc.left;
    int h = rc.bottom - rc.top;
    if (w <= 0 || h <= 0) return TRUE;

    char u8name[256] = {0}, u8role[128] = {0}, ename[512] = {0}, erole[256] = {0};
    WideCharToMultiByte(CP_UTF8, 0, wtext, -1, u8name, sizeof(u8name), NULL, NULL);
    WideCharToMultiByte(CP_UTF8, 0, wcls, -1, u8role, sizeof(u8role), NULL, NULL);
    if (!u8name[0]) return TRUE;

    json_escape_str(u8role, erole, sizeof(erole));
    json_escape_str(u8name, ename, sizeof(ename));
    int n = snprintf(ctx->buf + ctx->len, ctx->cap - ctx->len,
                     "%s{\"role\":\"%s\",\"name\":\"%s\",\"x\":%d,\"y\":%d,\"w\":%d,\"h\":%d}",
                     ctx->count > 0 ? "," : "",
                     erole[0] ? erole : "Control", ename,
                     (int)rc.left, (int)rc.top, w, h);
    if (n > 0 && ctx->len + (size_t)n < ctx->cap) {
        ctx->len += (size_t)n;
        ctx->count++;
    }
    return TRUE;
}

typedef struct {
    wchar_t needle[128];
    HWND    found;
} FindTreeWinCtx;

static BOOL CALLBACK find_tree_win_cb(HWND hwnd, LPARAM lp) {
    FindTreeWinCtx *ctx = (FindTreeWinCtx *)lp;
    if (!IsWindowVisible(hwnd) || hwnd == g.hwnd_main || hwnd == g.hwnd_drawer ||
        hwnd == g.hwnd_peek || hwnd == g.hwnd_backdrop) return TRUE;
    wchar_t title[256] = {0};
    if (GetWindowTextW(hwnd, title, 256) <= 0) return TRUE;
    if (wcsstr(title, ctx->needle) != NULL) {
        ctx->found = hwnd;
        return FALSE;
    }
    return TRUE;
}

static void ui_cache_init_once(void) {
    if (InterlockedCompareExchange(&g_ui_cache_cs_init, 1, 0) == 0) {
        InitializeCriticalSection(&g_ui_cache_cs);
    }
}

static uint64_t ui_cache_reset_for(HWND hwnd) {
    ui_cache_init_once();
    EnterCriticalSection(&g_ui_cache_cs);
    g_ui_cache_count = 0;
    g_ui_obs_seq++;
    if (g_ui_obs_seq == 0) g_ui_obs_seq = 1;
    g_ui_obs_hwnd = hwnd;
    uint64_t seq = g_ui_obs_seq;
    LeaveCriticalSection(&g_ui_cache_cs);
    return seq;
}

static void ui_cache_add(uint64_t obs_id, HWND hwnd, const char *id,
                         int left, int top, int right, int bottom, int interactive,
                         const LONG *runtime_id, int runtime_id_count,
                         int invoke_available, int scroll_available) {
    ui_cache_init_once();
    EnterCriticalSection(&g_ui_cache_cs);
    if (g_ui_cache_count < 128) {
        UiElemCacheEntry *e = &g_ui_cache[g_ui_cache_count];
        e->obs_id = obs_id;
        e->hwnd = hwnd;
        snprintf(e->id, 16, "%s", id);
        e->left = left; e->top = top; e->right = right; e->bottom = bottom;
        e->cx = left + (right - left) / 2;
        e->cy = top + (bottom - top) / 2;
        e->interactive = interactive;
        e->runtime_id_count = (runtime_id_count > 16) ? 16 : runtime_id_count;
        if (e->runtime_id_count > 0 && runtime_id) {
            memcpy(e->runtime_id, runtime_id, sizeof(LONG) * (size_t)e->runtime_id_count);
        }
        e->invoke_available = invoke_available;
        e->scroll_available = scroll_available;
        g_ui_cache_count++;
    }
    LeaveCriticalSection(&g_ui_cache_cs);
}

static int ui_cache_lookup(const char *ref, int *out_cx, int *out_cy, uint64_t *out_obs,
                           char *out_err, size_t err_cap) {
    ui_cache_init_once();
    uint64_t want_obs = 0;
    const char *id = ref ? ref : "";
    if (strncmp(id, "obs", 3) == 0) {
        const char *col = strchr(id, ':');
        if (col) {
            want_obs = (uint64_t)strtoull(id + 3, NULL, 10);
            id = col + 1;
        }
    }
    HWND fg = GetForegroundWindow();
    EnterCriticalSection(&g_ui_cache_cs);
    if (want_obs > 0 && want_obs != g_ui_obs_seq) {
        LeaveCriticalSection(&g_ui_cache_cs);
        if (out_err) snprintf(out_err, err_cap, "stale_element_ref: obs=%llu != current=%llu",
                              (unsigned long long)want_obs, (unsigned long long)g_ui_obs_seq);
        return 0;
    }
    if (g_ui_obs_hwnd && fg && g_ui_obs_hwnd != fg) {
        LeaveCriticalSection(&g_ui_cache_cs);
        if (out_err) snprintf(out_err, err_cap, "stale_element_ref: foreground window changed — call ui_tree again");
        return 0;
    }
    int found = 0;
    for (int i = 0; i < g_ui_cache_count; ++i) {
        if (strcmp(g_ui_cache[i].id, id) == 0) {
            if (out_cx) *out_cx = g_ui_cache[i].cx;
            if (out_cy) *out_cy = g_ui_cache[i].cy;
            if (out_obs) *out_obs = g_ui_cache[i].obs_id;
            found = 1;
            break;
        }
    }
    LeaveCriticalSection(&g_ui_cache_cs);
    if (!found && out_err) snprintf(out_err, err_cap, "element_id_not_found: %s", id);
    return found;
}

static int ui_cache_lookup_runtime(const char *ref, LONG out_runtime_id[16],
                                   int *out_count, int *out_invoke, int *out_scroll,
                                   HWND *out_hwnd, POINT *out_center,
                                   char *out_err, size_t err_cap) {
    ui_cache_init_once();
    uint64_t want_obs = 0;
    const char *id = ref ? ref : "";
    if (strncmp(id, "obs", 3) == 0) {
        const char *col = strchr(id, ':');
        if (col) {
            want_obs = (uint64_t)strtoull(id + 3, NULL, 10);
            id = col + 1;
        }
    }
    HWND fg = GetForegroundWindow();
    int found = 0;
    EnterCriticalSection(&g_ui_cache_cs);
    if ((want_obs > 0 && want_obs != g_ui_obs_seq) ||
        (g_ui_obs_hwnd && fg != g_ui_obs_hwnd)) {
        LeaveCriticalSection(&g_ui_cache_cs);
        if (out_err) snprintf(out_err, err_cap, "stale_element_ref: UIA snapshot or foreground window changed; call ui_tree again");
        return 0;
    }
    for (int i = 0; i < g_ui_cache_count; ++i) {
        UiElemCacheEntry *e = &g_ui_cache[i];
        if (strcmp(e->id, id) != 0) continue;
        if (e->runtime_id_count <= 0) {
            if (out_err) snprintf(out_err, err_cap, "uia_runtime_id_unavailable: use coordinate fallback only after a fresh tree");
            break;
        }
        if (out_runtime_id) memcpy(out_runtime_id, e->runtime_id,
                                   sizeof(LONG) * (size_t)e->runtime_id_count);
        if (out_count) *out_count = e->runtime_id_count;
        if (out_invoke) *out_invoke = e->invoke_available;
        if (out_scroll) *out_scroll = e->scroll_available;
        if (out_hwnd) *out_hwnd = e->hwnd;
        if (out_center) {
            out_center->x = e->cx;
            out_center->y = e->cy;
        }
        found = 1;
        break;
    }
    LeaveCriticalSection(&g_ui_cache_cs);
    if (!found && out_err && !out_err[0]) snprintf(out_err, err_cap, "element_id_not_found: %s", id);
    return found;
}

static int uia_is_interactive_role(CONTROLTYPEID ct) {
    switch (ct) {
        case UIA_ButtonControlTypeId:
        case UIA_EditControlTypeId:
        case UIA_TabItemControlTypeId:
        case UIA_MenuItemControlTypeId:
        case UIA_HyperlinkControlTypeId:
        case UIA_ListItemControlTypeId:
        case UIA_TreeItemControlTypeId:
        case UIA_CheckBoxControlTypeId:
        case UIA_ComboBoxControlTypeId:
            return 1;
        default:
            return 0;
    }
}

static const char *uia_role_name(CONTROLTYPEID ct) {
    switch (ct) {
        case UIA_ButtonControlTypeId:    return "Button";
        case UIA_EditControlTypeId:      return "Edit";
        case UIA_TabItemControlTypeId:   return "TabItem";
        case UIA_MenuItemControlTypeId:  return "MenuItem";
        case UIA_HyperlinkControlTypeId: return "Hyperlink";
        case UIA_ListItemControlTypeId:  return "ListItem";
        case UIA_TreeItemControlTypeId:  return "TreeItem";
        case UIA_CheckBoxControlTypeId:  return "CheckBox";
        case UIA_ComboBoxControlTypeId:  return "ComboBox";
        case UIA_TextControlTypeId:      return "Text";
        case UIA_WindowControlTypeId:    return "Window";
        case UIA_DocumentControlTypeId:  return "Document";
        case UIA_PaneControlTypeId:      return "Pane";
        default:                         return "Control";
    }
}

static int win32_ui_tree_uia_inproc(HWND target_hwnd, char *out_elems, size_t out_cap) {
    if (!target_hwnd || !out_elems || out_cap < 32) return 0;
    out_elems[0] = '\0';
    uint64_t obs_id = ui_cache_reset_for(target_hwnd);

    HRESULT hr_co = CoInitializeEx(NULL, COINIT_APARTMENTTHREADED);
    IUIAutomation *uia = NULL;
    IUIAutomationElement *root = NULL;
    IUIAutomationCondition *cond = NULL;
    IUIAutomationElementArray *arr = NULL;
    int added = 0;

    if (FAILED(CoCreateInstance(&CLSID_CUIAutomation, NULL, CLSCTX_INPROC_SERVER,
                                &IID_IUIAutomation, (void **)&uia)) || !uia) {
        if (SUCCEEDED(hr_co)) CoUninitialize();
        return 0;
    }
    if (FAILED(IUIAutomation_ElementFromHandle(uia, (UIA_HWND)target_hwnd, &root)) || !root) {
        IUIAutomation_Release(uia);
        if (SUCCEEDED(hr_co)) CoUninitialize();
        return 0;
    }

    VARIANT v;
    VariantInit(&v);
    v.vt = VT_BOOL;
    v.boolVal = VARIANT_FALSE;
    if (FAILED(IUIAutomation_CreatePropertyCondition(uia, UIA_IsOffscreenPropertyId, v, &cond)) || !cond) {
        (void)IUIAutomation_CreateTrueCondition(uia, &cond);
    }

    typedef struct {
        CONTROLTYPEID ct;
        RECT rc;
        char enm[160];
        int interactive;
        LONG runtime_id[16];
        int runtime_id_count;
        int invoke_available;
        int scroll_available;
    } TmpUiaItem;
    TmpUiaItem *items = (TmpUiaItem *)calloc(120, sizeof(TmpUiaItem));
    int n_inter = 0, n_other = 0;

    if (items && cond && SUCCEEDED(IUIAutomationElement_FindAll(root, TreeScope_Descendants, cond, &arr)) && arr) {
        int len = 0;
        (void)IUIAutomationElementArray_get_Length(arr, &len);
        if (len == 0) {
            IUIAutomationElementArray_Release(arr);
            arr = NULL;
            HWND core = FindWindowExW(target_hwnd, NULL, L"Windows.UI.Core.CoreWindow", NULL);
            if (core) {
                IUIAutomationElement *croot = NULL;
                if (SUCCEEDED(IUIAutomation_ElementFromHandle(uia, (UIA_HWND)core, &croot)) && croot) {
                    IUIAutomationElement_Release(root);
                    root = croot;
                    (void)IUIAutomationElement_FindAll(root, TreeScope_Descendants, cond, &arr);
                    if (arr) (void)IUIAutomationElementArray_get_Length(arr, &len);
                }
            }
            if (!arr || len == 0) {
                if (arr) { IUIAutomationElementArray_Release(arr); arr = NULL; }
                IUIAutomationCondition *tcond = NULL;
                if (SUCCEEDED(IUIAutomation_CreateTrueCondition(uia, &tcond)) && tcond) {
                    (void)IUIAutomationElement_FindAll(root, TreeScope_Descendants, tcond, &arr);
                    IUIAutomationCondition_Release(tcond);
                }
            }
        }
    }
    if (items && arr) {
        int len = 0;
        if (SUCCEEDED(IUIAutomationElementArray_get_Length(arr, &len))) {
            TmpUiaItem others[32];
            for (int i = 0; i < len && n_inter < 90; ++i) {
                IUIAutomationElement *el = NULL;
                if (FAILED(IUIAutomationElementArray_GetElement(arr, i, &el)) || !el) continue;

                BOOL is_en = TRUE;
                (void)IUIAutomationElement_get_CurrentIsEnabled(el, &is_en);
                if (!is_en) { IUIAutomationElement_Release(el); continue; }

                BSTR bname = NULL;
                RECT rc = {0};
                CONTROLTYPEID ct = 0;
                HRESULT hn = IUIAutomationElement_get_CurrentName(el, &bname);
                HRESULT hr = IUIAutomationElement_get_CurrentBoundingRectangle(el, &rc);
                (void)IUIAutomationElement_get_CurrentControlType(el, &ct);

                LONG runtime_values[16] = {0};
                int runtime_count = 0;
                SAFEARRAY *runtime_array = NULL;
                if (SUCCEEDED(IUIAutomationElement_GetRuntimeId(el, &runtime_array)) && runtime_array) {
                    LONG lb = 0, ub = -1;
                    if (SafeArrayGetDim(runtime_array) == 1 &&
                        SUCCEEDED(SafeArrayGetLBound(runtime_array, 1, &lb)) &&
                        SUCCEEDED(SafeArrayGetUBound(runtime_array, 1, &ub)) && ub >= lb) {
                        LONG *rid_data = NULL;
                        if (SUCCEEDED(SafeArrayAccessData(runtime_array, (void **)&rid_data)) && rid_data) {
                            LONG rid_len = ub - lb + 1;
                            if (rid_len > 16) rid_len = 16;
                            if (rid_len > 0) {
                                memcpy(runtime_values, rid_data, sizeof(LONG) * (size_t)rid_len);
                                runtime_count = (int)rid_len;
                            }
                            (void)SafeArrayUnaccessData(runtime_array);
                        }
                    }
                    SafeArrayDestroy(runtime_array);
                }
                int invoke_available = 0, scroll_available = 0;
                IUnknown *pattern_unknown = NULL;
                if (SUCCEEDED(IUIAutomationElement_GetCurrentPattern(el, UIA_InvokePatternId, &pattern_unknown)) && pattern_unknown) {
                    invoke_available = 1;
                    IUnknown_Release(pattern_unknown);
                    pattern_unknown = NULL;
                }
                if (SUCCEEDED(IUIAutomationElement_GetCurrentPattern(el, UIA_ScrollPatternId, &pattern_unknown)) && pattern_unknown) {
                    scroll_available = 1;
                    IUnknown_Release(pattern_unknown);
                    pattern_unknown = NULL;
                }

                int rw = rc.right - rc.left;
                int rh = rc.bottom - rc.top;
                if (SUCCEEDED(hn) && bname && bname[0] && SUCCEEDED(hr) && rw > 0 && rh > 0) {
                    char nm[160] = {0}, enm[160] = {0};
                    WideCharToMultiByte(CP_UTF8, 0, bname, -1, nm, sizeof(nm), NULL, NULL);
                    json_escape_str(nm, enm, sizeof(enm));
                    if (enm[0]) {
                        int inter = uia_is_interactive_role(ct);
                        if (inter) {
                            items[n_inter].ct = ct;
                            items[n_inter].rc = rc;
                            snprintf(items[n_inter].enm, sizeof(items[0].enm), "%s", enm);
                            items[n_inter].interactive = 1;
                            memcpy(items[n_inter].runtime_id, runtime_values, sizeof(runtime_values));
                            items[n_inter].runtime_id_count = runtime_count;
                            items[n_inter].invoke_available = invoke_available;
                            items[n_inter].scroll_available = scroll_available;
                            n_inter++;
                        } else if (n_other < 30) {
                            others[n_other].ct = ct;
                            others[n_other].rc = rc;
                            snprintf(others[n_other].enm, sizeof(others[0].enm), "%s", enm);
                            others[n_other].interactive = 0;
                            memcpy(others[n_other].runtime_id, runtime_values, sizeof(runtime_values));
                            others[n_other].runtime_id_count = runtime_count;
                            others[n_other].invoke_available = invoke_available;
                            others[n_other].scroll_available = scroll_available;
                            n_other++;
                        }
                    }
                }
                if (bname) SysFreeString(bname);
                IUIAutomationElement_Release(el);
            }
            for (int oi = 0; oi < n_other && n_inter < 120; ++oi) {
                items[n_inter++] = others[oi];
            }
            size_t pos = 0;
            out_elems[pos++] = '[';
            for (int i = 0; i < n_inter && pos + 240 < out_cap; ++i) {
                char eid[16];
                added++;
                snprintf(eid, sizeof(eid), "el_%d", added);
                int rw = items[i].rc.right - items[i].rc.left;
                int rh = items[i].rc.bottom - items[i].rc.top;
                ui_cache_add(obs_id, target_hwnd, eid,
                             (int)items[i].rc.left, (int)items[i].rc.top,
                             (int)items[i].rc.right, (int)items[i].rc.bottom, items[i].interactive,
                             items[i].runtime_id, items[i].runtime_id_count,
                             items[i].invoke_available, items[i].scroll_available);
                int n = snprintf(out_elems + pos, out_cap - pos - 2,
                                 "%s{\"id\":\"%s\",\"obs\":%llu,\"role\":\"%s\",\"name\":\"%.80s\",\"x\":%d,\"y\":%d,\"w\":%d,\"h\":%d,\"invoke\":%s,\"scroll\":%s}",
                                 (added > 1) ? "," : "", eid, (unsigned long long)obs_id,
                                 uia_role_name(items[i].ct), items[i].enm,
                                 (int)items[i].rc.left, (int)items[i].rc.top, rw, rh,
                                 items[i].invoke_available ? "true" : "false",
                                 items[i].scroll_available ? "true" : "false");
                if (n > 0) pos += (size_t)n;
            }
            out_elems[pos++] = ']';
            out_elems[pos] = '\0';
        }
        IUIAutomationElementArray_Release(arr);
    }
    free(items);

    if (cond) IUIAutomationCondition_Release(cond);
    IUIAutomationElement_Release(root);
    IUIAutomation_Release(uia);
    if (SUCCEEDED(hr_co)) CoUninitialize();

    if (added == 0) {
        out_elems[0] = '\0';
        return 0;
    }
    return 1;
}

static void get_win_title_u8(HWND h, char *out, size_t cap);

static DWORD WINAPI ui_tree_worker_fn(LPVOID arg) {
    UiTreeArg *a = (UiTreeArg *)arg;
    if (!a) return 0;

    HWND target = GetForegroundWindow();
    if (a->target[0] && strcmp(a->target, "foreground") != 0 &&
        strcmp(a->target, "full") != 0 && strcmp(a->target, "uia") != 0) {
        FindTreeWinCtx fc;
        memset(&fc, 0, sizeof(fc));
        MultiByteToWideChar(CP_UTF8, 0, a->target, -1, fc.needle, 128);
        EnumWindows(find_tree_win_cb, (LPARAM)&fc);
        if (fc.found) target = fc.found;
    }

    char fg_title[128] = {0}, efg[256] = {0};
    get_win_title_u8(target, fg_title, sizeof(fg_title));
    json_escape_str(fg_title, efg, sizeof(efg));

    char *elems = (char *)calloc(1, 6656);
    char *body  = (char *)calloc(1, 8192);
    if (!elems || !body) {
        free(elems);
        free(body);
        post_event_ack(a->seq, 0, "ui_tree_oom");
        free(a);
        return 0;
    }

    Win32TreeCtx ctx = { elems, 6600, 0, 0 };
    int used_uia = 0;
    char *uia_buf = NULL;
    if (target) {
        uia_buf = (char *)calloc(1, 6656);
        if (uia_buf && win32_ui_tree_uia_inproc(target, uia_buf, 6600)) {
            used_uia = 1;
        } else {
            EnumChildWindows(target, win32_ui_tree_enum_cb, (LPARAM)&ctx);
        }
    }

    if (used_uia && uia_buf && uia_buf[0]) {
        const char *arr_open = (uia_buf[0] == '[') ? "" : "[";
        const char *arr_close = (uia_buf[0] == '[') ? "" : "]";
        snprintf(body, 8000,
                 "{\"seq\":%llu,\"window\":\"%s\",\"source\":\"uia\",\"elements\":%s%s%s,"
                 "\"evidence\":\"ui_tree(uia): %.80s\"}",
                 (unsigned long long)a->seq, efg, arr_open, uia_buf, arr_close, efg);
    } else {
        snprintf(body, 8000,
                 "{\"seq\":%llu,\"window\":\"%s\",\"source\":\"win32\",\"count\":%d,\"elements\":[%s],"
                 "\"evidence\":\"ui_tree(win32): %d elements from %.80s\"}",
                 (unsigned long long)a->seq, efg, ctx.count, elems, ctx.count, efg);
    }

    char resp[256] = {0};
    int hrc = lila_http_json("POST", "/ui/tree", body, resp, sizeof(resp));
    if (hrc != 0) {
        post_event_ack(a->seq, 0, "ui_tree_post_failed");
    }

    free(uia_buf);
    free(elems);
    free(body);
    free(a);
    return 0;
}

#ifndef SP_PROT_TLS1_2_CLIENT
#define SP_PROT_TLS1_2_CLIENT 0x00000800
#endif

typedef struct {
    SOCKET                     sock;
    CredHandle                 cred;
    CtxtHandle                 ctxt;
    SecPkgContext_StreamSizes  sizes;
    int                        has_cred;
    int                        has_ctxt;
    uint8_t                    enc_buf[32768];
    size_t                     enc_len;
    uint8_t                    dec_buf[32768];
    size_t                     dec_pos;
    size_t                     dec_len;
} Win32SseConn;

static int sse_sock_send_all(SOCKET s, const uint8_t *buf, int len) {
    int sent = 0;
    while (sent < len) {
        int n = send(s, (const char *)buf + sent, len - sent, 0);
        if (n <= 0) return -1;
        sent += n;
    }
    return sent;
}

static void sse_conn_close(Win32SseConn *c) {
    if (!c) return;
    if (c->has_ctxt) { DeleteSecurityContext(&c->ctxt); c->has_ctxt = 0; }
    if (c->has_cred) { FreeCredentialsHandle(&c->cred); c->has_cred = 0; }
    if (c->sock != INVALID_SOCKET) { closesocket(c->sock); c->sock = INVALID_SOCKET; }
}

static int sse_conn_connect(Win32SseConn *c, const LilaSchannelAuth *auth, uint16_t port) {
    static int wsa_ready = 0;
    if (!wsa_ready) {
        WSADATA wd;
        if (WSAStartup(MAKEWORD(2, 2), &wd) == 0) wsa_ready = 1;
    }
    memset(c, 0, sizeof(*c));
    c->sock = INVALID_SOCKET;

    SOCKET s = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    if (s == INVALID_SOCKET) return -1;
    DWORD rcv_to = 1500, snd_to = 5000;
    setsockopt(s, SOL_SOCKET, SO_RCVTIMEO, (const char *)&rcv_to, sizeof(rcv_to));
    setsockopt(s, SOL_SOCKET, SO_SNDTIMEO, (const char *)&snd_to, sizeof(snd_to));

    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family      = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port        = htons(port);
    if (connect(s, (struct sockaddr *)&addr, sizeof(addr)) != 0) {
        closesocket(s);
        return -1;
    }
    c->sock = s;

    SCHANNEL_CRED sc;
    memset(&sc, 0, sizeof(sc));
    sc.dwVersion = SCHANNEL_CRED_VERSION;
    sc.grbitEnabledProtocols = SP_PROT_TLS1_2_CLIENT;
    sc.dwFlags = SCH_CRED_MANUAL_CRED_VALIDATION | SCH_CRED_NO_DEFAULT_CREDS | SCH_CRED_NO_SERVERNAME_CHECK;
    PCCERT_CONTEXT cert_arr[1] = { NULL };
    if (auth && auth->client_cert) {
        cert_arr[0] = auth->client_cert;
        sc.cCreds = 1;
        sc.paCred = cert_arr;
    }

    TimeStamp ts;
    if (AcquireCredentialsHandleA(NULL, (SEC_CHAR *)UNISP_NAME_A, SECPKG_CRED_OUTBOUND,
                                  NULL, &sc, NULL, NULL, &c->cred, &ts) != SEC_E_OK) {
        sse_conn_close(c);
        return -1;
    }
    c->has_cred = 1;

    DWORD req_flags = ISC_REQ_SEQUENCE_DETECT | ISC_REQ_REPLAY_DETECT | ISC_REQ_CONFIDENTIALITY |
                      ISC_REQ_EXTENDED_ERROR | ISC_REQ_ALLOCATE_MEMORY | ISC_REQ_STREAM |
                      ISC_REQ_MANUAL_CRED_VALIDATION;
    DWORD out_flags = 0;
    SecBuffer out_b = { 0, SECBUFFER_TOKEN, NULL };
    SecBufferDesc out_d = { SECBUFFER_VERSION, 1, &out_b };

    SECURITY_STATUS st = InitializeSecurityContextA(
        &c->cred, NULL, (SEC_CHAR *)"127.0.0.1", req_flags, 0, 0, NULL, 0,
        &c->ctxt, &out_d, &out_flags, &ts
    );
    if (st != SEC_I_CONTINUE_NEEDED) { sse_conn_close(c); return -1; }
    c->has_ctxt = 1;

    if (out_b.cbBuffer > 0 && out_b.pvBuffer) {
        int wr = sse_sock_send_all(c->sock, (const uint8_t *)out_b.pvBuffer, (int)out_b.cbBuffer);
        FreeContextBuffer(out_b.pvBuffer);
        if (wr < 0) { sse_conn_close(c); return -1; }
    }

    while (st == SEC_I_CONTINUE_NEEDED || st == SEC_E_INCOMPLETE_MESSAGE || st == SEC_I_INCOMPLETE_CREDENTIALS) {
        if (c->enc_len == 0 || st == SEC_E_INCOMPLETE_MESSAGE) {
            if (c->enc_len >= sizeof(c->enc_buf)) { sse_conn_close(c); return -1; }
            int n = recv(c->sock, (char *)c->enc_buf + c->enc_len, (int)(sizeof(c->enc_buf) - c->enc_len), 0);
            if (n <= 0) { sse_conn_close(c); return -1; }
            c->enc_len += (size_t)n;
        }
        SecBuffer in_b[2];
        in_b[0].pvBuffer = c->enc_buf;
        in_b[0].cbBuffer = (unsigned long)c->enc_len;
        in_b[0].BufferType = SECBUFFER_TOKEN;
        in_b[1].pvBuffer = NULL;
        in_b[1].cbBuffer = 0;
        in_b[1].BufferType = SECBUFFER_EMPTY;
        SecBufferDesc in_d = { SECBUFFER_VERSION, 2, in_b };

        out_b.pvBuffer = NULL; out_b.cbBuffer = 0; out_b.BufferType = SECBUFFER_TOKEN;
        st = InitializeSecurityContextA(
            &c->cred, &c->ctxt, (SEC_CHAR *)"127.0.0.1", req_flags, 0, 0, &in_d, 0,
            NULL, &out_d, &out_flags, &ts
        );
        if (st == SEC_E_OK || st == SEC_I_CONTINUE_NEEDED ||
            (FAILED(st) && (out_flags & ISC_RET_EXTENDED_ERROR))) {
            if (out_b.cbBuffer > 0 && out_b.pvBuffer) {
                int wr = sse_sock_send_all(c->sock, (const uint8_t *)out_b.pvBuffer, (int)out_b.cbBuffer);
                FreeContextBuffer(out_b.pvBuffer);
                if (wr < 0) { sse_conn_close(c); return -1; }
            }
        }
        if (st == SEC_E_INCOMPLETE_MESSAGE) continue;
        if (in_b[1].BufferType == SECBUFFER_EXTRA && in_b[1].cbBuffer > 0) {
            memmove(c->enc_buf, c->enc_buf + (c->enc_len - in_b[1].cbBuffer), in_b[1].cbBuffer);
            c->enc_len = in_b[1].cbBuffer;
        } else if (st == SEC_E_OK || st == SEC_I_CONTINUE_NEEDED) {
            c->enc_len = 0;
        }
        if (st == SEC_E_OK) break;
        if (st != SEC_I_CONTINUE_NEEDED && st != SEC_I_INCOMPLETE_CREDENTIALS) {
            sse_conn_close(c);
            return -1;
        }
    }

    if (auth && auth->server_sha256_pin) {
        PCCERT_CONTEXT srv = NULL;
        if (QueryContextAttributesA(&c->ctxt, SECPKG_ATTR_REMOTE_CERT_CONTEXT, &srv) != SEC_E_OK || !srv) {
            sse_conn_close(c);
            return -1;
        }
        uint8_t md[32];
        lila_sha256(srv->pbCertEncoded, srv->cbCertEncoded, md);
        int ok = lila_ct_equal(md, auth->server_sha256_pin, 32);
        CertFreeCertificateContext(srv);
        if (!ok) { sse_conn_close(c); return -1; }
    }

    if (QueryContextAttributesA(&c->ctxt, SECPKG_ATTR_STREAM_SIZES, &c->sizes) != SEC_E_OK) {
        sse_conn_close(c);
        return -1;
    }
    return 0;
}

static int sse_conn_write(Win32SseConn *c, const void *data, size_t len) {
    const uint8_t *p = (const uint8_t *)data;
    size_t max_msg = c->sizes.cbMaximumMessage;
    if (max_msg > 16384) max_msg = 16384;
    uint8_t *frame = (uint8_t *)malloc(c->sizes.cbHeader + max_msg + c->sizes.cbTrailer);
    if (!frame) return -1;

    size_t off = 0;
    while (off < len) {
        size_t chunk = len - off;
        if (chunk > max_msg) chunk = max_msg;
        memcpy(frame + c->sizes.cbHeader, p + off, chunk);

        SecBuffer bufs[4];
        bufs[0].pvBuffer = frame;                            bufs[0].cbBuffer = c->sizes.cbHeader;  bufs[0].BufferType = SECBUFFER_STREAM_HEADER;
        bufs[1].pvBuffer = frame + c->sizes.cbHeader;        bufs[1].cbBuffer = (unsigned long)chunk; bufs[1].BufferType = SECBUFFER_DATA;
        bufs[2].pvBuffer = frame + c->sizes.cbHeader + chunk; bufs[2].cbBuffer = c->sizes.cbTrailer; bufs[2].BufferType = SECBUFFER_STREAM_TRAILER;
        bufs[3].pvBuffer = NULL;                             bufs[3].cbBuffer = 0;                   bufs[3].BufferType = SECBUFFER_EMPTY;
        SecBufferDesc desc = { SECBUFFER_VERSION, 4, bufs };

        if (EncryptMessage(&c->ctxt, 0, &desc, 0) != SEC_E_OK) { free(frame); return -1; }
        int total = (int)(bufs[0].cbBuffer + bufs[1].cbBuffer + bufs[2].cbBuffer);
        if (sse_sock_send_all(c->sock, frame, total) < 0) { free(frame); return -1; }
        off += chunk;
    }
    free(frame);
    return (int)len;
}

static int sse_conn_read(Win32SseConn *c, void *out, size_t cap) {
    if (c->dec_pos < c->dec_len) {
        size_t avail = c->dec_len - c->dec_pos;
        if (avail > cap) avail = cap;
        memcpy(out, c->dec_buf + c->dec_pos, avail);
        c->dec_pos += avail;
        if (c->dec_pos == c->dec_len) c->dec_pos = c->dec_len = 0;
        return (int)avail;
    }
    for (;;) {
        if (c->enc_len > 0) {
            SecBuffer bufs[4];
            bufs[0].pvBuffer = c->enc_buf;
            bufs[0].cbBuffer = (unsigned long)c->enc_len;
            bufs[0].BufferType = SECBUFFER_DATA;
            for (int i = 1; i < 4; ++i) {
                bufs[i].pvBuffer = NULL; bufs[i].cbBuffer = 0; bufs[i].BufferType = SECBUFFER_EMPTY;
            }
            SecBufferDesc desc = { SECBUFFER_VERSION, 4, bufs };
            SECURITY_STATUS st = DecryptMessage(&c->ctxt, &desc, 0, NULL);
            if (st == SEC_E_OK) {
                SecBuffer *data_b = NULL, *extra_b = NULL;
                for (int i = 0; i < 4; ++i) {
                    if (bufs[i].BufferType == SECBUFFER_DATA)  data_b  = &bufs[i];
                    if (bufs[i].BufferType == SECBUFFER_EXTRA) extra_b = &bufs[i];
                }
                size_t got = 0;
                if (data_b && data_b->cbBuffer > 0) {
                    got = data_b->cbBuffer;
                    if (got > sizeof(c->dec_buf)) got = sizeof(c->dec_buf);
                    memcpy(c->dec_buf, data_b->pvBuffer, got);
                    c->dec_pos = 0;
                    c->dec_len = got;
                }
                if (extra_b && extra_b->cbBuffer > 0) {
                    memmove(c->enc_buf, extra_b->pvBuffer, extra_b->cbBuffer);
                    c->enc_len = extra_b->cbBuffer;
                } else {
                    c->enc_len = 0;
                }
                if (got > 0) return sse_conn_read(c, out, cap);
                continue;
            }
            if (st == SEC_I_CONTEXT_EXPIRED) return 0;
            if (st != SEC_E_INCOMPLETE_MESSAGE) return -1;
        }
        if (c->enc_len >= sizeof(c->enc_buf)) return -1;
        int n = recv(c->sock, (char *)c->enc_buf + c->enc_len, (int)(sizeof(c->enc_buf) - c->enc_len), 0);
        if (n == 0) return 0;
        if (n < 0) return (WSAGetLastError() == WSAETIMEDOUT) ? -2 : -1;
        c->enc_len += (size_t)n;
    }
}

static void sse_dispatch_data_line(const char *data_json) {
    while (*data_json == ' ' || *data_json == '\t') ++data_json;
    if (*data_json != '{' || !g.hwnd_main) return;

    if (strstr(data_json, "\"events\":[")) {
        const char *nc = strstr(data_json, "\"next_cursor\":");
        if (nc) {
            uint64_t cval = (uint64_t)strtoull(nc + 14, NULL, 10);
            if (cval > g.last_event_cursor) g.last_event_cursor = cval;
        }
        char *ev_resp = _strdup(data_json);
        if (ev_resp) PostMessageW(g.hwnd_main, WM_LILA_BG_EVENT, 0, (LPARAM)ev_resp);
    } else if (strstr(data_json, "\"seq\":")) {
        const char *sp = strstr(data_json, "\"seq\":");
        uint64_t seq = sp ? (uint64_t)strtoull(sp + 6, NULL, 10) : 0;
        if (seq > g.last_event_cursor) g.last_event_cursor = seq;
        size_t len = strlen(data_json) + 64;
        char *ev_resp = (char *)malloc(len);
        if (ev_resp) {
            snprintf(ev_resp, len, "{\"next_cursor\":%llu,\"events\":[%s]}",
                     (unsigned long long)seq, data_json);
            PostMessageW(g.hwnd_main, WM_LILA_BG_EVENT, 0, (LPARAM)ev_resp);
        }
    }
}

static int sse_run_event_stream(uint64_t since_cursor, int *out_http_status) {
    if (out_http_status) *out_http_status = 0;
    LilaSchannelAuth auth = make_schannel_auth();
    Win32SseConn conn;
    if (sse_conn_connect(&conn, &auth, 8765) != 0) return -1;

    char req[1024];
    int rlen = snprintf(
        req, sizeof(req),
        "GET /events/stream?since=%llu HTTP/1.1\r\n"
        "Host: 127.0.0.1:8765\r\n"
        "Authorization: Bearer %s\r\n"
        "Accept: text/event-stream\r\n"
        "Connection: close\r\n\r\n",
        (unsigned long long)since_cursor,
        auth.bearer_token ? auth.bearer_token : ""
    );
    if (rlen <= 0 || sse_conn_write(&conn, req, (size_t)rlen) < 0) {
        sse_conn_close(&conn);
        return -1;
    }

    char hdr[4096];
    size_t hlen = 0;
    int in_body = 0;
    size_t body_off = 0;
    while (hlen + 1 < sizeof(hdr)) {
        if (InterlockedCompareExchange(&g.ev_poll_stop, 1, 1) != 0) {
            sse_conn_close(&conn);
            return 0;
        }
        int n = sse_conn_read(&conn, hdr + hlen, sizeof(hdr) - 1 - hlen);
        if (n == -2) continue;
        if (n <= 0) { sse_conn_close(&conn); return -1; }
        hlen += (size_t)n;
        hdr[hlen] = '\0';
        char *sep = strstr(hdr, "\r\n\r\n");
        if (sep) {
            in_body = 1;
            body_off = (size_t)((sep + 4) - hdr);
            break;
        }
    }
    if (!in_body) { sse_conn_close(&conn); return -1; }

    int status = 0;
    sscanf(hdr, "HTTP/%*s %d", &status);
    if (out_http_status) *out_http_status = status;
    if (status != 200) {
        sse_conn_close(&conn);
        return -1;
    }

    size_t line_cap = 16384u;
    char *line = (char *)malloc(line_cap);
    if (!line) { sse_conn_close(&conn); return -1; }
    size_t lpos = 0;

    for (size_t i = body_off; i < hlen; ++i) {
        char ch = hdr[i];
        if (ch == '\n') {
            line[lpos] = '\0';
            if (strncmp(line, "data:", 5) == 0) sse_dispatch_data_line(line + 5);
            lpos = 0;
        } else if (ch != '\r' && lpos + 1 < line_cap) {
            line[lpos++] = ch;
        }
    }

    char chunk[1024];
    while (InterlockedCompareExchange(&g.ev_poll_stop, 1, 1) == 0) {
        int n = sse_conn_read(&conn, chunk, sizeof(chunk));
        if (n == -2) continue;
        if (n <= 0) break;
        for (int i = 0; i < n; ++i) {
            char ch = chunk[i];
            if (ch == '\n') {
                line[lpos] = '\0';
                if (strncmp(line, "data:", 5) == 0) sse_dispatch_data_line(line + 5);
                lpos = 0;
            } else if (ch != '\r' && lpos + 1 < line_cap) {
                line[lpos++] = ch;
            }
        }
    }

    free(line);
    sse_conn_close(&conn);
    return 0;
}

static void poll_events_once(void) {
    if (!g.hwnd_main) return;
    char epath[64];
    snprintf(epath, sizeof(epath), "/events?since=%llu", (unsigned long long)g.last_event_cursor);
    char *ev_resp = (char *)calloc(1, 8192);
    if (ev_resp) {
        if (lila_http_json("GET", epath, NULL, ev_resp, 8192) == 0 && strstr(ev_resp, "\"seq\":")) {
            PostMessageW(g.hwnd_main, WM_LILA_BG_EVENT, 0, (LPARAM)ev_resp);
        } else {
            free(ev_resp);
        }
    }
}

static DWORD WINAPI event_poll_thread_fn(LPVOID arg) {
    (void)arg;
    while (InterlockedCompareExchange(&g.ev_poll_stop, 1, 1) == 0) {
        if (!g.hwnd_main) {
            Sleep(400);
            continue;
        }
        int http_status = 0;
        (void)sse_run_event_stream(g.last_event_cursor, &http_status);
        if (InterlockedCompareExchange(&g.ev_poll_stop, 1, 1) != 0) break;

        /* Automatic fallback to GET /events?since=<cursor> on non-200 or disconnect */
        poll_events_once();
        if (http_status > 0 && http_status != 200) {
            for (int i = 0; i < 25 && InterlockedCompareExchange(&g.ev_poll_stop, 1, 1) == 0; ++i) {
                Sleep(400);
                poll_events_once();
            }
        } else {
            Sleep(400);
        }
    }
    return 0;
}

static int strcasestr_ascii(const char *hay, const char *needle) {
    if (!hay || !needle || !*needle) return 0;
    size_t nlen = strlen(needle);
    for (const char *p = hay; *p; ++p) {
        size_t i = 0;
        while (i < nlen && p[i] &&
               tolower((unsigned char)p[i]) == tolower((unsigned char)needle[i])) {
            ++i;
        }
        if (i == nlen) return 1;
    }
    return 0;
}

static int is_private_or_password_window(HWND fg, const char *title_u8) {
    if (fg && fg == g.hwnd_pair) return 1;
    if (fg) {
        GUITHREADINFO gti;
        memset(&gti, 0, sizeof(gti));
        gti.cbSize = sizeof(gti);
        if (GetGUIThreadInfo(GetWindowThreadProcessId(fg, NULL), &gti) && gti.hwndFocus) {
            if ((GetWindowLongW(gti.hwndFocus, GWL_STYLE) & ES_PASSWORD) != 0) return 1;
        }
    }
    if (title_u8 && title_u8[0]) {
        static const char *const k_priv_terms[] = {
            "password", "passphrase", "1password", "bitwarden", "keepass",
            "lastpass", "dashlane", "incognito", "inprivate", "private browsing",
            "tor browser", "keychain", "credential", "vault", "pinentry"
        };
        for (size_t i = 0; i < sizeof(k_priv_terms) / sizeof(k_priv_terms[0]); ++i) {
            if (strcasestr_ascii(title_u8, k_priv_terms[i])) return 1;
        }
    }
    return 0;
}

static int compute_screen_dhash64(int sw, int sh, uint64_t *out_hash) {
    if (sw <= 8 || sh <= 8 || !out_hash) return -1;
    BITMAPINFO bmi;
    memset(&bmi, 0, sizeof(bmi));
    bmi.bmiHeader.biSize        = sizeof(BITMAPINFOHEADER);
    bmi.bmiHeader.biWidth       = 9;
    bmi.bmiHeader.biHeight      = -8; /* top-down */
    bmi.bmiHeader.biPlanes      = 1;
    bmi.bmiHeader.biBitCount    = 32;
    bmi.bmiHeader.biCompression = BI_RGB;

    void *bits = NULL;
    HDC scr = GetDC(NULL);
    if (!scr) return -1;
    HDC mem = CreateCompatibleDC(scr);
    if (!mem) { ReleaseDC(NULL, scr); return -1; }
    HBITMAP hbm = CreateDIBSection(mem, &bmi, DIB_RGB_COLORS, &bits, NULL, 0);
    if (!hbm || !bits) {
        if (hbm) DeleteObject(hbm);
        DeleteDC(mem);
        ReleaseDC(NULL, scr);
        return -1;
    }

    HGDIOBJ ob = SelectObject(mem, hbm);
    SetStretchBltMode(mem, HALFTONE);
    StretchBlt(mem, 0, 0, 9, 8, scr, 0, 0, sw, sh, SRCCOPY);
    GdiFlush();

    const uint8_t *px = (const uint8_t *)bits;
    uint64_t h = 0;
    for (int y = 0; y < 8; ++y) {
        const uint8_t *row = px + y * 9 * 4;
        for (int x = 0; x < 8; ++x) {
            const uint8_t *p0 = row + x * 4;
            const uint8_t *p1 = row + (x + 1) * 4;
            uint32_t l0 = (uint32_t)p0[2] * 77u + (uint32_t)p0[1] * 150u + (uint32_t)p0[0] * 29u;
            uint32_t l1 = (uint32_t)p1[2] * 77u + (uint32_t)p1[1] * 150u + (uint32_t)p1[0] * 29u;
            if (l0 > l1) h |= (1ULL << (y * 8 + x));
        }
    }

    SelectObject(mem, ob);
    DeleteObject(hbm);
    DeleteDC(mem);
    ReleaseDC(NULL, scr);
    *out_hash = h;
    return 0;
}

static int hamming_dist64(uint64_t a, uint64_t b) {
    uint64_t d = a ^ b;
    int c = 0;
    while (d) {
        d &= (d - 1);
        ++c;
    }
    return c;
}

static DWORD WINAPI dhash_watcher_thread_fn(LPVOID arg) {
    (void)arg;
    while (InterlockedCompareExchange(&g.ev_poll_stop, 1, 1) == 0) {
        Sleep(667); /* 1.5 Hz */
        if (InterlockedCompareExchange(&g.ev_poll_stop, 1, 1) != 0) break;
        if (!g.is_ready || !g.hwnd_main) continue;

        uint64_t now_ms = lila_hal_now_ms();
        int active_win = (g.chat_busy || (g.last_action_ms > 0 && (now_ms - g.last_action_ms) < 5000u));
        if (active_win && g.last_frame_push_ms > 0 && (now_ms - g.last_frame_push_ms) < 1500u) {
            continue;
        }

        HWND fg = GetForegroundWindow();
        char fg_title[128] = {0};
        if (fg) get_win_title_u8(fg, fg_title, sizeof(fg_title));
        if (is_private_or_password_window(fg, fg_title)) continue;

        int sw = GetSystemMetrics(SM_CXSCREEN);
        int sh = GetSystemMetrics(SM_CYSCREEN);
        if (sw <= 8 || sh <= 8) continue;

        uint64_t hash = 0;
        if (compute_screen_dhash64(sw, sh, &hash) != 0) continue;
        if (g.last_frame_push_ms > 0 && hamming_dist64(hash, g.last_frame_hash) < 6) continue;
        g.last_frame_hash = hash;

        push_screen_frame_now("auto_dhash_stream");
    }
    return 0;
}

typedef struct {
    const char *title;
    const char *detail;
    int         ok;
    char        ev[256];
} DuplexUiArg;

static void duplex_send_ack(uint64_t seq, int ok, const char *evidence) {
    char clean[512] = {0};
    size_t o = 0;
    if (evidence) {
        for (size_t i = 0; evidence[i] && o + 1 < sizeof(clean); ++i) {
            char c = evidence[i];
            if (c == '\r' || c == '\n' || c == '\t') c = ' ';
            clean[o++] = c;
        }
    }
    clean[o] = '\0';
    char line[600];
    int n = snprintf(line, sizeof(line), "ACK %llu\t%d\t%s\n",
                     (unsigned long long)seq, ok ? 1 : 0, clean);
    if (n > 0) (void)duplex_send_raw(line, (size_t)n);
}

static int is_lila_window_focused(void) {
    HWND fg = GetForegroundWindow();
    if (!fg) return 0;
    if (g.hwnd_main && (fg == g.hwnd_main || IsChild(g.hwnd_main, fg))) return 1;
    if (g.hwnd_drawer && (fg == g.hwnd_drawer || IsChild(g.hwnd_drawer, fg))) return 1;
    return 0;
}

static int exec_os_act_with_evidence(const char *action, const char *detail, char *out_ev, size_t ev_cap) {
    int sw = GetSystemMetrics(SM_CXSCREEN);
    int sh = GetSystemMetrics(SM_CYSCREEN);
    if (sw <= 1) sw = 1920;
    if (sh <= 1) sh = 1080;
    uint64_t h_before = 0, h_after = 0;
    (void)compute_screen_dhash64(sw, sh, &h_before);
    char raw_ev[256] = {0};
    int arc = win32_exec_os_act(action, detail, raw_ev, sizeof(raw_ev));
    if (arc == 0) {
        Sleep(120);
        (void)compute_screen_dhash64(sw, sh, &h_after);
        int changed = (h_before != h_after) ? 1 : 0;
        char fg_t[96] = {0};
        get_win_title_u8(GetForegroundWindow(), fg_t, sizeof(fg_t));
        snprintf(out_ev, ev_cap, "%.180s | screen_changed=%s | fg=%.80s | screen=%dx%d",
                 raw_ev, changed ? "true" : "false", fg_t[0] ? fg_t : "unknown", sw, sh);
    } else {
        snprintf(out_ev, ev_cap, "%s", raw_ev);
    }
    return arc;
}

static void duplex_dispatch_cmd(uint64_t seq, const char *kind, const char *tool, const char *payload) {
    if (seq > 0 && seq <= g.last_executed_seq) {
        duplex_send_ack(seq, 1, "already_executed");
        return;
    }
    if (seq > g.last_executed_seq) g.last_executed_seq = seq;

    if (strcmp(kind, "os_act") == 0 || strcmp(kind, "device_act") == 0) {
        uint64_t now_act = lila_hal_now_ms();
        if (InterlockedCompareExchange(&g.act_killed, 1, 1) == 1 ||
            (g.last_human_input_ms > 0 && (now_act - g.last_human_input_ms) < LILA_ACT_HUMAN_YIELD_MS)) {
            show_peek_popup("Paused: human input priority");
            duplex_send_ack(seq, 0, "blocked_human_or_kill_switch");
            return;
        }
        char evm[512] = {0};
        int arc = exec_os_act_with_evidence(tool, payload, evm, sizeof(evm));
        push_screen_frame_now("post_act");
        duplex_send_ack(seq, (arc == 0) ? 1 : 0, evm);
    } else if (strcmp(kind, "host_control") == 0) {
        char evm[512] = {0};
        int hrc = win32_exec_host_control(tool, payload, evm, sizeof(evm));
        duplex_send_ack(seq, (hrc == 0) ? 1 : 0, evm);
    } else if (strcmp(kind, "host_open") == 0 && payload[0]) {
        wchar_t wtarget[512] = {0};
        MultiByteToWideChar(CP_UTF8, 0, payload, -1, wtarget, 512);
        HINSTANCE hres = ShellExecuteW(NULL, L"open", wtarget, NULL, NULL, SW_SHOWNORMAL);
        int hok = ((INT_PTR)hres > 32) ? 1 : 0;
        char evm[320];
        snprintf(evm, sizeof(evm), hok ? "Opened: %.250s" : "ShellExecuteW_failed: %.250s", payload);
        duplex_send_ack(seq, hok, evm);
    } else if (strcmp(kind, "screen_observe") == 0) {
        char *b64 = (char *)malloc(1048576);
        if (b64 && capture_screen_jpeg_b64(b64, 1048576) == 0) {
            g.last_frame_push_ms = lila_hal_now_ms();
            (void)duplex_send_frame(b64);
            int sw = GetSystemMetrics(SM_CXSCREEN), sh = GetSystemMetrics(SM_CYSCREEN);
            char fg_t[128] = {0}, evm[256] = {0};
            get_win_title_u8(GetForegroundWindow(), fg_t, sizeof(fg_t));
            snprintf(evm, sizeof(evm), "Captured JPEG screen=%dx%d; foreground=%s", sw, sh, fg_t);
            duplex_send_ack(seq, 1, evm);
        } else {
            duplex_send_ack(seq, 0, "screen_capture_failed");
        }
        free(b64);
    } else if (strcmp(kind, "ui_tree") == 0) {
        UiTreeArg *ut = (UiTreeArg *)calloc(1, sizeof(UiTreeArg));
        if (ut) {
            ut->seq = seq;
            snprintf(ut->target, sizeof(ut->target), "%s", tool);
            HANDLE th = CreateThread(NULL, 0, ui_tree_worker_fn, ut, 0, NULL);
            if (th) {
                WaitForSingleObject(th, 3500);
                CloseHandle(th);
                duplex_send_ack(seq, 1, "ui_tree_ready");
            } else {
                free(ut);
                duplex_send_ack(seq, 0, "ui_tree_thread_failed");
            }
        } else {
            duplex_send_ack(seq, 0, "ui_tree_oom");
        }
    } else if (strcmp(kind, "ui_control") == 0) {
        if (strcmp(tool, "annotate") == 0) {
            int ax = 0, ay = 0, aw = 80, ah = 36;
            char lbl[160] = {0};
            const char *bar = strchr(payload, '|');
            (void)sscanf(payload, "%d,%d,%d,%d", &ax, &ay, &aw, &ah);
            if (bar && bar[1]) snprintf(lbl, sizeof(lbl), "%s", bar + 1);
            show_cursor_fx(ax, ay, aw, ah, lbl, 1);
            char evm[192];
            snprintf(evm, sizeof(evm), "Annotated (%d,%d %dx%d)", ax, ay, aw, ah);
            duplex_send_ack(seq, 1, evm);
        } else if (g.hwnd_main) {
            DuplexUiArg du;
            memset(&du, 0, sizeof(du));
            du.title = tool;
            du.detail = payload;
            SendMessageW(g.hwnd_main, WM_LILA_DUPLEX_UI, 0, (LPARAM)&du);
            duplex_send_ack(seq, du.ok, du.ev);
        } else {
            duplex_send_ack(seq, 0, "hwnd_main_unavailable");
        }
    } else {
        char evm[128];
        snprintf(evm, sizeof(evm), "unsupported_duplex_kind: %.64s", kind);
        duplex_send_ack(seq, 0, evm);
    }
}

static DWORD WINAPI duplex_client_thread_fn(LPVOID arg) {
    (void)arg;
    WSADATA wd;
    (void)WSAStartup(MAKEWORD(2, 2), &wd);

    while (InterlockedCompareExchange(&g.ev_poll_stop, 1, 1) == 0) {
        SOCKET s = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
        if (s == INVALID_SOCKET) {
            for (int i = 0; i < 10 && InterlockedCompareExchange(&g.ev_poll_stop, 1, 1) == 0; ++i) Sleep(200);
            continue;
        }
        DWORD rcv_to = 1000, snd_to = 3000;
        BOOL nodelay = TRUE;
        setsockopt(s, SOL_SOCKET, SO_RCVTIMEO, (const char *)&rcv_to, sizeof(rcv_to));
        setsockopt(s, SOL_SOCKET, SO_SNDTIMEO, (const char *)&snd_to, sizeof(snd_to));
        setsockopt(s, IPPROTO_TCP, TCP_NODELAY, (const char *)&nodelay, sizeof(nodelay));

        struct sockaddr_in addr;
        memset(&addr, 0, sizeof(addr));
        addr.sin_family      = AF_INET;
        addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        addr.sin_port        = htons(8766);

        if (connect(s, (struct sockaddr *)&addr, sizeof(addr)) != 0) {
            closesocket(s);
            for (int i = 0; i < 10 && InterlockedCompareExchange(&g.ev_poll_stop, 1, 1) == 0; ++i) Sleep(200);
            continue;
        }

        g.last_executed_seq = 0;
        char auth_line[320];
        int alen = snprintf(auth_line, sizeof(auth_line), "AUTH %s\n", g.auth.token);
        if (alen <= 0 || send(s, auth_line, alen, 0) != alen) {
            closesocket(s);
            for (int i = 0; i < 10 && InterlockedCompareExchange(&g.ev_poll_stop, 1, 1) == 0; ++i) Sleep(200);
            continue;
        }

        char line[4096];
        size_t lpos = 0;
        int authed = 0;
        for (int tries = 0; tries < 3 && !authed && InterlockedCompareExchange(&g.ev_poll_stop, 1, 1) == 0; ++tries) {
            int n = recv(s, line + lpos, (int)(sizeof(line) - 1 - lpos), 0);
            if (n <= 0) break;
            lpos += (size_t)n;
            line[lpos] = '\0';
            char *nl = strchr(line, '\n');
            if (nl) {
                *nl = '\0';
                if (strncmp(line, "OK", 2) == 0) authed = 1;
                size_t rem = lpos - (size_t)((nl + 1) - line);
                if (rem > 0) memmove(line, nl + 1, rem);
                lpos = rem;
                line[lpos] = '\0';
                break;
            }
        }
        if (!authed) {
            closesocket(s);
            for (int i = 0; i < 10 && InterlockedCompareExchange(&g.ev_poll_stop, 1, 1) == 0; ++i) Sleep(200);
            continue;
        }

        EnterCriticalSection(&g.duplex_lock);
        g.duplex_sock = s;
        LeaveCriticalSection(&g.duplex_lock);
        InterlockedExchange(&g.duplex_connected, 1);

        while (InterlockedCompareExchange(&g.ev_poll_stop, 1, 1) == 0) {
            char *nl = strchr(line, '\n');
            while (nl) {
                *nl = '\0';
                size_t cmd_len = (size_t)(nl - line);
                if (cmd_len > 0 && line[cmd_len - 1] == '\r') line[--cmd_len] = '\0';
                if (strncmp(line, "CMD ", 4) == 0) {
                    char *p = line + 4;
                    char *t1 = strchr(p, '\t');
                    char *t2 = t1 ? strchr(t1 + 1, '\t') : NULL;
                    char *t3 = t2 ? strchr(t2 + 1, '\t') : NULL;
                    if (t1 && t2 && t3) {
                        *t1 = '\0'; *t2 = '\0'; *t3 = '\0';
                        uint64_t seq = (uint64_t)strtoull(p, NULL, 10);
                        duplex_dispatch_cmd(seq, t1 + 1, t2 + 1, t3 + 1);
                    }
                }
                size_t rem = lpos - (size_t)((nl + 1) - line);
                if (rem > 0) memmove(line, nl + 1, rem);
                lpos = rem;
                line[lpos] = '\0';
                nl = strchr(line, '\n');
            }

            if (lpos >= sizeof(line) - 1) { lpos = 0; line[0] = '\0'; }
            int n = recv(s, line + lpos, (int)(sizeof(line) - 1 - lpos), 0);
            if (n > 0) {
                lpos += (size_t)n;
                line[lpos] = '\0';
            } else if (n == 0) {
                break;
            } else {
                int err = WSAGetLastError();
                if (err != WSAETIMEDOUT) break;
            }
        }

        InterlockedExchange(&g.duplex_connected, 0);
        EnterCriticalSection(&g.duplex_lock);
        if (g.duplex_sock == s) g.duplex_sock = INVALID_SOCKET;
        LeaveCriticalSection(&g.duplex_lock);
        closesocket(s);

        for (int i = 0; i < 10 && InterlockedCompareExchange(&g.ev_poll_stop, 1, 1) == 0; ++i) Sleep(200);
    }
    return 0;
}

static DWORD WINAPI cancel_worker(LPVOID arg) {
    (void)arg;
    char buf[256];
    (void)lila_http_json("POST", "/chat/cancel", "{}", buf, sizeof(buf));
    return 0;
}

static DWORD WINAPI new_chat_worker(LPVOID arg) {
    (void)arg;
    char resp[512] = {0};
    (void)lila_http_json("POST", "/conversations/new", "{}", resp, sizeof(resp));
    return 0;
}

static DWORD WINAPI steer_worker(LPVOID arg) {
    char *payload = (char *)arg;
    if (!payload) return 0;
    char resp[1024] = {0};
    (void)lila_http_json("POST", "/chat/steer", payload, resp, sizeof(resp));
    free(payload);
    return 0;
}

static DWORD WINAPI kill_switch_worker(LPVOID arg) {
    (void)arg;
    INPUT rel[3];
    memset(rel, 0, sizeof(rel));
    WORD mods[3] = { VK_SHIFT, VK_CONTROL, VK_MENU };
    for (int i = 0; i < 3; ++i) {
        rel[i].type = INPUT_KEYBOARD;
        rel[i].ki.wVk = mods[i];
        rel[i].ki.dwFlags = KEYEVENTF_KEYUP;
    }
    SendInput(3, rel, sizeof(INPUT));
    char buf[256];
    (void)lila_http_json("POST", "/act/kill", "{}", buf, sizeof(buf));
    return 0;
}

static WORD parse_vk_name(const char *s, int *is_mod) {
    if (is_mod) *is_mod = 0;
    if (!s || !s[0]) return 0;
    if (_stricmp(s, "ctrl") == 0 || _stricmp(s, "control") == 0) { if (is_mod) *is_mod = 1; return VK_CONTROL; }
    if (_stricmp(s, "alt") == 0 || _stricmp(s, "menu") == 0)     { if (is_mod) *is_mod = 1; return VK_MENU; }
    if (_stricmp(s, "shift") == 0)                               { if (is_mod) *is_mod = 1; return VK_SHIFT; }
    if (_stricmp(s, "win") == 0 || _stricmp(s, "super") == 0 || _stricmp(s, "meta") == 0 || _stricmp(s, "cmd") == 0) {
        if (is_mod) *is_mod = 1; return VK_LWIN;
    }
    if (_stricmp(s, "enter") == 0 || _stricmp(s, "return") == 0) return VK_RETURN;
    if (_stricmp(s, "tab") == 0) return VK_TAB;
    if (_stricmp(s, "esc") == 0 || _stricmp(s, "escape") == 0) return VK_ESCAPE;
    if (_stricmp(s, "space") == 0) return VK_SPACE;
    if (_stricmp(s, "backspace") == 0 || _stricmp(s, "bs") == 0) return VK_BACK;
    if (_stricmp(s, "delete") == 0 || _stricmp(s, "del") == 0) return VK_DELETE;
    if (_stricmp(s, "insert") == 0 || _stricmp(s, "ins") == 0) return VK_INSERT;
    if (_stricmp(s, "home") == 0) return VK_HOME;
    if (_stricmp(s, "end") == 0) return VK_END;
    if (_stricmp(s, "pageup") == 0 || _stricmp(s, "pgup") == 0) return VK_PRIOR;
    if (_stricmp(s, "pagedown") == 0 || _stricmp(s, "pgdn") == 0) return VK_NEXT;
    if (_stricmp(s, "up") == 0) return VK_UP;
    if (_stricmp(s, "down") == 0) return VK_DOWN;
    if (_stricmp(s, "left") == 0) return VK_LEFT;
    if (_stricmp(s, "right") == 0) return VK_RIGHT;
    if (_stricmp(s, "printscreen") == 0 || _stricmp(s, "prtsc") == 0) return VK_SNAPSHOT;
    if (_stricmp(s, "capslock") == 0) return VK_CAPITAL;
    if ((s[0] == 'f' || s[0] == 'F') && s[1] >= '1' && s[1] <= '9') {
        int fn = atoi(s + 1);
        if (fn >= 1 && fn <= 24) return (WORD)(VK_F1 + fn - 1);
    }
    if (s[0] && !s[1]) {
        unsigned char c = (unsigned char)s[0];
        if (c >= 'a' && c <= 'z') return (WORD)('A' + (c - 'a'));
        if (c >= 'A' && c <= 'Z') return (WORD)c;
        if (c >= '0' && c <= '9') return (WORD)c;
        SHORT vk = VkKeyScanA((CHAR)c);
        if (vk != -1) return (WORD)(vk & 0xFF);
    }
    return 0;
}

static int win32_send_key_combo(const char *spec) {
    if (!spec || !spec[0]) return -1;
    char buf[128];
    snprintf(buf, sizeof(buf), "%s", spec);
    WORD mods[4] = {0};
    int nmods = 0;
    WORD keys[8] = {0};
    int nkeys = 0;

    char *p = buf;
    while (*p) {
        while (*p == ' ' || *p == '+' || *p == ',') ++p;
        if (!*p) break;
        char *tok = p;
        while (*p && *p != '+' && *p != ',') ++p;
        if (*p) *p++ = '\0';
        size_t tl = strlen(tok);
        while (tl > 0 && tok[tl - 1] == ' ') tok[--tl] = '\0';
        int is_mod = 0;
        WORD vk = parse_vk_name(tok, &is_mod);
        if (!vk) return -1;
        if (is_mod && nmods < 4) mods[nmods++] = vk;
        else if (nkeys < 8) keys[nkeys++] = vk;
    }
    if (nmods == 0 && nkeys == 0) return -1;
    if (nkeys == 0 && nmods > 0) { keys[0] = mods[--nmods]; nkeys = 1; }

    INPUT in[24];
    memset(in, 0, sizeof(in));
    int cnt = 0;
    for (int i = 0; i < nmods && cnt < 24; ++i) {
        in[cnt].type = INPUT_KEYBOARD; in[cnt].ki.wVk = mods[i]; ++cnt;
    }
    for (int i = 0; i < nkeys && cnt + 1 < 24; ++i) {
        in[cnt].type = INPUT_KEYBOARD; in[cnt].ki.wVk = keys[i]; ++cnt;
        in[cnt].type = INPUT_KEYBOARD; in[cnt].ki.wVk = keys[i]; in[cnt].ki.dwFlags = KEYEVENTF_KEYUP; ++cnt;
    }
    for (int i = nmods - 1; i >= 0 && cnt < 24; --i) {
        in[cnt].type = INPUT_KEYBOARD; in[cnt].ki.wVk = mods[i]; in[cnt].ki.dwFlags = KEYEVENTF_KEYUP; ++cnt;
    }
    UINT sk = SendInput((UINT)cnt, in, sizeof(INPUT));
    return (sk == (UINT)cnt) ? 0 : -2;
}

static void win32_norm_virtual_xy(int x, int y, int vx, int vy, int vw, int vh, LONG *out_dx, LONG *out_dy) {
    long long dx = ((long long)(x - vx) * 65535LL) / (long long)(vw - 1);
    long long dy = ((long long)(y - vy) * 65535LL) / (long long)(vh - 1);
    if (dx < 0) dx = 0; else if (dx > 65535) dx = 65535;
    if (dy < 0) dy = 0; else if (dy > 65535) dy = 65535;
    *out_dx = (LONG)dx;
    *out_dy = (LONG)dy;
}

static void glide_cursor_to(int tx, int ty, int duration_ms) {
    POINT cur = { tx, ty };
    if (!GetCursorPos(&cur)) { SetCursorPos(tx, ty); return; }
    int dx = tx - cur.x, dy = ty - cur.y;
    if (abs(dx) < 4 && abs(dy) < 4) { SetCursorPos(tx, ty); return; }
    int steps = 12;
    int step_ms = (duration_ms > steps) ? (duration_ms / steps) : 10;
    for (int i = 1; i <= steps; ++i) {
        if (InterlockedCompareExchange(&g.act_killed, 1, 1) == 1) break;
        float t = (float)i / (float)steps;
        float ease = (t < 0.5f) ? (4.0f * t * t * t) : (1.0f - powf(-2.0f * t + 2.0f, 3.0f) * 0.5f);
        int cx = cur.x + (int)lroundf((float)dx * ease);
        int cy = cur.y + (int)lroundf((float)dy * ease);
        SetCursorPos(cx, cy);
        if ((i % 4) == 0 || i == steps) show_cursor_fx(cx, cy, 0, 0, "", 0);
        Sleep((DWORD)step_ms);
    }
}

/* Never click, drag or scroll on an assumed pointer position. Verify the
   desktop's actual cursor location, with a single bounded SetCursorPos
   correction when the normal glide/input path misses. */
static int verify_cursor_at(int x, int y, POINT *actual) {
    POINT p = {0, 0};
    if (InterlockedCompareExchange(&g.act_killed, 1, 1) == 1) return 0;
    if (!GetCursorPos(&p) || abs(p.x - x) > 2 || abs(p.y - y) > 2) {
        if (InterlockedCompareExchange(&g.act_killed, 1, 1) == 1) return 0;
        if (!SetCursorPos(x, y)) return 0;
        Sleep(20);
        if (!GetCursorPos(&p)) return 0;
    }
    if (abs(p.x - x) > 2 || abs(p.y - y) > 2) return 0;
    if (actual) *actual = p;
    return 1;
}

static int uia_element_matches_runtime_id(IUIAutomationElement *element,
                                            const LONG *expected, int expected_count) {
    SAFEARRAY *runtime_array = NULL;
    LONG *runtime_data = NULL;
    LONG lb = 0, ub = -1;
    int matched = 0;
    if (!element || !expected || expected_count <= 0) return 0;
    if (FAILED(IUIAutomationElement_GetRuntimeId(element, &runtime_array)) || !runtime_array) return 0;
    if (SafeArrayGetDim(runtime_array) == 1 &&
        SUCCEEDED(SafeArrayGetLBound(runtime_array, 1, &lb)) &&
        SUCCEEDED(SafeArrayGetUBound(runtime_array, 1, &ub)) &&
        ub >= lb && (ub - lb + 1) == expected_count &&
        SUCCEEDED(SafeArrayAccessData(runtime_array, (void **)&runtime_data)) && runtime_data) {
        matched = (memcmp(runtime_data, expected, sizeof(LONG) * (size_t)expected_count) == 0);
        (void)SafeArrayUnaccessData(runtime_array);
    }
    SafeArrayDestroy(runtime_array);
    return matched;
}

static int win32_exec_uia_pattern(const char *action, const char *detail,
                                      char *out_ev, size_t ev_cap) {
    char element_ref[32] = {0};
    char direction[16] = "down";
    char magnitude[16] = "large";
    LONG runtime_id[16] = {0};
    int runtime_count = 0, invoke_available = 0, scroll_available = 0;
    HWND target_hwnd = NULL;
    POINT target_center = {0, 0};
    char lookup_error[192] = {0};
    IUIAutomation *uia = NULL;
    IUIAutomationElement *element = NULL;
    IUIAutomationTreeWalker *walker = NULL;
    IUnknown *pattern_unknown = NULL;
    IUIAutomationInvokePattern *invoke_pattern = NULL;
    IUIAutomationScrollPattern *scroll_pattern = NULL;
    HRESULT hr_co, hr = E_FAIL;
    int did_co_init = 0;
    int result = -1;
    int matched = 0;

    if (!action || !detail || !detail[0] ||
        sscanf(detail, "%31[^|]|%15[^|]|%15s", element_ref, direction, magnitude) < 1 ||
        !element_ref[0]) {
        snprintf(out_ev, ev_cap, "uia_element_reference_required");
        return -1;
    }
    if (is_lila_window_focused()) {
        snprintf(out_ev, ev_cap, "focus_is_lila_chat: native UIA action refused while Lila has focus");
        return -1;
    }
    if (!ui_cache_lookup_runtime(element_ref, runtime_id, &runtime_count,
                                 &invoke_available, &scroll_available,
                                 &target_hwnd, &target_center,
                                 lookup_error, sizeof(lookup_error))) {
        snprintf(out_ev, ev_cap, "%s", lookup_error[0] ? lookup_error : "uia_element_lookup_failed");
        return -1;
    }
    if (strcmp(action, "uia_scroll") == 0 && !scroll_available) {
        snprintf(out_ev, ev_cap, "uia_scroll_pattern_unavailable: refresh ui_tree or use supported input fallback");
        return -1;
    }

    hr_co = CoInitializeEx(NULL, COINIT_APARTMENTTHREADED);
    if (SUCCEEDED(hr_co)) did_co_init = 1;
    else if (hr_co != RPC_E_CHANGED_MODE) {
        snprintf(out_ev, ev_cap, "uia_com_initialize_failed: 0x%08lx", (unsigned long)hr_co);
        return -1;
    }

    hr = CoCreateInstance(&CLSID_CUIAutomation, NULL, CLSCTX_INPROC_SERVER,
                          &IID_IUIAutomation, (void **)&uia);
    if (FAILED(hr) || !uia) {
        snprintf(out_ev, ev_cap, "uia_activation_failed: 0x%08lx", (unsigned long)hr);
        goto cleanup;
    }

    /* UIA has no ElementFromRuntimeId client method. Reacquire at the cached
       center and walk ancestors until the exact runtime ID is found. */
    if (GetForegroundWindow() != target_hwnd) {
        snprintf(out_ev, ev_cap, "stale_element_ref: foreground window changed; call ui_tree again");
        goto cleanup;
    }
    hr = IUIAutomation_ElementFromPoint(uia, target_center, &element);
    if (FAILED(hr) || !element) {
        snprintf(out_ev, ev_cap, "uia_element_reacquire_failed: 0x%08lx; call ui_tree again", (unsigned long)hr);
        goto cleanup;
    }
    hr = IUIAutomation_get_ControlViewWalker(uia, &walker);
    if (FAILED(hr) || !walker) {
        snprintf(out_ev, ev_cap, "uia_control_view_walker_failed: 0x%08lx", (unsigned long)hr);
        goto cleanup;
    }
    for (int depth = 0; element && depth < 24; ++depth) {
        if (uia_element_matches_runtime_id(element, runtime_id, runtime_count)) {
            matched = 1;
            break;
        }
        IUIAutomationElement *parent = NULL;
        hr = IUIAutomationTreeWalker_GetParentElement(walker, element, &parent);
        IUIAutomationElement_Release(element);
        element = parent;
        if (FAILED(hr)) {
            if (element) {
                IUIAutomationElement_Release(element);
                element = NULL;
            }
            break;
        }
    }
    if (!matched || !element || GetForegroundWindow() != target_hwnd) {
        snprintf(out_ev, ev_cap, "stale_element_ref: runtime ID no longer matches cached UIA target; call ui_tree again");
        goto cleanup;
    }

    if (strcmp(action, "invoke") == 0) {
        int pat_ok = 0;
        const char *used_pat = "InvokePattern";
        if (invoke_available) {
            hr = IUIAutomationElement_GetCurrentPattern(element, UIA_InvokePatternId, &pattern_unknown);
            if (SUCCEEDED(hr) && pattern_unknown) {
                hr = IUnknown_QueryInterface(pattern_unknown, &IID_IUIAutomationInvokePattern,
                                             (void **)&invoke_pattern);
            }
            if (SUCCEEDED(hr) && invoke_pattern) {
                hr = IUIAutomationInvokePattern_Invoke(invoke_pattern);
                if (SUCCEEDED(hr)) pat_ok = 1;
            }
        }
        if (!pat_ok) {
            if (pattern_unknown) { IUnknown_Release(pattern_unknown); pattern_unknown = NULL; }
            hr = IUIAutomationElement_GetCurrentPattern(element, UIA_TogglePatternId, &pattern_unknown);
            if (SUCCEEDED(hr) && pattern_unknown) {
                IUIAutomationTogglePattern *tog = NULL;
                hr = IUnknown_QueryInterface(pattern_unknown, &IID_IUIAutomationTogglePattern, (void **)&tog);
                if (SUCCEEDED(hr) && tog) {
                    hr = IUIAutomationTogglePattern_Toggle(tog);
                    IUIAutomationTogglePattern_Release(tog);
                    if (SUCCEEDED(hr)) { pat_ok = 1; used_pat = "TogglePattern"; }
                }
            }
        }
        if (!pat_ok) {
            if (pattern_unknown) { IUnknown_Release(pattern_unknown); pattern_unknown = NULL; }
            hr = IUIAutomationElement_GetCurrentPattern(element, UIA_SelectionItemPatternId, &pattern_unknown);
            if (SUCCEEDED(hr) && pattern_unknown) {
                IUIAutomationSelectionItemPattern *sel = NULL;
                hr = IUnknown_QueryInterface(pattern_unknown, &IID_IUIAutomationSelectionItemPattern, (void **)&sel);
                if (SUCCEEDED(hr) && sel) {
                    hr = IUIAutomationSelectionItemPattern_Select(sel);
                    IUIAutomationSelectionItemPattern_Release(sel);
                    if (SUCCEEDED(hr)) { pat_ok = 1; used_pat = "SelectionItemPattern"; }
                }
            }
        }
        if (!pat_ok) {
            snprintf(out_ev, ev_cap, "uia_invoke_failed: 0x%08lx (tried Invoke/Toggle/SelectionItem)", (unsigned long)hr);
            goto cleanup;
        }
        g.last_action_ms = lila_hal_now_ms();
        snprintf(out_ev, ev_cap, "UIA %s succeeded for %s", used_pat, element_ref);
        result = 0;
    } else if (strcmp(action, "uia_scroll") == 0) {
        enum ScrollAmount horizontal = ScrollAmount_NoAmount;
        enum ScrollAmount vertical = ScrollAmount_NoAmount;
        int large = (_stricmp(magnitude, "small") != 0);
        if (_stricmp(direction, "down") == 0) {
            vertical = large ? ScrollAmount_LargeIncrement : ScrollAmount_SmallIncrement;
        } else if (_stricmp(direction, "up") == 0) {
            vertical = large ? ScrollAmount_LargeDecrement : ScrollAmount_SmallDecrement;
        } else if (_stricmp(direction, "right") == 0) {
            horizontal = large ? ScrollAmount_LargeIncrement : ScrollAmount_SmallIncrement;
        } else if (_stricmp(direction, "left") == 0) {
            horizontal = large ? ScrollAmount_LargeDecrement : ScrollAmount_SmallDecrement;
        } else {
            snprintf(out_ev, ev_cap, "uia_scroll_direction_invalid: use up/down/left/right");
            goto cleanup;
        }
        hr = IUIAutomationElement_GetCurrentPattern(element, UIA_ScrollPatternId, &pattern_unknown);
        if (SUCCEEDED(hr) && pattern_unknown) {
            hr = IUnknown_QueryInterface(pattern_unknown, &IID_IUIAutomationScrollPattern,
                                         (void **)&scroll_pattern);
        }
        if (SUCCEEDED(hr) && scroll_pattern) {
            hr = IUIAutomationScrollPattern_Scroll(scroll_pattern, horizontal, vertical);
        }
        if (FAILED(hr) || !scroll_pattern) {
            snprintf(out_ev, ev_cap, "uia_scroll_failed: 0x%08lx", (unsigned long)hr);
            goto cleanup;
        }
        g.last_action_ms = lila_hal_now_ms();
        snprintf(out_ev, ev_cap, "UIA ScrollPattern succeeded for %s direction=%s size=%s",
                 element_ref, direction, magnitude);
        result = 0;
    } else {
        snprintf(out_ev, ev_cap, "uia_pattern_action_unknown: %s", action);
    }

cleanup:
    if (scroll_pattern) IUIAutomationScrollPattern_Release(scroll_pattern);
    if (invoke_pattern) IUIAutomationInvokePattern_Release(invoke_pattern);
    if (pattern_unknown) IUnknown_Release(pattern_unknown);
    if (walker) IUIAutomationTreeWalker_Release(walker);
    if (element) IUIAutomationElement_Release(element);
    if (uia) IUIAutomation_Release(uia);
    if (did_co_init) CoUninitialize();
    return result;
}

static int win32_exec_os_act(const char *action, const char *detail, char *out_ev, size_t ev_cap) {
    int ax = 0, ay = 0;
    char txt[512] = {0};
    int is_coord = (strcmp(action, "click") == 0 || strcmp(action, "double_click") == 0 ||
                    strcmp(action, "right_click") == 0 || strcmp(action, "move") == 0 ||
                    strcmp(action, "drag") == 0 || strcmp(action, "scroll") == 0);
    if (detail && detail[0]) {
        int n = is_coord ? sscanf(detail, "%d,%d,%511[^\n]", &ax, &ay, txt) : 0;
        if (n < 2) {
            ax = 0; ay = 0;
            const char *dsrc = (!is_coord && strncmp(detail, "0,0,", 4) == 0) ? (detail + 4) : detail;
            snprintf(txt, sizeof(txt), "%s", dsrc);
        }
    }
    if (strcmp(action, "invoke") == 0 || strcmp(action, "uia_scroll") == 0) {
        return win32_exec_uia_pattern(action, txt, out_ev, ev_cap);
    }

    int vx = GetSystemMetrics(SM_XVIRTUALSCREEN);
    int vy = GetSystemMetrics(SM_YVIRTUALSCREEN);
    int vw = GetSystemMetrics(SM_CXVIRTUALSCREEN);
    int vh = GetSystemMetrics(SM_CYVIRTUALSCREEN);
    if (vw <= 1) vw = GetSystemMetrics(SM_CXSCREEN);
    if (vh <= 1) vh = GetSystemMetrics(SM_CYSCREEN);
    if (vw <= 1) vw = 1920;
    if (vh <= 1) vh = 1080;

    if (strcmp(action, "click") == 0 || strcmp(action, "double_click") == 0 ||
        strcmp(action, "right_click") == 0 || strcmp(action, "move") == 0) {
        char el_ref[24] = {0};
        uint64_t ref_obs = 0;
        if (strncmp(txt, "el_", 3) == 0 || strncmp(txt, "obs", 3) == 0) {
            snprintf(el_ref, sizeof(el_ref), "%.23s", txt);
            for (char *p = el_ref; *p; ++p) {
                if (*p == ',' || *p == ' ' || *p == '\r' || *p == '\n') { *p = '\0'; break; }
            }
            char lerr[128] = {0};
            if (!ui_cache_lookup(el_ref, &ax, &ay, &ref_obs, lerr, sizeof(lerr))) {
                snprintf(out_ev, ev_cap, "%s", lerr[0] ? lerr : "element_id_not_found");
                return -1;
            }
        }
        glide_cursor_to(ax, ay, 140);
        INPUT mv;
        memset(&mv, 0, sizeof(mv));
        mv.type = INPUT_MOUSE;
        win32_norm_virtual_xy(ax, ay, vx, vy, vw, vh, &mv.mi.dx, &mv.mi.dy);
        mv.mi.dwFlags = MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_VIRTUALDESK;
        UINT sent_mv = SendInput(1, &mv, sizeof(INPUT));
        Sleep(55); /* Hover settle for Chromium/Electron targets */
        POINT actual = {0, 0};
        if (!verify_cursor_at(ax, ay, &actual)) {
            snprintf(out_ev, ev_cap,
                     "cursor_target_unverified: target=(%d,%d) move_sent=%u",
                     ax, ay, (unsigned)sent_mv);
            return -1;
        }
        if (strcmp(action, "click") == 0) {
            INPUT clk[2];
            memset(clk, 0, sizeof(clk));
            clk[0].type = INPUT_MOUSE; clk[0].mi.dwFlags = MOUSEEVENTF_LEFTDOWN;
            clk[1].type = INPUT_MOUSE; clk[1].mi.dwFlags = MOUSEEVENTF_LEFTUP;
            UINT sc = SendInput(2, clk, sizeof(INPUT));
            if (sc != 2) {
                INPUT release = {0};
                release.type = INPUT_MOUSE;
                release.mi.dwFlags = MOUSEEVENTF_LEFTUP;
                (void)SendInput(1, &release, sizeof(INPUT));
                snprintf(out_ev, ev_cap, "sendinput_blocked_by_os: click sent=%u", (unsigned)sc);
                return -1;
            }
            show_cursor_fx(ax, ay, 0, 0, el_ref[0] ? el_ref : "Click", 0);
            snprintf(out_ev, ev_cap, "Clicked %s target=(%d,%d) actual=(%d,%d) sendinput=%u obs=%llu",
                     el_ref[0] ? el_ref : "xy", ax, ay, (int)actual.x, (int)actual.y,
                     (unsigned)(sent_mv + sc), (unsigned long long)ref_obs);
        } else if (strcmp(action, "double_click") == 0) {
            INPUT clk[4];
            memset(clk, 0, sizeof(clk));
            clk[0].type = INPUT_MOUSE; clk[0].mi.dwFlags = MOUSEEVENTF_LEFTDOWN;
            clk[1].type = INPUT_MOUSE; clk[1].mi.dwFlags = MOUSEEVENTF_LEFTUP;
            clk[2].type = INPUT_MOUSE; clk[2].mi.dwFlags = MOUSEEVENTF_LEFTDOWN;
            clk[3].type = INPUT_MOUSE; clk[3].mi.dwFlags = MOUSEEVENTF_LEFTUP;
            UINT s1 = SendInput(2, &clk[0], sizeof(INPUT));
            Sleep(35);
            UINT s2 = (s1 == 2) ? SendInput(2, &clk[2], sizeof(INPUT)) : 0;
            if (s1 != 2 || s2 != 2) {
                INPUT release = {0};
                release.type = INPUT_MOUSE;
                release.mi.dwFlags = MOUSEEVENTF_LEFTUP;
                (void)SendInput(1, &release, sizeof(INPUT));
                snprintf(out_ev, ev_cap, "sendinput_blocked_by_os: double_click first=%u second=%u",
                         (unsigned)s1, (unsigned)s2);
                return -1;
            }
            show_cursor_fx(ax, ay, 0, 0, el_ref[0] ? el_ref : "Double-click", 0);
            snprintf(out_ev, ev_cap, "Double-clicked %s target=(%d,%d) actual=(%d,%d) sendinput=%u obs=%llu",
                     el_ref[0] ? el_ref : "xy", ax, ay, (int)actual.x, (int)actual.y,
                     (unsigned)(sent_mv + s1 + s2), (unsigned long long)ref_obs);
        } else if (strcmp(action, "right_click") == 0) {
            INPUT clk[2];
            memset(clk, 0, sizeof(clk));
            clk[0].type = INPUT_MOUSE; clk[0].mi.dwFlags = MOUSEEVENTF_RIGHTDOWN;
            clk[1].type = INPUT_MOUSE; clk[1].mi.dwFlags = MOUSEEVENTF_RIGHTUP;
            UINT sc = SendInput(2, clk, sizeof(INPUT));
            if (sc != 2) {
                INPUT release = {0};
                release.type = INPUT_MOUSE;
                release.mi.dwFlags = MOUSEEVENTF_RIGHTUP;
                (void)SendInput(1, &release, sizeof(INPUT));
                snprintf(out_ev, ev_cap, "sendinput_blocked_by_os: right_click sent=%u", (unsigned)sc);
                return -1;
            }
            show_cursor_fx(ax, ay, 0, 0, el_ref[0] ? el_ref : "Right-click", 0);
            snprintf(out_ev, ev_cap, "Right-clicked %s target=(%d,%d) actual=(%d,%d) sendinput=%u obs=%llu",
                     el_ref[0] ? el_ref : "xy", ax, ay, (int)actual.x, (int)actual.y,
                     (unsigned)(sent_mv + sc), (unsigned long long)ref_obs);
        } else {
            snprintf(out_ev, ev_cap, "Moved cursor to (%d,%d) actual=(%d,%d) move_sent=%u",
                     ax, ay, (int)actual.x, (int)actual.y, (unsigned)sent_mv);
        }
        g.last_action_ms = lila_hal_now_ms();
        return 0;
    } else if (strcmp(action, "drag") == 0) {
        int x2 = ax, y2 = ay;
        if (sscanf(txt, "%d,%d", &x2, &y2) < 2) {
            snprintf(out_ev, ev_cap, "drag_requires_x1_y1_x2_y2");
            return -1;
        }
        glide_cursor_to(ax, ay, 150);
        POINT drag_point = {0, 0};
        if (!verify_cursor_at(ax, ay, &drag_point)) {
            snprintf(out_ev, ev_cap, "drag_start_unverified: (%d,%d)", ax, ay);
            return -1;
        }
        INPUT in[2];
        memset(in, 0, sizeof(in));
        in[0].type = INPUT_MOUSE;
        win32_norm_virtual_xy(ax, ay, vx, vy, vw, vh, &in[0].mi.dx, &in[0].mi.dy);
        in[0].mi.dwFlags = MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_VIRTUALDESK;
        in[1].type = INPUT_MOUSE;
        in[1].mi.dwFlags = MOUSEEVENTF_LEFTDOWN;
        UINT down_sent = SendInput(2, in, sizeof(INPUT));
        if (down_sent != 2) {
            INPUT release = {0};
            release.type = INPUT_MOUSE;
            release.mi.dwFlags = MOUSEEVENTF_LEFTUP;
            (void)SendInput(1, &release, sizeof(INPUT));
            snprintf(out_ev, ev_cap, "sendinput_blocked_by_os: drag_start sent=%u", (unsigned)down_sent);
            return -1;
        }
        glide_cursor_to(x2, y2, 220);
        if (!verify_cursor_at(x2, y2, &drag_point)) {
            INPUT release = {0};
            release.type = INPUT_MOUSE;
            release.mi.dwFlags = MOUSEEVENTF_LEFTUP;
            (void)SendInput(1, &release, sizeof(INPUT));
            snprintf(out_ev, ev_cap, "drag_end_unverified: target=(%d,%d)", x2, y2);
            return -1;
        }
        memset(in, 0, sizeof(in));
        in[0].type = INPUT_MOUSE;
        win32_norm_virtual_xy(x2, y2, vx, vy, vw, vh, &in[0].mi.dx, &in[0].mi.dy);
        in[0].mi.dwFlags = MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_VIRTUALDESK;
        in[1].type = INPUT_MOUSE;
        in[1].mi.dwFlags = MOUSEEVENTF_LEFTUP;
        UINT up_sent = SendInput(2, in, sizeof(INPUT));
        if (up_sent != 2) {
            INPUT release = {0};
            release.type = INPUT_MOUSE;
            release.mi.dwFlags = MOUSEEVENTF_LEFTUP;
            (void)SendInput(1, &release, sizeof(INPUT));
            snprintf(out_ev, ev_cap, "sendinput_blocked_by_os: drag_end sent=%u", (unsigned)up_sent);
            return -1;
        }
        if (!verify_cursor_at(x2, y2, &drag_point)) {
            snprintf(out_ev, ev_cap, "drag_final_cursor_unverified: target=(%d,%d)", x2, y2);
            return -1;
        }
        show_cursor_fx(x2, y2, 0, 0, "Drag", 0);
        g.last_action_ms = lila_hal_now_ms();
        snprintf(out_ev, ev_cap, "Dragged (%d,%d)->(%d,%d) verified_cursor=(%d,%d)",
                 ax, ay, x2, y2, (int)drag_point.x, (int)drag_point.y);
        return 0;
    } else if (strcmp(action, "scroll") == 0) {
        int delta = ay;
        if (delta == 0 && detail && detail[0] && strchr(detail, ',') == NULL) {
            delta = atoi(detail);
        }
        INPUT in;
        memset(&in, 0, sizeof(in));
        in.type = INPUT_MOUSE;
        in.mi.dwFlags = MOUSEEVENTF_WHEEL;
        in.mi.mouseData = (DWORD)(delta != 0 ? delta : -120);
        UINT scroll_sent = SendInput(1, &in, sizeof(INPUT));
        if (scroll_sent != 1) {
            snprintf(out_ev, ev_cap, "sendinput_blocked_by_os: scroll sent=%u", (unsigned)scroll_sent);
            return -1;
        }
        g.last_action_ms = lila_hal_now_ms();
        snprintf(out_ev, ev_cap, "Scrolled (%d)", (int)in.mi.mouseData);
        return 0;
    } else if (strcmp(action, "key") == 0) {
        if (is_lila_window_focused()) {
            snprintf(out_ev, ev_cap, "focus_is_lila_chat: Lila Quiet Glass currently has focus — focus the target app/input box first");
            return -1;
        }
        int krc = win32_send_key_combo(txt);
        if (krc == 0) {
            g.last_action_ms = lila_hal_now_ms();
            snprintf(out_ev, ev_cap, "Sent key: %s", txt);
            return 0;
        }
        snprintf(out_ev, ev_cap, (krc == -2) ? "sendinput_blocked_by_os: key=%s" : "unknown_key: %s", txt);
        return -1;
    } else if (strcmp(action, "type") == 0 && txt[0]) {
        if (is_lila_window_focused()) {
            snprintf(out_ev, ev_cap, "focus_is_lila_chat: Lila Quiet Glass currently has focus — focus the target app/input box first");
            return -1;
        }
        POINT pt = { 0, 0 };
        HWND fg = GetForegroundWindow();
        GUITHREADINFO gti;
        memset(&gti, 0, sizeof(gti));
        gti.cbSize = sizeof(gti);
        if (fg && GetGUIThreadInfo(GetWindowThreadProcessId(fg, NULL), &gti) &&
            gti.hwndCaret && (gti.rcCaret.right > gti.rcCaret.left || gti.rcCaret.bottom > gti.rcCaret.top)) {
            pt.x = gti.rcCaret.left;
            pt.y = gti.rcCaret.top;
            ClientToScreen(gti.hwndCaret, &pt);
        } else {
            GetCursorPos(&pt);
        }
        show_cursor_fx(pt.x, pt.y, 0, 0, "Type", 0);
        wchar_t wtxt[512] = {0};
        int wlen = MultiByteToWideChar(CP_UTF8, 0, txt, -1, wtxt, 512);
        for (int i = 0; i < wlen - 1; ++i) {
            INPUT in[2];
            memset(in, 0, sizeof(in));
            if (wtxt[i] == L'\n') {
                in[0].type = INPUT_KEYBOARD; in[0].ki.wVk = VK_RETURN;
                in[1].type = INPUT_KEYBOARD; in[1].ki.wVk = VK_RETURN; in[1].ki.dwFlags = KEYEVENTF_KEYUP;
            } else if (wtxt[i] == L'\t') {
                in[0].type = INPUT_KEYBOARD; in[0].ki.wVk = VK_TAB;
                in[1].type = INPUT_KEYBOARD; in[1].ki.wVk = VK_TAB; in[1].ki.dwFlags = KEYEVENTF_KEYUP;
            } else if (wtxt[i] == L'\r') {
                continue;
            } else {
                in[0].type = INPUT_KEYBOARD; in[0].ki.wScan = (WORD)wtxt[i]; in[0].ki.dwFlags = KEYEVENTF_UNICODE;
                in[1].type = INPUT_KEYBOARD; in[1].ki.wScan = (WORD)wtxt[i]; in[1].ki.dwFlags = KEYEVENTF_UNICODE | KEYEVENTF_KEYUP;
            }
            if (SendInput(2, in, sizeof(INPUT)) != 2) {
                snprintf(out_ev, ev_cap, "sendinput_blocked_by_os: type at char %d", i);
                return -1;
            }
            if (InterlockedCompareExchange(&g.act_killed, 1, 1) == 1) break;
            Sleep(10);
        }
        g.last_action_ms = lila_hal_now_ms();
        snprintf(out_ev, ev_cap, "Typed %d chars", wlen > 0 ? wlen - 1 : 0);
        return 0;
    } else if (strcmp(action, "batch") == 0) {
        if (!detail || !detail[0]) {
            snprintf(out_ev, ev_cap, "batch_empty");
            return -1;
        }
        char buf[2048];
        snprintf(buf, sizeof(buf), "%s", detail);
        int total = 0;
        for (const char *q = buf; *q; ) {
            while (*q == ' ' || *q == '\t' || *q == '|') ++q;
            if (!*q) break;
            ++total;
            while (*q && *q != '|') ++q;
        }
        if (total == 0) {
            snprintf(out_ev, ev_cap, "batch_empty");
            return -1;
        }
        int done = 0;
        char *p = buf;
        while (*p) {
            while (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n' || *p == '|') ++p;
            if (!*p) break;
            char *step = p;
            while (*p && *p != '|') ++p;
            if (*p) *p++ = '\0';
            size_t sl = strlen(step);
            while (sl > 0 && (step[sl - 1] == ' ' || step[sl - 1] == '\t' || step[sl - 1] == '\r' || step[sl - 1] == '\n')) {
                step[--sl] = '\0';
            }
            if (!step[0]) continue;

            uint64_t now_act = lila_hal_now_ms();
            if (InterlockedCompareExchange(&g.act_killed, 1, 1) == 1 ||
                (g.last_human_input_ms > 0 && (now_act - g.last_human_input_ms) < LILA_ACT_HUMAN_YIELD_MS)) {
                snprintf(out_ev, ev_cap, "batch_aborted: %d/%d steps (human_or_kill)", done, total);
                return -1;
            }

            char *colon = strchr(step, ':');
            char cmd[32] = {0};
            const char *arg = "";
            if (colon) {
                size_t cl = (size_t)(colon - step);
                if (cl >= sizeof(cmd)) cl = sizeof(cmd) - 1;
                memcpy(cmd, step, cl);
                cmd[cl] = '\0';
                while (cl > 0 && (cmd[cl - 1] == ' ' || cmd[cl - 1] == '\t')) cmd[--cl] = '\0';
                arg = colon + 1;
                while (*arg == ' ' || *arg == '\t') ++arg;
            } else {
                snprintf(cmd, sizeof(cmd), "%s", step);
            }

            char step_ev[192] = {0};
            int src = 0;
            if (strcmp(cmd, "focus") == 0) {
                src = win32_exec_host_control("focus_window", arg, step_ev, sizeof(step_ev));
            } else if (strcmp(cmd, "open") == 0) {
                wchar_t wtarget[512] = {0};
                MultiByteToWideChar(CP_UTF8, 0, arg, -1, wtarget, 512);
                HINSTANCE hres = ShellExecuteW(NULL, L"open", wtarget, NULL, NULL, SW_SHOWNORMAL);
                src = ((INT_PTR)hres > 32) ? 0 : -1;
                if (src != 0) snprintf(step_ev, sizeof(step_ev), "open_failed: %.80s", arg);
            } else if (strcmp(cmd, "wait") == 0) {
                int ms = atoi(arg);
                if (ms < 0) ms = 0;
                if (ms > 10000) ms = 10000;
                int elapsed = 0;
                while (elapsed < ms) {
                    int chunk = (ms - elapsed > 50) ? 50 : (ms - elapsed);
                    Sleep((DWORD)chunk);
                    elapsed += chunk;
                    uint64_t nw = lila_hal_now_ms();
                    if (InterlockedCompareExchange(&g.act_killed, 1, 1) == 1 ||
                        (g.last_human_input_ms > 0 && (nw - g.last_human_input_ms) < LILA_ACT_HUMAN_YIELD_MS)) {
                        snprintf(out_ev, ev_cap, "batch_aborted: %d/%d steps (human_or_kill)", done, total);
                        return -1;
                    }
                }
            } else if (strcmp(cmd, "click") == 0 || strcmp(cmd, "double_click") == 0 ||
                       strcmp(cmd, "right_click") == 0 || strcmp(cmd, "type") == 0 ||
                       strcmp(cmd, "key") == 0 || strcmp(cmd, "scroll") == 0 ||
                       strcmp(cmd, "drag") == 0) {
                src = win32_exec_os_act(cmd, arg, step_ev, sizeof(step_ev));
            } else {
                src = -1;
                snprintf(step_ev, sizeof(step_ev), "unknown_batch_step: %s", cmd);
            }

            if (src != 0) {
                snprintf(out_ev, ev_cap, "batch_partial: %d/%d steps (%.120s)", done, total, step_ev);
                return -1;
            }
            ++done;
            if (done < total) Sleep(30);
        }
        g.last_action_ms = lila_hal_now_ms();
        snprintf(out_ev, ev_cap, "batch_ok: %d/%d steps", done, total);
        return 0;
    } else if (strcmp(action, "clipboard_set") == 0) {
        int wlen = MultiByteToWideChar(CP_UTF8, 0, txt, -1, NULL, 0);
        if (wlen > 0 && OpenClipboard(NULL)) {
            EmptyClipboard();
            HGLOBAL hMem = GlobalAlloc(GMEM_MOVEABLE, (SIZE_T)wlen * sizeof(wchar_t));
            if (hMem) {
                wchar_t *dst = (wchar_t *)GlobalLock(hMem);
                if (dst) {
                    MultiByteToWideChar(CP_UTF8, 0, txt, -1, dst, wlen);
                    GlobalUnlock(hMem);
                    SetClipboardData(CF_UNICODETEXT, hMem);
                } else {
                    GlobalFree(hMem);
                }
            }
            CloseClipboard();
            snprintf(out_ev, ev_cap, "Clipboard set (%d chars)", wlen - 1);
            return 0;
        }
        snprintf(out_ev, ev_cap, "clipboard_set_failed");
        return -1;
    } else if (strcmp(action, "clipboard_get") == 0) {
        if (OpenClipboard(NULL)) {
            HANDLE hData = GetClipboardData(CF_UNICODETEXT);
            if (hData) {
                const wchar_t *src = (const wchar_t *)GlobalLock(hData);
                if (src) {
                    WideCharToMultiByte(CP_UTF8, 0, src, -1, out_ev, (int)ev_cap, NULL, NULL);
                    GlobalUnlock(hData);
                    CloseClipboard();
                    return 0;
                }
            }
            CloseClipboard();
            snprintf(out_ev, ev_cap, "(clipboard empty)");
            return 0;
        }
        snprintf(out_ev, ev_cap, "clipboard_get_failed");
        return -1;
    }
    snprintf(out_ev, ev_cap, "unsupported_os_act: %s", action);
    return -1;
}

typedef struct {
    wchar_t needle[128];
    HWND    found;
    HWND    fg;
    char    list_buf[450];
    int     list_cnt;
    int     mode; /* 0=match needle, 1=list_windows, 2=swap_next */
} FocusWinCtx;

static BOOL CALLBACK enum_focus_win_cb(HWND hwnd, LPARAM lp) {
    FocusWinCtx *ctx = (FocusWinCtx *)lp;
    if (!IsWindowVisible(hwnd) || hwnd == g.hwnd_main || hwnd == g.hwnd_drawer ||
        hwnd == g.hwnd_peek || hwnd == g.hwnd_backdrop) return TRUE;
    wchar_t title[256] = {0};
    if (GetWindowTextW(hwnd, title, 256) <= 0) return TRUE;
    if (wcscmp(title, L"Program Manager") == 0) return TRUE;

    if (ctx->mode == 1) {
        if (ctx->list_cnt < 10) {
            char u8[96] = {0};
            WideCharToMultiByte(CP_UTF8, 0, title, -1, u8, sizeof(u8), NULL, NULL);
            size_t cur = strlen(ctx->list_buf);
            snprintf(ctx->list_buf + cur, sizeof(ctx->list_buf) - cur, "%s%s", cur ? " | " : "", u8);
            ctx->list_cnt++;
        }
        return TRUE;
    }
    if (ctx->mode == 2) {
        if (hwnd != ctx->fg && !IsIconic(hwnd)) {
            ctx->found = hwnd;
            return FALSE;
        }
        return TRUE;
    }
    wchar_t low[256];
    wcsncpy(low, title, 255); low[255] = L'\0';
    _wcslwr(low);
    if (wcsstr(low, ctx->needle) != NULL) {
        ctx->found = hwnd;
        return FALSE;
    }
    return TRUE;
}

static void get_win_title_u8(HWND h, char *out, size_t cap) {
    wchar_t wt[128] = {0};
    if (h && GetWindowTextW(h, wt, 128) > 0) {
        WideCharToMultiByte(CP_UTF8, 0, wt, -1, out, (int)cap, NULL, NULL);
    } else {
        snprintf(out, cap, "window");
    }
}

static void send_vk_tap(WORD vk, int count) {
    for (int i = 0; i < count; ++i) {
        INPUT in[2];
        memset(in, 0, sizeof(in));
        in[0].type = INPUT_KEYBOARD; in[0].ki.wVk = vk;
        in[1].type = INPUT_KEYBOARD; in[1].ki.wVk = vk; in[1].ki.dwFlags = KEYEVENTF_KEYUP;
        SendInput(2, in, sizeof(INPUT));
    }
}

static int win32_exec_host_control(const char *action, const char *val, char *out_ev, size_t ev_cap) {
    if (!action || !action[0]) { snprintf(out_ev, ev_cap, "missing_action"); return -1; }
    if (strcmp(action, "media_next") == 0) {
        send_vk_tap(0xB0, 1); snprintf(out_ev, ev_cap, "Sent media_next"); return 0;
    } else if (strcmp(action, "media_prev") == 0) {
        send_vk_tap(0xB1, 1); snprintf(out_ev, ev_cap, "Sent media_prev"); return 0;
    } else if (strcmp(action, "media_play_pause") == 0) {
        send_vk_tap(0xB3, 1); snprintf(out_ev, ev_cap, "Sent media_play_pause"); return 0;
    } else if (strcmp(action, "volume_mute") == 0) {
        send_vk_tap(0xAD, 1); snprintf(out_ev, ev_cap, "Toggled volume_mute"); return 0;
    } else if (strcmp(action, "volume_up") == 0) {
        send_vk_tap(0xAF, 5); snprintf(out_ev, ev_cap, "Increased volume"); return 0;
    } else if (strcmp(action, "volume_down") == 0) {
        send_vk_tap(0xAE, 5); snprintf(out_ev, ev_cap, "Decreased volume"); return 0;
    } else if (strcmp(action, "volume_set") == 0) {
        int pct = val ? atoi(val) : 50;
        if (pct < 0) pct = 0;
        if (pct > 100) pct = 100;
        send_vk_tap(0xAE, 50);
        if (pct > 0) send_vk_tap(0xAF, pct / 2);
        snprintf(out_ev, ev_cap, "Set volume to %d%%", pct);
        return 0;
    } else if (strcmp(action, "brightness_set") == 0 ||
               strcmp(action, "brightness_up") == 0 ||
               strcmp(action, "brightness_down") == 0) {
        wchar_t cmd[512];
        if (strcmp(action, "brightness_set") == 0) {
            int pct = val ? atoi(val) : 60;
            if (pct < 10) pct = 10;
            if (pct > 100) pct = 100;
            _snwprintf(cmd, 512,
                L"-NoProfile -WindowStyle Hidden -Command \"(Get-WmiObject -Namespace root/WMI -Class WmiMonitorBrightnessMethods).WmiSetBrightness(1,%d)\"",
                pct);
        } else {
            int delta = (strcmp(action, "brightness_up") == 0) ? 15 : -15;
            _snwprintf(cmd, 512,
                L"-NoProfile -WindowStyle Hidden -Command \"$c=(Get-WmiObject -Namespace root/WMI -Class WmiMonitorBrightness).CurrentBrightness;$n=[Math]::Max(10,[Math]::Min(100,$c+(%d)));(Get-WmiObject -Namespace root/WMI -Class WmiMonitorBrightnessMethods).WmiSetBrightness(1,$n)\"",
                delta);
        }
        ShellExecuteW(NULL, L"open", L"powershell.exe", cmd, NULL, SW_HIDE);
        snprintf(out_ev, ev_cap, "Adjusted brightness (%s)", action);
        return 0;
    } else if (strcmp(action, "list_windows") == 0) {
        FocusWinCtx ctx;
        memset(&ctx, 0, sizeof(ctx));
        ctx.mode = 1;
        EnumWindows(enum_focus_win_cb, (LPARAM)&ctx);
        snprintf(out_ev, ev_cap, "%s", ctx.list_buf[0] ? ctx.list_buf : "no_visible_windows");
        return 0;
    } else if (strcmp(action, "swap_window") == 0) {
        FocusWinCtx ctx;
        memset(&ctx, 0, sizeof(ctx));
        ctx.mode = 2;
        ctx.fg = GetForegroundWindow();
        EnumWindows(enum_focus_win_cb, (LPARAM)&ctx);
        if (ctx.found) {
            if (IsIconic(ctx.found)) ShowWindow(ctx.found, SW_RESTORE);
            DWORD fg_tid = GetWindowThreadProcessId(GetForegroundWindow(), NULL);
            DWORD cur_tid = GetCurrentThreadId();
            if (fg_tid && fg_tid != cur_tid) AttachThreadInput(cur_tid, fg_tid, TRUE);
            AllowSetForegroundWindow(ASFW_ANY);
            BringWindowToTop(ctx.found);
            SetForegroundWindow(ctx.found);
            if (fg_tid && fg_tid != cur_tid) AttachThreadInput(cur_tid, fg_tid, FALSE);
            char wt[128]; get_win_title_u8(ctx.found, wt, sizeof(wt));
            snprintf(out_ev, ev_cap, "Swapped to: %s", wt);
            return 0;
        }
        snprintf(out_ev, ev_cap, "no_other_window_to_swap");
        return -1;
    } else if (strcmp(action, "focus_window") == 0 ||
               strcmp(action, "minimize_window") == 0 ||
               strcmp(action, "maximize_window") == 0 ||
               strcmp(action, "close_window") == 0) {
        HWND target = NULL;
        if (val && val[0]) {
            FocusWinCtx ctx;
            memset(&ctx, 0, sizeof(ctx));
            MultiByteToWideChar(CP_UTF8, 0, val, -1, ctx.needle, 128);
            _wcslwr(ctx.needle);
            EnumWindows(enum_focus_win_cb, (LPARAM)&ctx);
            target = ctx.found;
        } else {
            target = GetForegroundWindow();
        }
        if (!target) {
            snprintf(out_ev, ev_cap, "window_not_found: %s", val ? val : "");
            return -1;
        }
        char wt[128]; get_win_title_u8(target, wt, sizeof(wt));
        if (strcmp(action, "focus_window") == 0) {
            if (IsIconic(target)) ShowWindow(target, SW_RESTORE);
            DWORD fg_tid = GetWindowThreadProcessId(GetForegroundWindow(), NULL);
            DWORD cur_tid = GetCurrentThreadId();
            if (fg_tid && fg_tid != cur_tid) AttachThreadInput(cur_tid, fg_tid, TRUE);
            AllowSetForegroundWindow(ASFW_ANY);
            BringWindowToTop(target);
            SetForegroundWindow(target);
            if (fg_tid && fg_tid != cur_tid) AttachThreadInput(cur_tid, fg_tid, FALSE);
            Sleep(60);
            HWND now_fg = GetForegroundWindow();
            if (now_fg != target && GetAncestor(now_fg, GA_ROOT) != target) {
                SwitchToThisWindow(target, TRUE);
                Sleep(60);
                now_fg = GetForegroundWindow();
            }
            if (now_fg != target && GetAncestor(now_fg, GA_ROOT) != target) {
                char act_t[96] = {0};
                get_win_title_u8(now_fg, act_t, sizeof(act_t));
                snprintf(out_ev, ev_cap, "focus_window_failed: %.80s (fg=%.60s)", wt, act_t[0] ? act_t : "none");
                return -1;
            }
            snprintf(out_ev, ev_cap, "Focused: %s", wt);
        } else if (strcmp(action, "minimize_window") == 0) {
            ShowWindow(target, SW_MINIMIZE);
            snprintf(out_ev, ev_cap, "Minimized: %s", wt);
        } else if (strcmp(action, "maximize_window") == 0) {
            ShowWindow(target, SW_MAXIMIZE);
            snprintf(out_ev, ev_cap, "Maximized: %s", wt);
        } else {
            PostMessageW(target, WM_CLOSE, 0, 0);
            snprintf(out_ev, ev_cap, "Closed: %s", wt);
        }
        return 0;
    }
    snprintf(out_ev, ev_cap, "unsupported_host_control: %s", action);
    return -1;
}

typedef struct {
    char final_reply[CHAT_TEXT_CAP];
} SseStreamAcc;

typedef struct {
    char name[128];
    char win_path[512];
} ArtifactPost;

typedef struct {
    char tool[64];
    char target[80];
    char status[24];
    char output[512];
} ToolEventPost;

typedef struct {
    char invocation_id[48];
    char tool[64];
    char target[128];
} ApprovalPost;

static void on_chat_sse_line(const char *line, void *user_ctx) {
    SseStreamAcc *acc = (SseStreamAcc *)user_ctx;
    const char *p = line;
    if (strncmp(p, "data:", 5) != 0) return;
    p += 5;
    while (*p == ' ') p++;
    if (strstr(p, "\"thought\"")) {
        char delta[512] = {0};
        if (json_extract_str(p, "delta", delta, sizeof(delta)) && delta[0]) {
            PostMessageW(g.hwnd_main, WM_LILA_THOUGHT, 0, (LPARAM)_strdup(delta));
        }
    } else if (strstr(p, "\"answer_delta\"")) {
        char delta[512] = {0};
        if (json_extract_str(p, "delta", delta, sizeof(delta)) && delta[0]) {
            size_t cur = strlen(acc->final_reply);
            if (cur + strlen(delta) + 1 < sizeof(acc->final_reply)) strcat(acc->final_reply, delta);
            PostMessageW(g.hwnd_main, WM_LILA_CHAT_DELTA, 0, (LPARAM)_strdup(delta));
        }
    } else if (strstr(p, "\"agent_phase\"")) {
        char ph[160] = {0};
        if (json_extract_str(p, "phase", ph, sizeof(ph)) && ph[0]) {
            PostMessageW(g.hwnd_main, WM_LILA_THOUGHT, 1, (LPARAM)_strdup(ph));
        }
    } else if (strstr(p, "\"tool_event\"")) {
        ToolEventPost *tp = (ToolEventPost *)calloc(1, sizeof(ToolEventPost));
        if (tp) {
            json_extract_str(p, "tool", tp->tool, sizeof(tp->tool));
            json_extract_str(p, "target", tp->target, sizeof(tp->target));
            json_extract_str(p, "status", tp->status, sizeof(tp->status));
            json_extract_str(p, "output", tp->output, sizeof(tp->output));
            if (tp->tool[0]) PostMessageW(g.hwnd_main, WM_LILA_TOOL_EVENT, 0, (LPARAM)tp);
            else free(tp);
        }
    } else if (strstr(p, "\"approval\"")) {
        ApprovalPost *ap = (ApprovalPost *)calloc(1, sizeof(ApprovalPost));
        if (ap) {
            json_extract_str(p, "invocation_id", ap->invocation_id, sizeof(ap->invocation_id));
            json_extract_str(p, "tool", ap->tool, sizeof(ap->tool));
            json_extract_str(p, "target", ap->target, sizeof(ap->target));
            if (ap->invocation_id[0]) PostMessageW(g.hwnd_main, WM_LILA_APPROVAL, 0, (LPARAM)ap);
            else free(ap);
        }
    } else if (strstr(p, "\"artifact\"")) {
        ArtifactPost *ap = (ArtifactPost *)calloc(1, sizeof(ArtifactPost));
        if (ap) {
            json_extract_str(p, "name", ap->name, sizeof(ap->name));
            json_extract_str(p, "win_path", ap->win_path, sizeof(ap->win_path));
            if (!ap->win_path[0]) json_extract_str(p, "path", ap->win_path, sizeof(ap->win_path));
            PostMessageW(g.hwnd_main, WM_LILA_ARTIFACT, 0, (LPARAM)ap);
        }
    } else if (strstr(p, "\"answer_done\"")) {
        char *th = (char *)calloc(1, 512);
        if (th) {
            if (json_extract_str(p, "thought_summary", th, 512) && th[0]) {
                PostMessageW(g.hwnd_main, WM_LILA_THOUGHT, 1, (LPARAM)th);
            } else {
                free(th);
            }
        }
        char *full = (char *)calloc(1, CHAT_TEXT_CAP);
        if (full) {
            if (json_extract_str(p, "response", full, CHAT_TEXT_CAP) && full[0]) {
                snprintf(acc->final_reply, sizeof(acc->final_reply), "%s", full);
            }
            free(full);
        }
    }
}

static DWORD WINAPI chat_stream_worker(LPVOID arg) {
    char *user_text = (char *)arg;
    char *esc = (char *)calloc(1, 16384);
    char *img = g.attached_image_b64;
    g.attached_image_b64 = NULL;
    size_t pay_cap = 18432 + (img ? strlen(img) : 0);
    char *payload = (char *)calloc(1, pay_cap);
    SseStreamAcc *acc = (SseStreamAcc *)calloc(1, sizeof(SseStreamAcc));
    if (!esc || !payload || !acc) {
        free(user_text); free(esc); free(payload); free(acc); free(img);
        InterlockedExchange(&g.chat_busy, 0);
        return 0;
    }
    json_escape_str(user_text, esc, 16384);
    free(user_text);
    if (img && img[0]) {
        snprintf(payload, pay_cap, "{\"text\":\"%s\",\"stream\":true,\"image_base64\":\"%s\"}", esc, img);
    } else {
        snprintf(payload, pay_cap, "{\"text\":\"%s\",\"stream\":true}", esc);
    }
    free(img);

    LilaSchannelAuth a = make_schannel_auth();
    int rc = lila_schannel_sse_post(&a, 8765, "/chat", payload, on_chat_sse_line, acc);
    InterlockedExchange(&g.chat_busy, 0);
    if (rc != 0) {
        PostMessageW(g.hwnd_main, WM_LILA_CHAT_DONE, 0, (LPARAM)_strdup("Cannot reach Lila C11 daemon on 127.0.0.1:8765."));
    } else {
        PostMessageW(g.hwnd_main, WM_LILA_CHAT_DONE, 1, (LPARAM)_strdup(acc->final_reply));
    }
    free(esc); free(payload); free(acc);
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
        json_extract_str(buf, "engine_version", si->engine_version, sizeof(si->engine_version));
        si->cartridge_version  = (int)json_get_ll_key(buf, "cartridge_version", 0);
        si->n_layers           = (int)json_get_ll_key(buf, "n_layers", 0);
        si->hidden_size        = (int)json_get_ll_key(buf, "hidden_size", 0);
        si->model_size_mb      = json_get_ll_key(buf, "model_size_mb", 0);
        si->prefix_cache_ready = (strstr(buf, "\"prefix_cache_ready\":true") != NULL) ? 1 : 0;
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
        if (lila_http_json("GET", "/subagents", NULL, buf, 16384) == 0) {
            si->subagent_active = (int)json_get_ll_key(buf, "active", 0);
            const char *sp = strstr(buf, "\"subagents\"");
            if (sp) {
                while ((sp = strstr(sp, "{\"id\":\"")) != NULL && si->subagent_count < 12) {
                    int idx = si->subagent_count;
                    json_extract_str(sp, "id", si->subagents[idx].id, sizeof(si->subagents[0].id));
                    json_extract_str(sp, "role", si->subagents[idx].role, sizeof(si->subagents[0].role));
                    json_extract_str(sp, "status", si->subagents[idx].status, sizeof(si->subagents[0].status));
                    json_extract_str(sp, "question", si->subagents[idx].question, sizeof(si->subagents[0].question));
                    json_extract_str(sp, "result_preview", si->subagents[idx].preview, sizeof(si->subagents[0].preview));
                    si->subagent_count++;
                    sp += 7;
                }
            }
        }

        memset(buf, 0, 16384);
        if (lila_http_json("GET", "/hub/devices", NULL, buf, 16384) == 0) {
            const char *dp = strstr(buf, "\"devices\"");
            if (dp) {
                while ((dp = strstr(dp, "{\"node_id\":\"")) != NULL && si->device_count < SYSINFO_MAX_DEVICES) {
                    int idx = si->device_count;
                    LilaDeviceInfo *dv = &si->devices[idx];
                    json_extract_str(dp, "node_id", dv->node_id, sizeof(dv->node_id));
                    json_extract_str(dp, "device_type", dv->device_type, sizeof(dv->device_type));
                    json_extract_str(dp, "local_host", dv->local_host, sizeof(dv->local_host));
                    dv->local_port = (int)json_get_ll_key(dp, "local_port", 0);
                    json_extract_str(dp, "relay_host", dv->relay_host, sizeof(dv->relay_host));
                    dv->relay_port = (int)json_get_ll_key(dp, "relay_port", 0);
                    json_extract_str(dp, "transport_mode", dv->transport_mode, sizeof(dv->transport_mode));
                    json_extract_str(dp, "active_route", dv->active_route, sizeof(dv->active_route));
                    dv->last_rtt_ms = (int)json_get_ll_key(dp, "rtt_ms", -1);
                    json_extract_str(dp, "device_name", dv->device_name, sizeof(dv->device_name));
                    json_extract_str(dp, "device_details", dv->device_details, sizeof(dv->device_details));
                    json_extract_str(dp, "link_medium", dv->link_medium, sizeof(dv->link_medium));
                    json_extract_str(dp, "link_freq", dv->link_freq, sizeof(dv->link_freq));
                    si->device_count++;
                    dp += 12;
                }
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

        memset(buf, 0, 16384);
        if (lila_http_json("GET", "/tasks", NULL, buf, 16384) == 0) {
            const char *kp = buf;
            while ((kp = strstr(kp, "{\"id\":")) != NULL && si->task_count < SYSINFO_MAX_TASKS) {
                LilaTaskInfo *tk = &si->tasks[si->task_count];
                memset(tk, 0, sizeof(*tk));
                (void)json_extract_str(kp, "id", tk->id, sizeof(tk->id));
                (void)json_extract_str(kp, "kind", tk->kind, sizeof(tk->kind));
                (void)json_extract_str(kp, "message", tk->message, sizeof(tk->message));
                const char *ip = strstr(kp, "\"interval_sec\":");
                const char *ke = strchr(kp, '}');
                if (ip && (!ke || ip < ke)) tk->interval_sec = atoi(ip + 15);
                si->task_count++;
                kp += 6;
            }
        }

        memset(buf, 0, 16384);
        if (lila_http_json("GET", "/harness/evolve/status", NULL, buf, 16384) == 0) {
            si->evolve_total_proposals = (int)json_get_ll_key(buf, "proposals", 0);
            si->evolve_candidates = (int)json_get_ll_key(buf, "candidates", 0);
        }

        memset(buf, 0, 16384);
        if (lila_http_json("GET", "/harness/evolve/proposals", NULL, buf, 16384) == 0) {
            si->evolve_pending = (int)json_get_ll_key(buf, "pending", 0);
            const char *pp = buf;
            while ((pp = strstr(pp, "{\"id\":")) != NULL && si->evolve_prop_count < 8) {
                int idx = si->evolve_prop_count;
                (void)json_extract_str(pp, "id", si->evolve_props[idx].id, sizeof(si->evolve_props[0].id));
                (void)json_extract_str(pp, "failure_cluster", si->evolve_props[idx].cluster, sizeof(si->evolve_props[0].cluster));
                (void)json_extract_str(pp, "component", si->evolve_props[idx].component, sizeof(si->evolve_props[0].component));
                (void)json_extract_str(pp, "hypothesis", si->evolve_props[idx].hypothesis, sizeof(si->evolve_props[0].hypothesis));
                (void)json_extract_str(pp, "status", si->evolve_props[idx].status, sizeof(si->evolve_props[0].status));
                if (si->evolve_props[idx].id[0]) si->evolve_prop_count++;
                pp += 6;
            }
        }

        memset(buf, 0, 16384);
        if (lila_http_json("GET", "/harness/evolve/reviews", NULL, buf, 16384) == 0) {
            si->evolve_reviews = (int)json_get_ll_key(buf, "count", 0);
            const char *rp = buf;
            while ((rp = strstr(rp, "{\"review_id\":")) != NULL && si->evolve_rev_count < 6) {
                int idx = si->evolve_rev_count;
                (void)json_extract_str(rp, "review_id", si->evolve_revs[idx].id, sizeof(si->evolve_revs[0].id));
                (void)json_extract_str(rp, "outcome", si->evolve_revs[idx].outcome, sizeof(si->evolve_revs[0].outcome));
                si->evolve_revs[idx].rounds = (int)json_get_ll_key(rp, "rounds", 0);
                si->evolve_revs[idx].max_rounds = (int)json_get_ll_key(rp, "max_rounds", 0);
                (void)json_extract_str(rp, "summary", si->evolve_revs[idx].summary, sizeof(si->evolve_revs[0].summary));
                if (si->evolve_revs[idx].id[0]) si->evolve_rev_count++;
                rp += 13;
            }
        }
    }

    free(buf);
    InterlockedExchange(&g.sysinfo_busy, 0);
    PostMessageW(g.hwnd_main, WM_LILA_SYSINFO, 0, (LPARAM)si);
    return 0;
}

static void trigger_sysinfo_refresh(void);

static DWORD WINAPI evolve_decide_worker(LPVOID arg) {
    char *spec = (char *)arg;
    if (!spec) return 0;
    char *tab = strchr(spec, '\t');
    if (tab) {
        *tab = '\0';
        const char *pid = spec;
        const char *dec = tab + 1;
        char body[192], resp[512] = {0};
        snprintf(body, sizeof(body), "{\"id\":\"%s\",\"decision\":\"%s\"}", pid, dec);
        (void)lila_http_json("POST", "/harness/evolve/proposals/decide", body, resp, sizeof(resp));
    }
    free(spec);
    trigger_sysinfo_refresh();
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

/* Lila Live Voice Playback: 16-slot Speech Clause Queue (Kokoro-82M via /voice/speak) */
#define SPEAK_Q_CAP 16
static CRITICAL_SECTION g_speak_cs;
static HANDLE g_speak_sem = NULL;
static int g_speak_cs_init = 0;
static char *g_speak_q[SPEAK_Q_CAP];
static int g_speak_head = 0, g_speak_tail = 0, g_speak_count = 0;
static HANDLE g_speak_thread = NULL;

static void init_speak_queue(void) {
    if (!g_speak_cs_init) {
        InitializeCriticalSection(&g_speak_cs);
        g_speak_sem = CreateSemaphoreW(NULL, 0, SPEAK_Q_CAP, NULL);
        g_speak_cs_init = 1;
    }
}

static DWORD WINAPI speech_queue_worker(LPVOID arg) {
    (void)arg;
    for (;;) {
        WaitForSingleObject(g_speak_sem, INFINITE);
        char *clause = NULL;
        EnterCriticalSection(&g_speak_cs);
        if (g_speak_count > 0) {
            clause = g_speak_q[g_speak_head];
            g_speak_q[g_speak_head] = NULL;
            g_speak_head = (g_speak_head + 1) % SPEAK_Q_CAP;
            g_speak_count--;
        }
        LeaveCriticalSection(&g_speak_cs);
        if (!clause) continue;

        if (!g.is_muted && g.tts_replies_enabled) {
            char *esc = (char *)calloc(1, 4096);
            char *payload = (char *)calloc(1, 4608);
            if (esc && payload) {
                json_escape_str(clause, esc, 4096);
                snprintf(payload, 4608, "{\"text\":\"%s\"}", esc);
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
            }
            free(esc); free(payload);
        }
        free(clause);

        EnterCriticalSection(&g_speak_cs);
        int rem = g_speak_count;
        LeaveCriticalSection(&g_speak_cs);
        if (rem == 0) PostMessageW(g.hwnd_main, WM_LILA_SPEAK_DONE, 0, 0);
    }
    return 0;
}

static void stop_lila_speaking(void) {
    if (g_speak_cs_init) {
        EnterCriticalSection(&g_speak_cs);
        while (g_speak_count > 0) {
            free(g_speak_q[g_speak_head]);
            g_speak_q[g_speak_head] = NULL;
            g_speak_head = (g_speak_head + 1) % SPEAK_Q_CAP;
            g_speak_count--;
        }
        LeaveCriticalSection(&g_speak_cs);
    }
    PlaySoundW(NULL, NULL, 0);
    InterlockedExchange(&g.speaking_active, 0);
}

static void enqueue_speak_clause(const char *text) {
    if (!g.tts_replies_enabled || g.is_muted || !text) return;
    while (*text == ' ' || *text == '\t' || *text == '\r' || *text == '\n') text++;
    if (!*text) return;
    init_speak_queue();
    if (!g_speak_thread) {
        g_speak_thread = CreateThread(NULL, 0, speech_queue_worker, NULL, 0, NULL);
    }
    EnterCriticalSection(&g_speak_cs);
    int pushed = 0;
    if (g_speak_count < SPEAK_Q_CAP) {
        g_speak_q[g_speak_tail] = _strdup(text);
        g_speak_tail = (g_speak_tail + 1) % SPEAK_Q_CAP;
        g_speak_count++;
        pushed = 1;
    }
    LeaveCriticalSection(&g_speak_cs);
    if (pushed) {
        ReleaseSemaphore(g_speak_sem, 1, NULL);
        if (g.visual_state != LILA_VIS_SPEAKING) {
            g.visual_state = LILA_VIS_SPEAKING;
            snprintf(g.status_text, sizeof(g.status_text), "Speaking...");
            snprintf(g.dyn_title, sizeof(g.dyn_title), "Lila speaking");
            snprintf(g.dyn_sub, sizeof(g.dyn_sub), "Press Esc to interrupt");
            update_dynamic_island(1);
        }
    }
}

static void speak_reply_async(const char *text) {
    if (!g.tts_replies_enabled || g.is_muted || !text || !text[0]) return;
    stop_lila_speaking();
    enqueue_speak_clause(text);
}

static DWORD WINAPI history_load_worker(LPVOID arg) {
    (void)arg;
    char *resp = (char *)calloc(1, 65536);
    if (!resp) return 0;
    int rc = lila_http_json("GET", "/conversations/history", NULL, resp, 65536);
    PostMessageW(g.hwnd_main, WM_LILA_HISTORY, (WPARAM)(rc == 0 ? 1 : 0), (LPARAM)resp);
    return 0;
}

static DWORD WINAPI device_probe_worker(LPVOID arg) {
    (void)arg;
    char *resp = (char *)calloc(1, 4096);
    if (resp) {
        (void)lila_http_json("POST", "/hub/devices/probe", "{}", resp, 4096);
        free(resp);
    }
    trigger_sysinfo_refresh();
    return 0;
}

static DWORD WINAPI device_action_worker(LPVOID arg) {
    char *spec = (char *)arg; /* format: "R\t<node_id>" or "P\t<node_id>" or "A\t<json>" */
    if (!spec) return 0;
    char *resp = (char *)calloc(1, 4096);
    if (resp) {
        if (spec[0] == 'R' && spec[1] == '\t') {
            char payload[256];
            snprintf(payload, sizeof(payload), "{\"node_id\":\"%s\"}", spec + 2);
            (void)lila_http_json("POST", "/hub/devices/remove", payload, resp, 4096);
        } else if (spec[0] == 'P' && spec[1] == '\t') {
            char payload[512];
            snprintf(payload, sizeof(payload), "{\"node_id\":\"%s\",\"action\":\"ping\",\"params_json\":\"{}\"}", spec + 2);
            (void)lila_http_json("POST", "/hub/devices/cmd", payload, resp, 4096);
            (void)lila_http_json("POST", "/hub/devices/probe", "{}", resp, 4096);
        } else if (spec[0] == 'A' && spec[1] == '\t') {
            (void)lila_http_json("POST", "/hub/devices/register", spec + 2, resp, 4096);
            (void)lila_http_json("POST", "/hub/devices/probe", "{}", resp, 4096);
        }
        free(resp);
    }
    free(spec);
    trigger_sysinfo_refresh();
    return 0;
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
        if (!(kb->flags & LLKHF_INJECTED) && is_down && (vk == VK_ESCAPE || !is_lila_window_focused())) {
            g.last_human_input_ms = lila_hal_now_ms();
        }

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
            uint64_t now_esc = lila_hal_now_ms();
            if (g.last_esc_ms > 0 && (now_esc - g.last_esc_ms) <= 1000u) {
                InterlockedExchange(&g.act_killed, 1);
                CreateThread(NULL, 0, kill_switch_worker, NULL, 0, NULL);
            }
            g.last_esc_ms = now_esc;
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

static void apply_clean_rounded_dwm(HWND hwnd) {
    if (!hwnd) return;
    HMODULE dwm = LoadLibraryA("dwmapi.dll");
    if (!dwm) return;
    typedef HRESULT (WINAPI *pfn_DwmSetAttr)(HWND, DWORD, LPCVOID, DWORD);
    pfn_DwmSetAttr set_attr = NULL;
    FARPROC fp = GetProcAddress(dwm, "DwmSetWindowAttribute");
    if (fp) {
        memcpy(&set_attr, &fp, sizeof(fp));
        DWORD corner = 2; /* DWMWCP_ROUND */
        set_attr(hwnd, 33, &corner, sizeof(corner)); /* DWMWA_WINDOW_CORNER_PREFERENCE */
        DWORD no_border = 0xFFFFFFFEu; /* DWMWA_COLOR_NONE */
        set_attr(hwnd, 34, &no_border, sizeof(no_border)); /* DWMWA_BORDER_COLOR */
    }
    FreeLibrary(dwm);
}

static void sync_backdrop(int show_backdrop) {
    if (!g.hwnd_backdrop || !g.hwnd_main) return;
    if (!show_backdrop || g.dragging || g.animating_bounds || g.tucked || !g.expanded) {
        ShowWindow(g.hwnd_backdrop, SW_HIDE);
        return;
    }
    RECT rc;
    GetWindowRect(g.hwnd_main, &rc);
    int w = rc.right - rc.left, h = rc.bottom - rc.top;
    SetWindowPos(g.hwnd_backdrop, g.hwnd_main, rc.left, rc.top, w, h, SWP_NOACTIVATE);
    HDC hdc = GetDC(g.hwnd_backdrop);
    float rad = (float)S(22);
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
static void toggle_work_drawer(void);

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
        case WM_LBUTTONUP: {
            KillTimer(hwnd, TIMER_PEEK_HIDE);
            ShowWindow(hwnd, SW_HIDE);
            if (strcmp(g.peek_action, "open_evolve") == 0) {
                g.peek_action[0] = '\0';
                g.drawer_tab = 6;
                g.drawer_scroll_y = 0;
                if (g.hwnd_drawer) {
                    if (!IsWindowVisible(g.hwnd_drawer)) toggle_work_drawer();
                    else {
                        trigger_sysinfo_refresh();
                        InvalidateRect(g.hwnd_drawer, NULL, FALSE);
                    }
                }
            } else {
                set_expanded(1, 1);
            }
            return 0;
        }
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
                    lila_fill_rounded_box(&g.gp, gr, 1.0f, 1.0f, (float)w - 3.0f, (float)h - 3.0f,
                                          14.0f * g.dpi_scale, g.gp_pill, g.gp_pal_border, 1.3f);
                    g.gp.DeletePath(p);
                }
                g.gp.DeleteGraphics(gr);
            }
            SetBkMode(hdc, TRANSPARENT);
            SetTextColor(hdc, g.col_text);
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
    (void)border_col;
    lila_fill_rounded_box(&g.gp, gr, x, y, w, h, 14.0f * g.dpi_scale,
                          g.gp_pill, g.gp_pal_border, 1.0f);
    /* Subtle top glass highlight */
    GpPath *p = lila_make_rounded_rect(&g.gp, x + 1.0f, y + 1.0f, w - 2.0f, 18.0f * g.dpi_scale, 13.0f * g.dpi_scale);
    if (p) {
        GpRectF rf = { x, y, w, 18.0f * g.dpi_scale };
        GpLineGradient *lg = NULL;
        GpARGB hi = g.is_light_eff ? GP_ARGB(28, 255, 255, 255) : g.gp_pal_glow;
        if (g.gp.CreateLineBrush(&rf, hi, GP_ARGB(0, 255, 255, 255),
                                 90.0f, FALSE, GP_WRAP_TILE_FLIP_XY, &lg) == 0 && lg) {
            g.gp.FillPath(gr, lg, p);
            g.gp.DeleteBrush(lg);
        }
        g.gp.DeletePath(p);
    }
}

static void open_pair_device_modal(void);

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
            /* 7 Sidebar Nav Pills (left rail x in [14..sideW-8], y = 68 + t*40) */
            int sideW = S(156);
            if (x >= S(14) && x <= sideW - S(8) && y >= S(68) && y < S(68) + 7 * S(40)) {
                int t = (y - S(68)) / S(40);
                if (t >= 0 && t < 7) {
                    g.drawer_tab = t;
                    g.drawer_scroll_y = 0;
                    InvalidateRect(hwnd, NULL, FALSE);
                    return 0;
                }
            }
            /* Interactive Evolve Tab (tab 6) */
            if (g.drawer_tab == 6) {
                POINT pt = { x, y };
                for (int i = 0; i < g.sysinfo.evolve_prop_count && i < 8; ++i) {
                    if (PtInRect(&g.drawer_ev_approve_rects[i], pt)) {
                        char spec[96];
                        snprintf(spec, sizeof(spec), "%s\tapproved", g.sysinfo.evolve_props[i].id);
                        CreateThread(NULL, 0, evolve_decide_worker, _strdup(spec), 0, NULL);
                        return 0;
                    }
                    if (PtInRect(&g.drawer_ev_reject_rects[i], pt)) {
                        char spec[96];
                        snprintf(spec, sizeof(spec), "%s\trejected", g.sysinfo.evolve_props[i].id);
                        CreateThread(NULL, 0, evolve_decide_worker, _strdup(spec), 0, NULL);
                        return 0;
                    }
                }
            }
            /* Interactive Devices Tab (tab 2) */
            if (g.drawer_tab == 2) {
                POINT pt = { x, y };
                if (PtInRect(&g.drawer_dev_probe_rect, pt)) {
                    CreateThread(NULL, 0, device_probe_worker, NULL, 0, NULL);
                    return 0;
                }
                if (PtInRect(&g.drawer_dev_pair_rect, pt)) {
                    open_pair_device_modal();
                    return 0;
                }
                if (PtInRect(&g.drawer_dev_copy_rect, pt)) {
                    copy_text_to_clipboard(hwnd, g.qr_url);
                    g.qr_copied_until_ms = lila_hal_now_ms() + 1800u;
                    InvalidateRect(hwnd, NULL, FALSE);
                    return 0;
                }
                if (PtInRect(&g.drawer_dev_ip_rect, pt)) {
                    lila_companion_cycle_ip();
                    refresh_companion_qr();
                    InvalidateRect(hwnd, NULL, FALSE);
                    return 0;
                }
                if (PtInRect(&g.drawer_dev_new_rect, pt)) {
                    lila_companion_rotate_token();
                    refresh_companion_qr();
                    InvalidateRect(hwnd, NULL, FALSE);
                    return 0;
                }
                for (int i = 0; i < g.sysinfo.device_count; ++i) {
                    if (PtInRect(&g.drawer_dev_ping_rects[i], pt)) {
                        char spec[96];
                        snprintf(spec, sizeof(spec), "P\t%s", g.sysinfo.devices[i].node_id);
                        CreateThread(NULL, 0, device_action_worker, _strdup(spec), 0, NULL);
                        return 0;
                    }
                    if (PtInRect(&g.drawer_dev_rm_rects[i], pt)) {
                        char spec[96];
                        snprintf(spec, sizeof(spec), "R\t%s", g.sysinfo.devices[i].node_id);
                        CreateThread(NULL, 0, device_action_worker, _strdup(spec), 0, NULL);
                        return 0;
                    }
                }
            }
            /* Interactive Capability Toggle in Capabilities Tab (tab 3) */
            if (g.drawer_tab == 3) {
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
            int sideW = S(156);
            int padX = sideW + S(16);
            int cardW = w - padX - S(16);
            int body_top = S(62);
            int view_h = h - body_top - S(12);

            /* Estimate content height per tab for smooth mouse-wheel scroll */
            int total_content = S(440);
            if (g.drawer_tab == 0) total_content = S(490);
            else if (g.drawer_tab == 1) total_content = S(100) + ((si->mod_count + 1) / 2) * S(66) + S(70);
            else if (g.drawer_tab == 2) total_content = S(96) + S(154) + (si->device_count > 0 ? si->device_count : 1) * S(82) + S(30);
            else if (g.drawer_tab == 3) total_content = S(96) + si->cap_item_count * S(58) + S(20);
            else if (g.drawer_tab == 4) total_content = S(220) + (si->pending_approvals + si->trace_count + si->subagent_count) * S(32) + S(40);
            else if (g.drawer_tab == 5) total_content = S(96) + (si->task_count > 0 ? si->task_count : 1) * S(56) + S(30);
            else if (g.drawer_tab == 6) total_content = S(110) + (si->evolve_prop_count > 0 ? si->evolve_prop_count : 1) * S(114) + (si->evolve_rev_count > 0 ? si->evolve_rev_count : 1) * S(58) + S(40);
            g.drawer_max_scroll = (total_content > view_h) ? (total_content - view_h) : 0;
            if (g.drawer_scroll_y > g.drawer_max_scroll) g.drawer_scroll_y = g.drawer_max_scroll;
            if (g.drawer_scroll_y < 0) g.drawer_scroll_y = 0;

            memset(g.drawer_cap_rects, 0, sizeof(g.drawer_cap_rects));
            memset(&g.drawer_dev_probe_rect, 0, sizeof(g.drawer_dev_probe_rect));
            memset(&g.drawer_dev_pair_rect, 0, sizeof(g.drawer_dev_pair_rect));
            memset(g.drawer_dev_ping_rects, 0, sizeof(g.drawer_dev_ping_rects));
            memset(g.drawer_dev_rm_rects, 0, sizeof(g.drawer_dev_rm_rects));
            memset(g.drawer_ev_approve_rects, 0, sizeof(g.drawer_ev_approve_rects));
            memset(g.drawer_ev_reject_rects, 0, sizeof(g.drawer_ev_reject_rects));

            GpGraphics *gr = NULL;
            if (g.gp.CreateFromHDC(mdc, &gr) == 0 && gr) {
                g.gp.GraphicsClear(gr, g.gp_bg);
                lila_fill_rounded_box(&g.gp, gr, 0.5f, 0.5f, (float)(w - 1), (float)(h - 1),
                                      18.0f * g.dpi_scale, g.gp_bg, g.gp_pal_border, 1.2f);

                /* Header orb + Refresh pill + Close X */
                lila_draw_avatar(&g.gp, gr, (float)S(14), (float)S(11), (float)S(32), (float)S(32),
                                 si->daemon_ok ? LILA_VIS_IDLE : LILA_VIS_DISCONNECTED, g.is_muted, g.orb_phase, 0, 0.0f);
                lila_fill_rounded_box(&g.gp, gr, (float)(w - S(110)), (float)S(14), (float)S(62), (float)S(26),
                                      13.0f * g.dpi_scale, g.gp_pal_tint, g.gp_pal_border, 1.0f);
                LilaIconBtnStyle cb = { LILA_ICON_CLOSE, 0, 0, 0, 0, 0, 1, 0, 0, 0.0f, LILA_VIS_IDLE };
                lila_draw_icon_button(&g.gp, gr, (float)(w - S(40)), (float)S(13), (float)S(28), (float)S(28), &cb);

                /* Left Sidebar Panel + 7 Vertical Nav Pills */
                lila_fill_rounded_box(&g.gp, gr, (float)S(10), (float)body_top, (float)(sideW - S(12)), (float)view_h,
                                      14.0f * g.dpi_scale, g.gp_pill, g.gp_border, 0.8f);
                for (int t = 0; t < 7; ++t) {
                    int ty0 = S(68) + t * S(40);
                    int sel = (g.drawer_tab == t);
                    lila_fill_rounded_box(&g.gp, gr, (float)S(16), (float)ty0, (float)(sideW - S(24)), (float)S(34),
                                          10.0f * g.dpi_scale,
                                          sel ? g.gp_accent : GP_ARGB(0, 0, 0, 0),
                                          sel ? g.gp_pal_border : GP_ARGB(0, 0, 0, 0),
                                          sel ? 1.2f : 0.0f);
                }

                /* Clip scrollable right-pane body */
                GpPath *clip = lila_make_rounded_rect(&g.gp, (float)(sideW + S(4)), (float)body_top, (float)(w - sideW - S(12)), (float)view_h, 10.0f * g.dpi_scale);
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
                    /* Tab 2: Device Coordinator (Close No-Internet + Far Relay) */
                    draw_elevated_card(gr, (float)padX, (float)y, (float)cardW, (float)S(68), GP_ARGB(60, 70, 225, 255));
                    g.drawer_dev_probe_rect = (RECT){ padX + cardW - S(196), y + S(20), padX + cardW - S(114), y + S(46) };
                    g.drawer_dev_pair_rect  = (RECT){ padX + cardW - S(106), y + S(20), padX + cardW - S(12),  y + S(46) };
                    lila_fill_rounded_box(&g.gp, gr, (float)g.drawer_dev_probe_rect.left, (float)g.drawer_dev_probe_rect.top,
                                          (float)S(82), (float)S(26), 10.0f * g.dpi_scale,
                                          GP_ARGB(255, 28, 38, 56), GP_ARGB(90, 124, 156, 255), 1.0f);
                    lila_fill_rounded_box(&g.gp, gr, (float)g.drawer_dev_pair_rect.left, (float)g.drawer_dev_pair_rect.top,
                                          (float)S(94), (float)S(26), 10.0f * g.dpi_scale,
                                          GP_ARGB(255, 24, 68, 54), GP_ARGB(140, 94, 224, 160), 1.0f);
                    y += S(78);
                    /* Phone Quick-Pair QR Card (Zero Termux) */
                    draw_elevated_card(gr, (float)padX, (float)y, (float)cardW, (float)S(144), GP_ARGB(90, 94, 224, 160));
                    {
                        float qbox_x = (float)(padX + S(14));
                        float qbox_y = (float)(y + S(14));
                        float qbox_sz = (float)S(116);
                        lila_fill_rounded_box(&g.gp, gr, qbox_x, qbox_y, qbox_sz, qbox_sz, 8.0f * g.dpi_scale,
                                              GP_ARGB(255, 248, 250, 255), GP_ARGB(255, 248, 250, 255), 0.0f);
                        if (g.qr_ready) {
                            GpBrush *dark_br = NULL;
                            if (g.gp.CreateSolidFill(GP_ARGB(255, 11, 15, 25), &dark_br) == 0 && dark_br) {
                                float pad_q = (float)S(8);
                                float mod_sz = (qbox_sz - 2.0f * pad_q) / (float)LILA_QR_SIZE;
                                for (int ry = 0; ry < LILA_QR_SIZE; ++ry) {
                                    for (int rx = 0; rx < LILA_QR_SIZE; ++rx) {
                                        if (g.qr_mat[ry * LILA_QR_SIZE + rx]) {
                                            g.gp.FillRectangle(gr, dark_br,
                                                               qbox_x + pad_q + (float)rx * mod_sz,
                                                               qbox_y + pad_q + (float)ry * mod_sz,
                                                               mod_sz + 0.35f, mod_sz + 0.35f);
                                        }
                                    }
                                }
                                g.gp.DeleteBrush(dark_br);
                            }
                        }
                        int bx0 = padX + S(142);
                        g.drawer_dev_copy_rect = (RECT){ bx0, y + S(104), bx0 + S(76), y + S(130) };
                        g.drawer_dev_ip_rect   = (RECT){ bx0 + S(82), y + S(104), bx0 + S(158), y + S(130) };
                        g.drawer_dev_new_rect  = (RECT){ bx0 + S(164), y + S(104), bx0 + S(238), y + S(130) };
                        lila_fill_rounded_box(&g.gp, gr, (float)g.drawer_dev_copy_rect.left, (float)g.drawer_dev_copy_rect.top,
                                              (float)S(76), (float)S(26), 9.0f * g.dpi_scale,
                                              GP_ARGB(255, 28, 42, 64), GP_ARGB(100, 70, 225, 255), 1.0f);
                        lila_fill_rounded_box(&g.gp, gr, (float)g.drawer_dev_ip_rect.left, (float)g.drawer_dev_ip_rect.top,
                                              (float)S(76), (float)S(26), 9.0f * g.dpi_scale,
                                              GP_ARGB(255, 34, 40, 66), GP_ARGB(100, 124, 156, 255), 1.0f);
                        lila_fill_rounded_box(&g.gp, gr, (float)g.drawer_dev_new_rect.left, (float)g.drawer_dev_new_rect.top,
                                              (float)S(74), (float)S(26), 9.0f * g.dpi_scale,
                                              GP_ARGB(255, 24, 60, 48), GP_ARGB(110, 94, 224, 160), 1.0f);
                    }
                    y += S(154);
                    for (int i = 0; i < si->device_count; ++i) {
                        const LilaDeviceInfo *dv = &si->devices[i];
                        int is_loc = (strcmp(dv->active_route, "local_offline") == 0);
                        int is_rel = (strcmp(dv->active_route, "relay_online") == 0);
                        GpARGB brd = is_loc ? GP_ARGB(140, 94, 224, 160) : (is_rel ? GP_ARGB(140, 70, 225, 255) : GP_ARGB(45, 255, 255, 255));
                        draw_elevated_card(gr, (float)padX, (float)y, (float)cardW, (float)S(72), brd);
                        g.drawer_dev_ping_rects[i] = (RECT){ padX + cardW - S(124), y + S(22), padX + cardW - S(72), y + S(46) };
                        g.drawer_dev_rm_rects[i]   = (RECT){ padX + cardW - S(66),  y + S(22), padX + cardW - S(12), y + S(46) };
                        lila_fill_rounded_box(&g.gp, gr, (float)g.drawer_dev_ping_rects[i].left, (float)g.drawer_dev_ping_rects[i].top,
                                              (float)S(52), (float)S(24), 9.0f * g.dpi_scale,
                                              GP_ARGB(255, 30, 38, 56), GP_ARGB(70, 124, 156, 255), 1.0f);
                        lila_fill_rounded_box(&g.gp, gr, (float)g.drawer_dev_rm_rects[i].left, (float)g.drawer_dev_rm_rects[i].top,
                                              (float)S(54), (float)S(24), 9.0f * g.dpi_scale,
                                              GP_ARGB(255, 58, 30, 34), GP_ARGB(90, 255, 110, 110), 1.0f);
                        y += S(82);
                    }
                } else if (g.drawer_tab == 3) {
                    /* Tab 3: Standalone Capability Engine + Interactive Skill Cards */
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
                } else if (g.drawer_tab == 4) {
                    /* Tab 4: Harness, Sandbox, Approvals & Verification Traces */
                    draw_elevated_card(gr, (float)padX, (float)y, (float)cardW, (float)S(72), GP_ARGB(60, 255, 184, 107));
                    y += S(82);
                    int appH = S(46) + (si->pending_approvals > 0 ? si->pending_approvals * S(26) : S(24));
                    draw_elevated_card(gr, (float)padX, (float)y, (float)cardW, (float)appH, GP_ARGB(55, 255, 184, 107));
                    y += appH + S(10);
                    int trH = S(46) + (si->trace_count > 0 ? si->trace_count * S(22) : S(24));
                    draw_elevated_card(gr, (float)padX, (float)y, (float)cardW, (float)trH, GP_ARGB(46, 124, 156, 255));
                } else if (g.drawer_tab == 5) {
                    /* Tab 5: Task Drawer (Reminders, Watches & Background Jobs) */
                    draw_elevated_card(gr, (float)padX, (float)y, (float)cardW, (float)S(64), GP_ARGB(60, 70, 225, 255));
                    y += S(74);
                    for (int i = 0; i < si->task_count; ++i) {
                        draw_elevated_card(gr, (float)padX, (float)y, (float)cardW, (float)S(48), GP_ARGB(50, 94, 224, 160));
                        y += S(56);
                    }
                } else {
                    /* Tab 6: Evolve (Reviews, Proposals & Lineage) */
                    draw_elevated_card(gr, (float)padX, (float)y, (float)cardW, (float)S(68), GP_ARGB(70, 176, 108, 255));
                    y += S(78);
                    for (int i = 0; i < si->evolve_prop_count && i < 8; ++i) {
                        int is_pend = (strcmp(si->evolve_props[i].status, "pending") == 0);
                        draw_elevated_card(gr, (float)padX, (float)y, (float)cardW, (float)S(104),
                                           is_pend ? GP_ARGB(140, 255, 184, 107) : GP_ARGB(46, 255, 255, 255));
                        if (is_pend) {
                            g.drawer_ev_approve_rects[i] = (RECT){ padX + cardW - S(156), y + S(70), padX + cardW - S(86), y + S(94) };
                            g.drawer_ev_reject_rects[i]  = (RECT){ padX + cardW - S(80),  y + S(70), padX + cardW - S(12), y + S(94) };
                            lila_fill_rounded_box(&g.gp, gr, (float)g.drawer_ev_approve_rects[i].left, (float)g.drawer_ev_approve_rects[i].top,
                                                  (float)S(70), (float)S(24), 9.0f * g.dpi_scale,
                                                  GP_ARGB(255, 24, 72, 54), GP_ARGB(140, 94, 224, 160), 1.0f);
                            lila_fill_rounded_box(&g.gp, gr, (float)g.drawer_ev_reject_rects[i].left, (float)g.drawer_ev_reject_rects[i].top,
                                                  (float)S(68), (float)S(24), 9.0f * g.dpi_scale,
                                                  GP_ARGB(255, 58, 30, 34), GP_ARGB(110, 255, 110, 110), 1.0f);
                        }
                        y += S(114);
                    }
                    y += S(28);
                    for (int i = 0; i < si->evolve_rev_count && i < 6; ++i) {
                        draw_elevated_card(gr, (float)padX, (float)y, (float)cardW, (float)S(50), GP_ARGB(42, 124, 156, 255));
                        y += S(58);
                    }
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

            SetTextColor(mdc, g.col_text);
            RECT rr = { w - S(110), S(14), w - S(48), S(40) };
            DrawTextW(mdc, L"Refresh", -1, &rr, DT_CENTER | DT_VCENTER | DT_SINGLELINE);

            /* Sidebar Nav Labels */
            static const wchar_t *k_tabs[7] = { L"System", L"Hub", L"Devices", L"Capabilities", L"Harness", L"Tasks", L"Evolve" };
            SelectObject(mdc, g.f_status);
            for (int t = 0; t < 7; ++t) {
                int ty0 = S(68) + t * S(40);
                SetTextColor(mdc, (g.drawer_tab == t) ? g.col_me_text : g.col_mute);
                RECT tabr = { S(26), ty0, sideW - S(14), ty0 + S(34) };
                if (t == 6 && si->evolve_pending > 0) {
                    wchar_t evlbl[32];
                    _snwprintf(evlbl, 32, L"Evolve (%d)", si->evolve_pending);
                    DrawTextW(mdc, evlbl, -1, &tabr, DT_LEFT | DT_VCENTER | DT_SINGLELINE);
                } else {
                    DrawTextW(mdc, k_tabs[t], -1, &tabr, DT_LEFT | DT_VCENTER | DT_SINGLELINE);
                }
            }

            /* Clip GDI text cleanly to scrollable right pane */
            int saved_dc = SaveDC(mdc);
            IntersectClipRect(mdc, sideW + S(4), body_top, w - S(8), body_top + view_h);

            int y = body_top + S(4) - g.drawer_scroll_y;
            int tx = padX + S(14), tw = w - padX - S(14);
            wchar_t wbuf[1024];

            if (g.drawer_tab == 0) {
                /* Card 1: Hardware & Performance */
                SelectObject(mdc, g.f_bold_sm);
                SetTextColor(mdc, g.col_accent2);
                RECT h1 = { tx, y + S(12), tw, y + S(30) };
                DrawTextW(mdc, L"HARDWARE & LIVE PERFORMANCE", -1, &h1, DT_LEFT | DT_SINGLELINE | DT_NOPREFIX);

                SelectObject(mdc, g.f_status);
                SetTextColor(mdc, g.col_text);
                _snwprintf(wbuf, 512, L"%hs", si->cpu_model[0] ? si->cpu_model : "Detecting processor...");
                RECT rcpu = { tx, y + S(34), tw, y + S(52) };
                DrawTextW(mdc, wbuf, -1, &rcpu, DT_LEFT | DT_SINGLELINE | DT_END_ELLIPSIS);

                SetTextColor(mdc, g.col_mute);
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
                SetTextColor(mdc, g.col_text);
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

                SetTextColor(mdc, g.col_mute);
                _snwprintf(wbuf, 256, L"Kernel: %hs", si->kernel[0] ? si->kernel : "Linux");
                RECT lkrn = { tx, y + S(200), tw, y + S(218) };
                DrawTextW(mdc, wbuf, -1, &lkrn, DT_LEFT | DT_SINGLELINE | DT_END_ELLIPSIS);
                y += S(236);

                /* Card 2: ASI Engine & Runtime Performance */
                SelectObject(mdc, g.f_bold_sm);
                SetTextColor(mdc, g.col_accent2);
                RECT h2 = { tx, y + S(12), tw, y + S(30) };
                DrawTextW(mdc, L"ASI ENGINE & RUNTIME PERFORMANCE", -1, &h2, DT_LEFT | DT_SINGLELINE | DT_NOPREFIX);

                SelectObject(mdc, g.f_status);
                SetTextColor(mdc, g.col_text);
                char dup[32]; fmt_uptime_str(si->uptime_ms / 1000, dup, sizeof(dup));
                const char *mname = si->model[0] ? si->model : (g.model_name[0] ? g.model_name : "lila_qwen35_08b_v26_r4.asi");
                _snwprintf(wbuf, 1024,
                    L"ASI Engine: v%hs   •   Cartridge v%d (%dL/%dH, %lld MB)\n"
                    L"Model: %hs\n"
                    L"Decode Speed: %.2f tok/s   •   Prefill: %.0f ms   •   Prefix Cache: %hs\n"
                    L"Transport: mTLS 1.2 (%hs)   •   OIA: %hs   •   Sensa: %d/8\n"
                    L"Voice: %hs   •   Always-Active (Fn+P): %hs\n"
                    L"Daemon Uptime: %hs   •   Chat Messages: %d",
                    si->engine_version[0] ? si->engine_version : "2.7.0",
                    si->cartridge_version ? si->cartridge_version : 2,
                    si->n_layers, si->hidden_size, si->model_size_mb,
                    mname, si->last_tok_s, si->last_prefill_ms,
                    si->prefix_cache_ready ? "Ready" : "Cold",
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
                SetTextColor(mdc, g.col_accent2);
                _snwprintf(wbuf, 256, L"LILA HUB CONNECTOR BOARD (ABI v%d)", si->hub_abi ? si->hub_abi : 1);
                RECT h1 = { tx, y + S(10), tw, y + S(28) };
                DrawTextW(mdc, wbuf, -1, &h1, DT_LEFT | DT_SINGLELINE);
                SelectObject(mdc, g.f_status);
                SetTextColor(mdc, g.col_mute);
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
                    SetTextColor(mdc, g.col_text);
                    _snwprintf(wbuf, 128, L"%hs", si->mod_ids[i]);
                    RECT nr = { tx0 + S(15), ty0 + S(9), tx0 + tileW - S(20), ty0 + S(28) };
                    DrawTextW(mdc, wbuf, -1, &nr, DT_LEFT | DT_SINGLELINE | DT_END_ELLIPSIS);
                    SelectObject(mdc, g.f_footer);
                    SetTextColor(mdc, g.col_mute);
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
                /* Tab 2: Device Coordinator (Close No-Internet + Far Relay) */
                SelectObject(mdc, g.f_bold_sm);
                SetTextColor(mdc, RGB(70, 225, 255));
                RECT h1 = { tx, y + S(10), tw - S(200), y + S(28) };
                DrawTextW(mdc, L"DEVICE COORDINATOR", -1, &h1, DT_LEFT | DT_SINGLELINE);
                SelectObject(mdc, g.f_status);
                SetTextColor(mdc, RGB(175, 186, 206));
                _snwprintf(wbuf, 256, L"%d paired devices (LAN No-Internet / Far Relay)", si->device_count);
                RECT s1 = { tx, y + S(32), tw - S(200), y + S(52) };
                DrawTextW(mdc, wbuf, -1, &s1, DT_LEFT | DT_SINGLELINE | DT_END_ELLIPSIS);
                SetTextColor(mdc, RGB(215, 226, 245));
                DrawTextW(mdc, L"Probe All", -1, &g.drawer_dev_probe_rect, DT_CENTER | DT_VCENTER | DT_SINGLELINE);
                SetTextColor(mdc, RGB(94, 224, 160));
                DrawTextW(mdc, L"+ Pair Device", -1, &g.drawer_dev_pair_rect, DT_CENTER | DT_VCENTER | DT_SINGLELINE);
                y += S(78);
                /* Phone Quick-Pair QR Card text */
                {
                    int qtx = padX + S(142);
                    SelectObject(mdc, g.f_bold_sm);
                    SetTextColor(mdc, RGB(94, 224, 160));
                    RECT qh = { qtx, y + S(14), tw, y + S(32) };
                    DrawTextW(mdc, L"SCAN WITH PHONE CAMERA (NO TERMUX)", -1, &qh, DT_LEFT | DT_SINGLELINE | DT_END_ELLIPSIS);

                    SelectObject(mdc, g.f_status);
                    SetTextColor(mdc, RGB(205, 214, 232));
                    char act_med[96] = {0};
                    lila_companion_get_active_medium(act_med, sizeof(act_med));
                    _snwprintf(wbuf, 256, L"Active Link: %hs\nSame Wi-Fi / Hotspot / Bluetooth · Auto-reconnects", act_med);
                    RECT qi = { qtx, y + S(36), tw, y + S(74) };
                    DrawTextW(mdc, wbuf, -1, &qi, DT_LEFT | DT_WORDBREAK);

                    SelectObject(mdc, g.f_footer);
                    SetTextColor(mdc, RGB(145, 165, 198));
                    _snwprintf(wbuf, 256, L"%hs", g.qr_masked_url[0] ? g.qr_masked_url : "Starting LAN companion...");
                    RECT qu = { qtx, y + S(78), tw, y + S(96) };
                    DrawTextW(mdc, wbuf, -1, &qu, DT_LEFT | DT_SINGLELINE | DT_END_ELLIPSIS);

                    int copied = (lila_hal_now_ms() < g.qr_copied_until_ms);
                    SetTextColor(mdc, copied ? RGB(94, 224, 160) : RGB(215, 232, 252));
                    DrawTextW(mdc, copied ? L"Copied!" : L"Copy Link", -1, &g.drawer_dev_copy_rect, DT_CENTER | DT_VCENTER | DT_SINGLELINE);
                    SetTextColor(mdc, RGB(180, 200, 255));
                    DrawTextW(mdc, L"Switch IP", -1, &g.drawer_dev_ip_rect, DT_CENTER | DT_VCENTER | DT_SINGLELINE);
                    SetTextColor(mdc, RGB(94, 224, 160));
                    DrawTextW(mdc, L"New Code", -1, &g.drawer_dev_new_rect, DT_CENTER | DT_VCENTER | DT_SINGLELINE);
                }
                y += S(154);

                if (si->device_count == 0) {
                    SetTextColor(mdc, RGB(145, 158, 182));
                    RECT empty_r = { tx, y + S(12), tw, y + S(40) };
                    DrawTextW(mdc, L"No devices paired yet. Click '+ Pair Device' to add a phone or MCU.", -1, &empty_r, DT_LEFT | DT_SINGLELINE);
                }
                for (int i = 0; i < si->device_count; ++i) {
                    const LilaDeviceInfo *dv = &si->devices[i];
                    int is_loc = (strcmp(dv->active_route, "local_offline") == 0);
                    int is_rel = (strcmp(dv->active_route, "relay_online") == 0 || strcmp(dv->active_route, "far_relay") == 0);
                    const wchar_t *badge = is_loc ? L"Close (No Internet)" : (is_rel ? L"Far (Relay)" : L"Offline");
                    const char *disp_name = dv->device_name[0] ? dv->device_name : dv->node_id;
                    const char *med_str   = dv->link_medium[0] ? dv->link_medium : "lan";
                    const char *freq_str  = dv->link_freq[0] ? dv->link_freq : "auto";
                    SelectObject(mdc, g.f_bold_sm);
                    SetTextColor(mdc, RGB(238, 242, 252));
                    _snwprintf(wbuf, 256, L"%hs  (%hs • %hs %hs)", disp_name, dv->device_type, med_str, freq_str);
                    RECT dn = { tx, y + S(8), tw - S(136), y + S(26) };
                    DrawTextW(mdc, wbuf, -1, &dn, DT_LEFT | DT_SINGLELINE | DT_END_ELLIPSIS);

                    SelectObject(mdc, g.f_footer);
                    SetTextColor(mdc, is_loc ? RGB(94, 224, 160) : (is_rel ? RGB(70, 225, 255) : RGB(255, 140, 140)));
                    _snwprintf(wbuf, 256, L"● %ls  •  %hs:%d  •  RTT %d ms%hs%hs",
                               badge,
                               dv->local_host[0] ? dv->local_host : (dv->relay_host[0] ? dv->relay_host : "-"),
                               dv->local_port ? dv->local_port : dv->relay_port,
                               dv->last_rtt_ms,
                               dv->device_details[0] ? "  •  " : "",
                               dv->device_details[0] ? dv->device_details : "");
                    RECT ds = { tx, y + S(32), tw - S(136), y + S(54) };
                    DrawTextW(mdc, wbuf, -1, &ds, DT_LEFT | DT_SINGLELINE | DT_END_ELLIPSIS);

                    SetTextColor(mdc, RGB(215, 226, 245));
                    DrawTextW(mdc, L"Ping", -1, &g.drawer_dev_ping_rects[i], DT_CENTER | DT_VCENTER | DT_SINGLELINE);
                    SetTextColor(mdc, RGB(255, 145, 145));
                    DrawTextW(mdc, L"Remove", -1, &g.drawer_dev_rm_rects[i], DT_CENTER | DT_VCENTER | DT_SINGLELINE);
                    y += S(82);
                }

            } else if (g.drawer_tab == 3) {
                /* Tab 3: Standalone Capability Engine */
                SelectObject(mdc, g.f_bold_sm);
                SetTextColor(mdc, RGB(94, 224, 160));
                RECT h1 = { tx, y + S(10), tw, y + S(28) };
                DrawTextW(mdc, L"CAPABILITY ENGINE (STANDALONE C11)", -1, &h1, DT_LEFT | DT_SINGLELINE);
                SelectObject(mdc, g.f_status);
                SetTextColor(mdc, RGB(205, 214, 232));
                _snwprintf(wbuf, 512,
                    L"Total: %d  •  Ready for Lila: %d  •  Standby: %d  •  Gaps: %d\n"
                    L"Available for Lila's autonomous tool use (click to inspect/toggle)",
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
                    DrawTextW(mdc, act ? L"Ready" : L"Standby", -1, &cb, DT_CENTER | DT_VCENTER | DT_SINGLELINE);
                    y += S(58);
                }

            } else if (g.drawer_tab == 4) {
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
                int tr_h = S(44) + (si->trace_count > 0 ? si->trace_count * S(22) : S(22));
                y += tr_h + S(12);
                SelectObject(mdc, g.f_bold_sm);
                SetTextColor(mdc, RGB(70, 225, 255));
                _snwprintf(wbuf, 128, L"PARALLEL SUBAGENTS (%d active / %d total)", si->subagent_active, si->subagent_count);
                RECT h4 = { tx, y + S(10), tw, y + S(28) };
                DrawTextW(mdc, wbuf, -1, &h4, DT_LEFT | DT_SINGLELINE);
                SelectObject(mdc, g.f_status);
                if (si->subagent_count == 0) {
                    SetTextColor(mdc, RGB(145, 158, 182));
                    RECT nsa = { tx, y + S(34), tw, y + S(54) };
                    DrawTextW(mdc, L"No background subagents spawned in this session.", -1, &nsa, DT_LEFT | DT_SINGLELINE);
                } else {
                    for (int i = 0; i < si->subagent_count && i < 6; ++i) {
                        const char *st = si->subagents[i].status;
                        COLORREF scol = RGB(94, 224, 160);
                        if (strcmp(st, "running") == 0 || strcmp(st, "verifying") == 0) scol = RGB(70, 225, 255);
                        else if (strcmp(st, "blocked") == 0) scol = RGB(255, 184, 107);
                        else if (strcmp(st, "error") == 0) scol = RGB(255, 110, 110);
                        SetTextColor(mdc, scol);
                        const char *msg = si->subagents[i].question[0] ? si->subagents[i].question : si->subagents[i].preview;
                        _snwprintf(wbuf, 256, L"• %hs (%hs) [%hs]%hs%hs",
                                   si->subagents[i].id, si->subagents[i].role, st,
                                   msg[0] ? " — " : "", msg[0] ? msg : "");
                        RECT sar = { tx, y + S(34) + i * S(24), tw, y + S(56) + i * S(24) };
                        DrawTextW(mdc, wbuf, -1, &sar, DT_LEFT | DT_SINGLELINE | DT_END_ELLIPSIS);
                    }
                }
            } else if (g.drawer_tab == 5) {
                /* Tab 5: Task Drawer */
                SelectObject(mdc, g.f_bold_sm);
                SetTextColor(mdc, RGB(70, 225, 255));
                RECT h1 = { tx, y + S(10), tw, y + S(28) };
                DrawTextW(mdc, L"TASK DRAWER — BACKGROUND TASKS & REMINDERS", -1, &h1, DT_LEFT | DT_SINGLELINE);
                SelectObject(mdc, g.f_status);
                SetTextColor(mdc, RGB(180, 192, 214));
                _snwprintf(wbuf, 128, L"%d active background task(s) / reminder(s)", si->task_count);
                RECT s1 = { tx, y + S(32), tw, y + S(52) };
                DrawTextW(mdc, wbuf, -1, &s1, DT_LEFT | DT_SINGLELINE);
                y += S(74);

                if (si->task_count == 0) {
                    SetTextColor(mdc, RGB(145, 158, 182));
                    RECT nt = { tx, y + S(10), tw, y + S(34) };
                    DrawTextW(mdc, L"No active background tasks. Ask Lila to set a reminder or watch!", -1, &nt, DT_LEFT | DT_SINGLELINE);
                } else {
                    for (int i = 0; i < si->task_count; ++i) {
                        const LilaTaskInfo *tk = &si->tasks[i];
                        SelectObject(mdc, g.f_bold_sm);
                        SetTextColor(mdc, RGB(94, 224, 160));
                        _snwprintf(wbuf, 128, L"%hs  [%hs]  every %ds", tk->id, tk->kind, tk->interval_sec);
                        RECT tn = { tx, y + S(6), tw, y + S(24) };
                        DrawTextW(mdc, wbuf, -1, &tn, DT_LEFT | DT_SINGLELINE | DT_END_ELLIPSIS);
                        SelectObject(mdc, g.f_footer);
                        SetTextColor(mdc, RGB(215, 224, 240));
                        _snwprintf(wbuf, 192, L"%hs", tk->message);
                        RECT tm = { tx, y + S(24), tw, y + S(42) };
                        DrawTextW(mdc, wbuf, -1, &tm, DT_LEFT | DT_SINGLELINE | DT_END_ELLIPSIS);
                        y += S(56);
                    }
                }
            } else {
                /* Tab 6: Evolve (Reviews, Proposals & Lineage) */
                SelectObject(mdc, g.f_bold_sm);
                SetTextColor(mdc, RGB(196, 150, 255));
                RECT eh = { tx, y + S(10), tw, y + S(28) };
                DrawTextW(mdc, L"NEXORA EVOLVE — SELF-REVIEW & PROPOSALS", -1, &eh, DT_LEFT | DT_SINGLELINE);
                SelectObject(mdc, g.f_status);
                SetTextColor(mdc, RGB(205, 214, 232));
                _snwprintf(wbuf, 256, L"Reviews: %d   •   Proposals: %d (%d pending)   •   Candidates: %d",
                           si->evolve_reviews, si->evolve_total_proposals, si->evolve_pending, si->evolve_candidates);
                RECT es = { tx, y + S(32), tw, y + S(52) };
                DrawTextW(mdc, wbuf, -1, &es, DT_LEFT | DT_SINGLELINE);
                y += S(78);

                if (si->evolve_prop_count == 0) {
                    SetTextColor(mdc, RGB(145, 158, 182));
                    RECT ep0 = { tx, y + S(10), tw, y + S(34) };
                    DrawTextW(mdc, L"No evolution proposals recorded yet.", -1, &ep0, DT_LEFT | DT_SINGLELINE);
                } else {
                    for (int i = 0; i < si->evolve_prop_count && i < 8; ++i) {
                        int is_pend = (strcmp(si->evolve_props[i].status, "pending") == 0);
                        SelectObject(mdc, g.f_bold_sm);
                        SetTextColor(mdc, is_pend ? RGB(255, 200, 120) : RGB(180, 195, 220));
                        _snwprintf(wbuf, 256, L"%hs  •  %hs  [%hs]",
                                   si->evolve_props[i].id, si->evolve_props[i].cluster, si->evolve_props[i].status);
                        RECT pn = { tx, y + S(8), tw, y + S(26) };
                        DrawTextW(mdc, wbuf, -1, &pn, DT_LEFT | DT_SINGLELINE | DT_END_ELLIPSIS);
                        SelectObject(mdc, g.f_footer);
                        SetTextColor(mdc, RGB(215, 224, 240));
                        _snwprintf(wbuf, 256, L"%hs", si->evolve_props[i].hypothesis);
                        RECT ph = { tx, y + S(26), is_pend ? (tw - S(166)) : tw, y + S(96) };
                        DrawTextW(mdc, wbuf, -1, &ph, DT_LEFT | DT_WORDBREAK | DT_END_ELLIPSIS);
                        if (is_pend) {
                            SetTextColor(mdc, RGB(94, 224, 160));
                            DrawTextW(mdc, L"Approve", -1, &g.drawer_ev_approve_rects[i], DT_CENTER | DT_VCENTER | DT_SINGLELINE);
                            SetTextColor(mdc, RGB(255, 145, 145));
                            DrawTextW(mdc, L"Reject", -1, &g.drawer_ev_reject_rects[i], DT_CENTER | DT_VCENTER | DT_SINGLELINE);
                        }
                        y += S(114);
                    }
                }
                SelectObject(mdc, g.f_bold_sm);
                SetTextColor(mdc, RGB(124, 156, 255));
                RECT rh = { tx, y + S(4), tw, y + S(24) };
                DrawTextW(mdc, L"RECENT POST-TASK REVIEWS", -1, &rh, DT_LEFT | DT_SINGLELINE);
                y += S(28);
                for (int i = 0; i < si->evolve_rev_count && i < 6; ++i) {
                    SelectObject(mdc, g.f_bold_sm);
                    SetTextColor(mdc, strcmp(si->evolve_revs[i].outcome, "verified") == 0 ? RGB(94, 224, 160) : RGB(255, 184, 107));
                    _snwprintf(wbuf, 128, L"%hs  [%hs]  rounds=%d/%d",
                               si->evolve_revs[i].id, si->evolve_revs[i].outcome,
                               si->evolve_revs[i].rounds, si->evolve_revs[i].max_rounds);
                    RECT rn = { tx, y + S(6), tw, y + S(24) };
                    DrawTextW(mdc, wbuf, -1, &rn, DT_LEFT | DT_SINGLELINE | DT_END_ELLIPSIS);
                    SelectObject(mdc, g.f_footer);
                    SetTextColor(mdc, RGB(205, 214, 232));
                    _snwprintf(wbuf, 200, L"%hs", si->evolve_revs[i].summary);
                    RECT rs = { tx, y + S(24), tw, y + S(44) };
                    DrawTextW(mdc, wbuf, -1, &rs, DT_LEFT | DT_SINGLELINE | DT_END_ELLIPSIS);
                    y += S(58);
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
    int w = S(740), h = S(620);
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

    int pill_w = active_voice ? S(236) : S(168);
    int pill_h = S(34);
    int cap_h  = has_cap ? S(34) : 0;
    int gap    = has_cap ? S(8)  : 0;
    int w      = has_cap ? S(420) : pill_w;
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
            int pill_w = active_voice ? S(236) : S(168);
            int pill_h = S(34);
            if (pill_w > w) pill_w = w;
            int px = (w - pill_w) / 2;
            int py = h - pill_h;

            GpGraphics *gr = NULL;
            if (g.gp.CreateFromHDC(mdc, &gr) == 0 && gr) {
                /* Clear with exact LWA_COLORKEY transparent pixel RGB(1,2,3) -> ZERO outer rectangle! */
                g.gp.GraphicsClear(gr, GP_ARGB(255, 1, 2, 3));
                lila_draw_dynamic_island_pill(&g.gp, gr, (float)px, (float)py, (float)pill_w, (float)pill_h,
                                              g.dpi_scale, g.visual_state, !active_voice, g.orb_phase);
                g.gp.DeleteGraphics(gr);
            }

            SetBkMode(mdc, TRANSPARENT);
            if (has_cap) {
                SelectObject(mdc, g.f_bold_sm);
                wchar_t cline[600];
                _snwprintf(cline, 600, L"%hs: %hs", g.caption_speaker, g.caption_text);
                static const int kOff[12][2] = {
                    {-1,-1},{0,-1},{1,-1},{-1,0},{1,0},{-1,1},{0,1},{1,1},
                    {-2,0},{2,0},{0,-2},{0,2}
                };
                SetTextColor(mdc, RGB(0, 0, 0));
                for (int o = 0; o < 12; ++o) {
                    RECT cr_o = { S(14) + kOff[o][0], 1 + kOff[o][1], w - S(14) + kOff[o][0], S(33) + kOff[o][1] };
                    DrawTextW(mdc, cline, -1, &cr_o, DT_CENTER | DT_VCENTER | DT_SINGLELINE | DT_END_ELLIPSIS);
                }
                RECT cr = { S(14), 1, w - S(14), S(33) };
                SetTextColor(mdc, RGB(255, 255, 255));
                DrawTextW(mdc, cline, -1, &cr, DT_CENTER | DT_VCENTER | DT_SINGLELINE | DT_END_ELLIPSIS);
            }

            /* Compact Floating Glass single-line status */
            int text_l = px + S(34);
            int text_r = px + pill_w - S(12);
            SelectObject(mdc, g.f_bold_sm);
            SetTextColor(mdc, g.col_text);
            wchar_t wt[128];
            const char *t_str = g.dyn_title[0] ? g.dyn_title
                              : (g.visual_state == LILA_VIS_LISTENING) ? "Listening..."
                              : (g.visual_state == LILA_VIS_THINKING)  ? "Thinking..."
                              : (g.visual_state == LILA_VIS_SPEAKING)  ? "Speaking..."
                              : (g.voice_active ? "Listening..." : (g.chat_busy ? "Thinking..." : "Floating Glass"));
            MultiByteToWideChar(CP_UTF8, 0, t_str, -1, wt, 128);
            RECT tr1 = { text_l, py + S(2), text_r, py + pill_h - S(2) };
            DrawTextW(mdc, wt, -1, &tr1, DT_LEFT | DT_VCENTER | DT_SINGLELINE | DT_END_ELLIPSIS);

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

static DWORD WINAPI ptt_voice_worker(LPVOID arg) {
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
        L"$r.BabbleTimeout = [TimeSpan]::FromSeconds(1.2); "
        L"$r.InitialSilenceTimeout = [TimeSpan]::FromSeconds(8); "
        L"$r.EndSilenceTimeout = [TimeSpan]::FromMilliseconds(600); "
        L"$r.add_SpeechHypothesized({ param($s,$e); if ($e.Result -and $e.Result.Text) { "
        L"  [Console]::Out.WriteLine('PARTIAL:' + $e.Result.Text.Trim()); [Console]::Out.Flush(); } }); "
        L"$res = $r.Recognize([TimeSpan]::FromSeconds(10)); "
        L"if ($res -and $res.Text) { [Console]::Out.WriteLine('FINAL:' + $res.Text.Trim()); [Console]::Out.Flush(); } "
        L"else { [Console]::Out.WriteLine('FINAL:'); [Console]::Out.Flush(); }\"";

    STARTUPINFOW si;
    PROCESS_INFORMATION pi;
    memset(&si, 0, sizeof(si));
    memset(&pi, 0, sizeof(pi));
    si.cb = sizeof(si);
    si.dwFlags = STARTF_USESHOWWINDOW | STARTF_USESTDHANDLES;
    si.wShowWindow = SW_HIDE;
    si.hStdOutput = hWrite;
    si.hStdError  = hWrite;

    if (!CreateProcessW(NULL, cmd, NULL, NULL, TRUE, CREATE_NO_WINDOW, NULL, NULL, &si, &pi)) {
        CloseHandle(hWrite); CloseHandle(hRead);
        PostMessageW(g.hwnd_main, WM_LILA_PTT_FINAL, 0, (LPARAM)_strdup(""));
        return 0;
    }
    CloseHandle(hWrite);
    g.ptt_proc = pi.hProcess;
    CloseHandle(pi.hThread);

    char line[1024];
    size_t lp = 0;
    char ch = 0;
    DWORD nr = 0;
    int got_final = 0;
    while (!g.ptt_stop_flag && ReadFile(hRead, &ch, 1, &nr, NULL) && nr == 1) {
        if (ch == '\n') {
            line[lp] = '\0';
            if (strncmp(line, "PARTIAL:", 8) == 0 && line[8]) {
                PostMessageW(g.hwnd_main, WM_LILA_PTT_PARTIAL, 0, (LPARAM)_strdup(line + 8));
            } else if (strncmp(line, "FINAL:", 6) == 0) {
                got_final = 1;
                PostMessageW(g.hwnd_main, WM_LILA_PTT_FINAL, 1, (LPARAM)_strdup(line + 6));
                break;
            }
            lp = 0;
        } else if (ch != '\r' && lp + 1 < sizeof(line)) {
            line[lp++] = ch;
        }
    }
    if (!got_final) {
        PostMessageW(g.hwnd_main, WM_LILA_PTT_FINAL, 0, (LPARAM)_strdup(""));
    }
    CloseHandle(hRead);
    if (g.ptt_proc) { TerminateProcess(g.ptt_proc, 0); CloseHandle(g.ptt_proc); g.ptt_proc = NULL; }
    return 0;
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
    g.ptt_stop_flag = 0;
    g.visual_state = LILA_VIS_LISTENING;
    snprintf(g.status_text, sizeof(g.status_text), "Listening...");
    snprintf(g.dyn_title, sizeof(g.dyn_title), "Listening...");
    snprintf(g.dyn_sub, sizeof(g.dyn_sub), "%s", sub_hint ? sub_hint : "Release Right Ctrl to send");
    update_dynamic_island(1);
    InvalidateRect(g.hwnd_main, NULL, FALSE);
    CreateThread(NULL, 0, ptt_voice_worker, NULL, 0, NULL);
}

static void end_voice_capture(int cancel) {
    if (!g.voice_active) return;
    g.voice_active = 0;
    if (cancel) {
        InterlockedExchange(&g.ptt_stop_flag, 1);
        if (g.ptt_proc) { TerminateProcess(g.ptt_proc, 0); }
        g.voice_busy = 0;
        g.visual_state = g.is_muted ? LILA_VIS_MUTED : (g.is_ready ? LILA_VIS_IDLE : LILA_VIS_DISCONNECTED);
        snprintf(g.status_text, sizeof(g.status_text), "%s", g.is_ready ? "Ready" : "Checking Lila...");
        g.dyn_title[0] = g.dyn_sub[0] = '\0';
        update_dynamic_island(0);
        InvalidateRect(g.hwnd_main, NULL, FALSE);
    } else {
        g.visual_state = LILA_VIS_THINKING;
        snprintf(g.status_text, sizeof(g.status_text), "Finishing voice...");
        snprintf(g.dyn_title, sizeof(g.dyn_title), "Transcribing...");
        snprintf(g.dyn_sub, sizeof(g.dyn_sub), "Processing your voice");
        update_dynamic_island(1);
        InvalidateRect(g.hwnd_main, NULL, FALSE);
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
                int x1 = (g.hl_start.x < g.hl_curr.x) ? g.hl_start.x : g.hl_curr.x;
                int y1 = (g.hl_start.y < g.hl_curr.y) ? g.hl_start.y : g.hl_curr.y;
                int rw = abs(g.hl_curr.x - g.hl_start.x);
                int rh = abs(g.hl_curr.y - g.hl_start.y);
                ShowWindow(hwnd, SW_HIDE);
                if (rw > 8 && rh > 8) {
                    Sleep(60); /* allow desktop to repaint before capture */
                    (void)capture_screen_region_b64(x1, y1, rw, rh);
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

typedef struct {
    int  x, y, w, h;
    int  is_annotate;
    char label[160];
} CursorFxMsg;

static void cursor_fx_add_round_rect(GpPath *p, float x, float y, float w, float h, float r) {
    if (!p || w <= 0.0f || h <= 0.0f) return;
    if (r * 2.0f > w) r = w * 0.5f;
    if (r * 2.0f > h) r = h * 0.5f;
    float d = r * 2.0f;
    g.gp.AddPathArc(p, x, y, d, d, 180.0f, 90.0f);
    g.gp.AddPathArc(p, x + w - d, y, d, d, 270.0f, 90.0f);
    g.gp.AddPathArc(p, x + w - d, y + h - d, d, d, 0.0f, 90.0f);
    g.gp.AddPathArc(p, x, y + h - d, d, d, 90.0f, 90.0f);
    g.gp.ClosePathFigure(p);
}

static void show_cursor_fx_ui(int x, int y, int w, int h, const char *label, int is_annotate) {
    HWND hwnd = g.hwnd_cursor_fx;
    if (!hwnd || !g.gp.ready) return;

    wchar_t wlbl[160] = {0};
    int has_lbl = (label && label[0]) ? 1 : 0;
    if (has_lbl) MultiByteToWideChar(CP_UTF8, 0, label, -1, wlbl, 160);

    HDC screen_dc = GetDC(NULL);
    if (!screen_dc) return;
    HDC mem_dc = CreateCompatibleDC(screen_dc);
    if (!mem_dc) { ReleaseDC(NULL, screen_dc); return; }

    int pill_w = 0, pill_h = 26;
    if (has_lbl) {
        HFONT hf = g.f_bold_sm ? g.f_bold_sm : (HFONT)GetStockObject(DEFAULT_GUI_FONT);
        HGDIOBJ of = SelectObject(mem_dc, hf);
        RECT mr = { 0, 0, 320, 40 };
        DrawTextW(mem_dc, wlbl, -1, &mr, DT_CALCRECT | DT_SINGLELINE | DT_NOPREFIX);
        SelectObject(mem_dc, of);
        pill_w = (mr.right - mr.left) + 22;
        if (pill_w < 54) pill_w = 54;
        if (pill_w > 340) pill_w = 340;
    }

    int wx = 0, wy = 0, cw = 64, ch = 64;
    int box_x = 0, box_y = 0, box_w = w, box_h = h;
    int pill_x = 0, pill_y = 0;

    if (is_annotate) {
        if (box_w <= 8) box_w = 80;
        if (box_h <= 8) box_h = 36;
        int pad = 16;
        int lbl_gap = has_lbl ? (pill_h + 10) : 0;
        int lbl_above = (y - pad - lbl_gap >= 0) ? 1 : 0;
        cw = box_w + pad * 2;
        if (has_lbl && pill_w + pad * 2 > cw) cw = pill_w + pad * 2;
        ch = box_h + pad * 2 + lbl_gap;
        wx = x - pad;
        wy = y - pad - (lbl_above ? lbl_gap : 0);
        box_x = pad;
        box_y = pad + (lbl_above ? lbl_gap : 0);
        pill_x = pad;
        pill_y = lbl_above ? (pad - 4) : (box_y + box_h + 8);
    } else {
        int pad = 28;
        wx = x - pad;
        wy = y - pad;
        cw = pad * 2 + (has_lbl ? (pill_w + 18) : 20);
        ch = pad * 2 + (has_lbl ? 46 : 20);
        if (cw < 64) cw = 64;
        if (ch < 64) ch = 64;
        pill_x = pad + 18;
        pill_y = pad + 16;
    }

    BITMAPINFO bmi;
    memset(&bmi, 0, sizeof(bmi));
    bmi.bmiHeader.biSize = sizeof(BITMAPINFOHEADER);
    bmi.bmiHeader.biWidth = cw;
    bmi.bmiHeader.biHeight = -ch;
    bmi.bmiHeader.biPlanes = 1;
    bmi.bmiHeader.biBitCount = 32;
    bmi.bmiHeader.biCompression = BI_RGB;

    void *bits = NULL;
    HBITMAP bmp = CreateDIBSection(mem_dc, &bmi, DIB_RGB_COLORS, &bits, NULL, 0);
    if (bmp && bits) {
        memset(bits, 0, (size_t)cw * (size_t)ch * 4);
        HGDIOBJ old_bmp = SelectObject(mem_dc, bmp);
        GpGraphics *gr = NULL;
        if (g.gp.CreateFromHDC(mem_dc, &gr) == 0 && gr) {
            g.gp.SetSmoothingMode(gr, GP_SMOOTHING_ANTIALIAS);
            g.gp.SetPixelOffsetMode(gr, GP_PIXEL_OFFSET_HIGHQUAL);

            if (is_annotate) {
                GpPath *p_box = NULL;
                GpBrush *br_tint = NULL;
                GpPen *pen_glow = NULL, *pen_core = NULL;
                g.gp.CreatePath(GP_FILL_ALTERNATE, &p_box);
                if (p_box) {
                    cursor_fx_add_round_rect(p_box, (float)box_x, (float)box_y, (float)box_w, (float)box_h, 10.0f);
                    g.gp.CreateSolidFill(GP_ARGB(28, 139, 92, 246), &br_tint);
                    g.gp.CreatePen1(GP_ARGB(72, 167, 139, 250), 6.0f, GP_UNIT_WORLD, &pen_glow);
                    g.gp.CreatePen1(GP_ARGB(245, 167, 139, 250), 2.5f, GP_UNIT_WORLD, &pen_core);
                    if (br_tint) g.gp.FillPath(gr, br_tint, p_box);
                    if (pen_glow) g.gp.DrawPath(gr, pen_glow, p_box);
                    if (pen_core) g.gp.DrawPath(gr, pen_core, p_box);
                    if (pen_core) g.gp.DeletePen(pen_core);
                    if (pen_glow) g.gp.DeletePen(pen_glow);
                    if (br_tint) g.gp.DeleteBrush(br_tint);
                    g.gp.DeletePath(p_box);
                }
            } else {
                float cx = 28.0f, cy = 28.0f;
                GpPen *pen_halo = NULL, *pen_ring = NULL, *pen_ptr = NULL;
                GpBrush *br_dot = NULL, *br_ptr = NULL;
                g.gp.CreatePen1(GP_ARGB(75, 167, 139, 250), 4.5f, GP_UNIT_WORLD, &pen_halo);
                g.gp.CreatePen1(GP_ARGB(225, 139, 92, 246), 2.2f, GP_UNIT_WORLD, &pen_ring);
                g.gp.CreateSolidFill(GP_ARGB(210, 196, 181, 253), &br_dot);
                if (pen_halo) { g.gp.DrawEllipse(gr, pen_halo, cx - 20.0f, cy - 20.0f, 40.0f, 40.0f); g.gp.DeletePen(pen_halo); }
                if (pen_ring) { g.gp.DrawEllipse(gr, pen_ring, cx - 12.0f, cy - 12.0f, 24.0f, 24.0f); g.gp.DeletePen(pen_ring); }
                if (br_dot) { g.gp.FillEllipse(gr, br_dot, cx - 3.0f, cy - 3.0f, 6.0f, 6.0f); g.gp.DeleteBrush(br_dot); }

                GpPath *p_ptr = NULL;
                g.gp.CreatePath(GP_FILL_ALTERNATE, &p_ptr);
                if (p_ptr) {
                    const float pts[7][2] = {
                        {0.0f, 0.0f}, {0.0f, 18.0f}, {4.5f, 14.0f}, {8.0f, 21.0f},
                        {10.5f, 20.0f}, {7.0f, 13.0f}, {13.0f, 13.0f}
                    };
                    for (int i = 0; i < 6; ++i) {
                        g.gp.AddPathLine(p_ptr, cx + pts[i][0], cy + pts[i][1], cx + pts[i + 1][0], cy + pts[i + 1][1]);
                    }
                    g.gp.ClosePathFigure(p_ptr);
                    g.gp.CreateSolidFill(GP_ARGB(245, 167, 139, 250), &br_ptr);
                    g.gp.CreatePen1(GP_ARGB(255, 245, 243, 255), 1.5f, GP_UNIT_WORLD, &pen_ptr);
                    if (br_ptr) { g.gp.FillPath(gr, br_ptr, p_ptr); g.gp.DeleteBrush(br_ptr); }
                    if (pen_ptr) { g.gp.DrawPath(gr, pen_ptr, p_ptr); g.gp.DeletePen(pen_ptr); }
                    g.gp.DeletePath(p_ptr);
                }
            }

            if (has_lbl) {
                GpPath *p_pill = NULL;
                GpBrush *br_pill = NULL;
                GpPen *pen_pill = NULL;
                g.gp.CreatePath(GP_FILL_ALTERNATE, &p_pill);
                if (p_pill) {
                    cursor_fx_add_round_rect(p_pill, (float)pill_x, (float)pill_y, (float)pill_w, (float)pill_h, 13.0f);
                    g.gp.CreateSolidFill(GP_ARGB(240, 22, 26, 36), &br_pill);
                    g.gp.CreatePen1(GP_ARGB(225, 167, 139, 250), 1.4f, GP_UNIT_WORLD, &pen_pill);
                    if (br_pill) { g.gp.FillPath(gr, br_pill, p_pill); g.gp.DeleteBrush(br_pill); }
                    if (pen_pill) { g.gp.DrawPath(gr, pen_pill, p_pill); g.gp.DeletePen(pen_pill); }
                    g.gp.DeletePath(p_pill);
                }
            }
            g.gp.DeleteGraphics(gr);
        }

        if (has_lbl) {
            RECT tr = { pill_x + 6, pill_y + 2, pill_x + pill_w - 6, pill_y + pill_h - 2 };
            HFONT hf = g.f_bold_sm ? g.f_bold_sm : (HFONT)GetStockObject(DEFAULT_GUI_FONT);
            HGDIOBJ of = SelectObject(mem_dc, hf);
            SetBkMode(mem_dc, TRANSPARENT);
            SetTextColor(mem_dc, RGB(248, 250, 252));
            DrawTextW(mem_dc, wlbl, -1, &tr, DT_CENTER | DT_VCENTER | DT_SINGLELINE | DT_END_ELLIPSIS | DT_NOPREFIX);
            SelectObject(mem_dc, of);
            uint32_t *px = (uint32_t *)bits;
            int ty0 = (tr.top < 0) ? 0 : tr.top;
            int ty1 = (tr.bottom > ch) ? ch : tr.bottom;
            int tx0 = (tr.left < 0) ? 0 : tr.left;
            int tx1 = (tr.right > cw) ? cw : tr.right;
            for (int py = ty0; py < ty1; ++py) {
                for (int pxx = tx0; pxx < tx1; ++pxx) {
                    if ((px[py * cw + pxx] & 0xFF000000u) == 0) {
                        px[py * cw + pxx] |= 0xFF000000u;
                    }
                }
            }
        }

        POINT pt_dst = { wx, wy };
        SIZE  sz     = { cw, ch };
        POINT pt_src = { 0, 0 };
        BLENDFUNCTION bf = { AC_SRC_OVER, 0, 255, AC_SRC_ALPHA };
        UpdateLayeredWindow(hwnd, screen_dc, &pt_dst, &sz, mem_dc, &pt_src, 0, &bf, ULW_ALPHA);
        SelectObject(mem_dc, old_bmp);
        DeleteObject(bmp);
    }
    DeleteDC(mem_dc);
    ReleaseDC(NULL, screen_dc);

    SetWindowPos(hwnd, HWND_TOPMOST, wx, wy, cw, ch, SWP_NOACTIVATE | SWP_SHOWWINDOW);
    KillTimer(hwnd, TIMER_CURSOR_FX);
    SetTimer(hwnd, TIMER_CURSOR_FX, is_annotate ? 3500u : 1200u, NULL);
}

static void show_cursor_fx(int x, int y, int w, int h, const char *label, int is_annotate) {
    if (!g.hwnd_cursor_fx) return;
    DWORD ui_tid = GetWindowThreadProcessId(g.hwnd_cursor_fx, NULL);
    if (GetCurrentThreadId() == ui_tid) {
        show_cursor_fx_ui(x, y, w, h, label, is_annotate);
        return;
    }
    CursorFxMsg *m = (CursorFxMsg *)calloc(1, sizeof(CursorFxMsg));
    if (!m) return;
    m->x = x; m->y = y; m->w = w; m->h = h;
    m->is_annotate = is_annotate;
    if (label && label[0]) snprintf(m->label, sizeof(m->label), "%s", label);
    if (!PostMessageW(g.hwnd_cursor_fx, WM_LILA_CURSOR_FX, 0, (LPARAM)m)) {
        free(m);
    }
}

static LRESULT CALLBACK cursor_fx_proc(HWND hwnd, UINT msg, WPARAM wp, LPARAM lp) {
    switch (msg) {
        case WM_LILA_CURSOR_FX: {
            CursorFxMsg *m = (CursorFxMsg *)lp;
            if (m) {
                show_cursor_fx_ui(m->x, m->y, m->w, m->h, m->label, m->is_annotate);
                free(m);
            }
            return 0;
        }
        case WM_TIMER:
            if (wp == TIMER_CURSOR_FX) {
                KillTimer(hwnd, TIMER_CURSOR_FX);
                ShowWindow(hwnd, SW_HIDE);
            }
            return 0;
    }
    return DefWindowProcW(hwnd, msg, wp, lp);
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

/* Dark-Themed Centered + Pair Device Modal */
static HWND g_pr_id = NULL, g_pr_type = NULL, g_pr_lhost = NULL, g_pr_lport = NULL, g_pr_rhost = NULL, g_pr_rport = NULL;
static HWND g_pr_name = NULL, g_pr_med = NULL, g_pr_freq = NULL, g_pr_det = NULL;

static void pair_json_sanitize(char *s) {
    for (; s && *s; ++s) {
        if (*s == '"' || *s == '\\') *s = '\'';
        else if (*s == '\n' || *s == '\r' || *s == '\t') *s = ' ';
    }
}

static LRESULT CALLBACK pair_device_proc(HWND hwnd, UINT msg, WPARAM wp, LPARAM lp) {
    switch (msg) {
        case WM_CREATE:
            CreateWindowExW(0, L"STATIC", L"Pair Device (Wi-Fi / Hotspot / Bluetooth / RF / Relay)", WS_CHILD | WS_VISIBLE,
                            S(18), S(12), S(386), S(22), hwnd, NULL, g.hInst, NULL);
            CreateWindowExW(0, L"STATIC", L"Node ID:", WS_CHILD | WS_VISIBLE,
                            S(18), S(40), S(130), S(18), hwnd, NULL, g.hInst, NULL);
            g_pr_id = CreateWindowExW(WS_EX_CLIENTEDGE, L"EDIT", L"phone-1", WS_CHILD | WS_VISIBLE | ES_AUTOHSCROLL,
                                      S(18), S(58), S(135), S(24), hwnd, (HMENU)ID_PAIR_ID, g.hInst, NULL);
            CreateWindowExW(0, L"STATIC", L"Device Name:", WS_CHILD | WS_VISIBLE,
                            S(163), S(40), S(130), S(18), hwnd, NULL, g.hInst, NULL);
            g_pr_name = CreateWindowExW(WS_EX_CLIENTEDGE, L"EDIT", L"My Device", WS_CHILD | WS_VISIBLE | ES_AUTOHSCROLL,
                                        S(163), S(58), S(140), S(24), hwnd, (HMENU)ID_PAIR_NAME, g.hInst, NULL);
            CreateWindowExW(0, L"STATIC", L"Type:", WS_CHILD | WS_VISIBLE,
                            S(313), S(40), S(88), S(18), hwnd, NULL, g.hInst, NULL);
            g_pr_type = CreateWindowExW(WS_EX_CLIENTEDGE, L"EDIT", L"phone", WS_CHILD | WS_VISIBLE | ES_AUTOHSCROLL,
                                        S(313), S(58), S(89), S(24), hwnd, (HMENU)ID_PAIR_TYPE, g.hInst, NULL);

            CreateWindowExW(0, L"STATIC", L"Medium (wifi/hotspot/bt/ble/lora/rf):", WS_CHILD | WS_VISIBLE,
                            S(18), S(90), S(220), S(18), hwnd, NULL, g.hInst, NULL);
            g_pr_med = CreateWindowExW(WS_EX_CLIENTEDGE, L"EDIT", L"wifi", WS_CHILD | WS_VISIBLE | ES_AUTOHSCROLL,
                                       S(18), S(108), S(200), S(24), hwnd, (HMENU)ID_PAIR_MED, g.hInst, NULL);
            CreateWindowExW(0, L"STATIC", L"Wave / Frequency:", WS_CHILD | WS_VISIBLE,
                            S(228), S(90), S(174), S(18), hwnd, NULL, g.hInst, NULL);
            g_pr_freq = CreateWindowExW(WS_EX_CLIENTEDGE, L"EDIT", L"2.4/5 GHz", WS_CHILD | WS_VISIBLE | ES_AUTOHSCROLL,
                                        S(228), S(108), S(174), S(24), hwnd, (HMENU)ID_PAIR_FREQ, g.hInst, NULL);

            CreateWindowExW(0, L"STATIC", L"Device Details (OS / Hardware / Notes):", WS_CHILD | WS_VISIBLE,
                            S(18), S(140), S(380), S(18), hwnd, NULL, g.hInst, NULL);
            g_pr_det = CreateWindowExW(WS_EX_CLIENTEDGE, L"EDIT", L"", WS_CHILD | WS_VISIBLE | ES_AUTOHSCROLL,
                                       S(18), S(158), S(384), S(24), hwnd, (HMENU)ID_PAIR_DET, g.hInst, NULL);

            CreateWindowExW(0, L"STATIC", L"Local Host / BT / Endpoint:", WS_CHILD | WS_VISIBLE,
                            S(18), S(190), S(250), S(18), hwnd, NULL, g.hInst, NULL);
            g_pr_lhost = CreateWindowExW(WS_EX_CLIENTEDGE, L"EDIT", L"192.168.1.50", WS_CHILD | WS_VISIBLE | ES_AUTOHSCROLL,
                                         S(18), S(208), S(260), S(24), hwnd, (HMENU)ID_PAIR_LHOST, g.hInst, NULL);
            CreateWindowExW(0, L"STATIC", L"Port:", WS_CHILD | WS_VISIBLE,
                            S(290), S(190), S(112), S(18), hwnd, NULL, g.hInst, NULL);
            g_pr_lport = CreateWindowExW(WS_EX_CLIENTEDGE, L"EDIT", L"8780", WS_CHILD | WS_VISIBLE | ES_AUTOHSCROLL,
                                         S(290), S(208), S(112), S(24), hwnd, (HMENU)ID_PAIR_LPORT, g.hInst, NULL);

            CreateWindowExW(0, L"STATIC", L"Far Relay Host (optional):", WS_CHILD | WS_VISIBLE,
                            S(18), S(240), S(220), S(18), hwnd, NULL, g.hInst, NULL);
            g_pr_rhost = CreateWindowExW(WS_EX_CLIENTEDGE, L"EDIT", L"127.0.0.1", WS_CHILD | WS_VISIBLE | ES_AUTOHSCROLL,
                                         S(18), S(258), S(260), S(24), hwnd, (HMENU)ID_PAIR_RHOST, g.hInst, NULL);
            CreateWindowExW(0, L"STATIC", L"Relay Port:", WS_CHILD | WS_VISIBLE,
                            S(290), S(240), S(112), S(18), hwnd, NULL, g.hInst, NULL);
            g_pr_rport = CreateWindowExW(WS_EX_CLIENTEDGE, L"EDIT", L"8790", WS_CHILD | WS_VISIBLE | ES_AUTOHSCROLL,
                                         S(290), S(258), S(112), S(24), hwnd, (HMENU)ID_PAIR_RPORT, g.hInst, NULL);

            CreateWindowExW(0, L"BUTTON", L"Pair Device", WS_CHILD | WS_VISIBLE | BS_DEFPUSHBUTTON,
                            S(186), S(298), S(108), S(30), hwnd, (HMENU)ID_PAIR_OK, g.hInst, NULL);
            CreateWindowExW(0, L"BUTTON", L"Cancel", WS_CHILD | WS_VISIBLE,
                            S(302), S(298), S(100), S(30), hwnd, (HMENU)ID_PAIR_CANCEL, g.hInst, NULL);
            for (HWND c = GetWindow(hwnd, GW_CHILD); c; c = GetWindow(c, GW_HWNDNEXT))
                SendMessageW(c, WM_SETFONT, (WPARAM)g.f_bubble, TRUE);
            SetFocus(g_pr_id);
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
            if (LOWORD(wp) == ID_PAIR_CANCEL) { DestroyWindow(hwnd); g.hwnd_pair = NULL; return 0; }
            if (LOWORD(wp) == ID_PAIR_OK) {
                char nid[64] = {0}, dt[32] = {0}, lh[64] = {0}, lp_s[16] = {0}, rh[64] = {0}, rp_s[16] = {0};
                char dname[64] = {0}, lmed[32] = {0}, lfreq[32] = {0}, ddet[128] = {0};
                GetWindowTextA(g_pr_id, nid, sizeof(nid));
                GetWindowTextA(g_pr_type, dt, sizeof(dt));
                GetWindowTextA(g_pr_lhost, lh, sizeof(lh));
                GetWindowTextA(g_pr_lport, lp_s, sizeof(lp_s));
                GetWindowTextA(g_pr_rhost, rh, sizeof(rh));
                GetWindowTextA(g_pr_rport, rp_s, sizeof(rp_s));
                GetWindowTextA(g_pr_name, dname, sizeof(dname));
                GetWindowTextA(g_pr_med, lmed, sizeof(lmed));
                GetWindowTextA(g_pr_freq, lfreq, sizeof(lfreq));
                GetWindowTextA(g_pr_det, ddet, sizeof(ddet));
                if (!nid[0]) return 0;
                pair_json_sanitize(nid);
                pair_json_sanitize(dt);
                pair_json_sanitize(lh);
                pair_json_sanitize(rh);
                pair_json_sanitize(dname);
                pair_json_sanitize(lmed);
                pair_json_sanitize(lfreq);
                pair_json_sanitize(ddet);
                char spec[1400];
                snprintf(spec, sizeof(spec),
                    "A\t{\"node_id\":\"%s\",\"device_type\":\"%s\",\"device_name\":\"%s\","
                    "\"link_medium\":\"%s\",\"link_freq\":\"%s\",\"device_details\":\"%s\","
                    "\"local_host\":\"%s\",\"local_port\":%d,"
                    "\"relay_host\":\"%s\",\"relay_port\":%d,\"transport_mode\":\"auto\"}",
                    nid, dt[0] ? dt : "device", dname, lmed, lfreq, ddet,
                    lh, atoi(lp_s), rh, atoi(rp_s));
                CreateThread(NULL, 0, device_action_worker, _strdup(spec), 0, NULL);
                DestroyWindow(hwnd);
                g.hwnd_pair = NULL;
                return 0;
            }
            break;
        case WM_CLOSE:
            DestroyWindow(hwnd);
            g.hwnd_pair = NULL;
            return 0;
    }
    return DefWindowProcW(hwnd, msg, wp, lp);
}

static void open_pair_device_modal(void) {
    if (g.hwnd_pair && IsWindow(g.hwnd_pair)) {
        SetForegroundWindow(g.hwnd_pair);
        return;
    }
    int sw = GetSystemMetrics(SM_CXSCREEN), sh = GetSystemMetrics(SM_CYSCREEN);
    int w = S(424), h = S(376);
    int x = (sw - w) / 2, y = (sh - h) / 2;
    g.hwnd_pair = CreateWindowExW(
        WS_EX_TOPMOST, L"LilaPairModalC11", L"Pair Device",
        WS_OVERLAPPED | WS_CAPTION | WS_SYSMENU | WS_VISIBLE,
        x, y, w, h, g.hwnd_drawer ? g.hwnd_drawer : g.hwnd_main, NULL, g.hInst, NULL
    );
    if (g.hwnd_pair) {
        lila_win_apply_glass_backdrop(g.hwnd_pair);
        SetForegroundWindow(g.hwnd_pair);
    }
}

/* Dark-Themed Inline Approval Passphrase Modal */
typedef struct {
    int  msg_idx;
    char inv_id[48];
    char decision[16];
    char phrase[160];
} ApprovalDecideArg;

static DWORD WINAPI approval_decision_worker(LPVOID arg) {
    ApprovalDecideArg *a = (ApprovalDecideArg *)arg;
    char path[128], esc[256], payload[384], resp[1024];
    snprintf(path, sizeof(path), "/owner/approvals/%s/decision", a->inv_id);
    json_escape_str(a->phrase, esc, sizeof(esc));
    snprintf(payload, sizeof(payload), "{\"decision\":\"%s\",\"phrase\":\"%s\"}", a->decision, esc);
    lila_secure_zero(a->phrase, sizeof(a->phrase));
    lila_secure_zero(esc, sizeof(esc));
    int rc = lila_http_json("POST", path, payload, resp, sizeof(resp));
    lila_secure_zero(payload, sizeof(payload));
    if (rc == 0 && strstr(resp, "\"ok\":true")) {
        if (a->msg_idx >= 0 && a->msg_idx < g.msg_count) {
            g.msgs[a->msg_idx].approval_state = (strcmp(a->decision, "approve") == 0) ? 1 : -1;
        }
        PostMessageW(g.hwnd_main, WM_LILA_HEALTH, 1, (LPARAM)_strdup("{\"ready\":true}"));
    }
    free(a);
    return 0;
}

static HWND g_app_p1 = NULL;
static LRESULT CALLBACK approve_modal_proc(HWND hwnd, UINT msg, WPARAM wp, LPARAM lp) {
    switch (msg) {
        case WM_CREATE:
            CreateWindowExW(0, L"STATIC", L"Owner Approval Required", WS_CHILD | WS_VISIBLE,
                            S(18), S(14), S(320), S(22), hwnd, NULL, g.hInst, NULL);
            CreateWindowExW(0, L"STATIC", L"Enter Owner Passphrase to approve:", WS_CHILD | WS_VISIBLE,
                            S(18), S(40), S(320), S(18), hwnd, NULL, g.hInst, NULL);
            g_app_p1 = CreateWindowExW(WS_EX_CLIENTEDGE, L"EDIT", L"", WS_CHILD | WS_VISIBLE | ES_PASSWORD | ES_AUTOHSCROLL,
                                       S(18), S(64), S(340), S(28), hwnd, (HMENU)ID_APP_P1, g.hInst, NULL);
            CreateWindowExW(0, L"BUTTON", L"Approve", WS_CHILD | WS_VISIBLE | BS_DEFPUSHBUTTON,
                            S(150), S(106), S(100), S(28), hwnd, (HMENU)ID_APP_OK, g.hInst, NULL);
            CreateWindowExW(0, L"BUTTON", L"Cancel", WS_CHILD | WS_VISIBLE,
                            S(258), S(106), S(100), S(28), hwnd, (HMENU)ID_APP_CANCEL, g.hInst, NULL);
            for (HWND c = GetWindow(hwnd, GW_CHILD); c; c = GetWindow(c, GW_HWNDNEXT))
                SendMessageW(c, WM_SETFONT, (WPARAM)g.f_bubble, TRUE);
            SetFocus(g_app_p1);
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
            if (LOWORD(wp) == ID_APP_CANCEL) { DestroyWindow(hwnd); g.hwnd_approve = NULL; return 0; }
            if (LOWORD(wp) == ID_APP_OK) {
                ApprovalDecideArg *a = (ApprovalDecideArg *)calloc(1, sizeof(ApprovalDecideArg));
                if (a) {
                    a->msg_idx = g.pending_app_msg_idx;
                    snprintf(a->inv_id, sizeof(a->inv_id), "%s", g.pending_app_id);
                    snprintf(a->decision, sizeof(a->decision), "approve");
                    GetWindowTextA(g_app_p1, a->phrase, sizeof(a->phrase));
                    CreateThread(NULL, 0, approval_decision_worker, a, 0, NULL);
                }
                DestroyWindow(hwnd);
                g.hwnd_approve = NULL;
                return 0;
            }
            break;
        case WM_CLOSE:
            DestroyWindow(hwnd);
            g.hwnd_approve = NULL;
            return 0;
    }
    return DefWindowProcW(hwnd, msg, wp, lp);
}

static void open_approval_modal(int msg_idx) {
    if (msg_idx < 0 || msg_idx >= g.msg_count) return;
    g.pending_app_msg_idx = msg_idx;
    snprintf(g.pending_app_id, sizeof(g.pending_app_id), "%s", g.msgs[msg_idx].approval_id);
    if (g.hwnd_approve && IsWindow(g.hwnd_approve)) { SetForegroundWindow(g.hwnd_approve); return; }
    int sw = GetSystemMetrics(SM_CXSCREEN), sh = GetSystemMetrics(SM_CYSCREEN);
    int w = S(380), h = S(180);
    g.hwnd_approve = CreateWindowExW(
        WS_EX_TOPMOST, L"LilaApproveModalC11", L"Owner Approval",
        WS_OVERLAPPED | WS_CAPTION | WS_SYSMENU | WS_VISIBLE,
        (sw - w) / 2, (sh - h) / 2, w, h, g.hwnd_main, NULL, g.hInst, NULL
    );
    if (g.hwnd_approve) { lila_win_apply_glass_backdrop(g.hwnd_approve); SetForegroundWindow(g.hwnd_approve); }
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

static void close_all_island_menus(void) {
    if (g.hwnd_plus_menu && IsWindowVisible(g.hwnd_plus_menu))
        ShowWindow(g.hwnd_plus_menu, SW_HIDE);
    if (g.hwnd_ovf_menu && IsWindowVisible(g.hwnd_ovf_menu))
        ShowWindow(g.hwnd_ovf_menu, SW_HIDE);
    EndMenu();
}

static void ensure_layered_mode(int want_ulw) {
    if (!g.hwnd_main || g.ulw_mode == want_ulw) return;
    g.ulw_mode = want_ulw ? 1 : 0;
    LONG_PTR ex = GetWindowLongPtrW(g.hwnd_main, GWL_EXSTYLE);
    SetWindowLongPtrW(g.hwnd_main, GWL_EXSTYLE, ex & ~WS_EX_LAYERED);
    SetWindowLongPtrW(g.hwnd_main, GWL_EXSTYLE, ex | WS_EX_LAYERED);
    if (g.ulw_mode) {
        SetWindowRgn(g.hwnd_main, NULL, TRUE);
        if (g.hwnd_backdrop) ShowWindow(g.hwnd_backdrop, SW_HIDE);
    } else {
        SetLayeredWindowAttributes(g.hwnd_main, 0, (BYTE)(g.glass_active ? 222 : 240), LWA_ALPHA);
    }
}

static void update_floating_layered(HWND hwnd) {
    if (!hwnd || !g.gp.ready) return;
    RECT wr;
    GetWindowRect(hwnd, &wr);
    int w = wr.right - wr.left;
    int h = wr.bottom - wr.top;
    if (w <= 0 || h <= 0) return;

    BITMAPINFO bmi;
    memset(&bmi, 0, sizeof(bmi));
    bmi.bmiHeader.biSize = sizeof(BITMAPINFOHEADER);
    bmi.bmiHeader.biWidth = w;
    bmi.bmiHeader.biHeight = -h;
    bmi.bmiHeader.biPlanes = 1;
    bmi.bmiHeader.biBitCount = 32;
    bmi.bmiHeader.biCompression = BI_RGB;

    HDC screen_dc = GetDC(NULL);
    HDC mem_dc = CreateCompatibleDC(screen_dc);
    void *bits = NULL;
    HBITMAP bmp = CreateDIBSection(mem_dc, &bmi, DIB_RGB_COLORS, &bits, NULL, 0);
    if (bmp && bits) {
        memset(bits, 0, (size_t)w * (size_t)h * 4);
        HGDIOBJ old_bmp = SelectObject(mem_dc, bmp);
        GpGraphics *gr = NULL;
        if (g.gp.CreateFromHDC(mem_dc, &gr) == 0 && gr) {
            if (g.tucked) {
                lila_draw_tucked_peeker(&g.gp, gr, (float)w, (float)h, g.dpi_scale,
                                        g.docked_right, (g.hover_hit == HIT_EDGE_TAB),
                                        g.is_muted, g.visual_state);
            } else {
                float sz = (float)w;
                float oy = ((float)h - sz) * 0.5f;
                lila_draw_avatar(&g.gp, gr, 0.0f, oy, sz, sz,
                                 g.visual_state, g.is_muted, g.orb_phase, 0, 0.0f);
                if (g.visual_state == LILA_VIS_LISTENING || g.visual_state == LILA_VIS_SPEAKING) {
                    int eqW = S(22), eqH = S(12);
                    lila_draw_equalizer(&g.gp, gr, (float)((w - eqW) / 2), (float)(h - eqH - S(2)),
                                        (float)eqW, (float)eqH, g.visual_state, g.eq_phase);
                }
            }
            g.gp.DeleteGraphics(gr);
        }
        POINT pt_dst = { wr.left, wr.top };
        SIZE  sz     = { w, h };
        POINT pt_src = { 0, 0 };
        BLENDFUNCTION bf = { AC_SRC_OVER, 0, 255, AC_SRC_ALPHA };
        UpdateLayeredWindow(hwnd, screen_dc, &pt_dst, &sz, mem_dc, &pt_src, 0, &bf, ULW_ALPHA);
        SelectObject(mem_dc, old_bmp);
    }
    if (bmp) DeleteObject(bmp);
    DeleteDC(mem_dc);
    ReleaseDC(NULL, screen_dc);
}

static void update_main_region_and_controls(void) {
    RECT rc;
    GetClientRect(g.hwnd_main, &rc);
    int w = rc.right - rc.left, h = rc.bottom - rc.top;
    if (w <= 0 || h <= 0) return;

    if (g.tucked || !g.expanded) {
        ensure_layered_mode(1);
        SetWindowRgn(g.hwnd_main, NULL, FALSE);
        g.rc_avatar = (RECT){ 0, 0, w, h };
        ShowWindow(g.hwnd_edit, SW_HIDE);
        update_floating_layered(g.hwnd_main);
        return;
    }

    ensure_layered_mode(0);
    HDC hdc = GetDC(g.hwnd_main);
    float rad = (float)S(22);
    HRGN rgn = lila_make_rounded_hrgn(&g.gp, hdc, w, h, rad);
    ReleaseDC(g.hwnd_main, hdc);
    SetWindowRgn(g.hwnd_main, rgn, TRUE);

    /* Compute exact hit rectangles matching MainForm.cs */
    int hdr_h = S(64);
    if (!g.expanded || g.tucked) {
        g.rc_avatar = (RECT){ 0, 0, w, h };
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

    int padX = S(14), footer_h = S(30), comp_h = S(46);
    int comp_top = h - S(6) - footer_h - comp_h;
    int pill_h = S(42);
    int ctop = comp_top + (comp_h - pill_h) / 2;
    g.rc_pill      = (RECT){ padX, ctop, w - padX, ctop + pill_h };
    int plus_sz = S(32), send_sz = S(34);
    int plus_y = ctop + (pill_h - plus_sz) / 2;
    int send_y = ctop + (pill_h - send_sz) / 2;
    g.rc_attach    = (RECT){ g.rc_pill.left + S(6), plus_y, g.rc_pill.left + S(6) + plus_sz, plus_y + plus_sz };
    g.rc_send      = (RECT){ g.rc_pill.right - S(5) - send_sz, send_y, g.rc_pill.right - S(5), send_y + send_sz };
    SetRectEmpty(&g.rc_highlight);
    SetRectEmpty(&g.rc_mic);

    g.rc_conv = (RECT){ padX, hdr_h, w - padX, comp_top - S(4) };

    /* Place borderless input EDIT inside Quiet Glass composer pill */
    int edit_h = S(18);
    int ey = g.rc_pill.top + (pill_h - edit_h) / 2;
    int ex = g.rc_attach.right + S(6);
    int ew = (g.rc_send.left - S(6)) - ex;
    if (ew < S(40)) ew = S(40);
    MoveWindow(g.hwnd_edit, ex, ey, ew, edit_h, TRUE);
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
    if (!g.expanded) {
        close_all_island_menus();
        ensure_layered_mode(1);
    } else {
        ensure_layered_mode(0);
    }
    if (g.expanded && g.hwnd_peek) ShowWindow(g.hwnd_peek, SW_HIDE);

    RECT cur, wa;
    GetWindowRect(g.hwnd_main, &cur);
    get_work_area_for_rect(&cur, &wa);

    int tw = g.expanded ? S(380) : S(96);
    int th = g.expanded ? S(560) : S(80);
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
        int th = S(80);
        int tw = (int)((float)th * (164.0f / 300.0f) + 0.5f);
        int tx = g.docked_right ? (wa.right - tw) : wa.left;
        int ty = cur.top + ((cur.bottom - cur.top) - th) / 2;
        g.tucked = 1;
        g.expanded = 0;
        close_all_island_menus();
        ShowWindow(g.hwnd_edit, SW_HIDE);
        ensure_layered_mode(1);
        RECT tab = clamp_to_work_area((RECT){ tx, ty, tx + tw, ty + th }, &wa);
        start_bounds_animation(tab, 1);
    } else {
        g.tucked = 0;
        if ((g.restore_bounds.right - g.restore_bounds.left) > S(120)) {
            g.expanded = 1;
        }
        ensure_layered_mode(g.expanded ? 0 : 1);
        start_bounds_animation(g.restore_bounds, 1);
    }
}

/* ------------------------------------------------------------------------- */
/* 6. Exact Double-Buffered Paint (Zero Flicker, 1:1 Lila.Desktop Look)      */
/* ------------------------------------------------------------------------- */

static GpARGB rgb_to_gp(COLORREF c, BYTE a);
static void pick_attachment_file(HWND hwnd);
static void handle_menu_cmd(int id);

static void format_lila_display_text(const char *src, char *dst, size_t cap) {
    if (!dst || cap == 0) return;
    if (!src) { dst[0] = '\0'; return; }
    size_t j = 0;
    int at_line_start = 1;
    for (size_t i = 0; src[i] && j + 4 < cap; ) {
        if (at_line_start) {
            if (src[i] == '#') {
                size_t k = i;
                while (src[k] == '#') k++;
                if (src[k] == ' ') {
                    i = k + 1;
                    at_line_start = 0;
                    continue;
                }
            }
            if ((src[i] == '-' || src[i] == '*') && src[i + 1] == ' ') {
                dst[j++] = (char)0xE2; dst[j++] = (char)0x80; dst[j++] = (char)0xA2;
                dst[j++] = ' ';
                i += 2;
                at_line_start = 0;
                continue;
            }
        }
        if (src[i] == '*' && src[i + 1] == '*') {
            i += 2;
            at_line_start = 0;
            continue;
        }
        if (src[i] == '`') {
            i++;
            at_line_start = 0;
            continue;
        }
        char c = src[i++];
        dst[j++] = c;
        at_line_start = (c == '\n');
    }
    dst[j] = '\0';
}

static void paint_conversation_bubbles(HDC hdc, GpGraphics *gr) {
    RECT rc = g.rc_conv;
    int cw = rc.right - rc.left, ch = rc.bottom - rc.top;
    if (cw < 20 || ch < 20) return;

    /* Quiet Glass conversation well (pure black in dark mode with crisp palette border) */
    lila_fill_rounded_box(&g.gp, gr, (float)rc.left, (float)rc.top, (float)cw, (float)ch,
                          14.0f * g.dpi_scale, g.gp_well, g.gp_pal_border, 1.0f);

    if (g.msg_count == 0) {
        g.max_scroll_y = 0;
        g.scroll_y = 0;
        int orb_sz = S(64);
        int cy_mid = rc.top + ch / 2 - S(42);
        if (cy_mid < rc.top + S(16)) cy_mid = rc.top + S(16);
        int ox = rc.left + (cw - orb_sz) / 2;
        lila_draw_avatar(&g.gp, gr, (float)ox, (float)cy_mid, (float)orb_sz, (float)orb_sz,
                         g.visual_state, g.is_muted, g.orb_phase, 0, 0.0f);
        SetBkMode(hdc, TRANSPARENT);
        SelectObject(hdc, g.f_title);
        SetTextColor(hdc, g.col_text);
        RECT hr = { rc.left + S(12), cy_mid + orb_sz + S(12), rc.right - S(12), cy_mid + orb_sz + S(38) };
        DrawTextW(hdc, L"What are we doing?", -1, &hr, DT_CENTER | DT_SINGLELINE);

        static const wchar_t *kChips[3] = { L"Summarize my screen", L"Plan my day", L"Fix this error" };
        SelectObject(hdc, g.f_footer);
        int chip_h = S(28), chip_gap = S(8);
        int chip_y = hr.bottom + S(14);
        int row_w = 0, widths[3] = {0};
        for (int k = 0; k < 3; ++k) {
            RECT mr = { 0, 0, cw, 0 };
            DrawTextW(hdc, kChips[k], -1, &mr, DT_CALCRECT | DT_SINGLELINE);
            widths[k] = mr.right + S(24);
        }
        int r1_w = widths[0] + chip_gap + widths[1];
        int x0 = rc.left + (cw - r1_w) / 2;
        g.rc_sugg[0] = (RECT){ x0, chip_y, x0 + widths[0], chip_y + chip_h };
        g.rc_sugg[1] = (RECT){ x0 + widths[0] + chip_gap, chip_y, x0 + r1_w, chip_y + chip_h };
        row_w = widths[2];
        int x2 = rc.left + (cw - row_w) / 2;
        g.rc_sugg[2] = (RECT){ x2, chip_y + chip_h + chip_gap, x2 + row_w, chip_y + chip_h * 2 + chip_gap };
        for (int k = 0; k < 3; ++k) {
            RECT sr = g.rc_sugg[k];
            lila_fill_rounded_box(&g.gp, gr, (float)sr.left, (float)sr.top,
                                  (float)(sr.right - sr.left), (float)(sr.bottom - sr.top),
                                  14.0f * g.dpi_scale, g.gp_pal_tint, g.gp_pal_border, 1.0f);
            SetTextColor(hdc, g.col_text);
            DrawTextW(hdc, kChips[k], -1, &sr, DT_CENTER | DT_VCENTER | DT_SINGLELINE);
        }
        return;
    }
    for (int k = 0; k < 3; ++k) SetRectEmpty(&g.rc_sugg[k]);

    int padOuter = S(10), padX = S(11), padY = S(8), maxBubbleW = S(296);
    if (maxBubbleW > cw - padOuter * 2) maxBubbleW = cw - padOuter * 2;
    int maxTextW = maxBubbleW - padX * 2;
    if (maxTextW < S(60)) maxTextW = S(60);

    SelectObject(hdc, g.f_bubble);
    int b_heights[MAX_CHAT_ITEMS];
    int b_widths[MAX_CHAT_ITEMS];
    int total_h = padOuter;
    char *fbuf = (char *)calloc(CHAT_TEXT_CAP, 1);
    wchar_t *wbuf = (wchar_t *)calloc(CHAT_TEXT_CAP, sizeof(wchar_t));
    wchar_t *wt_buf = (wchar_t *)calloc(16384, sizeof(wchar_t));
    if (!fbuf || !wbuf || !wt_buf) { free(fbuf); free(wbuf); free(wt_buf); return; }

    for (int i = 0; i < g.msg_count; ++i) {
        g.msgs[i].bubble_rect = (RECT){ 0, 0, 0, 0 };
        g.msgs[i].artifact_rect = (RECT){ 0, 0, 0, 0 };
        g.msgs[i].approve_rect = (RECT){ 0, 0, 0, 0 };
        g.msgs[i].deny_rect = (RECT){ 0, 0, 0, 0 };
        const char *disp = g.msgs[i].text;
        if (g.msgs[i].kind == 0) {
            format_lila_display_text(g.msgs[i].text, fbuf, CHAT_TEXT_CAP);
            disp = fbuf;
        }
        MultiByteToWideChar(CP_UTF8, 0, disp, -1, wbuf, CHAT_TEXT_CAP);
        RECT mr = { 0, 0, maxTextW, 0 };
        DrawTextW(hdc, wbuf, -1, &mr, DT_CALCRECT | DT_WORDBREAK | DT_EDITCONTROL | DT_NOPREFIX);
        int tw = mr.right + S(8);
        int th = mr.bottom + S(8);
        if (tw > maxTextW) tw = maxTextW;
        if (tw < S(24)) tw = S(24);
        if (th < S(16)) th = S(16);
        int extra_thought = 0;
        int has_think_panel = (g.msgs[i].is_thinking || g.msgs[i].thought[0] || g.msgs[i].action_count > 0);
        if (has_think_panel) {
            if (g.msgs[i].thought_open) {
                extra_thought = S(22);
                if (g.msgs[i].thought[0]) {
                    MultiByteToWideChar(CP_UTF8, 0, g.msgs[i].thought, -1, wt_buf, 16384);
                    RECT trm = { 0, 0, maxTextW - S(18), 0 };
                    SelectObject(hdc, g.f_footer);
                    DrawTextW(hdc, wt_buf, -1, &trm, DT_CALCRECT | DT_WORDBREAK | DT_NOPREFIX);
                    SelectObject(hdc, g.f_bubble);
                    extra_thought += trm.bottom + S(26);
                }
                for (int k = 0; k < g.msgs[i].action_count; ++k) {
                    extra_thought += S(20);
                    if (g.msgs[i].actions[k].result_open && g.msgs[i].actions[k].result[0]) {
                        wchar_t wr[512];
                        MultiByteToWideChar(CP_UTF8, 0, g.msgs[i].actions[k].result, -1, wr, 512);
                        RECT rrm = { 0, 0, maxTextW - S(26), 0 };
                        SelectObject(hdc, g.f_footer);
                        DrawTextW(hdc, wr, -1, &rrm, DT_CALCRECT | DT_WORDBREAK | DT_NOPREFIX);
                        SelectObject(hdc, g.f_bubble);
                        extra_thought += rrm.bottom + S(12);
                    }
                }
                extra_thought += S(4);
            } else {
                extra_thought = S(22);
            }
        }
        int extra_tools = (!has_think_panel && g.msgs[i].tool_steps[0]) ? S(24) : 0;
        int extra_art   = g.msgs[i].artifact_name[0] ? S(30) : 0;
        int extra_app   = g.msgs[i].approval_id[0] ? S(34) : 0;
        if ((extra_art || extra_app || extra_tools || extra_thought) && tw < S(190)) tw = S(190);
        if (g.msgs[i].thought_open && (g.msgs[i].thought[0] || g.msgs[i].action_count > 0) && tw < maxTextW) {
            tw = maxTextW;
        }
        b_widths[i]  = tw + padX * 2;
        b_heights[i] = th + padY * 2 + extra_thought + extra_tools + extra_art + extra_app;
        total_h += b_heights[i] + S(10);
    }
    total_h += padOuter + S(14);

    int at_bottom = (g.scroll_y >= g.max_scroll_y - S(28));
    g.max_scroll_y = (total_h > ch) ? (total_h - ch) : 0;
    if (at_bottom) g.scroll_y = g.max_scroll_y;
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
        int is_user = (g.msgs[i].kind == 1);
        int bx = is_user ? (rc.right - padOuter - bw) : (rc.left + padOuter);
        if (y + bh >= rc.top && y <= rc.bottom) {
            int is_warn = (g.msgs[i].kind == 2);
            if (is_user || is_warn || g.msgs[i].highlighted) {
                GpARGB col = is_warn ? GP_ARGB(255, 97, 49, 53)
                           : is_user ? g.gp_accent
                                     : GP_ARGB(255, 52, 46, 30);
                GpARGB brd = g.msgs[i].highlighted ? GP_ARGB(190, 255, 198, 92) : 0;
                lila_fill_rounded_box(&g.gp, gr, (float)bx, (float)y, (float)bw, (float)bh,
                                      16.0f * g.dpi_scale, col, brd, g.msgs[i].highlighted ? 1.4f : 0.0f);
            }
            g.msgs[i].bubble_rect = (RECT){ bx, y, bx + bw, y + bh };
            const char *disp = g.msgs[i].text;
            if (g.msgs[i].kind == 0) {
                format_lila_display_text(g.msgs[i].text, fbuf, CHAT_TEXT_CAP);
                disp = fbuf;
            }
            MultiByteToWideChar(CP_UTF8, 0, disp, -1, wbuf, CHAT_TEXT_CAP);
            int th_h = 0;
            int has_think_panel = (g.msgs[i].is_thinking || g.msgs[i].thought[0] || g.msgs[i].action_count > 0);
            for (int k = 0; k < 8; ++k) SetRectEmpty(&g.msgs[i].actions[k].row_rect);
            if (has_think_panel) {
                int secs = g.msgs[i].is_thinking && g.msgs[i].think_start_ms > 0
                         ? (int)((lila_hal_now_ms() - g.msgs[i].think_start_ms) / 1000)
                         : g.msgs[i].think_secs;
                if (secs < 1 && !g.msgs[i].is_thinking) secs = 1;
                if (g.msgs[i].thought_open) {
                    th_h = S(22);
                    int cot_h = 0;
                    if (g.msgs[i].thought[0]) {
                        MultiByteToWideChar(CP_UTF8, 0, g.msgs[i].thought, -1, wt_buf, 16384);
                        RECT trm = { 0, 0, bw - padX * 2 - S(18), 0 };
                        SelectObject(hdc, g.f_footer);
                        DrawTextW(hdc, wt_buf, -1, &trm, DT_CALCRECT | DT_WORDBREAK | DT_NOPREFIX);
                        SelectObject(hdc, g.f_bubble);
                        cot_h = trm.bottom + S(26);
                        th_h += cot_h;
                    }
                    int act_hs[8] = {0}, res_hs[8] = {0};
                    for (int k = 0; k < g.msgs[i].action_count; ++k) {
                        act_hs[k] = S(20);
                        th_h += act_hs[k];
                        if (g.msgs[i].actions[k].result_open && g.msgs[i].actions[k].result[0]) {
                            wchar_t wr[512];
                            MultiByteToWideChar(CP_UTF8, 0, g.msgs[i].actions[k].result, -1, wr, 512);
                            RECT rrm = { 0, 0, bw - padX * 2 - S(26), 0 };
                            SelectObject(hdc, g.f_footer);
                            DrawTextW(hdc, wr, -1, &rrm, DT_CALCRECT | DT_WORDBREAK | DT_NOPREFIX);
                            SelectObject(hdc, g.f_bubble);
                            res_hs[k] = rrm.bottom + S(12);
                            th_h += res_hs[k];
                        }
                    }
                    th_h += S(4);
                    RECT hdr_r = { bx + padX, y + padY, bx + bw - padX, y + padY + S(20) };
                    g.msgs[i].thought_rect = hdr_r;
                    SelectObject(hdc, g.f_footer);
                    SetTextColor(hdc, g.col_mute);
                    wchar_t wh[128];
                    if (g.msgs[i].action_count > 0) {
                        _snwprintf(wh, 128, L"%ls for %ds · %d action%s ⌄",
                                   g.msgs[i].is_thinking ? L"Working" : L"Worked",
                                   secs, g.msgs[i].action_count, g.msgs[i].action_count == 1 ? L"" : L"s");
                    } else {
                        _snwprintf(wh, 128, L"%ls for %ds ⌄",
                                   g.msgs[i].is_thinking ? L"Thinking" : L"Thought", secs);
                    }
                    DrawTextW(hdc, wh, -1, &hdr_r, DT_LEFT | DT_VCENTER | DT_SINGLELINE | DT_END_ELLIPSIS);
                    int cy = y + padY + S(22);
                    if (g.msgs[i].thought[0]) {
                        RECT cot_box = { bx + padX, cy, bx + bw - padX, cy + cot_h - S(4) };
                        lila_fill_rounded_box(&g.gp, gr, (float)cot_box.left, (float)cot_box.top,
                                              (float)(cot_box.right - cot_box.left), (float)(cot_box.bottom - cot_box.top),
                                              8.0f * g.dpi_scale, g.gp_well, g.gp_border, 1.0f);
                        RECT chdr = { cot_box.left + S(8), cot_box.top + S(3), cot_box.right - S(8), cot_box.top + S(19) };
                        SetTextColor(hdc, g.col_mute);
                        wchar_t cw_hdr[48];
                        _snwprintf(cw_hdr, 48, L"Thought for %ds", secs);
                        DrawTextW(hdc, cw_hdr, -1, &chdr, DT_LEFT | DT_VCENTER | DT_SINGLELINE);
                        RECT body_r = { cot_box.left + S(8), cot_box.top + S(20), cot_box.right - S(8), cot_box.bottom - S(4) };
                        MultiByteToWideChar(CP_UTF8, 0, g.msgs[i].thought, -1, wt_buf, 16384);
                        SetTextColor(hdc, g.col_text);
                        DrawTextW(hdc, wt_buf, -1, &body_r, DT_LEFT | DT_WORDBREAK | DT_NOPREFIX);
                        cy += cot_h;
                    }
                    for (int k = 0; k < g.msgs[i].action_count; ++k) {
                        const ChatActionItem *ac = &g.msgs[i].actions[k];
                        RECT ar = { bx + padX + S(6), cy, bx + bw - padX, cy + act_hs[k] - S(2) };
                        g.msgs[i].actions[k].row_rect = ar;
                        const wchar_t *ico = (strcmp(ac->status, "ok") == 0) ? L"✓" : (strcmp(ac->status, "error") == 0 ? L"✕" : L"⏳");
                        const wchar_t *car = ac->result_open ? L"⌄" : L"›";
                        wchar_t albl[160];
                        _snwprintf(albl, 160, L"%ls Ran %hs(%hs) %ls", ico, ac->tool, ac->target[0] ? ac->target : "-", car);
                        SetTextColor(hdc, (strcmp(ac->status, "error") == 0) ? RGB(255, 145, 145) : g.col_mute);
                        DrawTextW(hdc, albl, -1, &ar, DT_LEFT | DT_VCENTER | DT_SINGLELINE | DT_END_ELLIPSIS);
                        cy += act_hs[k];
                        if (ac->result_open && ac->result[0]) {
                            RECT rr_box = { bx + padX + S(8), cy, bx + bw - padX, cy + res_hs[k] - S(4) };
                            lila_fill_rounded_box(&g.gp, gr, (float)rr_box.left, (float)rr_box.top,
                                                  (float)(rr_box.right - rr_box.left), (float)(rr_box.bottom - rr_box.top),
                                                  6.0f * g.dpi_scale, g.gp_pill, g.gp_border, 1.0f);
                            RECT rr = { rr_box.left + S(7), rr_box.top + S(3), rr_box.right - S(7), rr_box.bottom - S(3) };
                            wchar_t wr[512];
                            MultiByteToWideChar(CP_UTF8, 0, ac->result, -1, wr, 512);
                            SetTextColor(hdc, g.col_text);
                            DrawTextW(hdc, wr, -1, &rr, DT_LEFT | DT_WORDBREAK | DT_NOPREFIX);
                            cy += res_hs[k];
                        }
                    }
                    SelectObject(hdc, g.f_bubble);
                } else {
                    th_h = S(22);
                    RECT hdr_r = { bx + padX, y + padY, bx + bw - padX, y + padY + S(20) };
                    g.msgs[i].thought_rect = hdr_r;
                    SelectObject(hdc, g.f_footer);
                    SetTextColor(hdc, g.col_mute);
                    wchar_t wh[128];
                    if (g.msgs[i].action_count > 0) {
                        _snwprintf(wh, 128, L"%ls for %ds · %d action%s ›",
                                   g.msgs[i].is_thinking ? L"Working" : L"Worked",
                                   secs, g.msgs[i].action_count, g.msgs[i].action_count == 1 ? L"" : L"s");
                    } else if (g.msgs[i].thought[0]) {
                        char th_hdr[96];
                        snprintf(th_hdr, sizeof(th_hdr), "%.64s", g.msgs[i].thought);
                        for (char *cp = th_hdr; *cp; ++cp) if (*cp == '\n' || *cp == '\r') *cp = ' ';
                        _snwprintf(wh, 128, L"%hs ›", th_hdr);
                    } else {
                        _snwprintf(wh, 128, L"Thinking... ›");
                    }
                    DrawTextW(hdc, wh, -1, &hdr_r, DT_LEFT | DT_VCENTER | DT_SINGLELINE | DT_END_ELLIPSIS);
                    SelectObject(hdc, g.f_bubble);
                }
            } else {
                SetRectEmpty(&g.msgs[i].thought_rect);
            }
            int tool_h = (!has_think_panel && g.msgs[i].tool_steps[0]) ? S(24) : 0;
            int art_h  = g.msgs[i].artifact_name[0] ? S(30) : 0;
            int app_h  = g.msgs[i].approval_id[0] ? S(34) : 0;
            if (tool_h) {
                RECT tr_step = { bx + padX, y + padY + th_h, bx + bw - padX, y + padY + th_h + S(20) };
                lila_fill_rounded_box(&g.gp, gr, (float)tr_step.left, (float)tr_step.top,
                                      (float)(tr_step.right - tr_step.left), (float)S(20),
                                      6.0f * g.dpi_scale, g.gp_pal_tint, g.gp_pal_border, 1.0f);
                wchar_t ws[256];
                MultiByteToWideChar(CP_UTF8, 0, g.msgs[i].tool_steps, -1, ws, 256);
                SelectObject(hdc, g.f_footer);
                SetTextColor(hdc, g.col_text);
                DrawTextW(hdc, ws, -1, &tr_step, DT_CENTER | DT_VCENTER | DT_SINGLELINE | DT_END_ELLIPSIS);
                SelectObject(hdc, g.f_bubble);
            }
            RECT tr = { bx + padX, y + padY + th_h + tool_h, bx + bw - padX, y + bh - padY - art_h - app_h };
            SetTextColor(hdc, (is_user || g.msgs[i].kind == 2) ? g.col_me_text : g.col_text);
            DrawTextW(hdc, wbuf, -1, &tr, DT_LEFT | DT_WORDBREAK | DT_EDITCONTROL | DT_NOPREFIX);
            if (art_h) {
                int ay0 = y + bh - padY - app_h - S(24);
                RECT pr = { bx + padX, ay0, bx + bw - padX, ay0 + S(24) };
                lila_fill_rounded_box(&g.gp, gr, (float)pr.left, (float)pr.top,
                                      (float)(pr.right - pr.left), (float)(pr.bottom - pr.top),
                                      8.0f * g.dpi_scale, g.gp_accent, g.gp_pal_border, 1.0f);
                g.msgs[i].artifact_rect = pr;
                wchar_t apill[160];
                _snwprintf(apill, 160, L"Open %hs", g.msgs[i].artifact_name);
                SetTextColor(hdc, g.col_me_text);
                DrawTextW(hdc, apill, -1, &pr, DT_CENTER | DT_VCENTER | DT_SINGLELINE | DT_END_ELLIPSIS);
            }
            if (app_h) {
                int py0 = y + bh - padY - S(28);
                if (g.msgs[i].approval_state == 0) {
                    int mid = bx + padX + (bw - padX * 2) / 2;
                    RECT ar = { bx + padX, py0, mid - S(4), py0 + S(26) };
                    RECT dr = { mid + S(4), py0, bx + bw - padX, py0 + S(26) };
                    lila_fill_rounded_box(&g.gp, gr, (float)ar.left, (float)ar.top, (float)(ar.right - ar.left), (float)S(26),
                                          8.0f * g.dpi_scale, GP_ARGB(255, 24, 72, 54), GP_ARGB(150, 94, 224, 160), 1.0f);
                    lila_fill_rounded_box(&g.gp, gr, (float)dr.left, (float)dr.top, (float)(dr.right - dr.left), (float)S(26),
                                          8.0f * g.dpi_scale, GP_ARGB(255, 64, 30, 34), GP_ARGB(130, 255, 110, 110), 1.0f);
                    g.msgs[i].approve_rect = ar;
                    g.msgs[i].deny_rect = dr;
                    SelectObject(hdc, g.f_footer);
                    SetTextColor(hdc, RGB(94, 224, 160));
                    DrawTextW(hdc, L"Approve", -1, &ar, DT_CENTER | DT_VCENTER | DT_SINGLELINE);
                    SetTextColor(hdc, RGB(255, 145, 145));
                    DrawTextW(hdc, L"Deny", -1, &dr, DT_CENTER | DT_VCENTER | DT_SINGLELINE);
                    SelectObject(hdc, g.f_bubble);
                } else {
                    RECT sr = { bx + padX, py0, bx + bw - padX, py0 + S(24) };
                    SelectObject(hdc, g.f_footer);
                    SetTextColor(hdc, g.msgs[i].approval_state > 0 ? RGB(94, 224, 160) : RGB(255, 145, 145));
                    DrawTextW(hdc, g.msgs[i].approval_state > 0 ? L"✓ Approved by Owner" : L"✕ Denied by Owner",
                              -1, &sr, DT_CENTER | DT_VCENTER | DT_SINGLELINE);
                    SelectObject(hdc, g.f_bubble);
                }
            }
        }
        y += bh + S(10);
    }
    free(fbuf);
    free(wbuf);
    free(wt_buf);

    RestoreDC(hdc, saved_dc);
    g.gp.ResetClip(gr);

    if (g.max_scroll_y > 0 && g.scroll_y < g.max_scroll_y - S(16)) {
        int bsz = S(30);
        int bx = rc.left + (cw - bsz) / 2;
        int by = rc.bottom - bsz - S(8);
        g.rc_scroll_down = (RECT){ bx, by, bx + bsz, by + bsz };
        lila_fill_rounded_box(&g.gp, gr, (float)bx, (float)by, (float)bsz, (float)bsz,
                              (float)bsz * 0.5f, g.gp_pill, g.gp_pal_border, 1.0f);
        SelectObject(hdc, g.f_bold_sm);
        SetTextColor(hdc, g.col_text);
        DrawTextW(hdc, L"↓", -1, &g.rc_scroll_down, DT_CENTER | DT_VCENTER | DT_SINGLELINE);
    } else {
        SetRectEmpty(&g.rc_scroll_down);
    }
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
        g.gp.GraphicsClear(gr, g.gp_bg);

        if (g.tucked) {
            lila_draw_tucked_peeker(&g.gp, gr, (float)w, (float)h, g.dpi_scale,
                                    g.docked_right, (g.hover_hit == HIT_EDGE_TAB),
                                    g.is_muted, g.visual_state);
        } else if (!g.expanded) {
            /* Untucked 64x64 collapsed widget: ONLY the clean 64x64 Lila App Icon (never stretched) */
            int isz = (w < h) ? w : h;
            if (isz > S(64)) isz = S(64);
            lila_draw_app_icon(&g.gp, gr, (float)((w - isz) / 2), (float)((h - isz) / 2), (float)isz, (float)isz);
            if (g.visual_state == LILA_VIS_LISTENING || g.visual_state == LILA_VIS_SPEAKING) {
                int eqW = S(22), eqH = S(12);
                lila_draw_equalizer(&g.gp, gr, (float)((w - eqW) / 2), (float)(h - eqH - S(4)),
                                    (float)eqW, (float)eqH, g.visual_state, g.eq_phase);
            }
        } else {
            lila_fill_rounded_box(&g.gp, gr, 0.5f, 0.5f, (float)(w - 1), (float)(h - 1),
                                  22.0f * g.dpi_scale, g.gp_bg, g.gp_pal_border, 1.2f);

            float flash_t = 0.0f;
            if (g.flashing_mute) {
                float el = (float)(lila_hal_now_ms() - g.flash_start_ms);
                flash_t = el / 360.0f;
                if (flash_t >= 1.0f) { g.flashing_mute = 0; flash_t = 0.0f; }
            }

            /* Header Lila Icon */
            lila_draw_avatar(&g.gp, gr,
                             (float)g.rc_avatar.left, (float)g.rc_avatar.top,
                             (float)(g.rc_avatar.right - g.rc_avatar.left),
                             (float)(g.rc_avatar.bottom - g.rc_avatar.top),
                             g.visual_state, g.is_muted, g.orb_phase, g.flashing_mute, flash_t);

            {
                /* Expanded Header: "Lila", 7x7 dot, status text, EQ, Mute / More / Tuck */
                SetBkMode(mem_dc, TRANSPARENT);
                int left = S(62);
                SelectObject(mem_dc, g.f_title);
                SetTextColor(mem_dc, g.col_text);
                RECT tr_title = { left, S(12), g.rc_mute.left - S(10), S(34) };
                DrawTextW(mem_dc, L"Lila", -1, &tr_title, DT_LEFT | DT_SINGLELINE);

                /* 7x7 state color dot: Green=Listening/Ready, Amber=Thinking, Violet=Speaking, Red=Muted */
                int dsz = S(7); if (dsz < 6) dsz = 6;
                GpARGB dot_col = g.is_muted                              ? GP_ARGB(255, 255, 100, 100)
                               : (g.visual_state == LILA_VIS_LISTENING)  ? GP_ARGB(255,  95, 224, 168)
                               : (g.visual_state == LILA_VIS_THINKING || g.chat_busy) ? GP_ARGB(255, 255, 184, 107)
                               : (g.visual_state == LILA_VIS_SPEAKING)   ? GP_ARGB(255, 181, 140, 255)
                               : g.is_ready                              ? GP_ARGB(255,  95, 224, 168)
                                                                         : GP_ARGB(255, 125, 132, 145);
                const char *vis_lbl = g.is_muted                              ? "Muted"
                                    : (g.visual_state == LILA_VIS_LISTENING)  ? "Listening"
                                    : (g.visual_state == LILA_VIS_THINKING || g.chat_busy) ? "Thinking"
                                    : (g.visual_state == LILA_VIS_SPEAKING)   ? "Speaking"
                                                                              : g.status_text;
                GpSolidFill *db = NULL;
                if (g.gp.CreateSolidFill(dot_col, &db) == 0 && db) {
                    g.gp.FillEllipse(gr, db, (float)(left + S(1)), (float)S(38), (float)(dsz - 1), (float)(dsz - 1));
                    g.gp.DeleteBrush(db);
                }
                SelectObject(mem_dc, g.f_status);
                SetTextColor(mem_dc, g.col_mute);
                wchar_t wstat[128];
                MultiByteToWideChar(CP_UTF8, 0, vis_lbl, -1, wstat, 128);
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

                /* Quiet Glass Composer Pill: [+] [input...] [Mic / Send / Stop] */
                lila_fill_rounded_box(&g.gp, gr, (float)g.rc_pill.left, (float)g.rc_pill.top,
                                      (float)(g.rc_pill.right - g.rc_pill.left), (float)(g.rc_pill.bottom - g.rc_pill.top),
                                      21.0f * g.dpi_scale, g.gp_pill,
                                      g.input_focused ? g.gp_accent : g.gp_pal_border, g.input_focused ? 1.5f : 1.0f);

                /* '+' menu button inside left of composer pill */
                {
                    float ax = (float)g.rc_attach.left, ay = (float)g.rc_attach.top;
                    float aw = (float)(g.rc_attach.right - g.rc_attach.left);
                    float ah = (float)(g.rc_attach.bottom - g.rc_attach.top);
                    if (g.hover_hit == HIT_ATTACH || g.press_hit == HIT_ATTACH) {
                        lila_fill_rounded_box(&g.gp, gr, ax, ay, aw, ah, aw * 0.5f,
                                              g.is_light_eff ? GP_ARGB(20, 0, 0, 0) : GP_ARGB(36, 255, 255, 255), 0, 0.0f);
                    }
                    float cx = ax + aw * 0.5f, cy = ay + ah * 0.5f, arm = 5.5f * g.dpi_scale;
                    GpPen *pp = NULL;
                    if (g.gp.CreatePen1(rgb_to_gp(g.col_text, 210), 1.8f * g.dpi_scale, GP_UNIT_WORLD, &pp) == 0 && pp) {
                        g.gp.DrawLine(gr, pp, cx - arm, cy, cx + arm, cy);
                        g.gp.DrawLine(gr, pp, cx, cy - arm, cx, cy + arm);
                        g.gp.DeletePen(pp);
                    }
                }

                /* Single morphing Mic / Send / Stop button inside right of composer pill */
                int has_input = (GetWindowTextLengthW(g.hwnd_edit) > 0) || (g.attached_label[0] != '\0');
                LilaIconBtnStyle ss = {
                    g.chat_busy ? LILA_ICON_STOP : (has_input ? LILA_ICON_SEND : LILA_ICON_MICROPHONE),
                    0, has_input ? 1 : 0, 0, 0, 0, 1,
                    g.hover_hit == HIT_SEND, g.press_hit == HIT_SEND, 0, LILA_VIS_IDLE
                };
                lila_draw_icon_button(&g.gp, gr, (float)g.rc_send.left, (float)g.rc_send.top,
                                      (float)(g.rc_send.right - g.rc_send.left), (float)(g.rc_send.bottom - g.rc_send.top), &ss);

                /* Quiet footer hint */
                SelectObject(mem_dc, g.f_footer);
                SetTextColor(mem_dc, g.col_mute);
                RECT fr = { S(12), h - S(32), w - S(12), h - S(6) };
                if (g.attached_label[0]) {
                    wchar_t al[160];
                    _snwprintf(al, 160, L"Attached: %hs   |   Press Enter to send", g.attached_label);
                    DrawTextW(mem_dc, al, -1, &fr, DT_CENTER | DT_VCENTER | DT_SINGLELINE | DT_END_ELLIPSIS);
                } else {
                    DrawTextW(mem_dc, L"Hold Right Ctrl to talk",
                              -1, &fr, DT_CENTER | DT_VCENTER | DT_SINGLELINE);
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
    if (g.streaming_idx >= 0 && g.streaming_idx < g.msg_count) {
        g.msgs[g.streaming_idx].is_thinking = 1;
        g.msgs[g.streaming_idx].think_start_ms = lila_hal_now_ms();
        g.msgs[g.streaming_idx].think_secs = 0;
    }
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
        /* Typed text while busy queues a mid-flight correction; empty input stops. */
        wchar_t wtext[1024] = {0};
        GetWindowTextW(g.hwnd_edit, wtext, 1024);
        char utf8[2048] = {0};
        WideCharToMultiByte(CP_UTF8, 0, wtext, -1, utf8, sizeof(utf8), NULL, NULL);
        char *s = utf8;
        while (*s == ' ' || *s == '\t' || *s == '\r' || *s == '\n') s++;
        if (*s) {
            char esc[2048];
            json_escape_str(s, esc, sizeof(esc));
            char *payload = (char *)calloc(1, 4096);
            if (payload) {
                snprintf(payload, 4096, "{\"text\":\"%s\"}", esc);
                SetWindowTextW(g.hwnd_edit, L"");
                CreateThread(NULL, 0, steer_worker, payload, 0, NULL);
            }
            return;
        }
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

typedef struct {
    const char *slug;
    const wchar_t *label;
    COLORREF c1, c2, c3, c4, c5;
} LilaRoomPalette;

static const LilaRoomPalette kRoomPalettes[6] = {
    { "sandstone", L"Sandstone waves",     RGB(0x8C,0x38,0x1F), RGB(0xB8,0x55,0x2E), RGB(0xC9,0x9D,0x82), RGB(0xCB,0xBB,0xA6), RGB(0xE3,0xD7,0xC8) },
    { "turquoise", L"Turquoise shoreline", RGB(0x4A,0x75,0x75), RGB(0x74,0x9C,0x9C), RGB(0xA7,0xBE,0xBB), RGB(0xB8,0x90,0x6B), RGB(0xE2,0xD3,0xBC) },
    { "dahlia",    L"Pink dahlia",         RGB(0x94,0x58,0x5B), RGB(0xB8,0x7E,0x7D), RGB(0xD8,0xB0,0xAA), RGB(0xE8,0xCF,0xCB), RGB(0xEA,0xE0,0xD5) },
    { "burgundy",  L"Burgundy calla lily", RGB(0x3E,0x0D,0x14), RGB(0x63,0x1A,0x24), RGB(0x8C,0x6A,0x50), RGB(0xC9,0xB9,0xA3), RGB(0xE7,0xDE,0xC9) },
    { "magnolia",  L"Cream magnolia",      RGB(0xA8,0x89,0x6C), RGB(0xC7,0xB4,0x9E), RGB(0xD9,0xCC,0xB9), RGB(0xE9,0xE0,0xD1), RGB(0xF3,0xED,0xE2) },
    { "mossy",     L"Mossy river stones",  RGB(0x3A,0x43,0x22), RGB(0x5D,0x63,0x3B), RGB(0x86,0x88,0x68), RGB(0x4E,0x47,0x3E), RGB(0xC6,0xBA,0xAB) },
};

static GpARGB rgb_to_gp(COLORREF c, BYTE a) {
    return GP_ARGB(a, GetRValue(c), GetGValue(c), GetBValue(c));
}

static int detect_windows_light_theme(void) {
    DWORD val = 0, sz = sizeof(val);
    HKEY hk = NULL;
    if (RegOpenKeyExW(HKEY_CURRENT_USER,
                      L"Software\\Microsoft\\Windows\\CurrentVersion\\Themes\\Personalize",
                      0, KEY_READ, &hk) == ERROR_SUCCESS) {
        (void)RegQueryValueExW(hk, L"AppsUseLightTheme", NULL, NULL, (LPBYTE)&val, &sz);
        RegCloseKey(hk);
    }
    return (val != 0) ? 1 : 0;
}

static void get_theme_ini_path(char out[MAX_PATH]) {
    char la[MAX_PATH] = {0};
    if (GetEnvironmentVariableA("LOCALAPPDATA", la, MAX_PATH) > 0) {
        snprintf(out, MAX_PATH, "%s\\LilaDesktop\\NativeIsland\\theme.ini", la);
    } else {
        snprintf(out, MAX_PATH, "theme.ini");
    }
}

static void save_theme_prefs(void) {
    char path[MAX_PATH];
    get_theme_ini_path(path);
    FILE *f = fopen(path, "w");
    if (!f) return;
    fprintf(f, "mode=%d\npalette=%d\n", g.theme_mode, g.palette_idx);
    fclose(f);
}

static void load_theme_prefs(void) {
    g.theme_mode = 0;  /* Auto (follows device) */
    g.palette_idx = 0; /* Sandstone waves */
    char path[MAX_PATH];
    get_theme_ini_path(path);
    FILE *f = fopen(path, "r");
    if (!f) return;
    char line[64];
    while (fgets(line, sizeof(line), f)) {
        int v = 0;
        if (sscanf(line, "mode=%d", &v) == 1 && v >= 0 && v <= 2) g.theme_mode = v;
        else if (sscanf(line, "palette=%d", &v) == 1 && v >= 0 && v < 6) g.palette_idx = v;
    }
    fclose(f);
}

static void apply_theme_and_sync(void) {
    if (g.palette_idx < 0 || g.palette_idx >= 6) g.palette_idx = 0;
    const LilaRoomPalette *p = &kRoomPalettes[g.palette_idx];
    int light = (g.theme_mode == 2) ? 1 : (g.theme_mode == 1) ? 0 : detect_windows_light_theme();
    g.is_light_eff = light;

    if (light) {
        g.col_bg      = p->c5;
        g.col_well    = RGB(255, 255, 255);
        g.col_pill    = RGB(255, 255, 255);
        g.col_text    = RGB(24, 22, 20);
        g.col_mute    = RGB(92, 86, 80);
        g.col_accent  = p->c1;
        g.col_accent2 = p->c2;
        g.col_me_text = RGB(255, 255, 255);
        g.col_chip_bg = p->c4;
        g.gp_border     = GP_ARGB(45, 0, 0, 0);
        g.gp_pal_glow   = rgb_to_gp(p->c3, 60);
        g.gp_pal_border = rgb_to_gp(p->c2, 95);
        g.gp_pal_tint   = rgb_to_gp(p->c4, 180);
    } else {
        /* Super-black dark mode: black chat/input/menus with crisp room-palette accents */
        g.col_bg      = RGB(0, 0, 0);
        g.col_well    = RGB(6, 6, 8);
        g.col_pill    = RGB(10, 10, 12);
        g.col_text    = RGB(244, 242, 238);
        g.col_mute    = RGB(152, 150, 163);
        g.col_accent  = p->c2;
        g.col_accent2 = p->c3;
        g.col_me_text = RGB(255, 255, 255);
        g.col_chip_bg = RGB(14, 14, 18);
        g.gp_border     = GP_ARGB(42, 255, 255, 255);
        g.gp_pal_glow   = 0;
        g.gp_pal_border = rgb_to_gp(p->c2, 150);
        g.gp_pal_tint   = rgb_to_gp(p->c1, 60);
    }
    g.gp_bg      = rgb_to_gp(g.col_bg, 255);
    g.gp_well    = rgb_to_gp(g.col_well, 255);
    g.gp_pill    = rgb_to_gp(g.col_pill, 255);
    g.gp_accent  = rgb_to_gp(g.col_accent, 255);
    g.gp_chip_bg = rgb_to_gp(g.col_chip_bg, 255);

    if (g.br_dark_bg) DeleteObject(g.br_dark_bg);
    if (g.br_input_bg) DeleteObject(g.br_input_bg);
    g.br_dark_bg  = CreateSolidBrush(g.col_bg);
    g.br_input_bg = CreateSolidBrush(g.col_pill);

    const char *mstr = (g.theme_mode == 1) ? "dark" : (g.theme_mode == 2) ? "light" : "auto";
    lila_render_set_theme(light, g.gp_bg, g.gp_pill, rgb_to_gp(p->c1, 255), rgb_to_gp(p->c2, 255), rgb_to_gp(p->c3, 255), rgb_to_gp(g.col_text, 255));
    lila_companion_set_theme(mstr, p->slug);

    if (g.hwnd_main) InvalidateRect(g.hwnd_main, NULL, FALSE);
    if (g.hwnd_caption && IsWindowVisible(g.hwnd_caption)) InvalidateRect(g.hwnd_caption, NULL, TRUE);
    if (g.hwnd_drawer && IsWindowVisible(g.hwnd_drawer)) InvalidateRect(g.hwnd_drawer, NULL, TRUE);
    if (g.hwnd_ovf_menu && IsWindowVisible(g.hwnd_ovf_menu)) InvalidateRect(g.hwnd_ovf_menu, NULL, TRUE);
}

typedef struct {
    char user_msg[2048];
    char ai_reply[8192];
} CompanionSyncMsg;

static void companion_chat_sync_cb(const char *user_msg, const char *ai_reply) {
    if (!g.hwnd_main) return;
    CompanionSyncMsg *sm = (CompanionSyncMsg *)calloc(1, sizeof(CompanionSyncMsg));
    if (!sm) return;
    if (user_msg) snprintf(sm->user_msg, sizeof(sm->user_msg), "%s", user_msg);
    if (ai_reply) snprintf(sm->ai_reply, sizeof(sm->ai_reply), "%s", ai_reply);
    if (!PostMessageW(g.hwnd_main, WM_LILA_COMPANION_SYNC, 0, (LPARAM)sm)) free(sm);
}

static void show_plus_menu(HWND owner) {
    if (!g.hwnd_plus_menu) return;
    int mw = S(176), mh = S(78);
    POINT pt = { g.rc_attach.left, g.rc_attach.top - S(6) };
    ClientToScreen(owner, &pt);
    g.plus_hover = -1;
    HDC hdc = GetDC(g.hwnd_plus_menu);
    HRGN rgn = lila_make_rounded_hrgn(&g.gp, hdc, mw, mh, 14.0f * g.dpi_scale);
    ReleaseDC(g.hwnd_plus_menu, hdc);
    SetWindowRgn(g.hwnd_plus_menu, rgn, TRUE);
    SetWindowPos(g.hwnd_plus_menu, HWND_TOPMOST, pt.x, pt.y - mh, mw, mh, SWP_SHOWWINDOW);
    SetForegroundWindow(g.hwnd_plus_menu);
    InvalidateRect(g.hwnd_plus_menu, NULL, TRUE);
}

static LRESULT CALLBACK plus_menu_proc(HWND hwnd, UINT msg, WPARAM wp, LPARAM lp) {
    switch (msg) {
        case WM_ACTIVATE:
            if (LOWORD(wp) == WA_INACTIVE) ShowWindow(hwnd, SW_HIDE);
            return 0;
        case WM_KEYDOWN:
            if (wp == VK_ESCAPE) ShowWindow(hwnd, SW_HIDE);
            return 0;
        case WM_MOUSEMOVE: {
            int y = GET_Y_LPARAM(lp);
            RECT rc; GetClientRect(hwnd, &rc);
            int nh = (y < rc.bottom / 2) ? 0 : 1;
            if (nh != g.plus_hover) { g.plus_hover = nh; InvalidateRect(hwnd, NULL, FALSE); }
            TRACKMOUSEEVENT tme = { sizeof(tme), TME_LEAVE, hwnd, 0 };
            TrackMouseEvent(&tme);
            return 0;
        }
        case WM_MOUSELEAVE:
            g.plus_hover = -1;
            InvalidateRect(hwnd, NULL, FALSE);
            return 0;
        case WM_LBUTTONUP: {
            int y = GET_Y_LPARAM(lp);
            RECT rc; GetClientRect(hwnd, &rc);
            int item = (y < rc.bottom / 2) ? 0 : 1;
            ShowWindow(hwnd, SW_HIDE);
            if (item == 0) pick_attachment_file(g.hwnd_main);
            else start_screen_highlight();
            return 0;
        }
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
            GpGraphics *gr = NULL;
            if (g.gp.CreateFromHDC(mdc, &gr) == 0 && gr) {
                g.gp.GraphicsClear(gr, g.gp_pill);
                lila_fill_rounded_box(&g.gp, gr, 0.5f, 0.5f, (float)(w - 1), (float)(h - 1),
                                      14.0f * g.dpi_scale, g.gp_pill, g.gp_border, 1.0f);
                for (int k = 0; k < 2; ++k) {
                    int ry = S(5) + k * S(34);
                    if (g.plus_hover == k) {
                        GpARGB hv = g.is_light_eff ? GP_ARGB(22, 0, 0, 0) : GP_ARGB(24, 255, 255, 255);
                        lila_fill_rounded_box(&g.gp, gr, (float)S(5), (float)ry, (float)(w - S(10)), (float)S(32),
                                              10.0f * g.dpi_scale, hv, 0, 0.0f);
                    }
                    LilaIconBtnStyle ic = { k == 0 ? LILA_ICON_ATTACH : LILA_ICON_SCREEN_HIGHLIGHT,
                                            0, 0, 0, 0, 0, 1, 0, 0, 0.0f, LILA_VIS_IDLE };
                    lila_draw_icon_button(&g.gp, gr, (float)S(10), (float)(ry + S(4)), (float)S(24), (float)S(24), &ic);
                }
                g.gp.DeleteGraphics(gr);
            }
            SetBkMode(mdc, TRANSPARENT);
            SelectObject(mdc, g.f_bubble);
            SetTextColor(mdc, g.col_text);
            RECT r0 = { S(40), S(5), w - S(8), S(37) };
            RECT r1 = { S(40), S(39), w - S(8), S(71) };
            DrawTextW(mdc, L"Attach file", -1, &r0, DT_LEFT | DT_VCENTER | DT_SINGLELINE);
            DrawTextW(mdc, L"Highlight screen", -1, &r1, DT_LEFT | DT_VCENTER | DT_SINGLELINE);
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

static void pick_and_send_file_to_companion(HWND hwnd) {
    wchar_t pathW[MAX_PATH] = {0};
    OPENFILENAMEW ofn;
    memset(&ofn, 0, sizeof(ofn));
    ofn.lStructSize = sizeof(ofn);
    ofn.hwndOwner = hwnd;
    ofn.lpstrFilter = L"All Files (*.*)\0*.*\0";
    ofn.lpstrFile = pathW;
    ofn.nMaxFile = MAX_PATH;
    ofn.Flags = OFN_FILEMUSTEXIST | OFN_PATHMUSTEXIST;
    ofn.lpstrTitle = L"Send file from PC to Phone Companion";
    if (!GetOpenFileNameW(&ofn)) return;
    char u8[MAX_PATH * 3] = {0}, name[128] = {0};
    WideCharToMultiByte(CP_UTF8, 0, pathW, -1, u8, sizeof(u8), NULL, NULL);
    if (lila_companion_share_file(u8, name, sizeof(name)) == 0) {
        char msg[192];
        snprintf(msg, sizeof(msg), "Sent %.120s to Phone Companion", name);
        show_peek_popup(msg);
    } else {
        show_peek_popup("Could not send file (empty or >16 MB)");
    }
}

static LRESULT CALLBACK ovf_menu_proc(HWND hwnd, UINT msg, WPARAM wp, LPARAM lp) {
    static const int kMainRows = 9;
    switch (msg) {
        case WM_ACTIVATE:
            if (LOWORD(wp) == WA_INACTIVE) ShowWindow(hwnd, SW_HIDE);
            return 0;
        case WM_KEYDOWN:
            if (wp == VK_ESCAPE) {
                if (g.ovf_page == 1) { g.ovf_page = 0; g.ovf_hover = -1; InvalidateRect(hwnd, NULL, TRUE); }
                else ShowWindow(hwnd, SW_HIDE);
            }
            return 0;
        case WM_MOUSEMOVE: {
            int y = GET_Y_LPARAM(lp);
            int nh = -1;
            if (g.ovf_page == 0) {
                int list_top = S(8), row_h = S(29);
                if (y >= list_top) nh = (y - list_top) / row_h;
                if (nh >= kMainRows) nh = -1;
            } else {
                if (y >= S(8) && y < S(36)) nh = 100; /* Back */
                else if (y >= S(84)) nh = (y - S(84)) / S(30);
                if (nh >= 6 && nh != 100) nh = -1;
            }
            if (nh != g.ovf_hover) { g.ovf_hover = nh; InvalidateRect(hwnd, NULL, FALSE); }
            TRACKMOUSEEVENT tme = { sizeof(tme), TME_LEAVE, hwnd, 0 };
            TrackMouseEvent(&tme);
            return 0;
        }
        case WM_MOUSELEAVE:
            g.ovf_hover = -1;
            InvalidateRect(hwnd, NULL, FALSE);
            return 0;
        case WM_LBUTTONUP: {
            int x = GET_X_LPARAM(lp), y = GET_Y_LPARAM(lp);
            RECT rc; GetClientRect(hwnd, &rc);
            int w = rc.right - rc.left;
            if (g.ovf_page == 0) {
                int list_top = S(8), row_h = S(29);
                int row = (y >= list_top) ? (y - list_top) / row_h : -1;
                if (row < 0 || row >= kMainRows) return 0;
                if (row == 2) {
                    g.ovf_page = 1;
                    g.ovf_hover = -1;
                    InvalidateRect(hwnd, NULL, TRUE);
                    return 0;
                }
                ShowWindow(hwnd, SW_HIDE);
                static const int kCmds[9] = {
                    IDM_NEW_CHAT, IDM_WORK_DRAWER, 0,
                    IDM_ALWAYS_VOICE, IDM_VOICE_REPLIES, IDM_CAPTIONS,
                    IDM_ENROLL, IDM_RETRY, IDM_EXIT
                };
                handle_menu_cmd(kCmds[row]);
                return 0;
            } else {
                if (y >= S(8) && y < S(36)) {
                    g.ovf_page = 0; g.ovf_hover = -1;
                    InvalidateRect(hwnd, NULL, TRUE);
                    return 0;
                }
                if (y >= S(42) && y <= S(72)) {
                    int bw = (w - S(28)) / 3;
                    int tm = (x - S(10)) / (bw + S(4));
                    if (tm >= 0 && tm <= 2) {
                        g.theme_mode = tm;
                        save_theme_prefs();
                        apply_theme_and_sync();
                    }
                    return 0;
                }
                if (y >= S(84)) {
                    int pi = (y - S(84)) / S(30);
                    if (pi >= 0 && pi < 6) {
                        g.palette_idx = pi;
                        save_theme_prefs();
                        apply_theme_and_sync();
                    }
                }
                return 0;
            }
        }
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
            GpGraphics *gr = NULL;
            if (g.gp.CreateFromHDC(mdc, &gr) == 0 && gr) {
                g.gp.GraphicsClear(gr, g.gp_pill);
                lila_fill_rounded_box(&g.gp, gr, 0.5f, 0.5f, (float)(w - 1), (float)(h - 1),
                                      16.0f * g.dpi_scale, g.gp_pill, g.gp_pal_border, 1.2f);
                if (g.ovf_page == 0) {
                    int list_top = S(8), row_h = S(29);
                    int toggles[9] = { -1,-1,-1, g.always_active_voice, g.tts_replies_enabled, g.captions_enabled, -1,-1,-1 };
                    for (int r = 0; r < kMainRows; ++r) {
                        int ry = list_top + r * row_h;
                        if (g.ovf_hover == r) {
                            GpARGB hv = g.is_light_eff ? GP_ARGB(18, 0, 0, 0) : GP_ARGB(22, 255, 255, 255);
                            lila_fill_rounded_box(&g.gp, gr, (float)S(6), (float)ry, (float)(w - S(12)), (float)(row_h - S(1)),
                                                  9.0f * g.dpi_scale, hv, 0, 0.0f);
                        }
                        if (r == 2) {
                            GpSolidFill *sb = NULL;
                            if (g.gp.CreateSolidFill(rgb_to_gp(kRoomPalettes[g.palette_idx].c2, 255), &sb) == 0 && sb) {
                                g.gp.FillEllipse(gr, sb, (float)(w - S(34)), (float)(ry + (row_h - S(10)) / 2), (float)S(10), (float)S(10));
                                g.gp.DeleteBrush(sb);
                            }
                        } else if (toggles[r] >= 0) {
                            GpARGB dc = toggles[r] ? GP_ARGB(255, 95, 224, 168) : GP_ARGB(90, 140, 145, 160);
                            GpSolidFill *db = NULL;
                            if (g.gp.CreateSolidFill(dc, &db) == 0 && db) {
                                g.gp.FillEllipse(gr, db, (float)(w - S(22)), (float)(ry + (row_h - S(7)) / 2), (float)S(7), (float)S(7));
                                g.gp.DeleteBrush(db);
                            }
                        }
                    }
                } else {
                    if (g.ovf_hover == 100) {
                        GpARGB hv = g.is_light_eff ? GP_ARGB(18, 0, 0, 0) : GP_ARGB(22, 255, 255, 255);
                        lila_fill_rounded_box(&g.gp, gr, (float)S(6), (float)S(8), (float)(w - S(12)), (float)S(26),
                                              9.0f * g.dpi_scale, hv, 0, 0.0f);
                    }
                    int bw = (w - S(28)) / 3;
                    for (int t = 0; t < 3; ++t) {
                        int bx = S(10) + t * (bw + S(4));
                        int act = (g.theme_mode == t);
                        GpARGB bg = act ? g.gp_accent : (g.is_light_eff ? GP_ARGB(14, 0, 0, 0) : GP_ARGB(16, 255, 255, 255));
                        lila_fill_rounded_box(&g.gp, gr, (float)bx, (float)S(42), (float)bw, (float)S(28),
                                              10.0f * g.dpi_scale, bg, act ? 0 : g.gp_border, act ? 0.0f : 1.0f);
                    }
                    for (int i = 0; i < 6; ++i) {
                        int ry = S(84) + i * S(30);
                        if (g.ovf_hover == i || g.palette_idx == i) {
                            GpARGB hv = (g.palette_idx == i) ? g.gp_pal_tint : (g.is_light_eff ? GP_ARGB(14, 0, 0, 0) : GP_ARGB(18, 255, 255, 255));
                            lila_fill_rounded_box(&g.gp, gr, (float)S(6), (float)ry, (float)(w - S(12)), (float)S(28),
                                                  10.0f * g.dpi_scale, hv, (g.palette_idx == i) ? g.gp_pal_border : 0, (g.palette_idx == i) ? 1.0f : 0.0f);
                        }
                        GpSolidFill *sb = NULL;
                        if (g.gp.CreateSolidFill(rgb_to_gp(kRoomPalettes[i].c2, 255), &sb) == 0 && sb) {
                            g.gp.FillEllipse(gr, sb, (float)S(14), (float)(ry + S(7)), (float)S(14), (float)S(14));
                            g.gp.DeleteBrush(sb);
                        }
                    }
                }
                g.gp.DeleteGraphics(gr);
            }
            SetBkMode(mdc, TRANSPARENT);
            if (g.ovf_page == 0) {
                SelectObject(mdc, g.f_bubble);
                static const wchar_t *kLabels[9] = {
                    L"New chat", L"System Info & Harness Hub", L"Appearance",
                    L"Always-active voice (Fn+P)", L"Speak replies (Lila Voice)", L"Live captions",
                    L"Ownership enrollment", L"Reconnect daemon (mTLS)", L"Exit Lila"
                };
                int list_top = S(8), row_h = S(29);
                for (int r = 0; r < kMainRows; ++r) {
                    RECT rr = { S(14), list_top + r * row_h, w - S(38), list_top + (r + 1) * row_h };
                    SetTextColor(mdc, (r == 8) ? RGB(255, 130, 130) : g.col_text);
                    DrawTextW(mdc, kLabels[r], -1, &rr, DT_LEFT | DT_VCENTER | DT_SINGLELINE | DT_NOPREFIX);
                    if (r == 2) {
                        RECT ar = { w - S(22), list_top + r * row_h, w - S(10), list_top + (r + 1) * row_h };
                        SetTextColor(mdc, g.col_mute);
                        DrawTextW(mdc, L"›", -1, &ar, DT_CENTER | DT_VCENTER | DT_SINGLELINE);
                    }
                }
            } else {
                SelectObject(mdc, g.f_bold_sm);
                SetTextColor(mdc, g.col_text);
                RECT bk = { S(12), S(8), w - S(12), S(34) };
                DrawTextW(mdc, L"‹  Appearance", -1, &bk, DT_LEFT | DT_VCENTER | DT_SINGLELINE);

                SelectObject(mdc, g.f_footer);
                static const wchar_t *kTm[3] = { L"Auto", L"Dark", L"Light" };
                int bw = (w - S(28)) / 3;
                for (int t = 0; t < 3; ++t) {
                    RECT tr = { S(10) + t * (bw + S(4)), S(42), S(10) + t * (bw + S(4)) + bw, S(70) };
                    SetTextColor(mdc, (g.theme_mode == t) ? RGB(255, 255, 255) : g.col_text);
                    DrawTextW(mdc, kTm[t], -1, &tr, DT_CENTER | DT_VCENTER | DT_SINGLELINE);
                }
                SelectObject(mdc, g.f_bubble);
                for (int i = 0; i < 6; ++i) {
                    int ry = S(84) + i * S(30);
                    RECT pr = { S(36), ry, w - S(24), ry + S(28) };
                    SetTextColor(mdc, g.col_text);
                    DrawTextW(mdc, kRoomPalettes[i].label, -1, &pr, DT_LEFT | DT_VCENTER | DT_SINGLELINE | DT_NOPREFIX);
                    if (g.palette_idx == i) {
                        RECT ck = { w - S(24), ry, w - S(10), ry + S(28) };
                        SetTextColor(mdc, g.col_accent2);
                        DrawTextW(mdc, L"✓", -1, &ck, DT_CENTER | DT_VCENTER | DT_SINGLELINE);
                    }
                }
            }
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

static void show_overflow_menu(HWND hwnd, int screen_x, int screen_y) {
    if (!g.hwnd_ovf_menu) return;
    int mw = S(236), mh = S(278);
    RECT wa;
    POINT pt = { screen_x, screen_y };
    HMONITOR hm = MonitorFromPoint(pt, MONITOR_DEFAULTTONEAREST);
    MONITORINFO mi;
    memset(&mi, 0, sizeof(mi));
    mi.cbSize = sizeof(mi);
    if (GetMonitorInfoW(hm, &mi)) wa = mi.rcWork;
    else SystemParametersInfoW(SPI_GETWORKAREA, 0, &wa, 0);
    int x = screen_x - mw + S(24);
    int y = screen_y;
    if (x + mw > wa.right - S(8)) x = wa.right - mw - S(8);
    if (x < wa.left + S(8)) x = wa.left + S(8);
    if (y + mh > wa.bottom - S(8)) y = wa.bottom - mh - S(8);
    if (y < wa.top + S(8)) y = wa.top + S(8);
    g.ovf_page = 0;
    g.ovf_hover = -1;
    HDC hdc = GetDC(g.hwnd_ovf_menu);
    HRGN rgn = lila_make_rounded_hrgn(&g.gp, hdc, mw, mh, 16.0f * g.dpi_scale);
    ReleaseDC(g.hwnd_ovf_menu, hdc);
    SetWindowRgn(g.hwnd_ovf_menu, rgn, TRUE);
    SetWindowPos(g.hwnd_ovf_menu, HWND_TOPMOST, x, y, mw, mh, SWP_SHOWWINDOW);
    SetForegroundWindow(g.hwnd_ovf_menu);
    InvalidateRect(g.hwnd_ovf_menu, NULL, TRUE);
    (void)hwnd;
}

static void handle_menu_cmd(int id) {
    if (id >= IDM_PAL_BASE && id < IDM_PAL_BASE + 6) {
        g.palette_idx = id - IDM_PAL_BASE;
        save_theme_prefs();
        apply_theme_and_sync();
        return;
    }
    switch (id) {
        case IDM_NEW_CHAT:
            g.msg_count = 0; g.scroll_y = 0; g.max_scroll_y = 0;
            InvalidateRect(g.hwnd_main, NULL, FALSE);
            CreateThread(NULL, 0, new_chat_worker, NULL, 0, NULL);
            break;
        case IDM_THEME_AUTO:  g.theme_mode = 0; save_theme_prefs(); apply_theme_and_sync(); break;
        case IDM_THEME_DARK:  g.theme_mode = 1; save_theme_prefs(); apply_theme_and_sync(); break;
        case IDM_THEME_LIGHT: g.theme_mode = 2; save_theme_prefs(); apply_theme_and_sync(); break;
        case IDM_SEND_FILE_PHONE:
            pick_and_send_file_to_companion(g.hwnd_main);
            break;
        case IDM_BUBBLE_SEND_PHONE:
            if (g.ctx_msg_idx >= 0 && g.ctx_msg_idx < g.msg_count) {
                lila_companion_push_cmd("message", g.msgs[g.ctx_msg_idx].text);
                show_peek_popup("Sent to Phone Companion");
            }
            break;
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
        case IDM_BUBBLE_COPY:
            if (g.ctx_msg_idx >= 0 && g.ctx_msg_idx < g.msg_count && OpenClipboard(g.hwnd_main)) {
                EmptyClipboard();
                int wlen = MultiByteToWideChar(CP_UTF8, 0, g.msgs[g.ctx_msg_idx].text, -1, NULL, 0);
                HGLOBAL hg = GlobalAlloc(GMEM_MOVEABLE, (size_t)wlen * sizeof(wchar_t));
                if (hg) {
                    wchar_t *dst = (wchar_t *)GlobalLock(hg);
                    if (dst) {
                        MultiByteToWideChar(CP_UTF8, 0, g.msgs[g.ctx_msg_idx].text, -1, dst, wlen);
                        GlobalUnlock(hg);
                        SetClipboardData(CF_UNICODETEXT, hg);
                    }
                }
                CloseClipboard();
            }
            break;
        case IDM_BUBBLE_REPLY:
            if (g.ctx_msg_idx >= 0 && g.ctx_msg_idx < g.msg_count && g.hwnd_edit) {
                char qbuf[220];
                snprintf(qbuf, sizeof(qbuf), "> %.120s\r\n", g.msgs[g.ctx_msg_idx].text);
                for (char *p = qbuf; *p; ++p) if (*p == '\n' && p > qbuf && p[-1] != '\r') *p = ' ';
                SetWindowTextA(g.hwnd_edit, qbuf);
                SetFocus(g.hwnd_edit);
                SendMessageW(g.hwnd_edit, EM_SETSEL, (WPARAM)-1, (LPARAM)-1);
            }
            break;
        case IDM_BUBBLE_FORWARD:
            if (g.ctx_msg_idx >= 0 && g.ctx_msg_idx < g.msg_count && g.hwnd_edit) {
                SetWindowTextA(g.hwnd_edit, g.msgs[g.ctx_msg_idx].text);
                SetFocus(g.hwnd_edit);
            }
            break;
        case IDM_BUBBLE_HIGHLIGHT:
            if (g.ctx_msg_idx >= 0 && g.ctx_msg_idx < g.msg_count) {
                g.msgs[g.ctx_msg_idx].highlighted = !g.msgs[g.ctx_msg_idx].highlighted;
                InvalidateRect(g.hwnd_main, NULL, FALSE);
            }
            break;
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

static void reset_speech_filter(void) {
    g.speak_accum[0] = '\0';
    g.clauses_queued_this_turn = 0;
    g.speak_in_code_block = 0;
    g.speak_in_tool_tag = 0;
    g.speak_tick_run = 0;
    g.speak_tag_buf[0] = '\0';
    g.speak_filtered_any = 0;
}

static void filter_speech_delta(const char *delta) {
    if (!delta) return;
    for (const char *p = delta; *p; ++p) {
        char ch = *p;
        if (ch == '`') {
            g.speak_tick_run++;
            if (g.speak_tick_run == 3) {
                g.speak_in_code_block = !g.speak_in_code_block;
                g.speak_tick_run = 0;
                g.speak_filtered_any = 1;
            }
            continue;
        }
        g.speak_tick_run = 0;
        if (g.speak_in_code_block) {
            g.speak_filtered_any = 1;
            continue;
        }

        if (ch == '<' && !g.speak_tag_buf[0]) {
            snprintf(g.speak_tag_buf, sizeof(g.speak_tag_buf), "<");
            continue;
        }
        if (g.speak_tag_buf[0]) {
            size_t tl = strlen(g.speak_tag_buf);
            if (tl + 2 < sizeof(g.speak_tag_buf)) {
                g.speak_tag_buf[tl] = ch;
                g.speak_tag_buf[tl + 1] = '\0';
            }
            if (ch == '>') {
                if (strcmp(g.speak_tag_buf, "<tool_call>") == 0) {
                    g.speak_in_tool_tag = 1;
                    g.speak_filtered_any = 1;
                } else if (strcmp(g.speak_tag_buf, "</tool_call>") == 0) {
                    g.speak_in_tool_tag = 0;
                    g.speak_filtered_any = 1;
                } else if (!g.speak_in_tool_tag) {
                    size_t ac = strlen(g.speak_accum);
                    if (ac + strlen(g.speak_tag_buf) + 1 < sizeof(g.speak_accum)) {
                        strcat(g.speak_accum, g.speak_tag_buf);
                    }
                }
                g.speak_tag_buf[0] = '\0';
            } else if (strlen(g.speak_tag_buf) > 16 || ch == ' ' || ch == '\n') {
                if (!g.speak_in_tool_tag) {
                    size_t ac = strlen(g.speak_accum);
                    if (ac + strlen(g.speak_tag_buf) + 1 < sizeof(g.speak_accum)) {
                        strcat(g.speak_accum, g.speak_tag_buf);
                    }
                }
                g.speak_tag_buf[0] = '\0';
            }
            continue;
        }

        if (g.speak_in_tool_tag) {
            g.speak_filtered_any = 1;
            continue;
        }

        size_t ac = strlen(g.speak_accum);
        if (ac + 2 < sizeof(g.speak_accum)) {
            g.speak_accum[ac] = ch;
            g.speak_accum[ac + 1] = '\0';
        }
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

            /* System Tray Icon + Window HICON (Lila App Icon) */
            {
                BITMAPV5HEADER bi;
                memset(&bi, 0, sizeof(bi));
                bi.bV5Size = sizeof(bi);
                bi.bV5Width = 48;
                bi.bV5Height = -48;
                bi.bV5Planes = 1;
                bi.bV5BitCount = 32;
                bi.bV5Compression = BI_BITFIELDS;
                bi.bV5RedMask   = 0x00FF0000;
                bi.bV5GreenMask = 0x0000FF00;
                bi.bV5BlueMask  = 0x000000FF;
                bi.bV5AlphaMask = 0xFF000000;
                void *bits = NULL;
                HDC sdc = GetDC(NULL);
                HDC mdc = CreateCompatibleDC(sdc);
                HBITMAP hColor = CreateDIBSection(sdc, (BITMAPINFO *)&bi, DIB_RGB_COLORS, &bits, NULL, 0);
                HBITMAP hMask = CreateBitmap(48, 48, 1, 1, NULL);
                if (hColor && bits) {
                    memset(bits, 0, 48 * 48 * 4);
                    HGDIOBJ ob = SelectObject(mdc, hColor);
                    GpGraphics *gr = NULL;
                    if (g.gp.CreateFromHDC(mdc, &gr) == 0 && gr) {
                        g.gp.GraphicsClear(gr, 0);
                        lila_draw_app_icon(&g.gp, gr, 0.0f, 0.0f, 48.0f, 48.0f);
                        g.gp.DeleteGraphics(gr);
                    }
                    SelectObject(mdc, ob);
                    ICONINFO ii = { TRUE, 0, 0, hMask, hColor };
                    g.app_icon = CreateIconIndirect(&ii);
                }
                if (hMask) DeleteObject(hMask);
                if (hColor) DeleteObject(hColor);
                DeleteDC(mdc);
                ReleaseDC(NULL, sdc);
            }
            if (g.app_icon) {
                SendMessageW(hwnd, WM_SETICON, ICON_BIG, (LPARAM)g.app_icon);
                SendMessageW(hwnd, WM_SETICON, ICON_SMALL, (LPARAM)g.app_icon);
            }
            memset(&g.tray, 0, sizeof(g.tray));
            g.tray.cbSize = sizeof(g.tray);
            g.tray.hWnd = hwnd;
            g.tray.uID = 1;
            g.tray.uFlags = NIF_ICON | NIF_MESSAGE | NIF_TIP;
            g.tray.uCallbackMessage = WM_LILA_TRAY;
            g.tray.hIcon = g.app_icon ? g.app_icon : LoadIconA(NULL, IDI_APPLICATION);
            wcscpy(g.tray.szTip, L"Lila \u2014 Quiet Glass");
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
                static unsigned s_anim_tick = 0;
                s_anim_tick++;
                g.orb_phase = fmodf(g.orb_phase + 0.028f, 1.0f);
                g.eq_phase  = fmodf(g.eq_phase  + 0.085f, 1.0f);
                int need_paint = 0;
                if (g.flashing_mute || g.visual_state == LILA_VIS_LISTENING ||
                    g.visual_state == LILA_VIS_SPEAKING || g.visual_state == LILA_VIS_ATTENTION) {
                    need_paint = 1;
                } else if (g.visual_state == LILA_VIS_THINKING) {
                    need_paint = g.expanded ? ((s_anim_tick % 8u) == 0) : ((s_anim_tick % 3u) == 0);
                } else if (!g.expanded && !g.tucked) {
                    need_paint = ((s_anim_tick % 4u) == 0);
                }
                if (need_paint) {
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
                if (!g.expanded && !g.tucked) {
                    InvalidateRect(hwnd, NULL, FALSE);
                }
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
                if (g.tucked) {
                    /* The side peek tab slides vertically along its docked
                       screen edge only; free dragging is for the main widget. */
                    int tw = nr.right - nr.left;
                    nr.left = g.docked_right ? (wa.right - tw) : wa.left;
                    nr.right = nr.left + tw;
                }
                SetWindowPos(hwnd, HWND_TOPMOST, nr.left, nr.top, 0, 0, SWP_NOSIZE | SWP_NOACTIVATE);
                if (!g.tucked) g.docked_right = ((nr.left + (nr.right - nr.left) / 2) >= (wa.left + (wa.right - wa.left) / 2)) ? 1 : 0;
                InvalidateRect(hwnd, NULL, FALSE);
                return 0;
            }
            IslandHitId h = hit_test_point(x, y);
            /* Hover never untucks the side peek tab: click (or drag) is required,
               so the tucked tab can be dragged anywhere without popping open. */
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
            if ((hit == HIT_HEADER_DRAG && !g.tucked) || (hit == HIT_EDGE_TAB && g.tucked)) {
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
                    if (g.tucked) { g.tuck_mode = 0; set_tucked(0); }
                    else set_expanded(!g.expanded, 1);
                } else {
                    RECT cur, wa; GetWindowRect(hwnd, &cur); get_work_area_for_rect(&cur, &wa);
                    int w = cur.right - cur.left, h = cur.bottom - cur.top, snap = S(24);
                    if (!g.tucked) {
                        if (abs(cur.left - wa.left) <= snap) { cur.left = wa.left; cur.right = cur.left + w; }
                        else if (abs(wa.right - cur.right) <= snap) { cur.right = wa.right; cur.left = cur.right - w; }
                    }
                    SetWindowPos(hwnd, HWND_TOPMOST, cur.left, cur.top, w, h, SWP_NOACTIVATE);
                    if (g.tucked) {
                        int rw = g.restore_bounds.right - g.restore_bounds.left;
                        int rh = g.restore_bounds.bottom - g.restore_bounds.top;
                        if (rw < S(300) || rh < S(300)) { rw = S(420); rh = S(580); }
                        RECT nr = { cur.left - (rw - w) / 2, cur.top, 0, 0 };
                        nr.right = nr.left + rw;
                        nr.bottom = nr.top + rh;
                        g.restore_bounds = clamp_to_work_area(nr, &wa);
                    } else {
                        g.restore_bounds = cur;
                    }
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
                else if (hit == HIT_ATTACH) {
                    show_plus_menu(hwnd);
                }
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
                else if (hit == HIT_SEND) {
                    if (g.chat_busy || GetWindowTextLengthW(g.hwnd_edit) > 0 || g.attached_label[0]) {
                        trigger_send_or_stop();
                    } else if (g.voice_active) {
                        end_voice_capture(0);
                    } else {
                        begin_voice_capture("Tap again or pause to send");
                    }
                }
            }
            if (g.expanded && !g.tucked && g.msg_count == 0) {
                static const char *kPrompts[3] = { "Summarize my screen", "Plan my day", "Fix this error" };
                POINT pt = { x, y };
                for (int k = 0; k < 3; ++k) {
                    if (PtInRect(&g.rc_sugg[k], pt)) {
                        submit_chat_text(kPrompts[k]);
                        return 0;
                    }
                }
            }
            if (g.expanded && !g.tucked) {
                POINT pt = { x, y };
                if (PtInRect(&g.rc_scroll_down, pt)) {
                    g.scroll_y = g.max_scroll_y;
                    InvalidateRect(hwnd, NULL, FALSE);
                    return 0;
                }
                for (int i = 0; i < g.msg_count; ++i) {
                    int has_think_panel = (g.msgs[i].is_thinking || g.msgs[i].thought[0] || g.msgs[i].action_count > 0);
                    if (has_think_panel && PtInRect(&g.msgs[i].thought_rect, pt)) {
                        g.msgs[i].thought_open = !g.msgs[i].thought_open;
                        InvalidateRect(hwnd, NULL, FALSE);
                        return 0;
                    }
                    if (g.msgs[i].thought_open) {
                        for (int k = 0; k < g.msgs[i].action_count; ++k) {
                            if (PtInRect(&g.msgs[i].actions[k].row_rect, pt)) {
                                g.msgs[i].actions[k].result_open = !g.msgs[i].actions[k].result_open;
                                InvalidateRect(hwnd, NULL, FALSE);
                                return 0;
                            }
                        }
                    }
                    if (g.msgs[i].artifact_winpath[0] && PtInRect(&g.msgs[i].artifact_rect, pt)) {
                        wchar_t wp[512];
                        MultiByteToWideChar(CP_UTF8, 0, g.msgs[i].artifact_winpath, -1, wp, 512);
                        ShellExecuteW(NULL, L"open", wp, NULL, NULL, SW_SHOWNORMAL);
                        return 0;
                    }
                    if (g.msgs[i].approval_id[0] && g.msgs[i].approval_state == 0) {
                        if (PtInRect(&g.msgs[i].approve_rect, pt)) {
                            open_approval_modal(i);
                            return 0;
                        }
                        if (PtInRect(&g.msgs[i].deny_rect, pt)) {
                            ApprovalDecideArg *a = (ApprovalDecideArg *)calloc(1, sizeof(ApprovalDecideArg));
                            if (a) {
                                a->msg_idx = i;
                                snprintf(a->inv_id, sizeof(a->inv_id), "%s", g.msgs[i].approval_id);
                                snprintf(a->decision, sizeof(a->decision), "deny");
                                CreateThread(NULL, 0, approval_decision_worker, a, 0, NULL);
                            }
                            return 0;
                        }
                    }
                }
            }
            InvalidateRect(hwnd, NULL, FALSE);
            return 0;
        }

        case WM_RBUTTONUP: {
            int x = GET_X_LPARAM(lp), y = GET_Y_LPARAM(lp);
            POINT pt_cli = { x, y };
            POINT pt_scr; GetCursorPos(&pt_scr);
            if (g.expanded && !g.tucked) {
                for (int i = 0; i < g.msg_count; ++i) {
                    if (PtInRect(&g.msgs[i].bubble_rect, pt_cli)) {
                        g.ctx_msg_idx = i;
                        HMENU bm = CreatePopupMenu();
                        AppendMenuW(bm, MF_STRING, IDM_BUBBLE_COPY, L"Copy");
                        AppendMenuW(bm, MF_STRING, IDM_BUBBLE_REPLY, L"Reply to this");
                        AppendMenuW(bm, MF_STRING, IDM_BUBBLE_FORWARD, L"Forward to composer");
                        AppendMenuW(bm, MF_STRING, IDM_BUBBLE_SEND_PHONE, L"Send to Phone Companion");
                        AppendMenuW(bm, MF_STRING, IDM_BUBBLE_HIGHLIGHT,
                                    g.msgs[i].highlighted ? L"Remove highlight" : L"Highlight");
                        SetForegroundWindow(hwnd);
                        TrackPopupMenu(bm, TPM_RIGHTBUTTON, pt_scr.x, pt_scr.y, 0, hwnd, NULL);
                        DestroyMenu(bm);
                        return 0;
                    }
                }
            }
            show_overflow_menu(hwnd, pt_scr.x, pt_scr.y);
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
            if (HIWORD(wp) == EN_CHANGE && (HWND)lp == g.hwnd_edit) {
                InvalidateRect(hwnd, &g.rc_send, FALSE);
                return 0;
            }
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
                if (!g.history_loaded) {
                    g.history_loaded = 1;
                    CreateThread(NULL, 0, history_load_worker, NULL, 0, NULL);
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
                if (g.sysinfo.evolve_prop_count > 0 &&
                    strcmp(g.sysinfo.evolve_props[0].status, "pending") == 0 &&
                    strcmp(g.last_seen_proposal_id, g.sysinfo.evolve_props[0].id) != 0) {
                    snprintf(g.last_seen_proposal_id, sizeof(g.last_seen_proposal_id), "%s", g.sysinfo.evolve_props[0].id);
                    snprintf(g.peek_action, sizeof(g.peek_action), "open_evolve");
                    char pmsg[256];
                    snprintf(pmsg, sizeof(pmsg), "Evolve Proposal %s: %.160s (Click to review)",
                             g.sysinfo.evolve_props[0].id, g.sysinfo.evolve_props[0].hypothesis);
                    show_peek_popup(pmsg);
                }
                if (g.hwnd_drawer && IsWindowVisible(g.hwnd_drawer)) {
                    InvalidateRect(g.hwnd_drawer, NULL, FALSE);
                }
            }
            return 0;
        }

        case WM_LILA_HISTORY: {
            char *resp = (char *)lp;
            if (wp == 1 && resp && g.msg_count == 0) {
                const char *tp = strstr(resp, "\"turns\"");
                if (tp) {
                    while ((tp = strstr(tp, "{\"role\":\"")) != NULL && g.msg_count < MAX_CHAT_ITEMS) {
                        char role[16] = {0};
                        char *txt = (char *)calloc(1, CHAT_TEXT_CAP);
                        if (!txt) break;
                        json_extract_str(tp, "role", role, sizeof(role));
                        json_extract_str(tp, "text", txt, CHAT_TEXT_CAP);
                        if (txt[0]) append_chat_msg((strcmp(role, "user") == 0) ? 1 : 0, txt);
                        free(txt);
                        tp += 9;
                    }
                    g.scroll_y = 999999;
                }
            }
            free(resp);
            InvalidateRect(hwnd, NULL, FALSE);
            return 0;
        }

        case WM_LILA_ARTIFACT: {
            ArtifactPost *ap = (ArtifactPost *)lp;
            if (ap) {
                if (g.streaming_idx >= 0 && g.streaming_idx < g.msg_count) {
                    snprintf(g.msgs[g.streaming_idx].artifact_name, sizeof(g.msgs[0].artifact_name), "%s", ap->name);
                    snprintf(g.msgs[g.streaming_idx].artifact_winpath, sizeof(g.msgs[0].artifact_winpath), "%s", ap->win_path);
                } else if (g.msg_count > 0) {
                    snprintf(g.msgs[g.msg_count - 1].artifact_name, sizeof(g.msgs[0].artifact_name), "%s", ap->name);
                    snprintf(g.msgs[g.msg_count - 1].artifact_winpath, sizeof(g.msgs[0].artifact_winpath), "%s", ap->win_path);
                }
                free(ap);
                InvalidateRect(hwnd, NULL, FALSE);
            }
            return 0;
        }

        case WM_LILA_THOUGHT: {
            char *th = (char *)lp;
            if (th && th[0]) {
                int idx = (g.streaming_idx >= 0 && g.streaming_idx < g.msg_count) ? g.streaming_idx : (g.msg_count - 1);
                if (idx >= 0) {
                    if (wp == 1) {
                        /* Phase updates enrich the status line only; never wipe
                           the accumulated thinking / tool activity text. */
                        if (!g.msgs[idx].thought[0])
                            snprintf(g.msgs[idx].thought, sizeof(g.msgs[0].thought), "%s\n", th);
                        snprintf(g.dyn_sub, sizeof(g.dyn_sub), "%.120s", th);
                    } else {
                        size_t cur = strlen(g.msgs[idx].thought);
                        size_t add = strlen(th);
                        if (cur + 1 < sizeof(g.msgs[0].thought)) {
                            size_t avail = sizeof(g.msgs[0].thought) - 1 - cur;
                            size_t cp = add < avail ? add : avail;
                            memcpy(g.msgs[idx].thought + cur, th, cp);
                            g.msgs[idx].thought[cur + cp] = '\0';
                        }
                    }
                    InvalidateRect(hwnd, NULL, FALSE);
                }
            }
            free(th);
            return 0;
        }

        case WM_LILA_TOOL_EVENT: {
            ToolEventPost *tp = (ToolEventPost *)lp;
            if (tp && tp->tool[0]) {
                snprintf(g.status_text, sizeof(g.status_text), "Running %s...", tp->tool);
                snprintf(g.dyn_title, sizeof(g.dyn_title), "Working...");
                snprintf(g.dyn_sub, sizeof(g.dyn_sub), "Running %s", tp->tool);
                update_dynamic_island(1);
                int idx = (g.streaming_idx >= 0 && g.streaming_idx < g.msg_count) ? g.streaming_idx : (g.msg_count - 1);
                if (idx >= 0) {
                    const char *ico = (strcmp(tp->status, "ok") == 0) ? "✓ " : "⏳ ";
                    size_t cur = strlen(g.msgs[idx].tool_steps);
                    if (cur + strlen(tp->tool) + 8 < sizeof(g.msgs[0].tool_steps)) {
                        snprintf(g.msgs[idx].tool_steps + cur, sizeof(g.msgs[0].tool_steps) - cur,
                                 "%s%s%s", cur > 0 ? " → " : "", ico, tp->tool);
                    }
                    int slot = -1;
                    for (int k = g.msgs[idx].action_count - 1; k >= 0; --k) {
                        if (strcmp(g.msgs[idx].actions[k].tool, tp->tool) == 0 &&
                            strcmp(g.msgs[idx].actions[k].target, tp->target) == 0) {
                            slot = k;
                            break;
                        }
                    }
                    if (slot < 0 && g.msgs[idx].action_count < 8) {
                        slot = g.msgs[idx].action_count++;
                        snprintf(g.msgs[idx].actions[slot].tool, sizeof(g.msgs[0].actions[0].tool), "%s", tp->tool);
                        snprintf(g.msgs[idx].actions[slot].target, sizeof(g.msgs[0].actions[0].target), "%s", tp->target);
                    }
                    if (slot >= 0) {
                        snprintf(g.msgs[idx].actions[slot].status, sizeof(g.msgs[0].actions[0].status), "%s", tp->status);
                        if (tp->output[0]) {
                            snprintf(g.msgs[idx].actions[slot].result, sizeof(g.msgs[0].actions[0].result), "%s", tp->output);
                        }
                    }
                }
                InvalidateRect(hwnd, NULL, FALSE);
            }
            free(tp);
            return 0;
        }

        case WM_LILA_APPROVAL: {
            ApprovalPost *ap = (ApprovalPost *)lp;
            if (ap && ap->invocation_id[0]) {
                int idx = (g.streaming_idx >= 0 && g.streaming_idx < g.msg_count) ? g.streaming_idx : (g.msg_count - 1);
                if (idx >= 0) {
                    snprintf(g.msgs[idx].approval_id, sizeof(g.msgs[0].approval_id), "%s", ap->invocation_id);
                    snprintf(g.msgs[idx].approval_tool, sizeof(g.msgs[0].approval_tool), "%s", ap->tool);
                    snprintf(g.msgs[idx].approval_target, sizeof(g.msgs[0].approval_target), "%s", ap->target);
                    g.msgs[idx].approval_state = 0;
                    InvalidateRect(hwnd, NULL, FALSE);
                }
            }
            free(ap);
            return 0;
        }

        case WM_LILA_BG_EVENT: {
            char *ev_resp = (char *)lp;
            if (ev_resp) {
                const char *nc = strstr(ev_resp, "\"next_cursor\":");
                if (nc) g.last_event_cursor = (uint64_t)strtoull(nc + 14, NULL, 10);
                const char *ep = strstr(ev_resp, "\"events\":[");
                if (ep) {
                    ep += 10;
                    while (*ep) {
                        while (*ep && *ep != '{' && *ep != ']') ++ep;
                        if (*ep != '{') break;
                        const char *obj_start = ep;
                        int in_str = 0, esc = 0, depth = 0;
                        while (*ep) {
                            char ch = *ep++;
                            if (esc) { esc = 0; continue; }
                            if (ch == '\\' && in_str) { esc = 1; continue; }
                            if (ch == '"') { in_str = !in_str; continue; }
                            if (!in_str) {
                                if (ch == '{') ++depth;
                                else if (ch == '}' && --depth == 0) break;
                            }
                        }
                        size_t olen = (size_t)(ep - obj_start);
                        if (olen >= 2048) olen = 2047;
                        char ev_obj[2048];
                        memcpy(ev_obj, obj_start, olen);
                        ev_obj[olen] = '\0';

                        char kind[32] = {0}, title[64] = {0}, detail[1024] = {0};
                        const char *sp = strstr(ev_obj, "\"seq\":");
                        uint64_t ev_seq = sp ? (uint64_t)strtoull(sp + 6, NULL, 10) : 0;
                        if (ev_seq > 0 && ev_seq <= g.last_executed_seq) continue;
                        if (ev_seq > g.last_executed_seq) g.last_executed_seq = ev_seq;
                        (void)json_extract_str(ev_obj, "kind", kind, sizeof(kind));
                        (void)json_extract_str(ev_obj, "title", title, sizeof(title));
                        (void)json_extract_str(ev_obj, "detail", detail, sizeof(detail));
                        if (strcmp(kind, "host_open") == 0 && detail[0]) {
                            wchar_t wtarget[512] = {0};
                            MultiByteToWideChar(CP_UTF8, 0, detail, -1, wtarget, 512);
                            HINSTANCE hres = ShellExecuteW(NULL, L"open", wtarget, NULL, NULL, SW_SHOWNORMAL);
                            int hok = ((INT_PTR)hres > 32) ? 1 : 0;
                            char evm[320];
                            snprintf(evm, sizeof(evm), hok ? "Opened: %.250s" : "ShellExecuteW_failed: %.250s", detail);
                            post_event_ack(ev_seq, hok, evm);
                        } else if (strcmp(kind, "host_control") == 0) {
                            char evm[512] = {0};
                            int hrc = win32_exec_host_control(title, detail, evm, sizeof(evm));
                            post_event_ack(ev_seq, (hrc == 0) ? 1 : 0, evm);
                        } else if (strcmp(kind, "screen_observe") == 0) {
                            int sw = GetSystemMetrics(SM_CXSCREEN);
                            int sh = GetSystemMetrics(SM_CYSCREEN);
                            if (sw <= 1) sw = 1920;
                            if (sh <= 1) sh = 1080;
                            int dw = 0, dh = 0;
                            char *b64 = capture_scaled_screen_b64(0, 0, sw, sh, sw, sh, &dw, &dh);
                            if (b64) {
                                char fg_t[128];
                                get_win_title_u8(GetForegroundWindow(), fg_t, sizeof(fg_t));
                                ScreenFrameArg *sf = (ScreenFrameArg *)calloc(1, sizeof(ScreenFrameArg));
                                if (sf) {
                                    sf->seq = ev_seq;
                                    sf->b64 = b64;
                                    snprintf(sf->evidence, sizeof(sf->evidence),
                                             "Captured %dx%d screen; foreground=%s", dw, dh, fg_t);
                                    HANDLE th = CreateThread(NULL, 0, screen_frame_worker_fn, sf, 0, NULL);
                                    if (th) CloseHandle(th);
                                    else { free(sf->b64); free(sf); }
                                } else {
                                    free(b64);
                                }
                            } else {
                                post_event_ack(ev_seq, 0, "screen_capture_failed");
                            }
                        } else if (strcmp(kind, "ui_tree") == 0) {
                            UiTreeArg *ut = (UiTreeArg *)calloc(1, sizeof(UiTreeArg));
                            if (ut) {
                                ut->seq = ev_seq;
                                snprintf(ut->target, sizeof(ut->target), "%s", title);
                                HANDLE th = CreateThread(NULL, 0, ui_tree_worker_fn, ut, 0, NULL);
                                if (th) CloseHandle(th);
                                else { free(ut); post_event_ack(ev_seq, 0, "ui_tree_thread_failed"); }
                            } else {
                                post_event_ack(ev_seq, 0, "ui_tree_oom");
                            }
                        } else if (strcmp(kind, "host_skill_exec") == 0 && detail[0]) {
                            char spath[512] = {0}, sargs[256] = {0};
                            const char *bar = strchr(detail, '|');
                            if (bar) {
                                size_t pl = (size_t)(bar - detail);
                                if (pl >= sizeof(spath)) pl = sizeof(spath) - 1;
                                memcpy(spath, detail, pl);
                                spath[pl] = '\0';
                                snprintf(sargs, sizeof(sargs), "%s", bar + 1);
                            } else {
                                snprintf(spath, sizeof(spath), "%s", detail);
                            }
                            wchar_t wcmd[1024] = {0}, wpath[512] = {0}, wargs[256] = {0};
                            MultiByteToWideChar(CP_UTF8, 0, spath, -1, wpath, 512);
                            MultiByteToWideChar(CP_UTF8, 0, sargs, -1, wargs, 256);
                            HINSTANCE sh_res = 0;
                            if (strcmp(title, "sh") == 0) {
                                _snwprintf(wcmd, 1024, L"-NoProfile -WindowStyle Hidden -ExecutionPolicy Bypass -File \"%ls\" %ls", wpath, wargs);
                                sh_res = ShellExecuteW(NULL, L"open", L"powershell.exe", wcmd, NULL, SW_HIDE);
                            } else {
                                _snwprintf(wcmd, 1024, L"\"%ls\" %ls", wpath, wargs);
                                sh_res = ShellExecuteW(NULL, L"open", L"python.exe", wcmd, NULL, SW_HIDE);
                            }
                            int hok = ((INT_PTR)sh_res > 32) ? 1 : 0;
                            char evm[320];
                            snprintf(evm, sizeof(evm), hok ? "Host skill launched: %.240s" : "Host skill failed: %.240s", spath);
                            post_event_ack(ev_seq, hok, evm);
                            show_peek_popup("Running verified skill on host");
                        } else if (strcmp(kind, "host_attach") == 0 && detail[0]) {
                            const char *bn = strrchr(detail, '\\');
                            if (!bn) bn = strrchr(detail, '/');
                            bn = bn ? bn + 1 : detail;
                            snprintf(g.attached_label, sizeof(g.attached_label), "File: %.50s", bn);
                            FILE *af = fopen(detail, "rb");
                            if (af) {
                                fseek(af, 0, SEEK_END);
                                long sz = ftell(af);
                                fseek(af, 0, SEEK_SET);
                                const char *ext = strrchr(bn, '.');
                                int is_img = ext && (_stricmp(ext, ".png") == 0 || _stricmp(ext, ".jpg") == 0 || _stricmp(ext, ".jpeg") == 0);
                                if (is_img && sz > 0 && sz < 190000) {
                                    uint8_t *raw = (uint8_t *)malloc((size_t)sz);
                                    if (raw && fread(raw, 1, (size_t)sz, af) == (size_t)sz) {
                                        static const char b64[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
                                        size_t out_len = ((size_t)sz + 2) / 3 * 4;
                                        char *enc = (char *)malloc(out_len + 1);
                                        if (enc) {
                                            size_t j = 0;
                                            for (long k = 0; k < sz; k += 3) {
                                                uint32_t v = ((uint32_t)raw[k] << 16) |
                                                             ((k + 1 < sz) ? ((uint32_t)raw[k + 1] << 8) : 0u) |
                                                             ((k + 2 < sz) ? (uint32_t)raw[k + 2] : 0u);
                                                enc[j++] = b64[(v >> 18) & 63];
                                                enc[j++] = b64[(v >> 12) & 63];
                                                enc[j++] = (k + 1 < sz) ? b64[(v >> 6) & 63] : '=';
                                                enc[j++] = (k + 2 < sz) ? b64[v & 63] : '=';
                                            }
                                            enc[j] = '\0';
                                            free(g.attached_image_b64);
                                            g.attached_image_b64 = enc;
                                        }
                                    }
                                    free(raw);
                                }
                                fclose(af);
                            }
                            char msg[128];
                            snprintf(msg, sizeof(msg), "Attached: %.80s", bn);
                            show_peek_popup(msg);
                            InvalidateRect(g.hwnd_main, NULL, FALSE);
                        } else if (strcmp(kind, "ui_control") == 0) {
                            int ui_ok = 1;
                            char ui_ev[192] = {0};
                            if (strcmp(title, "summon") == 0) {
                                set_tucked(0);
                                set_expanded(1, 0);
                                SetForegroundWindow(g.hwnd_main);
                                if (detail[0]) show_peek_popup(detail);
                                snprintf(ui_ev, sizeof(ui_ev), "Island summoned (expanded=1, tucked=0)");
                            } else if (strcmp(title, "tuck") == 0) {
                                set_tucked(1);
                                if (g.hwnd_drawer) ShowWindow(g.hwnd_drawer, SW_HIDE);
                                snprintf(ui_ev, sizeof(ui_ev), "Island tucked to edge (tucked=%d, expanded=%d)", g.tucked, g.expanded);
                            } else if (strcmp(title, "untuck") == 0) {
                                set_tucked(0);
                                snprintf(ui_ev, sizeof(ui_ev), "Island untucked (tucked=%d)", g.tucked);
                            } else if (strcmp(title, "dismiss") == 0) {
                                set_expanded(0, 1);
                                if (g.hwnd_drawer) ShowWindow(g.hwnd_drawer, SW_HIDE);
                                snprintf(ui_ev, sizeof(ui_ev), "Island collapsed (expanded=%d)", g.expanded);
                            } else if (strcmp(title, "close_drawer") == 0) {
                                if (g.hwnd_drawer) ShowWindow(g.hwnd_drawer, SW_HIDE);
                                snprintf(ui_ev, sizeof(ui_ev), "Drawer hidden");
                            } else if (strcmp(title, "mute") == 0) {
                                g.is_muted = 1;
                                g.tts_replies_enabled = 0;
                                InvalidateRect(g.hwnd_main, NULL, FALSE);
                                show_peek_popup("Muted");
                                snprintf(ui_ev, sizeof(ui_ev), "Voice muted (is_muted=1)");
                            } else if (strcmp(title, "set_theme") == 0) {
                                if (strcmp(detail, "dark") == 0) g.theme_mode = 1;
                                else if (strcmp(detail, "light") == 0) g.theme_mode = 2;
                                else g.theme_mode = 0;
                                save_theme_prefs();
                                apply_theme_and_sync();
                                snprintf(ui_ev, sizeof(ui_ev), "Theme set to %s", detail[0] ? detail : "auto");
                            } else if (strcmp(title, "set_palette") == 0) {
                                int pidx = -1;
                                for (int k = 0; k < 6; ++k) {
                                    if (strstr(detail, kRoomPalettes[k].slug) != NULL) { pidx = k; break; }
                                }
                                if (pidx >= 0) {
                                    g.palette_idx = pidx;
                                    save_theme_prefs();
                                    apply_theme_and_sync();
                                    snprintf(ui_ev, sizeof(ui_ev), "Palette set to %s", kRoomPalettes[pidx].slug);
                                } else {
                                    ui_ok = 0;
                                    snprintf(ui_ev, sizeof(ui_ev), "unknown_palette: %s", detail);
                                }
                            } else if (strcmp(title, "new_chat") == 0 || strcmp(title, "clear_chat") == 0) {
                                g.msg_count = 0; g.scroll_y = 0; g.max_scroll_y = 0;
                                InvalidateRect(g.hwnd_main, NULL, FALSE);
                                CreateThread(NULL, 0, new_chat_worker, NULL, 0, NULL);
                                snprintf(ui_ev, sizeof(ui_ev), "Started new chat thread (fresh context; old history preserved)");
                            } else if (strcmp(title, "send_to_companion") == 0) {
                                if (detail[0]) {
                                    lila_companion_push_cmd("message", detail);
                                    show_peek_popup("Sent to Phone Companion");
                                    snprintf(ui_ev, sizeof(ui_ev), "Sent message to Phone Companion");
                                } else {
                                    ui_ok = 0;
                                    snprintf(ui_ev, sizeof(ui_ev), "missing_companion_message");
                                }
                            } else if (strcmp(title, "send_file_to_companion") == 0) {
                                char fname[128] = {0};
                                if (detail[0] && lila_companion_share_file(detail, fname, sizeof(fname)) == 0) {
                                    char pk[192];
                                    snprintf(pk, sizeof(pk), "Sent %.120s to Phone Companion", fname);
                                    show_peek_popup(pk);
                                    snprintf(ui_ev, sizeof(ui_ev), "Sent file %s to Phone Companion", fname);
                                } else {
                                    ui_ok = 0;
                                    snprintf(ui_ev, sizeof(ui_ev), "file_not_found_or_too_large: %.120s", detail);
                                }
                            } else if (strcmp(title, "unmute") == 0) {
                                g.is_muted = 0;
                                g.tts_replies_enabled = 1;
                                InvalidateRect(g.hwnd_main, NULL, FALSE);
                                show_peek_popup("Unmuted");
                                snprintf(ui_ev, sizeof(ui_ev), "Voice unmuted (is_muted=0)");
                            } else if (strcmp(title, "start_highlight") == 0) {
                                if (g.hwnd_highlight) {
                                    int sw = GetSystemMetrics(SM_CXVIRTUALSCREEN);
                                    int sh = GetSystemMetrics(SM_CYVIRTUALSCREEN);
                                    int sx = GetSystemMetrics(SM_XVIRTUALSCREEN);
                                    int sy = GetSystemMetrics(SM_YVIRTUALSCREEN);
                                    SetWindowPos(g.hwnd_highlight, HWND_TOPMOST, sx, sy, sw, sh, SWP_SHOWWINDOW);
                                    SetForegroundWindow(g.hwnd_highlight);
                                    show_peek_popup("Drag any region to capture");
                                }
                                snprintf(ui_ev, sizeof(ui_ev), "Highlight overlay active");
                            } else if (strcmp(title, "highlight_region") == 0) {
                                int sw = GetSystemMetrics(SM_CXSCREEN);
                                int sh = GetSystemMetrics(SM_CYSCREEN);
                                if (sw <= 0) sw = 1920;
                                if (sh <= 0) sh = 1080;
                                int rx = 0, ry = 0, rw = sw / 3, rh = sh / 3;
                                if (strcmp(detail, "full") == 0) {
                                    rx = 0; ry = 0; rw = sw; rh = sh;
                                } else if (detail[0] && strcmp(detail, "top_left") != 0) {
                                    int px = 0, py = 0, pw = 0, ph = 0;
                                    if (sscanf(detail, "%d,%d,%d,%d", &px, &py, &pw, &ph) == 4 && pw > 8 && ph > 8) {
                                        rx = px; ry = py; rw = pw; rh = ph;
                                    }
                                }
                                if (capture_screen_region_b64(rx, ry, rw, rh) == 0) {
                                    show_peek_popup("Captured screen region — attached to chat");
                                    InvalidateRect(g.hwnd_main, NULL, FALSE);
                                    snprintf(ui_ev, sizeof(ui_ev), "Captured region %d,%d %dx%d", rx, ry, rw, rh);
                                } else {
                                    ui_ok = 0;
                                    snprintf(ui_ev, sizeof(ui_ev), "Region capture failed");
                                }
                            } else if (strcmp(title, "toast") == 0) {
                                if (detail[0]) {
                                    snprintf(g.dyn_title, sizeof(g.dyn_title), "Lila");
                                    snprintf(g.dyn_sub, sizeof(g.dyn_sub), "%.120s", detail);
                                    update_dynamic_island(1);
                                    show_peek_popup(detail);
                                }
                                snprintf(ui_ev, sizeof(ui_ev), "Toast displayed");
                            } else if (strcmp(title, "focus_tab") == 0) {
                                int tab = 0;
                                if (strcmp(detail, "hub") == 0) tab = 1;
                                else if (strcmp(detail, "devices") == 0) tab = 2;
                                else if (strcmp(detail, "capabilities") == 0) tab = 3;
                                else if (strcmp(detail, "harness") == 0) tab = 4;
                                else if (strcmp(detail, "tasks") == 0) tab = 5;
                                g.drawer_tab = tab;
                                g.drawer_scroll_y = 0;
                                if (g.hwnd_drawer) {
                                    ShowWindow(g.hwnd_drawer, SW_SHOW);
                                    InvalidateRect(g.hwnd_drawer, NULL, FALSE);
                                }
                                snprintf(ui_ev, sizeof(ui_ev), "Focused drawer tab=%d", tab);
                            } else if (strcmp(title, "annotate") == 0) {
                                int ax = 0, ay = 0, aw = 80, ah = 36;
                                char lbl[160] = {0};
                                const char *bar = strchr(detail, '|');
                                (void)sscanf(detail, "%d,%d,%d,%d", &ax, &ay, &aw, &ah);
                                if (bar && bar[1]) snprintf(lbl, sizeof(lbl), "%s", bar + 1);
                                show_cursor_fx(ax, ay, aw, ah, lbl, 1);
                                snprintf(ui_ev, sizeof(ui_ev), "Annotated (%d,%d %dx%d)", ax, ay, aw, ah);
                            } else {
                                ui_ok = 0;
                                snprintf(ui_ev, sizeof(ui_ev), "unknown_ui_action:%s", title);
                            }
                            post_event_ack(ev_seq, ui_ok, ui_ev);
                        } else if (strcmp(kind, "device_sense") == 0) {
                            if (strcmp(title, "eyes:local") == 0) {
                                WebcamArg *wa = (WebcamArg *)calloc(1, sizeof(WebcamArg));
                                if (wa) {
                                    wa->seq = ev_seq;
                                    HANDLE th = CreateThread(NULL, 0, webcam_capture_worker_fn, wa, 0, NULL);
                                    if (th) CloseHandle(th);
                                    else { free(wa); post_event_ack(ev_seq, 0, "webcam_thread_failed"); }
                                } else {
                                    post_event_ack(ev_seq, 0, "webcam_oom");
                                }
                            } else if (strcmp(title, "eyes:phone") == 0) {
                                lila_companion_push_cmd("eye_snap", "");
                                post_event_ack(ev_seq, 1, "Requested camera frame from Phone Companion");
                            } else if (strcmp(title, "eyes:phone_live") == 0) {
                                lila_companion_push_cmd("eye_start", "");
                                post_event_ack(ev_seq, 1, "Started continuous Live Eye on Phone Companion");
                            } else if (strcmp(title, "eyes:phone_stop") == 0) {
                                lila_companion_push_cmd("eye_stop", "");
                                post_event_ack(ev_seq, 1, "Stopped Live Eye on Phone Companion");
                            } else if (strcmp(title, "mouth:local") == 0) {
                                if (detail[0]) speak_reply_async(detail);
                                post_event_ack(ev_seq, detail[0] ? 1 : 0, detail[0] ? "Spoke on local PC speakers" : "missing_speech_text");
                            } else if (strcmp(title, "mouth:phone") == 0) {
                                if (detail[0]) lila_companion_push_cmd("speak", detail);
                                post_event_ack(ev_seq, detail[0] ? 1 : 0, detail[0] ? "Sent speech to Phone Companion speaker" : "missing_speech_text");
                            } else if (strcmp(title, "ears:local") == 0) {
                                begin_voice_capture("Listening...");
                                post_event_ack(ev_seq, 1, "Local PC microphone listening");
                            } else if (strcmp(title, "ears:phone") == 0) {
                                lila_companion_push_cmd("listen", detail);
                                post_event_ack(ev_seq, 1, "Activated Phone Companion microphone");
                            } else if (strcmp(title, "list") == 0) {
                                UINT nin = waveInGetNumDevs();
                                UINT nout = waveOutGetNumDevs();
                                int ncam = 0;
                                HMODULE hAvi = LoadLibraryW(L"avicap32.dll");
                                if (hAvi) {
                                    typedef BOOL (WINAPI *CapDescFn)(UINT, LPWSTR, int, LPWSTR, int);
                                    CapDescFn pDesc = (CapDescFn)(void *)GetProcAddress(hAvi, "capGetDriverDescriptionW");
                                    if (pDesc) {
                                        wchar_t nm[80], vr[80];
                                        for (UINT ci = 0; ci < 5; ++ci) {
                                            if (pDesc(ci, nm, 80, vr, 80)) ncam++;
                                        }
                                    }
                                    FreeLibrary(hAvi);
                                }
                                char lbuf[192];
                                snprintf(lbuf, sizeof(lbuf), "cameras=%d mics=%u speakers=%u", ncam, (unsigned)nin, (unsigned)nout);
                                post_event_ack(ev_seq, 1, lbuf);
                            } else {
                                post_event_ack(ev_seq, 0, "unknown_device_sense");
                            }
                        } else if (strcmp(kind, "evolve_proposal") == 0) {
                            snprintf(g.last_seen_proposal_id, sizeof(g.last_seen_proposal_id), "%s", title);
                            snprintf(g.peek_action, sizeof(g.peek_action), "open_evolve");
                            char pmsg[256];
                            snprintf(pmsg, sizeof(pmsg), "New Evolve Proposal (%s): %.160s — Click to review",
                                     title, detail);
                            show_peek_popup(pmsg);
                            trigger_sysinfo_refresh();
                            post_event_ack(ev_seq, 1, "Proposal notification displayed");
                        } else if (strcmp(kind, "os_act") == 0) {
                            uint64_t now_act = lila_hal_now_ms();
                            if (InterlockedCompareExchange(&g.act_killed, 1, 1) == 1 ||
                                (g.last_human_input_ms > 0 && (now_act - g.last_human_input_ms) < LILA_ACT_HUMAN_YIELD_MS)) {
                                show_peek_popup("Paused: human input priority");
                                post_event_ack(ev_seq, 0, "blocked_human_or_kill_switch");
                            } else {
                                char evm[512] = {0};
                                int arc = exec_os_act_with_evidence(title, detail, evm, sizeof(evm));
                                push_screen_frame_async("post_act");
                                post_event_ack(ev_seq, (arc == 0) ? 1 : 0, evm);
                            }
                        } else if (title[0] && detail[0]) {
                            snprintf(g.dyn_title, sizeof(g.dyn_title), "%s", title[0] ? title : "Lila Alert");
                            snprintf(g.dyn_sub, sizeof(g.dyn_sub), "%.120s", detail);
                            update_dynamic_island(1);
                            show_peek_popup(detail);
                        }
                    }
                }
            }
            free(ev_resp);
            return 0;
        }

        case WM_LILA_DUPLEX_UI: {
            DuplexUiArg *du = (DuplexUiArg *)lp;
            if (du && du->title) {
                du->ok = 1;
                const char *title = du->title;
                const char *detail = du->detail ? du->detail : "";
                if (strcmp(title, "summon") == 0) {
                    set_tucked(0);
                    set_expanded(1, 0);
                    SetForegroundWindow(g.hwnd_main);
                    if (detail[0]) show_peek_popup(detail);
                    snprintf(du->ev, sizeof(du->ev), "Island summoned");
                } else if (strcmp(title, "tuck") == 0) {
                    set_tucked(1);
                    if (g.hwnd_drawer) ShowWindow(g.hwnd_drawer, SW_HIDE);
                    snprintf(du->ev, sizeof(du->ev), "Island tucked");
                } else if (strcmp(title, "untuck") == 0) {
                    set_tucked(0);
                    snprintf(du->ev, sizeof(du->ev), "Island untucked");
                } else if (strcmp(title, "dismiss") == 0) {
                    set_expanded(0, 1);
                    if (g.hwnd_drawer) ShowWindow(g.hwnd_drawer, SW_HIDE);
                    snprintf(du->ev, sizeof(du->ev), "Island collapsed");
                } else if (strcmp(title, "close_drawer") == 0) {
                    if (g.hwnd_drawer) ShowWindow(g.hwnd_drawer, SW_HIDE);
                    snprintf(du->ev, sizeof(du->ev), "Drawer hidden");
                } else if (strcmp(title, "mute") == 0) {
                    g.is_muted = 1; g.tts_replies_enabled = 0;
                    InvalidateRect(g.hwnd_main, NULL, FALSE);
                    show_peek_popup("Muted");
                    snprintf(du->ev, sizeof(du->ev), "Voice muted");
                } else if (strcmp(title, "unmute") == 0) {
                    g.is_muted = 0; g.tts_replies_enabled = 1;
                    InvalidateRect(g.hwnd_main, NULL, FALSE);
                    show_peek_popup("Unmuted");
                    snprintf(du->ev, sizeof(du->ev), "Voice unmuted");
                } else if (strcmp(title, "toast") == 0) {
                    if (detail[0]) {
                        snprintf(g.dyn_title, sizeof(g.dyn_title), "Lila");
                        snprintf(g.dyn_sub, sizeof(g.dyn_sub), "%.120s", detail);
                        update_dynamic_island(1);
                        show_peek_popup(detail);
                    }
                    snprintf(du->ev, sizeof(du->ev), "Toast displayed");
                } else {
                    du->ok = 0;
                    snprintf(du->ev, sizeof(du->ev), "unknown_ui_action:%s", title);
                }
            }
            return 0;
        }

        case WM_LILA_CHAT_DELTA: {
            char *delta = (char *)lp;
            if (delta && g.streaming_idx >= 0 && g.streaming_idx < g.msg_count) {
                size_t cur = strlen(g.msgs[g.streaming_idx].text);
                if (cur + strlen(delta) + 1 < CHAT_TEXT_CAP) strcat(g.msgs[g.streaming_idx].text, delta);
                if (g.tts_replies_enabled && !g.is_muted) {
                    filter_speech_delta(delta);
                    size_t len = strlen(g.speak_accum);
                    char last = (len > 0) ? g.speak_accum[len - 1] : '\0';
                    if (last == '.' || last == '!' || last == '?' || last == '\n' || (last == ',' && len >= 40)) {
                        enqueue_speak_clause(g.speak_accum);
                        g.clauses_queued_this_turn++;
                        g.speak_accum[0] = '\0';
                    }
                }
                g.scroll_y = 999999;
                InvalidateRect(hwnd, NULL, FALSE);
            }
            free(delta);
            return 0;
        }

        case WM_LILA_CHAT_DONE: {
            char *reply = (char *)lp;
            int spoken = 0;
            if (g.streaming_idx >= 0 && g.streaming_idx < g.msg_count) {
                g.msgs[g.streaming_idx].is_thinking = 0;
                int s = (int)((lila_hal_now_ms() - g.msgs[g.streaming_idx].think_start_ms + 500) / 1000);
                g.msgs[g.streaming_idx].think_secs = (s > 0) ? s : 1;
            }
            if (wp == 1 && reply && reply[0]) {
                if (g.streaming_idx >= 0 && g.streaming_idx < g.msg_count) {
                    snprintf(g.msgs[g.streaming_idx].text, CHAT_TEXT_CAP, "%s", reply);
                } else {
                    append_chat_msg(0, reply);
                }
                show_caption_overlay("Lila", reply);
                if (!g.expanded || g.tucked) show_peek_popup(reply);
                if (g.tts_replies_enabled && !g.is_muted) {
                    if (g.clauses_queued_this_turn > 0) {
                        if (g.speak_accum[0]) enqueue_speak_clause(g.speak_accum);
                        spoken = 1;
                    } else if (g.speak_accum[0]) {
                        speak_reply_async(g.speak_accum);
                        spoken = 1;
                    } else if (g.speak_filtered_any) {
                        speak_reply_async("Done — I've posted the result in chat.");
                        spoken = 1;
                    } else if (!strstr(reply, "```") && !strstr(reply, "<tool_call>")) {
                        speak_reply_async(reply);
                        spoken = 1;
                    }
                }
            } else if (reply && reply[0]) {
                if (g.streaming_idx >= 0 && g.streaming_idx < g.msg_count) {
                    g.msgs[g.streaming_idx].kind = 2;
                    snprintf(g.msgs[g.streaming_idx].text, CHAT_TEXT_CAP, "%s", reply);
                } else {
                    append_chat_msg(2, reply);
                }
            }
            reset_speech_filter();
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

        case WM_LILA_PTT_PARTIAL: {
            char *ptxt = (char *)lp;
            if (ptxt && ptxt[0] && g.voice_active) {
                snprintf(g.dyn_sub, sizeof(g.dyn_sub), "%.120s", ptxt);
                update_dynamic_island(1);
                show_caption_overlay("You", ptxt);
            }
            free(ptxt);
            return 0;
        }

        case WM_LILA_PTT_FINAL: {
            char *ftxt = (char *)lp;
            g.voice_busy = 0;
            g.voice_active = 0;
            if (ftxt && ftxt[0]) {
                show_caption_overlay("You", ftxt);
                submit_chat_text(ftxt);
            } else {
                g.visual_state = g.is_muted ? LILA_VIS_MUTED : (g.is_ready ? LILA_VIS_IDLE : LILA_VIS_DISCONNECTED);
                snprintf(g.status_text, sizeof(g.status_text), "%s", g.is_ready ? "Ready" : "Checking Lila...");
                g.dyn_title[0] = g.dyn_sub[0] = '\0';
                update_dynamic_island(0);
            }
            free(ftxt);
            InvalidateRect(hwnd, NULL, FALSE);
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

        case WM_LILA_COMPANION_SYNC: {
            CompanionSyncMsg *sm = (CompanionSyncMsg *)lp;
            if (sm) {
                if (sm->user_msg[0]) append_chat_msg(1, sm->user_msg);
                if (sm->ai_reply[0]) append_chat_msg(0, sm->ai_reply);
                free(sm);
            }
            return 0;
        }

        case WM_SETTINGCHANGE:
            if (g.theme_mode == 0) apply_theme_and_sync();
            return 0;

        case WM_CTLCOLOREDIT: {
            HDC hdc = (HDC)wp;
            SetTextColor(hdc, g.col_text);
            SetBkColor(hdc, g.col_pill);
            return (LRESULT)g.br_input_bg;
        }

        case WM_ERASEBKGND:
            return 1;

        case WM_PAINT: {
            PAINTSTRUCT ps;
            HDC hdc = BeginPaint(hwnd, &ps);
            if (g.tucked || !g.expanded) {
                EndPaint(hwnd, &ps);
                update_floating_layered(hwnd);
                return 0;
            }
            paint_main_window(hwnd, hdc);
            EndPaint(hwnd, &ps);
            return 0;
        }

        case WM_DPICHANGED: {
            UINT ndpi = HIWORD(wp);
            if (ndpi > 0) g.dpi_scale = (float)ndpi / 96.0f;
            return 0;
        }

        case WM_SHOWWINDOW:
            if (!wp) close_all_island_menus();
            break;

        case WM_CLOSE:
            close_all_island_menus();
            break;

        case WM_DESTROY:
            close_all_island_menus();
            set_always_active_voice(0);
            stop_lila_speaking();
            lila_schannel_reset_pool();
            stop_wsl_daemon_keepalive();
            Shell_NotifyIconW(NIM_DELETE, &g.tray);
            if (g.app_icon) { DestroyIcon(g.app_icon); g.app_icon = NULL; }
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
    {
        HMODULE u32 = GetModuleHandleA("user32.dll");
        typedef BOOL (WINAPI *SetDpiCtxFn)(void *);
        SetDpiCtxFn pfn = u32 ? (SetDpiCtxFn)(void *)GetProcAddress(u32, "SetProcessDpiAwarenessContext") : NULL;
        if (!pfn || !pfn((void *)(intptr_t)-4)) {
            SetProcessDPIAware();
        }
    }

    memset(&g, 0, sizeof(g));
    g.hInst = hInst;
    g.dpi_scale = 1.0f;
    g.captions_enabled = 1;
    g.tts_replies_enabled = 1;
    g.streaming_idx = -1;
    g.visual_state = LILA_VIS_DISCONNECTED;
    g.duplex_sock = INVALID_SOCKET;
    InitializeCriticalSection(&g.duplex_lock);
    snprintf(g.status_text, sizeof(g.status_text), "Checking Lila...");

    if (lila_gdip_init(&g.gp) != 0) return 1;
    init_win_auth();
    (void)lila_companion_srv_start(lila_http_json);
    refresh_companion_qr();
    load_theme_prefs();
    apply_theme_and_sync();
    lila_companion_set_chat_sync_cb(companion_chat_sync_cb);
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
    wc.lpfnWndProc = pair_device_proc; wc.lpszClassName = L"LilaPairModalC11";     RegisterClassW(&wc);
    wc.lpfnWndProc = approve_modal_proc; wc.lpszClassName = L"LilaApproveModalC11"; RegisterClassW(&wc);
    wc.lpfnWndProc = plus_menu_proc;     wc.lpszClassName = L"LilaPlusMenuC11";     RegisterClassW(&wc);
    wc.lpfnWndProc = ovf_menu_proc;      wc.lpszClassName = L"LilaOverflowMenuC11"; RegisterClassW(&wc);
    wc.lpfnWndProc = cursor_fx_proc;     wc.lpszClassName = L"LilaCursorFxC11";     RegisterClassW(&wc);

    /* Paired frosted-glass DWM backdrop window */
    g.hwnd_backdrop = CreateWindowExW(
        WS_EX_TOPMOST | WS_EX_TOOLWINDOW | WS_EX_TRANSPARENT | WS_EX_NOACTIVATE,
        L"LilaBackdropExactC11", L"", WS_POPUP, 0, 0, 96, 80, NULL, NULL, hInst, NULL
    );
    if (g.hwnd_backdrop) {
        lila_win_apply_glass_backdrop(g.hwnd_backdrop);
        apply_clean_rounded_dwm(g.hwnd_backdrop);
    }

    /* Main Island Window */
    g.hwnd_main = CreateWindowExW(
        WS_EX_TOPMOST | WS_EX_TOOLWINDOW | WS_EX_LAYERED,
        L"LilaIslandExactC11", L"Lila", WS_POPUP | WS_VISIBLE,
        0, 0, 96, 80, NULL, NULL, hInst, NULL
    );
    if (!g.hwnd_main) { cleanup_win_auth(); lila_gdip_shutdown(&g.gp); return 1; }
    apply_clean_rounded_dwm(g.hwnd_main);

    /* Satellite popups (hidden until triggered) */
    g.hwnd_peek = CreateWindowExW(
        WS_EX_TOPMOST | WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE,
        L"LilaPeekExactC11", L"", WS_POPUP, 0, 0, 200, 48, NULL, NULL, hInst, NULL
    );
    g.hwnd_drawer = CreateWindowExW(
        WS_EX_TOPMOST | WS_EX_TOOLWINDOW | WS_EX_LAYERED,
        L"LilaDrawerExactC11", L"System Info", WS_POPUP, 0, 0, 520, 600, NULL, NULL, hInst, NULL
    );
    if (g.hwnd_drawer) {
        SetLayeredWindowAttributes(g.hwnd_drawer, 0, 245, LWA_ALPHA);
        apply_clean_rounded_dwm(g.hwnd_drawer);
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
    g.hwnd_plus_menu = CreateWindowExW(
        WS_EX_TOPMOST | WS_EX_TOOLWINDOW,
        L"LilaPlusMenuC11", L"", WS_POPUP, 0, 0, 176, 78, g.hwnd_main, NULL, hInst, NULL
    );
    apply_clean_rounded_dwm(g.hwnd_plus_menu);
    g.hwnd_ovf_menu = CreateWindowExW(
        WS_EX_TOPMOST | WS_EX_TOOLWINDOW,
        L"LilaOverflowMenuC11", L"", WS_POPUP, 0, 0, 248, 424, g.hwnd_main, NULL, hInst, NULL
    );
    apply_clean_rounded_dwm(g.hwnd_ovf_menu);

    g.hwnd_cursor_fx = CreateWindowExW(
        WS_EX_TOPMOST | WS_EX_TOOLWINDOW | WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_NOACTIVATE,
        L"LilaCursorFxC11", L"", WS_POPUP, 0, 0, 1, 1, NULL, NULL, hInst, NULL
    );

    /* Optional CLI flag `--expanded` so user or test can open expanded directly */
    if (lpCmd && strstr(lpCmd, "--expanded")) {
        set_expanded(1, 0);
    }

    g.ev_poll_stop = 0;
    g.ev_poll_thread = CreateThread(NULL, 0, event_poll_thread_fn, NULL, 0, NULL);
    g.dhash_thread   = CreateThread(NULL, 0, dhash_watcher_thread_fn, NULL, 0, NULL);
    g.duplex_thread  = CreateThread(NULL, 0, duplex_client_thread_fn, NULL, 0, NULL);

    MSG msg;
    while (GetMessageW(&msg, NULL, 0, 0) > 0) {
        TranslateMessage(&msg);
        DispatchMessageW(&msg);
    }

    InterlockedExchange(&g.ev_poll_stop, 1);
    if (g.ev_poll_thread) {
        WaitForSingleObject(g.ev_poll_thread, 1000);
        CloseHandle(g.ev_poll_thread);
        g.ev_poll_thread = NULL;
    }
    if (g.dhash_thread) {
        WaitForSingleObject(g.dhash_thread, 1000);
        CloseHandle(g.dhash_thread);
        g.dhash_thread = NULL;
    }
    if (g.duplex_thread) {
        WaitForSingleObject(g.duplex_thread, 1200);
        CloseHandle(g.duplex_thread);
        g.duplex_thread = NULL;
    }
    DeleteCriticalSection(&g.duplex_lock);

    if (g.kbd_hook) { UnhookWindowsHookEx(g.kbd_hook); g.kbd_hook = NULL; }
    lila_companion_srv_stop();
    cleanup_win_auth();
    lila_gdip_shutdown(&g.gp);
    return 0;
}

#endif /* _WIN32 */

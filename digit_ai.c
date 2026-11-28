#ifdef _WIN32
#define _CRT_SECURE_NO_WARNINGS
#define UNICODE
#define _UNICODE
#include <windows.h>
#include <commdlg.h>
#ifdef _MSC_VER
#pragma comment(lib, "user32.lib")
#pragma comment(lib, "gdi32.lib")
#pragma comment(lib, "comdlg32.lib")
#endif
#else
#include <SDL.h>
#include <SDL_ttf.h>
#endif

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdarg.h>
#include <string.h>
#include <time.h>

/* =========================================================================
 * 定数・データ構造
 * ========================================================================= */
#define IMG_W          16
#define IMG_H          16
#define NUM_IN         (IMG_W * IMG_H) /* 256 */
#define NUM_OUT        10
#define MAX_HIDDEN     4
#define MAX_LAYERS     (MAX_HIDDEN + 1) /* 最大5 (入力0 + 隠れ1..4 + 出力5) */
#define MAX_HID_NODES  16
#define MAX_PRE        256
#define MAX_POST       16
#define MAX_LOSS_HIST  160

typedef enum { ACT_SIGMOID = 0, ACT_RELU, ACT_TANH } ActType;
typedef enum { MODAL_NONE = 0, MODAL_BIGNET, MODAL_3D } ModalMode;

typedef struct {
    int size;
    ActType act;
} HiddenCfg;

typedef struct {
    int L; /* 接続層数 = num_hidden + 1 (1..5) */
    int sizes[MAX_LAYERS + 1];
    ActType acts[MAX_LAYERS + 1];

    double W[MAX_LAYERS + 1][MAX_POST][MAX_PRE];
    double b[MAX_LAYERS + 1][MAX_POST];
    double z[MAX_LAYERS + 1][MAX_POST];
    double a[MAX_LAYERS + 1][NUM_IN]; /* a[0]のみ256、他は最大16 */

    double dW[MAX_LAYERS + 1][MAX_POST][MAX_PRE];
    double db[MAX_LAYERS + 1][MAX_POST];
    double dz[MAX_LAYERS + 1][MAX_POST];
    double da[MAX_LAYERS + 1][NUM_IN];

    double loss;
} NeuralNet;

enum {
    BTN_EDU = 0, BTN_AUTO, BTN_EPOCH, BTN_LR, BTN_RESET, BTN_SAVE, BTN_LOAD, BTN_OPEN3D,
    BTN_CLEAR, BTN_ERASER, BTN_BRUSH,
    BTN_PAT_0, BTN_PAT_1, BTN_PAT_2, BTN_PAT_3, BTN_PAT_4,
    BTN_PAT_5, BTN_PAT_6, BTN_PAT_7, BTN_PAT_8, BTN_PAT_9,
    BTN_TGT_0, BTN_TGT_1, BTN_TGT_2, BTN_TGT_3, BTN_TGT_4,
    BTN_TGT_5, BTN_TGT_6, BTN_TGT_7, BTN_TGT_8, BTN_TGT_9,
    BTN_BIGNET, BTN_L_DEC, BTN_L_INC,
    BTN_HC0_DEC, BTN_HC0_INC, BTN_HC0_ACT,
    BTN_HC1_DEC, BTN_HC1_INC, BTN_HC1_ACT,
    BTN_HC2_DEC, BTN_HC2_INC, BTN_HC2_ACT,
    BTN_HC3_DEC, BTN_HC3_INC, BTN_HC3_ACT,
    BTN_W_APPLY, BTN_W_DEC, BTN_W_INC,
    BTN_B_APPLY, BTN_B_DEC, BTN_B_INC,
    BTN_STEP, BTN_CLR_GRAPH,
    BTN_M_CLOSE, BTN_M_STEP, BTN_M_AUTO,
    BTN_COUNT
};

typedef struct { int x, y, w, h; } RectI;
typedef struct { int x, y; } Pt2I;
typedef struct { unsigned char r, g, b; } ColRGB;

typedef struct {
    HiddenCfg hcfg[MAX_HIDDEN];
    int num_hidden;
    NeuralNet net;

    double input_x[NUM_IN];
    double target_vec[NUM_OUT];
    int target_cls;

    int sel_layer, sel_i, sel_j, sel_mode; /* mode: 0=weight, 1=node */
    int sel_input_p;

    int edu_mode, auto_train, soft_brush, eraser_mode;
    int step_count, lr_idx;
    double lr;
    double loss_hist[MAX_LOSS_HIST];
    int loss_cnt;

    ModalMode modal;
    double rot_y, rot_x;
    int dragging_canvas, dragging_3d, last_mx, last_my;
    int active_edit; /* 0:none, 1:W, 2:B */
    char edit_w[32], edit_b[32];
    char toast[160];
    int toast_ticks;

    int win_w, win_h;
    RectI rc_btns[BTN_COUNT], rc_canvas, rc_net, rc_act, rc_deriv, rc_eye, rc_graph;
    RectI rc_edit_w, rc_edit_b, rc_modal_box, rc_modal_canvas;
    int cell_size;
} AppState;

static AppState g_app;
static const double LR_CHOICES[4] = { 0.15, 0.40, 0.80, 1.50 };
static const char* ACT_NAMES[3] = { "Sigmoid", "ReLU", "Tanh" };
static const char* ACT_LOWER[3] = { "sigmoid", "relu", "tanh" };

/* =========================================================================
 * OS別 抽象化グラフィックス＆ダイアログ層
 * ========================================================================= */
static ColRGB rgb(unsigned char r, unsigned char g, unsigned char b) {
    ColRGB c = { r, g, b }; return c;
}
static void set_rect(RectI* r, int x, int y, int w, int h) { r->x = x; r->y = y; r->w = w; r->h = h; }
static int pt_in(int x, int y, const RectI* r) { return x >= r->x && x < r->x + r->w && y >= r->y && y < r->y + r->h; }
static double clamp_d(double v, double lo, double hi) { return v < lo ? lo : (v > hi ? hi : v); }
static int clamp_i(int v, int lo, int hi) { return v < lo ? lo : (v > hi ? hi : v); }
static double rand_range(double lo, double hi) { return lo + ((double)rand() / (double)RAND_MAX) * (hi - lo); }

/* フォントID: 0=tiny(10), 1=small(12), 2=norm(13), 3=bold(13B), 4=title(15B), 5=edu_b(14), 6=edu_t(17B) */
#ifdef _WIN32
typedef struct {
    HWND hwnd;
    HDC mem_dc, cur_dc;
    HBITMAP mem_bmp, old_bmp;
    int buf_w, buf_h;
    HFONT fonts[7];
    int line_h[7];
} WinBackend;
static WinBackend g_win;

static void utf8_to_wide(const char* s, wchar_t* w, int cap) {
    if (!s) { w[0] = 0; return; }
    MultiByteToWideChar(CP_UTF8, 0, s, -1, w, cap);
    w[cap - 1] = 0;
}

static void gfx_fill_rect(int x, int y, int w, int h, ColRGB c) {
    RECT r = { x, y, x + w, y + h };
    HBRUSH br = CreateSolidBrush(RGB(c.r, c.g, c.b));
    FillRect(g_win.cur_dc, &r, br);
    DeleteObject(br);
}
static void gfx_draw_rect(int x, int y, int w, int h, ColRGB c, int pw) {
    HPEN pen = CreatePen(PS_SOLID, pw, RGB(c.r, c.g, c.b));
    HPEN op = (HPEN)SelectObject(g_win.cur_dc, pen);
    HBRUSH ob = (HBRUSH)SelectObject(g_win.cur_dc, GetStockObject(NULL_BRUSH));
    Rectangle(g_win.cur_dc, x, y, x + w, y + h);
    SelectObject(g_win.cur_dc, ob);
    SelectObject(g_win.cur_dc, op);
    DeleteObject(pen);
}
static void gfx_draw_line(int x1, int y1, int x2, int y2, int pw, ColRGB c) {
    HPEN pen = CreatePen(PS_SOLID, pw, RGB(c.r, c.g, c.b));
    HPEN op = (HPEN)SelectObject(g_win.cur_dc, pen);
    MoveToEx(g_win.cur_dc, x1, y1, NULL);
    LineTo(g_win.cur_dc, x2, y2);
    SelectObject(g_win.cur_dc, op);
    DeleteObject(pen);
}
static void gfx_fill_circle(int cx, int cy, int r, ColRGB fill, ColRGB bd, int bw) {
    HBRUSH br = CreateSolidBrush(RGB(fill.r, fill.g, fill.b));
    HPEN pen = CreatePen(PS_SOLID, bw, RGB(bd.r, bd.g, bd.b));
    HBRUSH ob = (HBRUSH)SelectObject(g_win.cur_dc, br);
    HPEN op = (HPEN)SelectObject(g_win.cur_dc, pen);
    Ellipse(g_win.cur_dc, cx - r, cy - r, cx + r, cy + r);
    SelectObject(g_win.cur_dc, ob); SelectObject(g_win.cur_dc, op);
    DeleteObject(br); DeleteObject(pen);
}
static void gfx_fill_poly4(const Pt2I pts[4], ColRGB fill, ColRGB bd) {
    POINT wp[4];
    HBRUSH br = CreateSolidBrush(RGB(fill.r, fill.g, fill.b));
    HPEN pen = CreatePen(PS_SOLID, 1, RGB(bd.r, bd.g, bd.b));
    HBRUSH ob = (HBRUSH)SelectObject(g_win.cur_dc, br);
    HPEN op = (HPEN)SelectObject(g_win.cur_dc, pen);
    int i; for (i = 0; i < 4; i++) { wp[i].x = pts[i].x; wp[i].y = pts[i].y; }
    Polygon(g_win.cur_dc, wp, 4);
    SelectObject(g_win.cur_dc, ob); SelectObject(g_win.cur_dc, op);
    DeleteObject(br); DeleteObject(pen);
}
static void gfx_draw_text(int fid, const char* txt, int x, int y, ColRGB c) {
    wchar_t wb[512];
    HFONT of;
    if (!txt || !txt[0]) return;
    utf8_to_wide(txt, wb, 512);
    of = (HFONT)SelectObject(g_win.cur_dc, g_win.fonts[fid]);
    SetBkMode(g_win.cur_dc, TRANSPARENT);
    SetTextColor(g_win.cur_dc, RGB(c.r, c.g, c.b));
    TextOutW(g_win.cur_dc, x, y, wb, (int)wcslen(wb));
    SelectObject(g_win.cur_dc, of);
}
static void gfx_draw_text_center(int fid, const char* txt, const RectI* r, ColRGB c) {
    wchar_t wb[256];
    RECT wr = { r->x, r->y, r->x + r->w, r->y + r->h };
    HFONT of;
    if (!txt || !txt[0]) return;
    utf8_to_wide(txt, wb, 256);
    of = (HFONT)SelectObject(g_win.cur_dc, g_win.fonts[fid]);
    SetBkMode(g_win.cur_dc, TRANSPARENT);
    SetTextColor(g_win.cur_dc, RGB(c.r, c.g, c.b));
    DrawTextW(g_win.cur_dc, wb, -1, &wr, DT_CENTER | DT_VCENTER | DT_SINGLELINE);
    SelectObject(g_win.cur_dc, of);
}
static int gfx_line_h(int fid) { return g_win.line_h[fid]; }
static void gfx_set_clip(const RectI* r) {
    if (!r) { SelectClipRgn(g_win.cur_dc, NULL); }
    else {
        HRGN rgn = CreateRectRgn(r->x, r->y, r->x + r->w, r->y + r->h);
        SelectClipRgn(g_win.cur_dc, rgn);
        DeleteObject(rgn);
    }
}
static FILE* os_open_file_dialog(int is_save, char* out_name, int cap) {
    WCHAR wpath[MAX_PATH] = L"digit_ai_weights.json";
    OPENFILENAMEW ofn;
    memset(&ofn, 0, sizeof(ofn));
    ofn.lStructSize = sizeof(ofn);
    ofn.hwndOwner = g_win.hwnd;
    ofn.lpstrFilter = L"JSON Weight Files (*.json)\0*.json\0All Files (*.*)\0*.*\0";
    ofn.lpstrFile = wpath;
    ofn.nMaxFile = MAX_PATH;
    ofn.lpstrDefExt = L"json";
    if (!is_save) {
        wpath[0] = 0;
        ofn.Flags = OFN_FILEMUSTEXIST | OFN_PATHMUSTEXIST | OFN_NOCHANGEDIR;
        if (!GetOpenFileNameW(&ofn)) return NULL;
        WideCharToMultiByte(CP_UTF8, 0, wpath, -1, out_name, cap, NULL, NULL);
        return _wfopen(wpath, L"rb");
    } else {
        ofn.Flags = OFN_OVERWRITEPROMPT | OFN_PATHMUSTEXIST | OFN_NOCHANGEDIR;
        if (!GetSaveFileNameW(&ofn)) return NULL;
        WideCharToMultiByte(CP_UTF8, 0, wpath, -1, out_name, cap, NULL, NULL);
        return _wfopen(wpath, L"wb");
    }
}

#else /* Mac / Ubuntu (SDL2 + SDL_ttf) */
typedef struct {
    SDL_Window* win;
    SDL_Renderer* ren;
    TTF_Font* fonts[7];
    int line_h[7];
} SdlBackend;
static SdlBackend g_sdl;

static void gfx_fill_rect(int x, int y, int w, int h, ColRGB c) {
    SDL_Rect r = { x, y, w, h };
    SDL_SetRenderDrawColor(g_sdl.ren, c.r, c.g, c.b, 255);
    SDL_RenderFillRect(g_sdl.ren, &r);
}
static void gfx_draw_rect(int x, int y, int w, int h, ColRGB c, int pw) {
    int i;
    SDL_SetRenderDrawColor(g_sdl.ren, c.r, c.g, c.b, 255);
    for (i = 0; i < pw; i++) {
        SDL_Rect r = { x + i, y + i, w - 2*i, h - 2*i };
        SDL_RenderDrawRect(g_sdl.ren, &r);
    }
}
static void gfx_draw_line(int x1, int y1, int x2, int y2, int pw, ColRGB c) {
    double dx = (double)(x2 - x1), dy = (double)(y2 - y1), len = sqrt(dx*dx + dy*dy);
    int i, half = pw / 2;
    SDL_SetRenderDrawColor(g_sdl.ren, c.r, c.g, c.b, 255);
    if (pw <= 1 || len < 1.0) { SDL_RenderDrawLine(g_sdl.ren, x1, y1, x2, y2); return; }
    for (i = -half; i <= half; i++) {
        double nx = -dy / len, ny = dx / len;
        SDL_RenderDrawLine(g_sdl.ren, (int)(x1 + nx*i), (int)(y1 + ny*i), (int)(x2 + nx*i), (int)(y2 + ny*i));
    }
}
static void gfx_fill_circle(int cx, int cy, int r, ColRGB fill, ColRGB bd, int bw) {
    int dy, dx, ri = r - bw;
    SDL_SetRenderDrawColor(g_sdl.ren, bd.r, bd.g, bd.b, 255);
    for (dy = -r; dy <= r; dy++) {
        dx = (int)sqrt((double)(r * r - dy * dy));
        SDL_RenderDrawLine(g_sdl.ren, cx - dx, cy + dy, cx + dx, cy + dy);
    }
    if (ri > 0) {
        SDL_SetRenderDrawColor(g_sdl.ren, fill.r, fill.g, fill.b, 255);
        for (dy = -ri; dy <= ri; dy++) {
            dx = (int)sqrt((double)(ri * ri - dy * dy));
            SDL_RenderDrawLine(g_sdl.ren, cx - dx, cy + dy, cx + dx, cy + dy);
        }
    }
}
static void gfx_fill_poly4(const Pt2I pts[4], ColRGB fill, ColRGB bd) {
    int miny = pts[0].y, maxy = pts[0].y, y, i;
    for (i = 1; i < 4; i++) {
        if (pts[i].y < miny) miny = pts[i].y;
        if (pts[i].y > maxy) maxy = pts[i].y;
    }
    SDL_SetRenderDrawColor(g_sdl.ren, fill.r, fill.g, fill.b, 255);
    for (y = miny; y <= maxy; y++) {
        int xs[4], cnt = 0;
        for (i = 0; i < 4; i++) {
            Pt2I a = pts[i], b = pts[(i + 1) & 3];
            if ((a.y <= y && b.y > y) || (b.y <= y && a.y > y)) {
                xs[cnt++] = a.x + (int)((double)(y - a.y) * (b.x - a.x) / (double)(b.y - a.y));
            }
        }
        if (cnt >= 2) {
            int mn = xs[0], mx = xs[0];
            for (i = 1; i < cnt; i++) { if (xs[i] < mn) mn = xs[i]; if (xs[i] > mx) mx = xs[i]; }
            SDL_RenderDrawLine(g_sdl.ren, mn, y, mx, y);
        }
    }
    SDL_SetRenderDrawColor(g_sdl.ren, bd.r, bd.g, bd.b, 255);
    for (i = 0; i < 4; i++) {
        Pt2I a = pts[i], b = pts[(i + 1) & 3];
        SDL_RenderDrawLine(g_sdl.ren, a.x, a.y, b.x, b.y);
    }
}
static void gfx_draw_text(int fid, const char* txt, int x, int y, ColRGB c) {
    SDL_Color sc = { c.r, c.g, c.b, 255 };
    SDL_Surface* sf; SDL_Texture* tx; SDL_Rect dst;
    if (!g_sdl.fonts[fid] || !txt || !txt[0]) return;
    sf = TTF_RenderUTF8_Blended(g_sdl.fonts[fid], txt, sc);
    if (!sf) return;
    tx = SDL_CreateTextureFromSurface(g_sdl.ren, sf);
    dst.x = x; dst.y = y; dst.w = sf->w; dst.h = sf->h;
    SDL_RenderCopy(g_sdl.ren, tx, NULL, &dst);
    SDL_DestroyTexture(tx); SDL_FreeSurface(sf);
}
static void gfx_draw_text_center(int fid, const char* txt, const RectI* r, ColRGB c) {
    SDL_Color sc = { c.r, c.g, c.b, 255 };
    SDL_Surface* sf; SDL_Texture* tx; SDL_Rect dst;
    if (!g_sdl.fonts[fid] || !txt || !txt[0]) return;
    sf = TTF_RenderUTF8_Blended(g_sdl.fonts[fid], txt, sc);
    if (!sf) return;
    tx = SDL_CreateTextureFromSurface(g_sdl.ren, sf);
    dst.x = r->x + (r->w - sf->w) / 2; dst.y = r->y + (r->h - sf->h) / 2; dst.w = sf->w; dst.h = sf->h;
    SDL_RenderCopy(g_sdl.ren, tx, NULL, &dst);
    SDL_DestroyTexture(tx); SDL_FreeSurface(sf);
}
static int gfx_line_h(int fid) { return g_sdl.line_h[fid]; }
static void gfx_set_clip(const RectI* r) {
    if (!r) SDL_RenderSetClipRect(g_sdl.ren, NULL);
    else { SDL_Rect sr = { r->x, r->y, r->w, r->h }; SDL_RenderSetClipRect(g_sdl.ren, &sr); }
}
static FILE* os_open_file_dialog(int is_save, char* out_name, int cap) {
    char path[512] = "";
    FILE* pp;
#ifdef __APPLE__
    const char* cmd = is_save
        ? "osascript -e 'POSIX path of (choose file name default name \"digit_ai_weights.json\" with prompt \"重みファイルを保存\")' 2>/dev/null"
        : "osascript -e 'POSIX path of (choose file of type {\"json\"} with prompt \"重みファイルを選択\")' 2>/dev/null";
#else
    const char* cmd = is_save
        ? "zenity --file-selection --save --confirm-overwrite --filename='digit_ai_weights.json' 2>/dev/null"
        : "zenity --file-selection --file-filter='*.json' 2>/dev/null";
#endif
    pp = popen(cmd, "r");
    if (pp) {
        if (fgets(path, sizeof(path), pp)) {
            size_t len = strlen(path);
            while (len > 0 && (path[len-1] == '\n' || path[len-1] == '\r')) path[--len] = '\0';
        }
        if (pclose(pp) != 0 && !path[0]) {
            /* コマンド自体がない場合のフォールバック */
            snprintf(path, sizeof(path), "digit_ai_weights.json");
        }
    }
    if (!path[0]) return NULL;
    snprintf(out_name, cap, "%s", path);
    return fopen(path, is_save ? "wb" : "rb");
}
#endif

/* =========================================================================
 * ニューラルネットワーク計算処理 (0〜4隠れ層, Sigmoid/ReLU/Tanh)
 * ========================================================================= */
static double act_fn(double z, ActType act) {
    if (act == ACT_RELU) return z > 0.0 ? z : 0.0;
    if (act == ACT_TANH) return tanh(z);
    return z > 20.0 ? 1.0 : (z < -20.0 ? 0.0 : 1.0 / (1.0 + exp(-z)));
}
static double act_deriv(double z, double a, ActType act) {
    if (act == ACT_RELU) return z > 0.0 ? 1.0 : 0.0;
    if (act == ACT_TANH) return 1.0 - a * a;
    return a * (1.0 - a);
}

static void build_network(int preserve_old) {
    NeuralNet old = g_app.net;
    NeuralNet* nn = &g_app.net;
    int l, i, j;

    nn->L = g_app.num_hidden + 1;
    nn->sizes[0] = NUM_IN;
    nn->acts[0] = ACT_SIGMOID;
    for (l = 0; l < g_app.num_hidden; l++) {
        nn->sizes[l + 1] = g_app.hcfg[l].size;
        nn->acts[l + 1]  = g_app.hcfg[l].act;
    }
    nn->sizes[nn->L] = NUM_OUT;
    nn->acts[nn->L]  = ACT_SIGMOID;

    for (l = 1; l <= nn->L; l++) {
        int nin = nn->sizes[l - 1], nout = nn->sizes[l];
        ActType act = nn->acts[l];
        double scale = (act == ACT_RELU) ? sqrt(3.0 / nin) : sqrt(6.0 / (nin + nout));
        for (i = 0; i < nout; i++) {
            nn->b[l][i] = (preserve_old && l <= old.L && i < old.sizes[l]) ? old.b[l][i] : ((act == ACT_RELU) ? 0.05 : 0.0);
            for (j = 0; j < nin; j++) {
                nn->W[l][i][j] = (preserve_old && l <= old.L && i < old.sizes[l] && j < old.sizes[l - 1])
                    ? old.W[l][i][j] : rand_range(-scale, scale);
            }
        }
    }
    g_app.sel_layer = clamp_i(g_app.sel_layer, 1, nn->L);
    g_app.sel_i = clamp_i(g_app.sel_i, 0, nn->sizes[g_app.sel_layer] - 1);
    g_app.sel_j = clamp_i(g_app.sel_j, 0, nn->sizes[g_app.sel_layer - 1] - 1);
    if (g_app.sel_layer == 1) g_app.sel_input_p = g_app.sel_j;
}

static void nn_forward(void) {
    NeuralNet* nn = &g_app.net;
    int l, i, j, k;
    double loss = 0.0, eps = 1e-7;
    memcpy(nn->a[0], g_app.input_x, sizeof(double) * NUM_IN);
    for (l = 1; l <= nn->L; l++) {
        int nin = nn->sizes[l - 1], nout = nn->sizes[l];
        for (i = 0; i < nout; i++) {
            double s = nn->b[l][i];
            for (j = 0; j < nin; j++) s += nn->W[l][i][j] * nn->a[l - 1][j];
            nn->z[l][i] = s;
            nn->a[l][i] = act_fn(s, nn->acts[l]);
        }
    }
    for (k = 0; k < NUM_OUT; k++) {
        double yk = clamp_d(nn->a[nn->L][k], eps, 1.0 - eps);
        loss += -(g_app.target_vec[k] * log(yk) + (1.0 - g_app.target_vec[k]) * log(1.0 - yk));
    }
    nn->loss = loss;
}

static void nn_backward(void) {
    NeuralNet* nn = &g_app.net;
    int L = nn->L, l, i, j, k;
    for (k = 0; k < NUM_OUT; k++) {
        double y = nn->a[L][k], denom = y * (1.0 - y), dz = y - g_app.target_vec[k];
        nn->da[L][k] = denom > 1e-6 ? (dz / denom) : 0.0;
        nn->dz[L][k] = dz; nn->db[L][k] = dz;
        for (j = 0; j < nn->sizes[L - 1]; j++) nn->dW[L][k][j] = dz * nn->a[L - 1][j];
    }
    for (l = L - 1; l >= 1; l--) {
        for (i = 0; i < nn->sizes[l]; i++) {
            double da = 0.0, dz;
            for (k = 0; k < nn->sizes[l + 1]; k++) da += nn->dz[l + 1][k] * nn->W[l + 1][k][i];
            nn->da[l][i] = da;
            dz = da * act_deriv(nn->z[l][i], nn->a[l][i], nn->acts[l]);
            nn->dz[l][i] = dz; nn->db[l][i] = dz;
            for (j = 0; j < nn->sizes[l - 1]; j++) nn->dW[l][i][j] = dz * nn->a[l - 1][j];
        }
    }
}

static void nn_update(void) {
    NeuralNet* nn = &g_app.net;
    int l, i, j;
    for (l = 1; l <= nn->L; l++) {
        for (i = 0; i < nn->sizes[l]; i++) {
            nn->b[l][i] = clamp_d(nn->b[l][i] - g_app.lr * clamp_d(nn->db[l][i], -4.0, 4.0), -10.0, 10.0);
            for (j = 0; j < nn->sizes[l - 1]; j++) {
                nn->W[l][i][j] = clamp_d(nn->W[l][i][j] - g_app.lr * clamp_d(nn->dW[l][i][j], -4.0, 4.0), -10.0, 10.0);
            }
        }
    }
}

static void record_loss(double loss) {
    if (g_app.loss_cnt < MAX_LOSS_HIST) g_app.loss_hist[g_app.loss_cnt++] = loss;
    else {
        memmove(&g_app.loss_hist[0], &g_app.loss_hist[1], sizeof(double) * (MAX_LOSS_HIST - 1));
        g_app.loss_hist[MAX_LOSS_HIST - 1] = loss;
    }
}

static void set_target(int d) {
    int k;
    g_app.target_cls = d;
    for (k = 0; k < NUM_OUT; k++) g_app.target_vec[k] = (k == d) ? 1.0 : 0.0;
}

static void load_digit(int d, int jitter) {
    static const char* DIGITS[10][16] = {
        {"................",".....######.....","...##########...","..####....####..","..###......###..",".###........###.",".###........###.",".###........###.",".###........###.",".###........###.",".###........###.","..###......###..","..####....####..","...##########...",".....######.....","................"},
        {"................",".......###......","......####......","....######......","...#######......",".......###......",".......###......",".......###......",".......###......",".......###......",".......###......",".......###......",".......###......","...###########..","...###########..","................"},
        {"................","....#######.....","..###########...","..###.....###...","..........###...",".........####...","........####....",".......####.....","......####......",".....####.......","....####........","...####.........","..####..........","..############..","..############..","................"},
        {"................","...#########....","..###########...","..........####..","..........###...",".........####...",".....#######....",".....#######....",".........####...","..........####..","..........####..","..###.....####..","..###########...","...#########....","................","................"},
        {"................",".........###....","........####....",".......#####....","......######....",".....###.###....","....###..###....","...###...###....","..###....###....","..############..","..############..",".........###....",".........###....",".........###....",".........###....","................"},
        {"................","..###########...","..###########...","..###...........","..###...........","..#########.....","..###########...","..........####..","...........###..","...........###..","..###......###..","..####....####..","...##########...","....########....","................","................"},
        {"................",".....######.....","...#########....","..###...........",".###............",".###............",".##########.....",".############...",".###......####..",".###.......###..",".###.......###..","..###.....###...","...##########...","....########....","................","................"},
        {"................","..############..","..############..","..........####..",".........####...","........####....",".......####.....","......####......","......###.......",".....###........",".....###........",".....###........",".....###........",".....###........","................","................"},
        {"................","....#######.....","..###########...","..###.....###...","..###.....###...","...###...###....","....#######.....","....#######.....","...###...###....","..###.....###...","..###.....###...","..###.....###...","...#########....","....#######.....","................","................"},
        {"................","....########....","..###########...","..###.....####..",".###.......###..",".###.......###..","..####....####..","...###########..",".....#########..","..........###...",".........####...","........####....","...########.....","...######.......","................","................"}
    };
    static const char* OPEN4[16] = {
        "................","...###....###...","...###....###...","...###....###...","...###....###...","...###....###...","...###....###...","...###########..","...###########..","..........###...","..........###...","..........###...","..........###...","..........###...","................","................"
    };
    const char** src = (d == 4 && jitter && (rand() % 2 == 0)) ? OPEN4 : DIGITS[d];
    int r, c, dr = jitter ? (rand() % 3 - 1) : 0, dc = jitter ? (rand() % 3 - 1) : 0;
    double blur[16][16];
    for (r = 0; r < 16; r++) for (c = 0; c < 16; c++) {
        int sr = r - dr, sc = c - dc;
        blur[r][c] = (sr >= 0 && sr < 16 && sc >= 0 && sc < 16 && src[sr][sc] == '#') ? 1.0 : 0.0;
    }
    for (r = 0; r < 16; r++) for (c = 0; c < 16; c++) {
        double v = blur[r][c];
        if (jitter && (rand() % 2 == 0) && v < 0.5) {
            int near_on = (r>0 && blur[r-1][c]>0.5) + (r<15 && blur[r+1][c]>0.5) + (c>0 && blur[r][c-1]>0.5) + (c<15 && blur[r][c+1]>0.5);
            v = clamp_d(near_on * 0.16, 0.0, 0.7);
        }
        if (jitter) v = clamp_d(v + rand_range(-0.05, 0.05), 0.0, 1.0);
        g_app.input_x[r * 16 + c] = v;
    }
    set_target(d);
    nn_forward(); nn_backward();
}

/* =========================================================================
 * JSON 保存 / 読み込み (HTML版 digit_ai.html と100%相互互換)
 * ========================================================================= */
static void show_toast(const char* msg) {
    snprintf(g_app.toast, sizeof(g_app.toast), "%s", msg);
    g_app.toast_ticks = 60;
}

static void save_weights_json(void) {
    char path[512] = "";
    FILE* fp = os_open_file_dialog(1, path, sizeof(path));
    NeuralNet* nn = &g_app.net;
    int i, l, j;
    if (!fp) return;

    fprintf(fp, "{\"version\":1,\"hiddenConfigs\":[");
    for (i = 0; i < g_app.num_hidden; i++) {
        fprintf(fp, "%s{\"size\":%d,\"act\":\"%s\"}", i ? "," : "", g_app.hcfg[i].size, ACT_LOWER[g_app.hcfg[i].act]);
    }
    fprintf(fp, "],\"lrIdx\":%d,\"stepCount\":%d,\"lossHist\":[", g_app.lr_idx, g_app.step_count);
    for (i = 0; i < g_app.loss_cnt; i++) fprintf(fp, "%s%.6f", i ? "," : "", g_app.loss_hist[i]);
    fprintf(fp, "],\"W\":[null");
    for (l = 1; l <= nn->L; l++) {
        fprintf(fp, ",[");
        for (i = 0; i < nn->sizes[l]; i++) {
            fprintf(fp, "%s[", i ? "," : "");
            for (j = 0; j < nn->sizes[l - 1]; j++) fprintf(fp, "%s%.6f", j ? "," : "", nn->W[l][i][j]);
            fprintf(fp, "]");
        }
        fprintf(fp, "]");
    }
    fprintf(fp, "],\"b\":[null");
    for (l = 1; l <= nn->L; l++) {
        fprintf(fp, ",[");
        for (i = 0; i < nn->sizes[l]; i++) fprintf(fp, "%s%.6f", i ? "," : "", nn->b[l][i]);
        fprintf(fp, "]");
    }
    fprintf(fp, "]}");
    fclose(fp);
    show_toast("重みとネットワーク構造をJSONファイルに保存しました！");
}

/* 再帰JSONヘルパ */
static void j_skip_ws(const char** p) {
    while (**p == ' ' || **p == '\t' || **p == '\r' || **p == '\n') (*p)++;
}
static int j_read_str(const char** p, char* out, int cap) {
    int n = 0;
    j_skip_ws(p);
    if (**p != '"') return 0;
    (*p)++;
    while (**p && **p != '"') {
        if (**p == '\\' && *(*p + 1)) (*p)++;
        if (n < cap - 1) out[n++] = **p;
        (*p)++;
    }
    out[n] = '\0';
    if (**p == '"') (*p)++;
    return 1;
}
static void j_skip_val(const char** p) {
    char tmp[64];
    j_skip_ws(p);
    if (**p == '"') { j_read_str(p, tmp, sizeof(tmp)); return; }
    if (**p == '{' || **p == '[') {
        char close_c = (**p == '{') ? '}' : ']';
        (*p)++;
        while (**p && **p != close_c) {
            j_skip_ws(p);
            if (**p == close_c) break;
            if (**p == ',' || **p == ':') { (*p)++; continue; }
            j_skip_val(p);
        }
        if (**p == close_c) (*p)++;
        return;
    }
    while (**p && **p != ',' && **p != '}' && **p != ']' && **p != ' ' && **p != '\t' && **p != '\r' && **p != '\n') (*p)++;
}

static void load_weights_json(void) {
    char path[512] = "";
    FILE* fp = os_open_file_dialog(0, path, sizeof(path));
    long fsize;
    char* buf;
    const char* p;
    HiddenCfg tmp_h[MAX_HIDDEN];
    int tmp_nh = 0, tmp_lr = 1, tmp_step = 0, has_hc = 0, has_w = 0, has_b = 0;
    double tmp_lh[MAX_LOSS_HIST];
    int tmp_lcnt = 0;

    if (!fp) return;
    fseek(fp, 0, SEEK_END); fsize = ftell(fp); fseek(fp, 0, SEEK_SET);
    if (fsize <= 0 || fsize > 4 * 1024 * 1024) { fclose(fp); show_toast("ファイルサイズエラー"); return; }
    buf = (char*)malloc((size_t)fsize + 1);
    if (!buf) { fclose(fp); return; }
    fread(buf, 1, (size_t)fsize, fp);
    buf[fsize] = '\0';
    fclose(fp);

    /* 第一パス: hiddenConfigs, lrIdx, stepCount, lossHist を読んでネットワーク構築 */
    p = buf;
    j_skip_ws(&p);
    if (*p != '{') { free(buf); show_toast("JSON形式エラー"); return; }
    p++;
    while (*p && *p != '}') {
        char key[64];
        j_skip_ws(&p);
        if (*p == ',') { p++; continue; }
        if (!j_read_str(&p, key, sizeof(key))) break;
        j_skip_ws(&p); if (*p == ':') p++; j_skip_ws(&p);

        if (strcmp(key, "hiddenConfigs") == 0 && *p == '[') {
            has_hc = 1; p++;
            while (*p && *p != ']') {
                j_skip_ws(&p);
                if (*p == ',') { p++; continue; }
                if (*p == '{' && tmp_nh < MAX_HIDDEN) {
                    HiddenCfg hc = { 8, ACT_SIGMOID };
                    p++;
                    while (*p && *p != '}') {
                        char sk[32], sv[32];
                        j_skip_ws(&p);
                        if (*p == ',') { p++; continue; }
                        if (!j_read_str(&p, sk, sizeof(sk))) break;
                        j_skip_ws(&p); if (*p == ':') p++; j_skip_ws(&p);
                        if (strcmp(sk, "size") == 0) hc.size = clamp_i((int)strtol(p, (char**)&p, 10), 2, MAX_HID_NODES);
                        else if (strcmp(sk, "act") == 0 && j_read_str(&p, sv, sizeof(sv))) {
                            if (strcmp(sv, "relu") == 0) hc.act = ACT_RELU;
                            else if (strcmp(sv, "tanh") == 0) hc.act = ACT_TANH;
                            else hc.act = ACT_SIGMOID;
                        } else j_skip_val(&p);
                    }
                    if (*p == '}') p++;
                    tmp_h[tmp_nh++] = hc;
                } else j_skip_val(&p);
            }
            if (*p == ']') p++;
        } else if (strcmp(key, "lrIdx") == 0) {
            tmp_lr = clamp_i((int)strtol(p, (char**)&p, 10), 0, 3);
        } else if (strcmp(key, "stepCount") == 0) {
            tmp_step = (int)strtol(p, (char**)&p, 10);
        } else if (strcmp(key, "lossHist") == 0 && *p == '[') {
            p++;
            while (*p && *p != ']') {
                j_skip_ws(&p);
                if (*p == ',') { p++; continue; }
                if (*p == ']') break;
                {
                    double v = strtod(p, (char**)&p);
                    if (tmp_lcnt < MAX_LOSS_HIST) tmp_lh[tmp_lcnt++] = v;
                    else { memmove(&tmp_lh[0], &tmp_lh[1], sizeof(double)*(MAX_LOSS_HIST-1)); tmp_lh[MAX_LOSS_HIST-1] = v; }
                }
            }
            if (*p == ']') p++;
        } else {
            j_skip_val(&p);
        }
    }

    if (!has_hc) { free(buf); show_toast("hiddenConfigs が見つかりません"); return; }
    g_app.num_hidden = tmp_nh;
    memcpy(g_app.hcfg, tmp_h, sizeof(tmp_h));
    g_app.lr_idx = tmp_lr; g_app.lr = LR_CHOICES[tmp_lr];
    g_app.step_count = tmp_step;
    build_network(0);

    /* 第二パス: W と b を読み込む */
    p = buf;
    j_skip_ws(&p); p++;
    while (*p && *p != '}') {
        char key[64];
        j_skip_ws(&p);
        if (*p == ',') { p++; continue; }
        if (!j_read_str(&p, key, sizeof(key))) break;
        j_skip_ws(&p); if (*p == ':') p++; j_skip_ws(&p);

        if (strcmp(key, "W") == 0 && *p == '[') {
            int l = 0; has_w = 1; p++;
            while (*p && *p != ']') {
                j_skip_ws(&p);
                if (*p == ',') { p++; continue; }
                if (*p == '[' && l <= g_app.net.L) {
                    int i = 0; p++;
                    while (*p && *p != ']') {
                        j_skip_ws(&p);
                        if (*p == ',') { p++; continue; }
                        if (*p == '[' && i < g_app.net.sizes[l]) {
                            int j = 0; p++;
                            while (*p && *p != ']') {
                                j_skip_ws(&p);
                                if (*p == ',') { p++; continue; }
                                if (*p == ']') break;
                                {
                                    double v = strtod(p, (char**)&p);
                                    if (j < g_app.net.sizes[l - 1]) g_app.net.W[l][i][j] = clamp_d(v, -10.0, 10.0);
                                    j++;
                                }
                            }
                            if (*p == ']') p++;
                            i++;
                        } else j_skip_val(&p);
                    }
                    if (*p == ']') p++;
                    l++;
                } else { j_skip_val(&p); l++; }
            }
            if (*p == ']') p++;
        } else if (strcmp(key, "b") == 0 && *p == '[') {
            int l = 0; has_b = 1; p++;
            while (*p && *p != ']') {
                j_skip_ws(&p);
                if (*p == ',') { p++; continue; }
                if (*p == '[' && l <= g_app.net.L) {
                    int i = 0; p++;
                    while (*p && *p != ']') {
                        j_skip_ws(&p);
                        if (*p == ',') { p++; continue; }
                        if (*p == ']') break;
                        {
                            double v = strtod(p, (char**)&p);
                            if (i < g_app.net.sizes[l]) g_app.net.b[l][i] = clamp_d(v, -10.0, 10.0);
                            i++;
                        }
                    }
                    if (*p == ']') p++;
                    l++;
                } else { j_skip_val(&p); l++; }
            }
            if (*p == ']') p++;
        } else {
            j_skip_val(&p);
        }
    }
    free(buf);
    if (!has_w || !has_b) { show_toast("Wまたはbの読み込みに失敗しました"); return; }

    nn_forward(); nn_backward();
    if (tmp_lcnt > 0) { g_app.loss_cnt = tmp_lcnt; memcpy(g_app.loss_hist, tmp_lh, sizeof(double) * tmp_lcnt); }
    else { g_app.loss_cnt = 0; record_loss(g_app.net.loss); }
    snprintf(g_app.edit_w, 32, "%.4f", g_app.net.W[g_app.sel_layer][g_app.sel_i][g_app.sel_j]);
    snprintf(g_app.edit_b, 32, "%.4f", g_app.net.b[g_app.sel_layer][g_app.sel_i]);
    show_toast("JSONから重みとネットワーク構造を読み込みました！");
}

/* =========================================================================
 * UI レイアウト・ヘルパ
 * ========================================================================= */
static void sync_edits(void) {
    snprintf(g_app.edit_w, 32, "%.4f", g_app.net.W[g_app.sel_layer][g_app.sel_i][g_app.sel_j]);
    snprintf(g_app.edit_b, 32, "%.4f", g_app.net.b[g_app.sel_layer][g_app.sel_i]);
}

static void apply_edit(int is_bias) {
    char* endp = NULL;
    const char* s = is_bias ? g_app.edit_b : g_app.edit_w;
    double v = strtod(s, &endp);
    if (endp != s) {
        v = clamp_d(v, -10.0, 10.0);
        if (is_bias) g_app.net.b[g_app.sel_layer][g_app.sel_i] = v;
        else g_app.net.W[g_app.sel_layer][g_app.sel_i][g_app.sel_j] = v;
        nn_forward(); nn_backward(); record_loss(g_app.net.loss);
    }
    sync_edits();
}

static void compute_layout(int w, int h) {
    int i, mid_x = 314, right_w, mid_w, right_x, sub_h, net_bot, graph_h;
    if (w < 1000) w = 1000;
    if (h < 700) h = 700;
    g_app.win_w = w; g_app.win_h = h;

    /* ヘッダーボタン */
    set_rect(&g_app.rc_btns[BTN_EDU],    10,  8, 128, 30);
    set_rect(&g_app.rc_btns[BTN_AUTO],   144, 8, 102, 30);
    set_rect(&g_app.rc_btns[BTN_EPOCH],  252, 8, 128, 30);
    set_rect(&g_app.rc_btns[BTN_LR],     386, 8, 92,  30);
    set_rect(&g_app.rc_btns[BTN_RESET],  484, 8, 76,  30);
    set_rect(&g_app.rc_btns[BTN_SAVE],   566, 8, 82,  30);
    set_rect(&g_app.rc_btns[BTN_LOAD],   654, 8, 82,  30);
    set_rect(&g_app.rc_btns[BTN_OPEN3D], 742, 8, 96,  30);

    /* 左ペイン */
    g_app.cell_size = 16;
    set_rect(&g_app.rc_canvas, 24, 80, 256, 256);
    set_rect(&g_app.rc_btns[BTN_CLEAR],  24,  358, 62, 24);
    set_rect(&g_app.rc_btns[BTN_ERASER], 90,  358, 96, 24);
    set_rect(&g_app.rc_btns[BTN_BRUSH],  190, 358, 96, 24);
    for (i = 0; i < 10; i++) {
        int col = i % 5, row = i / 5;
        set_rect(&g_app.rc_btns[BTN_PAT_0 + i], 20 + col * 54, 402 + row * 24, 50, 21);
        set_rect(&g_app.rc_btns[BTN_TGT_0 + i], 20 + col * 54, 470 + row * 24, 50, 21);
    }

    right_w = g_app.edu_mode ? 470 : 450;
    if (w > 1380) right_w += (w - 1380) / 3;
    mid_w = w - mid_x - right_w - 20;
    if (mid_w < 430) { mid_w = 430; right_w = w - mid_x - mid_w - 20; }
    right_x = mid_x + mid_w + 10;

    /* 中央ペイン */
    set_rect(&g_app.rc_btns[BTN_BIGNET], mid_x + mid_w - 114, 58, 104, 24);
    set_rect(&g_app.rc_btns[BTN_L_DEC],  mid_x + 96,  89, 24, 20);
    set_rect(&g_app.rc_btns[BTN_L_INC],  mid_x + 158, 89, 24, 20);
    for (i = 0; i < MAX_HIDDEN; i++) {
        int cx = mid_x + 10 + i * 130;
        int cy = 114;
        set_rect(&g_app.rc_btns[BTN_HC0_DEC + i * 3], cx + 38, cy + 2, 18, 18);
        set_rect(&g_app.rc_btns[BTN_HC0_INC + i * 3], cx + 76, cy + 2, 18, 18);
        set_rect(&g_app.rc_btns[BTN_HC0_ACT + i * 3], cx + 96, cy + 2, 30, 18);
    }

    sub_h = 180;
    net_bot = h - sub_h - 16;
    set_rect(&g_app.rc_net, mid_x + 6, 152, mid_w - 12, net_bot - 156);

    {
        int sy = net_bot + 8;
        int gw = (mid_w - 118) / 2;
        set_rect(&g_app.rc_act,   mid_x + 8,          sy + 24, gw,      108);
        set_rect(&g_app.rc_deriv, mid_x + 16 + gw,    sy + 24, gw,      108);
        set_rect(&g_app.rc_eye,   mid_x + mid_w - 92, sy + 28, 80,      80);
    }

    /* 右ペイン */
    graph_h = 166;
    set_rect(&g_app.rc_graph, right_x, h - graph_h - 10, right_w, graph_h);
    set_rect(&g_app.rc_btns[BTN_CLR_GRAPH], right_x + right_w - 84, g_app.rc_graph.y + 6, 74, 20);

    /* モーダル */
    if (g_app.modal == MODAL_BIGNET) {
        int mw = w - 60, mh = h - 60;
        set_rect(&g_app.rc_modal_box, 30, 30, mw, mh);
        set_rect(&g_app.rc_modal_canvas, 44, 72, mw - 28, mh - 74);
        set_rect(&g_app.rc_btns[BTN_M_CLOSE], 30 + mw - 86, 40, 72, 24);
        set_rect(&g_app.rc_btns[BTN_M_AUTO],  30 + mw - 196, 40, 102, 24);
        set_rect(&g_app.rc_btns[BTN_M_STEP],  30 + mw - 314, 40, 110, 24);
    } else if (g_app.modal == MODAL_3D) {
        int mw = 820, mh = 600, mx = (w - mw) / 2, my = (h - mh) / 2;
        if (mx < 10) mx = 10; if (my < 10) my = 10;
        set_rect(&g_app.rc_modal_box, mx, my, mw, mh);
        set_rect(&g_app.rc_modal_canvas, mx + 14, my + 68, mw - 28, mh - 102);
        set_rect(&g_app.rc_btns[BTN_M_CLOSE], mx + mw - 86, my + 10, 72, 24);
        set_rect(&g_app.rc_btns[BTN_M_STEP],  mx + mw - 230, my + 10, 136, 24);
    }
}

/* =========================================================================
 * 共通描画コンポーネント
 * ========================================================================= */
static void draw_box_c(const RectI* r, ColRGB bg, ColRGB bd, int pw) {
    gfx_fill_rect(r->x, r->y, r->w, r->h, bg);
    gfx_draw_rect(r->x, r->y, r->w, r->h, bd, pw);
}
static void draw_btn_c(const RectI* r, const char* txt, ColRGB bg, ColRGB fg, ColRGB bd, int fid) {
    draw_box_c(r, bg, bd, 1);
    gfx_draw_text_center(fid, txt, r, fg);
}
static void draw_std_btn(const RectI* r, const char* txt, int act, int fid) {
    draw_btn_c(r, txt,
        act ? rgb(37, 99, 235) : rgb(248, 250, 252),
        act ? rgb(255, 255, 255) : rgb(30, 41, 59),
        act ? rgb(29, 78, 216) : rgb(180, 190, 205), fid);
}

static ColRGB heat_color(double w) {
    double m = clamp_d(fabs(w) / 0.8, 0.0, 1.0);
    if (w >= 0.0) return rgb(255, (unsigned char)(255 - m * 200), (unsigned char)(255 - m * 200));
    return rgb((unsigned char)(255 - m * 205), (unsigned char)(255 - m * 145), 255);
}
static ColRGB line_weight_col(double w, int dim) {
    double m = clamp_d(fabs(w) / 1.5, 0.2, 1.0);
    if (dim) return (w >= 0.0) ? rgb(242, 205, 205) : rgb(205, 222, 245);
    if (fabs(w) < 0.04) return rgb(203, 213, 225);
    if (w > 0.0) return rgb((unsigned char)(185 + 55*m), (unsigned char)(120 - 90*m), (unsigned char)(120 - 90*m));
    return rgb((unsigned char)(120 - 90*m), (unsigned char)(140 - 65*m), (unsigned char)(190 + 55*m));
}

static void layer_node_name(int l, int idx, char* out, int cap) {
    if (l == 0) snprintf(out, cap, "X%d", idx);
    else if (l == g_app.net.L) snprintf(out, cap, "O%d", idx);
    else snprintf(out, cap, "L%dH%d", l, idx);
}

static void compute_net_positions(const RectI* area, Pt2I pos[MAX_LAYERS + 1][NUM_IN]) {
    NeuralNet* nn = &g_app.net;
    int cols = nn->L + 1, xL = area->x + 48, xR = area->x + area->w - 52;
    int yT = area->y + 34, yB = area->y + area->h - 14, spanY = yB - yT;
    int l, i;
    for (l = 0; l < cols; l++) {
        int x = (cols == 1) ? xL : xL + (l * (xR - xL)) / (cols - 1);
        int n = nn->sizes[l];
        for (i = 0; i < n; i++) {
            pos[l][i].x = x;
            pos[l][i].y = (n == 1) ? (yT + spanY / 2) : yT + (i * spanY) / (n - 1);
        }
    }
}

static void draw_network_area(const RectI* area, int is_big) {
    NeuralNet* nn = &g_app.net;
    static Pt2I pos[MAX_LAYERS + 1][NUM_IN];
    int l, i, j, p, k;
    char buf[48];

    compute_net_positions(area, pos);
    gfx_set_clip(area);

    /* 結合線 */
    for (l = 1; l <= nn->L; l++) {
        int nin = nn->sizes[l - 1], nout = nn->sizes[l], is_in = (l == 1);
        for (i = 0; i < nout; i++) {
            for (j = 0; j < nin; j++) {
                double w = nn->W[l][i][j];
                int is_sel = (g_app.sel_layer == l && g_app.sel_i == i && g_app.sel_j == j && g_app.sel_mode == 0);
                int is_rel = (g_app.sel_layer == l && g_app.sel_i == i && g_app.sel_mode == 1);
                if (is_in && !is_sel) {
                    int act_strong = (nn->a[0][j] > 0.15 && fabs(w) > 0.16);
                    if (!is_rel && !act_strong) continue;
                    if (!is_rel && !is_big && (j % 2 != 0)) continue;
                }
                {
                    int pw = is_sel ? (is_big ? 4 : 3) : (is_in ? 1 : (int)clamp_d(1.0 + fabs(w)*1.4, 1.0, 4.0));
                    ColRGB col = is_sel ? rgb(245, 158, 11) : line_weight_col(w, is_in);
                    gfx_draw_line(pos[l - 1][j].x, pos[l - 1][j].y, pos[l][i].x, pos[l][i].y, pw, col);
                }
            }
        }
    }

    /* 入力層 (縦256) */
    gfx_draw_text(1, "入力(256)", pos[0][0].x - 24, area->y + 4, rgb(51, 65, 85));
    {
        int bw = is_big ? 18 : 14, bx = pos[0][0].x - bw / 2;
        int y0 = pos[0][0].y, y1 = pos[0][NUM_IN - 1].y;
        for (p = 0; p < NUM_IN; p++) {
            int py = pos[0][p].y;
            double v = g_app.input_x[p];
            unsigned char g = (unsigned char)((1.0 - v) * 245.0);
            gfx_fill_rect(bx, py - 1, bw, 2, v > 0.05 ? rgb(g, g, g) : rgb(226, 232, 240));
        }
        gfx_draw_rect(bx, y0 - 1, bw, y1 - y0 + 2, rgb(148, 163, 184), 1);
        {
            int py = pos[0][g_app.sel_input_p].y;
            gfx_draw_rect(bx - 2, py - 2, bw + 4, 4, rgb(245, 158, 11), 2);
            snprintf(buf, sizeof(buf), "X%d", g_app.sel_input_p);
            gfx_draw_text(0, buf, bx - 34, py - 6, rgb(217, 119, 6));
        }
    }

    /* 隠れ層 */
    for (l = 1; l < nn->L; l++) {
        int n = nn->sizes[l], rad = (n >= 12 ? 10 : (n >= 9 ? 12 : 14)) * (is_big ? 3 : 2) / 2;
        snprintf(buf, sizeof(buf), "隠れ%d(%d)", l, n);
        gfx_draw_text(1, buf, pos[l][0].x - 26, area->y + 2, rgb(51, 65, 85));
        gfx_draw_text(0, ACT_NAMES[nn->acts[l]], pos[l][0].x - 18, area->y + 15, rgb(100, 116, 139));
        for (i = 0; i < n; i++) {
            double a = nn->a[l][i];
            double norm = clamp_d(fabs(a) / (nn->acts[l] == ACT_RELU ? 2.5 : 1.0), 0.0, 1.0);
            int is_sel = (g_app.sel_layer == l && g_app.sel_i == i);
            RectI tr = { pos[l][i].x - rad, pos[l][i].y - rad, rad * 2, rad * 2 };
            gfx_fill_circle(pos[l][i].x, pos[l][i].y, rad,
                rgb(255, (unsigned char)(248 - norm*120), (unsigned char)(235 - norm*185)),
                is_sel ? rgb(245, 158, 11) : rgb(234, 88, 12), is_sel ? 3 : 2);
            snprintf(buf, sizeof(buf), "%.2f", a);
            gfx_draw_text_center(is_big ? 1 : 0, buf, &tr, rgb(15, 23, 42));
        }
    }

    /* 出力層 */
    {
        int L = nn->L, rad = is_big ? 21 : 15;
        gfx_draw_text(1, "出力(10)", pos[L][0].x - 22, area->y + 4, rgb(51, 65, 85));
        for (k = 0; k < NUM_OUT; k++) {
            double y = nn->a[L][k];
            int is_sel = (g_app.sel_layer == L && g_app.sel_i == k);
            RectI tr = { pos[L][k].x - rad, pos[L][k].y - rad, rad * 2, rad * 2 };
            gfx_fill_circle(pos[L][k].x, pos[L][k].y, rad,
                rgb((unsigned char)(245 - y*195), (unsigned char)(248 - y*135), 255),
                is_sel ? rgb(245, 158, 11) : rgb(37, 99, 235), is_sel ? 3 : 2);
            snprintf(buf, sizeof(buf), "%.2f", y);
            gfx_draw_text_center(is_big ? 1 : 0, buf, &tr, y > 0.55 ? rgb(255,255,255) : rgb(15,23,42));
            snprintf(buf, sizeof(buf), "%d%s", k, (k == g_app.target_cls) ? "*" : "");
            gfx_draw_text(3, buf, pos[L][k].x + rad + 4, pos[L][k].y - 7,
                (k == g_app.target_cls) ? rgb(22, 163, 74) : rgb(51, 65, 85));
        }
    }
    gfx_set_clip(NULL);
}

static void draw_header(void) {
    char buf[160];
    gfx_fill_rect(0, 0, g_app.win_w, 46, rgb(24, 32, 48));

    draw_btn_c(&g_app.rc_btns[BTN_EDU], g_app.edu_mode ? "[✓] 教育モード" : "[ ] 教育モード",
        g_app.edu_mode ? rgb(245, 158, 11) : rgb(51, 65, 85),
        g_app.edu_mode ? rgb(17, 24, 39) : rgb(241, 245, 249), rgb(251, 191, 36), 3);

    draw_std_btn(&g_app.rc_btns[BTN_AUTO], g_app.auto_train ? "自動学習:ON" : "自動学習:OFF", g_app.auto_train, 3);
    draw_std_btn(&g_app.rc_btns[BTN_EPOCH], "10エポック学習", 0, 2);
    snprintf(buf, sizeof(buf), "学習率 %.2f", g_app.lr);
    draw_std_btn(&g_app.rc_btns[BTN_LR], buf, 0, 1);
    draw_std_btn(&g_app.rc_btns[BTN_RESET], "初期化", 0, 2);

    draw_btn_c(&g_app.rc_btns[BTN_SAVE], "重み保存", rgb(13, 148, 136), rgb(255,255,255), rgb(15, 118, 110), 3);
    draw_btn_c(&g_app.rc_btns[BTN_LOAD], "重み読込", rgb(13, 148, 136), rgb(255,255,255), rgb(15, 118, 110), 3);
    draw_btn_c(&g_app.rc_btns[BTN_OPEN3D], "3Dグラフ", rgb(124, 58, 237), rgb(255,255,255), rgb(109, 40, 217), 3);

    snprintf(buf, sizeof(buf), "Loss = %.4f  |  更新 = %d", g_app.net.loss, g_app.step_count);
    gfx_draw_text(3, buf, 850, 14, rgb(226, 232, 240));
}

static void draw_left_panel(void) {
    RectI p = { 10, 52, 294, g_app.win_h - 62 };
    int r, c, k, best_k = 0;
    double best_y = -1.0;
    char buf[64];

    draw_box_c(&p, rgb(255,255,255), rgb(203,213,225), 1);
    gfx_draw_text(4, "1. 16×16 手書きキャンバス", 20, 58, rgb(15, 23, 42));

    for (r = 0; r < 16; r++) for (c = 0; c < 16; c++) {
        unsigned char g = (unsigned char)((1.0 - g_app.input_x[r * 16 + c]) * 255.0);
        RectI cr = { g_app.rc_canvas.x + c * 16, g_app.rc_canvas.y + r * 16, 16, 16 };
        draw_box_c(&cr, rgb(g, g, g), rgb(203, 213, 225), 1);
    }
    /* 選択中の入力ノードXを黄色枠で強調 */
    {
        int sr = g_app.sel_input_p / 16, sc = g_app.sel_input_p % 16;
        gfx_draw_rect(g_app.rc_canvas.x + sc * 16, g_app.rc_canvas.y + sr * 16, 16, 16, rgb(245, 158, 11), 2);
        snprintf(buf, sizeof(buf), "選択入力: X%d (行%d,列%d) = %.2f", g_app.sel_input_p, sr, sc, g_app.input_x[g_app.sel_input_p]);
        gfx_draw_text(0, buf, 46, 340, rgb(180, 83, 9));
    }

    draw_std_btn(&g_app.rc_btns[BTN_CLEAR], "クリア", 0, 1);
    draw_std_btn(&g_app.rc_btns[BTN_ERASER], g_app.eraser_mode ? "操作:消しゴム" : "操作:描く(左)", g_app.eraser_mode, 1);
    draw_std_btn(&g_app.rc_btns[BTN_BRUSH], g_app.soft_brush ? "ペン:ソフト" : "ペン:くっきり", g_app.soft_brush, 1);

    gfx_draw_text(1, "サンプル数字読み込み:", 20, 386, rgb(71, 85, 105));
    for (k = 0; k < 10; k++) { snprintf(buf, sizeof(buf), "%d", k); draw_std_btn(&g_app.rc_btns[BTN_PAT_0 + k], buf, 0, 3); }
    gfx_draw_text(1, "正解ラベル (Target) 指定:", 20, 454, rgb(71, 85, 105));
    for (k = 0; k < 10; k++) { snprintf(buf, sizeof(buf), "%d", k); draw_std_btn(&g_app.rc_btns[BTN_TGT_0 + k], buf, g_app.target_cls == k, 3); }

    for (k = 0; k < NUM_OUT; k++) if (g_app.net.a[g_app.net.L][k] > best_y) { best_y = g_app.net.a[g_app.net.L][k]; best_k = k; }
    snprintf(buf, sizeof(buf), "出力層の予測確信度 (予想: %d)", best_k);
    gfx_draw_text(3, buf, 20, 522, rgb(15, 23, 42));

    for (k = 0; k < NUM_OUT; k++) {
        int by = 544 + k * 20;
        double y = g_app.net.a[g_app.net.L][k];
        int is_b = (k == best_k);
        RectI bg = { 42, by + 2, 190, 13 };
        snprintf(buf, sizeof(buf), "%d:", k);
        gfx_draw_text(is_b ? 3 : 1, buf, 20, by, is_b ? rgb(29, 78, 216) : rgb(51, 65, 85));
        draw_box_c(&bg, rgb(226, 232, 240), rgb(203, 213, 225), 1);
        {
            int fw = (int)(188 * clamp_d(y, 0.0, 1.0));
            if (fw > 0) gfx_fill_rect(43, by + 3, fw, 11, is_b ? rgb(37, 99, 235) : (k == g_app.target_cls ? rgb(22, 163, 74) : rgb(100, 116, 139)));
        }
        snprintf(buf, sizeof(buf), "%5.1f%%", y * 100.0);
        gfx_draw_text(is_b ? 3 : 1, buf, 238, by, is_b ? rgb(29, 78, 216) : rgb(51, 65, 85));
    }
}

static void draw_center_panel(void) {
    int mid_x = 314, mid_w = g_app.rc_graph.x - mid_x - 10;
    int sub_y = g_app.rc_act.y - 24;
    RectI p_top = { mid_x, 52, mid_w, sub_y - 58 };
    RectI p_sub = { mid_x, sub_y, mid_w, g_app.win_h - sub_y - 10 };
    int i, r, c;
    char buf[128];

    draw_box_c(&p_top, rgb(255,255,255), rgb(203,213,225), 1);
    snprintf(buf, sizeof(buf), "2. ネットワーク可視化 (隠れ層数: %d層)", g_app.num_hidden);
    gfx_draw_text(4, buf, mid_x + 10, 58, rgb(15, 23, 42));
    draw_std_btn(&g_app.rc_btns[BTN_BIGNET], "🔍 大きく表示", 1, 1);

    /* 隠れ層調整 */
    gfx_draw_text(1, "隠れ層の数:", mid_x + 12, 91, rgb(51, 65, 85));
    draw_std_btn(&g_app.rc_btns[BTN_L_DEC], "-", 0, 3);
    snprintf(buf, sizeof(buf), "%d層", g_app.num_hidden);
    gfx_draw_text(3, buf, mid_x + 128, 91, rgb(15, 23, 42));
    draw_std_btn(&g_app.rc_btns[BTN_L_INC], "+", 0, 3);

    for (i = 0; i < g_app.num_hidden; i++) {
        int cx = mid_x + 10 + i * 130, cy = 114;
        RectI chip = { cx, cy, 127, 22 };
        draw_box_c(&chip, (g_app.sel_layer == i + 1) ? rgb(254, 243, 199) : rgb(248, 250, 252),
            (g_app.sel_layer == i + 1) ? rgb(245, 158, 11) : rgb(203, 213, 225), 1);
        snprintf(buf, sizeof(buf), "隠%d:", i + 1);
        gfx_draw_text(0, buf, cx + 4, cy + 4, rgb(15, 23, 42));
        draw_std_btn(&g_app.rc_btns[BTN_HC0_DEC + i * 3], "-", 0, 0);
        snprintf(buf, sizeof(buf), "%2d", g_app.hcfg[i].size);
        gfx_draw_text(1, buf, cx + 58, cy + 3, rgb(15, 23, 42));
        draw_std_btn(&g_app.rc_btns[BTN_HC0_INC + i * 3], "+", 0, 0);
        {
            const char* an = (g_app.hcfg[i].act == ACT_RELU) ? "ReL" : (g_app.hcfg[i].act == ACT_TANH ? "Tnh" : "Sig");
            draw_std_btn(&g_app.rc_btns[BTN_HC0_ACT + i * 3], an, 0, 0);
        }
    }

    draw_network_area(&g_app.rc_net, 0);

    /* 下部: 活性化関数のグラフ + 微分のグラフ (完全分離) + AIの目 */
    draw_box_c(&p_sub, rgb(255,255,255), rgb(203,213,225), 1);
    {
        NeuralNet* nn = &g_app.net;
        int l = g_app.sel_layer, idx = g_app.sel_i;
        ActType act = nn->acts[l];
        double z_cur = nn->z[l][idx], a_cur = nn->a[l][idx];
        double d_cur = act_deriv(z_cur, a_cur, act);
        RectI ra = g_app.rc_act, rd = g_app.rc_deriv;

        /* 活性化関数 */
        snprintf(buf, sizeof(buf), "活性化関数 (%s)", ACT_NAMES[act]);
        gfx_draw_text(3, buf, ra.x, ra.y - 18, rgb(30, 64, 175));
        draw_box_c(&ra, rgb(248, 250, 252), rgb(148, 163, 184), 1);
        {
            double ymn = (act == ACT_TANH) ? -1.15 : -0.12, ymx = (act == ACT_RELU) ? 4.0 : 1.15;
            int s, px0 = 0, py0 = 0;
            int x0 = ra.x + ra.w / 2, y0 = ra.y + ra.h - (int)((0.0 - ymn) / (ymx - ymn) * ra.h);
            gfx_draw_line(x0, ra.y, x0, ra.y + ra.h, 1, rgb(203, 213, 225));
            gfx_draw_line(ra.x, y0, ra.x + ra.w, y0, 1, rgb(203, 213, 225));
            for (s = 0; s <= 50; s++) {
                double z = -5.0 + (10.0 * s) / 50.0, v = act_fn(z, act);
                int px = ra.x + (int)(((z + 5.0) / 10.0) * ra.w);
                int py = ra.y + ra.h - (int)(clamp_d((v - ymn) / (ymx - ymn), 0.0, 1.0) * ra.h);
                if (s > 0) gfx_draw_line(px0, py0, px, py, 2, rgb(37, 99, 235));
                px0 = px; py0 = py;
            }
            {
                int cx = ra.x + (int)(((clamp_d(z_cur, -5.0, 5.0) + 5.0) / 10.0) * ra.w);
                int cy = ra.y + ra.h - (int)(clamp_d((a_cur - ymn) / (ymx - ymn), 0.0, 1.0) * ra.h);
                gfx_fill_circle(cx, cy, 4, rgb(220, 38, 38), rgb(153, 27, 27), 1);
            }
        }
        snprintf(buf, sizeof(buf), "入力=%.2f -> 出力=%.2f", z_cur, a_cur);
        gfx_draw_text(0, buf, ra.x, ra.y + ra.h + 5, rgb(30, 64, 175));

        /* 微分のグラフ */
        gfx_draw_text(3, "微分のグラフ (傾き)", rd.x, rd.y - 18, rgb(21, 128, 61));
        draw_box_c(&rd, rgb(248, 250, 252), rgb(148, 163, 184), 1);
        {
            double ymn = -0.05, ymx = (act == ACT_SIGMOID) ? 0.32 : 1.18;
            int s, px0 = 0, py0 = 0;
            int x0 = rd.x + rd.w / 2, y0 = rd.y + rd.h - (int)((0.0 - ymn) / (ymx - ymn) * rd.h);
            gfx_draw_line(x0, rd.y, x0, rd.y + rd.h, 1, rgb(203, 213, 225));
            gfx_draw_line(rd.x, y0, rd.x + rd.w, y0, 1, rgb(203, 213, 225));
            for (s = 0; s <= 60; s++) {
                double z = -5.0 + (10.0 * s) / 60.0, a = act_fn(z, act), dv = act_deriv(z, a, act);
                int px = rd.x + (int)(((z + 5.0) / 10.0) * rd.w);
                int py = rd.y + rd.h - (int)(clamp_d((dv - ymn) / (ymx - ymn), 0.0, 1.0) * rd.h);
                if (s > 0) gfx_draw_line(px0, py0, px, py, 2, rgb(22, 163, 74));
                px0 = px; py0 = py;
            }
            {
                int cx = rd.x + (int)(((clamp_d(z_cur, -5.0, 5.0) + 5.0) / 10.0) * rd.w);
                int cy = rd.y + rd.h - (int)(clamp_d((d_cur - ymn) / (ymx - ymn), 0.0, 1.0) * rd.h);
                gfx_fill_circle(cx, cy, 4, rgb(220, 38, 38), rgb(153, 27, 27), 1);
            }
        }
        snprintf(buf, sizeof(buf), "いまの傾き = %.3f", d_cur);
        gfx_draw_text(0, buf, rd.x, rd.y + rd.h + 5, rgb(21, 128, 61));

        /* AIの目 */
        {
            int target_n = (g_app.sel_layer == 1) ? g_app.sel_i : 0;
            snprintf(buf, sizeof(buf), (nn->L == 1) ? "O%dの目" : "隠1 H%dの目", target_n);
            gfx_draw_text(1, buf, g_app.rc_eye.x, g_app.rc_eye.y - 16, rgb(15, 23, 42));
            for (r = 0; r < 16; r++) for (c = 0; c < 16; c++) {
                gfx_fill_rect(g_app.rc_eye.x + c * 5, g_app.rc_eye.y + r * 5, 5, 5, heat_color(nn->W[1][target_n][r * 16 + c]));
            }
            gfx_draw_rect(g_app.rc_eye.x, g_app.rc_eye.y, 80, 80, rgb(148, 163, 184), 1);
        }
    }
}

static int draw_card_lines(int x, int y, int w, ColRGB bg, ColRGB bd, const char* head, ColRGB hc, int fh, const char** lines, int nlines, ColRGB bc, int fb) {
    int lh = gfx_line_h(fh) + 2, lb = gfx_line_h(fb) + 2, i;
    int total_h = 12 + lh + nlines * lb;
    RectI card = { x, y, w, total_h };
    draw_box_c(&card, bg, bd, 1);
    gfx_draw_text(fh, head, x + 10, y + 6, hc);
    for (i = 0; i < nlines; i++) gfx_draw_text(fb, lines[i], x + 10, y + 8 + lh + i * lb, bc);
    return y + total_h + 7;
}

static void draw_right_panel(void) {
    int rx = g_app.rc_graph.x, rw = g_app.rc_graph.w, top_bot = g_app.rc_graph.y - 8;
    RectI p = { rx, 52, rw, top_bot - 52 };
    NeuralNet* nn = &g_app.net;
    int l = g_app.sel_layer, ii = g_app.sel_i, jj = g_app.sel_j;
    char post_n[24], pre_n[24], buf[128];
    int cy, fh = g_app.edu_mode ? 6 : 4, fb = g_app.edu_mode ? 5 : 1;

    draw_box_c(&p, rgb(255,255,255), rgb(203,213,225), 1);
    gfx_set_clip(&p);
    gfx_draw_text(fh, "3. 重み手動編集 & 学習のようす", rx + 12, 58, rgb(15, 23, 42));

    layer_node_name(l, ii, post_n, sizeof(post_n));
    layer_node_name(l - 1, jj, pre_n, sizeof(pre_n));
    snprintf(buf, sizeof(buf), "重み W[%s<-%s]", post_n, pre_n);
    gfx_draw_text(1, buf, rx + 12, 86, rgb(51, 65, 85));
    snprintf(buf, sizeof(buf), "バイアス b[%s]", post_n);
    gfx_draw_text(1, buf, rx + 12, 114, rgb(51, 65, 85));

    {
        int ex = rx + 144, ew = 72, bx = ex + ew + 4;
        set_rect(&g_app.rc_edit_w, ex, 84, ew, 22);
        set_rect(&g_app.rc_btns[BTN_W_APPLY], bx,      84, 42, 22);
        set_rect(&g_app.rc_btns[BTN_W_DEC],   bx + 45, 84, 28, 22);
        set_rect(&g_app.rc_btns[BTN_W_INC],   bx + 76, 84, 28, 22);

        set_rect(&g_app.rc_edit_b, ex, 112, ew, 22);
        set_rect(&g_app.rc_btns[BTN_B_APPLY], bx,      112, 42, 22);
        set_rect(&g_app.rc_btns[BTN_B_DEC],   bx + 45, 112, 28, 22);
        set_rect(&g_app.rc_btns[BTN_B_INC],   bx + 76, 112, 28, 22);

        set_rect(&g_app.rc_btns[BTN_STEP], bx + 110, 84, rw - (bx + 110 - rx) - 10, 50);
    }

    draw_box_c(&g_app.rc_edit_w, rgb(255,255,255), g_app.active_edit==1 ? rgb(37,99,235) : rgb(148,163,184), g_app.active_edit==1 ? 2 : 1);
    gfx_draw_text(1, g_app.edit_w, g_app.rc_edit_w.x + 5, g_app.rc_edit_w.y + 3, rgb(15, 23, 42));
    draw_box_c(&g_app.rc_edit_b, rgb(255,255,255), g_app.active_edit==2 ? rgb(37,99,235) : rgb(148,163,184), g_app.active_edit==2 ? 2 : 1);
    gfx_draw_text(1, g_app.edit_b, g_app.rc_edit_b.x + 5, g_app.rc_edit_b.y + 3, rgb(15, 23, 42));

    draw_std_btn(&g_app.rc_btns[BTN_W_APPLY], "適用", 0, 0);
    draw_std_btn(&g_app.rc_btns[BTN_W_DEC],   "-",    0, 3);
    draw_std_btn(&g_app.rc_btns[BTN_W_INC],   "+",    0, 3);
    draw_std_btn(&g_app.rc_btns[BTN_B_APPLY], "適用", 0, 0);
    draw_std_btn(&g_app.rc_btns[BTN_B_DEC],   "-",    0, 3);
    draw_std_btn(&g_app.rc_btns[BTN_B_INC],   "+",    0, 3);
    draw_btn_c(&g_app.rc_btns[BTN_STEP], "1ステップ学習", rgb(22,163,74), rgb(255,255,255), rgb(21,128,61), 3);

    cy = 144;
    if (g_app.edu_mode) {
        const char* elines[3] = {
            "AIは重みを動かしたら誤差が減る方向を自動で探します。",
            "上の「3Dグラフ」を押すと今の重みと誤差がどの坂にいるか",
            "立体で見られます！（青い谷底が正解に近い場所です）"
        };
        cy = draw_card_lines(rx + 10, cy, rw - 20, rgb(254, 243, 199), rgb(245, 158, 11),
            "【学習のしくみ（坂道を下るイメージ）】", rgb(146, 64, 14), 3, elines, 3, rgb(120, 53, 15), fb);
    }

    {
        double w = nn->W[l][ii][jj], ap = nn->a[l - 1][jj], z = nn->z[l][ii], a = nn->a[l][ii], gw = nn->dW[l][ii][jj];
        double wn = clamp_d(w - g_app.lr * clamp_d(gw, -4.0, 4.0), -10.0, 10.0), delta = wn - w;
        char c1a[128], c1b[128], c1h[96], c2a[128], c2b[128], c2h[96], c3a[128], c3b[128];
        const char* L1[2] = { c1a, c1b };
        const char* L2[2] = { c2a, c2b };
        const char* L3[2] = { c3a, c3b };

        snprintf(c1h, sizeof(c1h), "① 今の信号の流れ [%s <- %s]", post_n, pre_n);
        snprintf(c1a, sizeof(c1a), "前の値(%.3f) × 重み(%.3f) = %+.3f", ap, w, ap * w);
        snprintf(c1b, sizeof(c1b), "合計 z = %.3f -> %s後 = %.4f", z, ACT_NAMES[nn->acts[l]], a);
        cy = draw_card_lines(rx + 10, cy, rw - 20, rgb(239, 246, 255), rgb(147, 197, 253), c1h, rgb(30, 64, 175), 3, L1, 2, rgb(15, 23, 42), fb);

        snprintf(c2h, sizeof(c2h), "② いまの誤差 (Loss) [正解=%d]", g_app.target_cls);
        snprintf(c2a, sizeof(c2a), "全体の誤差 Loss = %.4f (0に近づくほど正解)", nn->loss);
        if (l == nn->L) snprintf(c2b, sizeof(c2b), "ノード %s: 目標 %.1f / 出力 %.3f", post_n, g_app.target_vec[ii], a);
        else snprintf(c2b, sizeof(c2b), "※重みや正解ラベルを変えるとリアルタイム変化");
        cy = draw_card_lines(rx + 10, cy, rw - 20, rgb(248, 250, 252), rgb(203, 213, 225), c2h, rgb(51, 65, 85), 3, L2, 2, rgb(15, 23, 42), fb);

        snprintf(c3a, sizeof(c3a), "今の重み %.4f -> 次の重み %.4f", w, wn);
        if (fabs(delta) < 1e-5) snprintf(c3b, sizeof(c3b), "ほぼ動かない状態です。");
        else if (delta > 0.0) snprintf(c3b, sizeof(c3b), "誤差を下げるため +%.4f 増やします。", delta);
        else snprintf(c3b, sizeof(c3b), "誤差を下げるため %.4f 減らします。", delta);
        draw_card_lines(rx + 10, cy, rw - 20, rgb(240, 253, 244), rgb(134, 239, 172), "③ 1ステップ学習での重み w の変化", rgb(21, 128, 61), 3, L3, 2, rgb(15, 23, 42), fb);
    }
    gfx_set_clip(NULL);

    /* 4. Lossグラフ */
    {
        RectI g = g_app.rc_graph, plot = { g.x + 46, g.y + 30, g.w - 60, g.h - 44 };
        double max_l = 0.5;
        int i, px0 = 0, py0 = 0;
        draw_box_c(&g, rgb(255,255,255), rgb(203,213,225), 1);
        snprintf(buf, sizeof(buf), "4. 誤差 (Loss) の推移グラフ [現在: %.4f]", nn->loss);
        gfx_draw_text(3, buf, g.x + 12, g.y + 6, rgb(15, 23, 42));
        draw_std_btn(&g_app.rc_btns[BTN_CLR_GRAPH], "履歴クリア", 0, 0);
        draw_box_c(&plot, rgb(248,250,252), rgb(148,163,184), 1);

        for (i = 0; i < g_app.loss_cnt; i++) if (g_app.loss_hist[i] > max_l) max_l = g_app.loss_hist[i];
        max_l *= 1.1;
        for (i = 0; i <= 4; i++) {
            int gy = plot.y + plot.h - (i * plot.h) / 4;
            gfx_draw_line(plot.x, gy, plot.x + plot.w, gy, 1, rgb(203, 213, 225));
            snprintf(buf, sizeof(buf), "%.2f", (max_l * i) / 4.0);
            gfx_draw_text(0, buf, g.x + 6, gy - 6, rgb(100, 116, 139));
        }
        if (g_app.loss_cnt == 1) {
            int py = plot.y + plot.h - (int)(clamp_d(g_app.loss_hist[0] / max_l, 0.0, 1.0) * plot.h);
            gfx_fill_circle(plot.x + 8, py, 4, rgb(220, 38, 38), rgb(153, 27, 27), 1);
        } else if (g_app.loss_cnt >= 2) {
            for (i = 0; i < g_app.loss_cnt; i++) {
                int px = plot.x + (i * plot.w) / (g_app.loss_cnt - 1);
                int py = plot.y + plot.h - (int)(clamp_d(g_app.loss_hist[i] / max_l, 0.0, 1.0) * plot.h);
                if (i > 0) gfx_draw_line(px0, py0, px, py, 2, rgb(220, 38, 38));
                px0 = px; py0 = py;
            }
            gfx_fill_circle(px0, py0, 3, rgb(220, 38, 38), rgb(153, 27, 27), 1);
        }
    }
}

/* =========================================================================
 * 3D 損失曲面グラフ (モーダル時のみ計算・描画)
 * ========================================================================= */
static double eval_loss_at_wb(double w_test, double b_test) {
    NeuralNet* nn = &g_app.net;
    int l = g_app.sel_layer, ii = g_app.sel_i, jj = g_app.sel_j, ll, i, j, k;
    double tmp_a[MAX_LAYERS + 1][MAX_POST];
    double z_base = nn->z[l][ii] - nn->W[l][ii][jj] * nn->a[l - 1][jj] - nn->b[l][ii];
    double loss = 0.0, eps = 1e-7;

    for (ll = 1; ll <= nn->L; ll++) for (i = 0; i < nn->sizes[ll]; i++) tmp_a[ll][i] = nn->a[ll][i];
    tmp_a[l][ii] = act_fn(z_base + w_test * nn->a[l - 1][jj] + b_test, nn->acts[l]);

    for (ll = l + 1; ll <= nn->L; ll++) {
        for (i = 0; i < nn->sizes[ll]; i++) {
            double s = nn->b[ll][i];
            for (j = 0; j < nn->sizes[ll - 1]; j++) s += nn->W[ll][i][j] * tmp_a[ll - 1][j];
            tmp_a[ll][i] = act_fn(s, nn->acts[ll]);
        }
    }
    for (k = 0; k < NUM_OUT; k++) {
        double yk = clamp_d(tmp_a[nn->L][k], eps, 1.0 - eps);
        loss += -(g_app.target_vec[k] * log(yk) + (1.0 - g_app.target_vec[k]) * log(1.0 - yk));
    }
    return loss;
}

typedef struct { Pt2I p[4]; double depth, ratio; } Quad3D;
static int cmp_quad3d(const void* a, const void* b) {
    double da = ((const Quad3D*)a)->depth, db = ((const Quad3D*)b)->depth;
    return (da < db) ? -1 : (da > db ? 1 : 0);
}
static Pt2I proj3d(double x, double y, double z, int cx, int cy, double scale, double* out_d) {
    double cy1 = cos(g_app.rot_y), sy1 = sin(g_app.rot_y);
    double x1 = x * cy1 - y * sy1, y1 = x * sy1 + y * cy1;
    double cx1 = cos(g_app.rot_x), sx1 = sin(g_app.rot_x);
    double y2 = y1 * cx1 - z * sx1, z2 = y1 * sx1 + z * cx1;
    Pt2I pt = { cx + (int)(x1 * scale), cy - (int)(z2 * scale) };
    if (out_d) *out_d = y2;
    return pt;
}

static void draw_modals(void) {
    if (g_app.modal == MODAL_NONE) return;
    draw_box_c(&g_app.rc_modal_box, rgb(255,255,255), rgb(51,65,85), 2);

    if (g_app.modal == MODAL_BIGNET) {
        char buf[128], pn[24], prn[24];
        gfx_draw_text(4, "ネットワーク拡大表示 (ノードや線をクリックして選択できます)", g_app.rc_modal_box.x + 14, g_app.rc_modal_box.y + 12, rgb(15,23,42));
        draw_btn_c(&g_app.rc_btns[BTN_M_STEP], "1ステップ学習", rgb(22,163,74), rgb(255,255,255), rgb(21,128,61), 3);
        draw_std_btn(&g_app.rc_btns[BTN_M_AUTO], g_app.auto_train ? "自動学習:ON" : "自動学習:OFF", g_app.auto_train, 3);
        draw_std_btn(&g_app.rc_btns[BTN_M_CLOSE], "閉じる", 0, 3);
        draw_box_c(&g_app.rc_modal_canvas, rgb(255,255,255), rgb(203,213,225), 1);
        draw_network_area(&g_app.rc_modal_canvas, 1);

        layer_node_name(g_app.sel_layer, g_app.sel_i, pn, sizeof(pn));
        layer_node_name(g_app.sel_layer - 1, g_app.sel_j, prn, sizeof(prn));
        snprintf(buf, sizeof(buf), "選択中: W[%s<-%s] = %.4f  |  b[%s] = %.4f  |  Loss = %.4f",
            pn, prn, g_app.net.W[g_app.sel_layer][g_app.sel_i][g_app.sel_j], pn, g_app.net.b[g_app.sel_layer][g_app.sel_i], g_app.net.loss);
        gfx_draw_text(3, buf, g_app.rc_modal_box.x + 14, g_app.rc_modal_box.y + g_app.rc_modal_box.h - 24, rgb(30, 64, 175));
    } else if (g_app.modal == MODAL_3D) {
        RectI c = g_app.rc_modal_canvas;
        NeuralNet* nn = &g_app.net;
        int l = g_app.sel_layer, ii = g_app.sel_i, jj = g_app.sel_j, gw, gb, qcnt = 0;
        double w_cur = nn->W[l][ii][jj], b_cur = nn->b[l][ii], span = 3.0;
        double grid_l[15][15], min_l = 1e9, max_l = -1e9, l_range;
        Quad3D quads[14 * 14];
        int cx = c.x + c.w / 2, cy = c.y + (int)(c.h * 0.56);
        double scale = 170.0;
        char buf[160];

        gfx_draw_text(4, "3次元グラフ：重み(w)・バイアス(b) と 誤差(Loss) の地形", g_app.rc_modal_box.x + 14, g_app.rc_modal_box.y + 12, rgb(15,23,42));
        gfx_draw_text(1, "ドラッグで360度回転できます！ 青い低い場所(谷底)が正解に近い状態です。", g_app.rc_modal_box.x + 14, g_app.rc_modal_box.y + 42, rgb(71,85,105));
        draw_btn_c(&g_app.rc_btns[BTN_M_STEP], "1ステップ学習(谷へ)", rgb(22,163,74), rgb(255,255,255), rgb(21,128,61), 1);
        draw_std_btn(&g_app.rc_btns[BTN_M_CLOSE], "閉じる", 0, 3);

        gfx_fill_rect(c.x, c.y, c.w, c.h, rgb(15, 23, 42));
        gfx_set_clip(&c);
        for (gw = 0; gw <= 14; gw++) for (gb = 0; gb <= 14; gb++) {
            double v = eval_loss_at_wb(w_cur - span + (2.0 * span * gw) / 14.0, b_cur - span + (2.0 * span * gb) / 14.0);
            grid_l[gw][gb] = v;
            if (v < min_l) min_l = v;
            if (v > max_l) max_l = v;
        }
        l_range = (max_l - min_l < 0.5) ? 0.5 : (max_l - min_l);

        for (gw = 0; gw < 14; gw++) for (gb = 0; gb < 14; gb++) {
            double d0, d1, d2, d3;
            double avg = (grid_l[gw][gb] + grid_l[gw+1][gb] + grid_l[gw+1][gb+1] + grid_l[gw][gb+1]) * 0.25;
            Quad3D q;
            q.p[0] = proj3d((gw/14.0)*2-1, (gb/14.0)*2-1, ((grid_l[gw][gb]-min_l)/l_range)*1.4-0.5, cx, cy, scale, &d0);
            q.p[1] = proj3d(((gw+1)/14.0)*2-1, (gb/14.0)*2-1, ((grid_l[gw+1][gb]-min_l)/l_range)*1.4-0.5, cx, cy, scale, &d1);
            q.p[2] = proj3d(((gw+1)/14.0)*2-1, ((gb+1)/14.0)*2-1, ((grid_l[gw+1][gb+1]-min_l)/l_range)*1.4-0.5, cx, cy, scale, &d2);
            q.p[3] = proj3d((gw/14.0)*2-1, ((gb+1)/14.0)*2-1, ((grid_l[gw][gb+1]-min_l)/l_range)*1.4-0.5, cx, cy, scale, &d3);
            q.depth = (d0 + d1 + d2 + d3) * 0.25;
            q.ratio = clamp_d((avg - min_l) / l_range, 0.0, 1.0);
            quads[qcnt++] = q;
        }
        qsort(quads, qcnt, sizeof(Quad3D), cmp_quad3d);
        for (gw = 0; gw < qcnt; gw++) {
            double t = quads[gw].ratio;
            unsigned char r = t < 0.5 ? (unsigned char)(t * 2 * 230) : 230;
            unsigned char g = t < 0.5 ? (unsigned char)(130 + t * 200) : (unsigned char)(230 - (t - 0.5) * 2 * 180);
            unsigned char b = t < 0.5 ? (unsigned char)(245 - t * 2 * 200) : 45;
            gfx_fill_poly4(quads[gw].p, rgb(r, g, b), rgb(30, 41, 59));
        }

        /* 軸ラベル & 現在点 & 矢印 */
        {
            Pt2I aw = proj3d(1.15, -1.05, -0.5, cx, cy, scale, NULL);
            Pt2I ab = proj3d(-1.05, 1.15, -0.5, cx, cy, scale, NULL);
            Pt2I al = proj3d(-1.05, -1.05, 1.05, cx, cy, scale, NULL);
            Pt2I pc = proj3d(0.0, 0.0, ((nn->loss - min_l) / l_range) * 1.4 - 0.5, cx, cy, scale, NULL);
            double dw = nn->dW[l][ii][jj], db = nn->db[l][ii], glen = hypot(dw, db);
            gfx_draw_text(1, "w (重み)->", aw.x, aw.y, rgb(148, 163, 184));
            gfx_draw_text(1, "b (バイアス)->", ab.x, ab.y, rgb(148, 163, 184));
            gfx_draw_text(1, "Loss (誤差)", al.x, al.y, rgb(148, 163, 184));
            if (glen > 1e-4) {
                double sc = 0.45 / (glen > 0.3 ? glen : 0.3);
                double nx = clamp_d(-dw * sc, -0.8, 0.8), ny = clamp_d(-db * sc, -0.8, 0.8);
                double nl = eval_loss_at_wb(w_cur + nx * span, b_cur + ny * span);
                Pt2I pn = proj3d(nx, ny, ((nl - min_l) / l_range) * 1.4 - 0.46, cx, cy, scale, NULL);
                gfx_draw_line(pc.x, pc.y, pn.x, pn.y, 4, rgb(250, 204, 21));
                gfx_fill_circle(pn.x, pn.y, 5, rgb(250, 204, 21), rgb(202, 138, 4), 1);
            }
            gfx_fill_circle(pc.x, pc.y, 7, rgb(255, 255, 255), rgb(239, 68, 68), 3);
        }
        gfx_set_clip(NULL);
        snprintf(buf, sizeof(buf), "白丸=現在(w=%.3f, b=%.3f, Loss=%.4f) | 黄矢印=誤差が下がる方向 (谷底=%.4f)", w_cur, b_cur, nn->loss, min_l);
        gfx_draw_text(1, buf, g_app.rc_modal_box.x + 14, g_app.rc_modal_box.y + g_app.rc_modal_box.h - 24, rgb(51, 65, 85));
    }
}

static void render_all(void) {
    gfx_fill_rect(0, 0, g_app.win_w, g_app.win_h, rgb(241, 245, 249));
    draw_header();
    draw_left_panel();
    draw_center_panel();
    draw_right_panel();
    draw_modals();
    if (g_app.toast_ticks > 0) {
        RectI tr = { g_app.win_w / 2 - 210, g_app.win_h - 46, 420, 32 };
        draw_box_c(&tr, rgb(15, 23, 42), rgb(56, 189, 248), 2);
        gfx_draw_text_center(3, g_app.toast, &tr, rgb(248, 250, 252));
    }
}

/* =========================================================================
 * 共通入力・イベントハンドラ
 * ========================================================================= */
static void paint_canvas(int px, int py, int erase) {
    int c = (px - g_app.rc_canvas.x) / 16, r = (py - g_app.rc_canvas.y) / 16;
    if (r < 0 || r >= 16 || c < 0 || c >= 16) return;
    if (erase) {
        g_app.input_x[r * 16 + c] = 0.0;
        if (g_app.soft_brush) {
            int dr, dc;
            for (dr = -1; dr <= 1; dr++) for (dc = -1; dc <= 1; dc++) {
                if (r+dr>=0 && r+dr<16 && c+dc>=0 && c+dc<16)
                    g_app.input_x[(r+dr)*16+(c+dc)] = clamp_d(g_app.input_x[(r+dr)*16+(c+dc)] - 0.35, 0.0, 1.0);
            }
        }
    } else if (g_app.soft_brush) {
        int dr, dc;
        g_app.input_x[r * 16 + c] = clamp_d(g_app.input_x[r * 16 + c] + 0.55, 0.0, 1.0);
        for (dr = -1; dr <= 1; dr++) for (dc = -1; dc <= 1; dc++) {
            if ((dr || dc) && r+dr>=0 && r+dr<16 && c+dc>=0 && c+dc<16)
                g_app.input_x[(r+dr)*16+(c+dc)] = clamp_d(g_app.input_x[(r+dr)*16+(c+dc)] + ((dr==0||dc==0)?0.20:0.08), 0.0, 1.0);
        }
    } else g_app.input_x[r * 16 + c] = 1.0;
    nn_forward(); nn_backward();
}

static double train_one_epoch(void) {
    int d; double s = 0.0;
    for (d = 0; d < 10; d++) { load_digit(d, 1); s += g_app.net.loss; nn_update(); g_app.step_count++; }
    return s / 10.0;
}

static void click_net_area(const RectI* area, int x, int y, int is_big) {
    NeuralNet* nn = &g_app.net;
    static Pt2I pos[MAX_LAYERS + 1][NUM_IN];
    int l, i, j, hit_r = is_big ? 24 : 16;
    double best_d = is_big ? 10.0 : 7.0;
    int bl = -1, bi = -1, bj = -1;

    compute_net_positions(area, pos);
    if (abs(x - pos[0][0].x) <= (is_big ? 18 : 14) && y >= pos[0][0].y - 6 && y <= pos[0][NUM_IN-1].y + 6) {
        double t = clamp_d((double)(y - pos[0][0].y) / (double)(pos[0][NUM_IN-1].y - pos[0][0].y), 0.0, 1.0);
        g_app.sel_input_p = (int)(t * (NUM_IN - 1) + 0.5);
        g_app.sel_layer = 1; g_app.sel_j = g_app.sel_input_p; g_app.sel_mode = 0;
        g_app.sel_i = clamp_i(g_app.sel_i, 0, nn->sizes[1] - 1);
        sync_edits(); return;
    }
    for (l = 1; l <= nn->L; l++) for (i = 0; i < nn->sizes[l]; i++) {
        int dx = x - pos[l][i].x, dy = y - pos[l][i].y;
        if (dx*dx + dy*dy <= hit_r * hit_r) {
            g_app.sel_layer = l; g_app.sel_i = i; g_app.sel_mode = 1;
            g_app.sel_j = clamp_i(g_app.sel_j, 0, nn->sizes[l - 1] - 1);
            if (l == 1) g_app.sel_input_p = g_app.sel_j;
            sync_edits(); return;
        }
    }
    for (l = 1; l <= nn->L; l++) for (i = 0; i < nn->sizes[l]; i++) for (j = 0; j < nn->sizes[l - 1]; j++) {
        double dx, dy, len2, t, d;
        if (l == 1 && !(nn->a[0][j] > 0.15 && fabs(nn->W[1][i][j]) > 0.16)) continue;
        dx = pos[l][i].x - pos[l-1][j].x; dy = pos[l][i].y - pos[l-1][j].y; len2 = dx*dx + dy*dy;
        t = (len2 < 1e-6) ? 0.0 : clamp_d(((x - pos[l-1][j].x)*dx + (y - pos[l-1][j].y)*dy) / len2, 0.0, 1.0);
        d = hypot(x - (pos[l-1][j].x + t*dx), y - (pos[l-1][j].y + t*dy));
        if (d < best_d) { best_d = d; bl = l; bi = i; bj = j; }
    }
    if (bl >= 1) {
        g_app.sel_layer = bl; g_app.sel_i = bi; g_app.sel_j = bj; g_app.sel_mode = 0;
        if (bl == 1) g_app.sel_input_p = bj;
        sync_edits();
    }
}

static void on_mouse_down(int x, int y, int is_right) {
    int i;
    if (g_app.modal != MODAL_NONE) {
        if (pt_in(x, y, &g_app.rc_btns[BTN_M_CLOSE])) { g_app.modal = MODAL_NONE; compute_layout(g_app.win_w, g_app.win_h); return; }
        if (pt_in(x, y, &g_app.rc_btns[BTN_M_STEP])) {
            nn_forward(); nn_backward(); nn_update(); nn_forward(); nn_backward();
            g_app.step_count++; record_loss(g_app.net.loss); sync_edits(); return;
        }
        if (g_app.modal == MODAL_BIGNET && pt_in(x, y, &g_app.rc_btns[BTN_M_AUTO])) { g_app.auto_train = !g_app.auto_train; return; }
        if (pt_in(x, y, &g_app.rc_modal_canvas)) {
            if (g_app.modal == MODAL_BIGNET) click_net_area(&g_app.rc_modal_canvas, x, y, 1);
            else if (g_app.modal == MODAL_3D) { g_app.dragging_3d = 1; g_app.last_mx = x; g_app.last_my = y; }
        }
        return;
    }

    if (is_right) {
        if (pt_in(x, y, &g_app.rc_canvas)) { g_app.dragging_canvas = 2; paint_canvas(x, y, 1); }
        return;
    }
    if (pt_in(x, y, &g_app.rc_edit_w)) { g_app.active_edit = 1; return; }
    if (pt_in(x, y, &g_app.rc_edit_b)) { g_app.active_edit = 2; return; }
    g_app.active_edit = 0;

    for (i = 0; i < BTN_COUNT; i++) {
        if (i >= BTN_M_CLOSE) continue;
        if (i >= BTN_HC0_DEC && i <= BTN_HC3_ACT && ((i - BTN_HC0_DEC) / 3) >= g_app.num_hidden) continue;
        if (pt_in(x, y, &g_app.rc_btns[i])) {
            switch (i) {
            case BTN_EDU:    g_app.edu_mode = !g_app.edu_mode; compute_layout(g_app.win_w, g_app.win_h); break;
            case BTN_AUTO:   g_app.auto_train = !g_app.auto_train; break;
            case BTN_EPOCH:  { int ep; for (ep = 0; ep < 10; ep++) record_loss(train_one_epoch()); nn_forward(); nn_backward(); sync_edits(); break; }
            case BTN_LR:     g_app.lr_idx = (g_app.lr_idx + 1) % 4; g_app.lr = LR_CHOICES[g_app.lr_idx]; break;
            case BTN_RESET:  build_network(0); nn_forward(); nn_backward(); g_app.step_count = 0; g_app.loss_cnt = 0; record_loss(g_app.net.loss); sync_edits(); break;
            case BTN_SAVE:   save_weights_json(); break;
            case BTN_LOAD:   load_weights_json(); break;
            case BTN_OPEN3D: g_app.modal = MODAL_3D; compute_layout(g_app.win_w, g_app.win_h); break;
            case BTN_BIGNET: g_app.modal = MODAL_BIGNET; compute_layout(g_app.win_w, g_app.win_h); break;
            case BTN_CLEAR:  memset(g_app.input_x, 0, sizeof(g_app.input_x)); nn_forward(); nn_backward(); break;
            case BTN_ERASER: g_app.eraser_mode = !g_app.eraser_mode; break;
            case BTN_BRUSH:  g_app.soft_brush = !g_app.soft_brush; break;
            case BTN_L_DEC:  if (g_app.num_hidden > 0) { g_app.num_hidden--; build_network(1); nn_forward(); nn_backward(); sync_edits(); } break;
            case BTN_L_INC:  if (g_app.num_hidden < MAX_HIDDEN) { g_app.hcfg[g_app.num_hidden].size = 6; g_app.hcfg[g_app.num_hidden].act = ACT_SIGMOID; g_app.num_hidden++; build_network(1); nn_forward(); nn_backward(); sync_edits(); } break;
            case BTN_W_APPLY: apply_edit(0); break;
            case BTN_B_APPLY: apply_edit(1); break;
            case BTN_W_DEC: case BTN_W_INC: case BTN_B_DEC: case BTN_B_INC: {
                int l = g_app.sel_layer, ii = g_app.sel_i, jj = g_app.sel_j;
                if (i == BTN_W_DEC) g_app.net.W[l][ii][jj] = clamp_d(g_app.net.W[l][ii][jj] - 0.1, -10.0, 10.0);
                if (i == BTN_W_INC) g_app.net.W[l][ii][jj] = clamp_d(g_app.net.W[l][ii][jj] + 0.1, -10.0, 10.0);
                if (i == BTN_B_DEC) g_app.net.b[l][ii] = clamp_d(g_app.net.b[l][ii] - 0.1, -10.0, 10.0);
                if (i == BTN_B_INC) g_app.net.b[l][ii] = clamp_d(g_app.net.b[l][ii] + 0.1, -10.0, 10.0);
                nn_forward(); nn_backward(); record_loss(g_app.net.loss); sync_edits(); break;
            }
            case BTN_STEP:
                nn_forward(); nn_backward(); nn_update(); nn_forward(); nn_backward();
                g_app.step_count++; record_loss(g_app.net.loss); sync_edits(); break;
            case BTN_CLR_GRAPH: g_app.loss_cnt = 0; record_loss(g_app.net.loss); break;
            default:
                if (i >= BTN_PAT_0 && i <= BTN_PAT_9) load_digit(i - BTN_PAT_0, 0);
                else if (i >= BTN_TGT_0 && i <= BTN_TGT_9) { set_target(i - BTN_TGT_0); nn_forward(); nn_backward(); }
                else if (i >= BTN_HC0_DEC && i <= BTN_HC3_ACT) {
                    int idx = (i - BTN_HC0_DEC) / 3, sub = (i - BTN_HC0_DEC) % 3;
                    if (sub == 0 && g_app.hcfg[idx].size > 2) g_app.hcfg[idx].size--;
                    if (sub == 1 && g_app.hcfg[idx].size < MAX_HID_NODES) g_app.hcfg[idx].size++;
                    if (sub == 2) g_app.hcfg[idx].act = (ActType)((g_app.hcfg[idx].act + 1) % 3);
                    build_network(1); nn_forward(); nn_backward(); sync_edits();
                }
                break;
            }
            return;
        }
    }
    if (pt_in(x, y, &g_app.rc_canvas)) {
        g_app.dragging_canvas = g_app.eraser_mode ? 2 : 1;
        paint_canvas(x, y, g_app.dragging_canvas == 2);
        return;
    }
    if (pt_in(x, y, &g_app.rc_net)) click_net_area(&g_app.rc_net, x, y, 0);
}

static void on_mouse_move(int x, int y) {
    if (g_app.dragging_canvas) paint_canvas(x, y, g_app.dragging_canvas == 2);
    else if (g_app.dragging_3d) {
        g_app.rot_y += (x - g_app.last_mx) * 0.01;
        g_app.rot_x = clamp_d(g_app.rot_x + (y - g_app.last_my) * 0.01, 0.1, 1.45);
        g_app.last_mx = x; g_app.last_my = y;
    }
}

static void on_char_input(char ch) {
    char* dst; size_t len;
    if (!g_app.active_edit) return;
    dst = (g_app.active_edit == 1) ? g_app.edit_w : g_app.edit_b;
    len = strlen(dst);
    if (ch == '\b') { if (len > 0) dst[len - 1] = '\0'; }
    else if (ch == '\r' || ch == '\n') { apply_edit(g_app.active_edit == 2); g_app.active_edit = 0; }
    else if (((ch >= '0' && ch <= '9') || ch == '.' || ch == '-') && len < 12) { dst[len] = ch; dst[len + 1] = '\0'; }
}

static void init_app_state(void) {
    srand((unsigned int)time(NULL));
    g_app.num_hidden = 1;
    g_app.hcfg[0].size = 8; g_app.hcfg[0].act = ACT_SIGMOID;
    g_app.soft_brush = 1; g_app.lr_idx = 1; g_app.lr = LR_CHOICES[1];
    g_app.sel_layer = 1; g_app.sel_i = 0; g_app.sel_j = 120; g_app.sel_input_p = 120;
    g_app.rot_y = 0.65; g_app.rot_x = 0.55;
    build_network(0);
    load_digit(0, 0);
    record_loss(g_app.net.loss);
    sync_edits();
}

/* =========================================================================
 * エントリポイント (Windows WinMain / Mac・Ubuntu SDL2 main)
 * ========================================================================= */
#ifdef _WIN32
static HFONT win_font(int h, int bold, int* out_lh) {
    HFONT f = CreateFontW(h, 0, 0, 0, bold ? FW_BOLD : FW_NORMAL, FALSE, FALSE, FALSE,
        DEFAULT_CHARSET, OUT_DEFAULT_PRECIS, CLIP_DEFAULT_PRECIS, CLEARTYPE_QUALITY, DEFAULT_PITCH | FF_SWISS, L"Yu Gothic UI");
    if (out_lh) *out_lh = h + 2;
    return f;
}

static LRESULT CALLBACK WinProc(HWND hwnd, UINT msg, WPARAM wParam, LPARAM lParam) {
    switch (msg) {
    case WM_CREATE: {
        int hs[7] = { 12, 14, 14, 14, 17, 16, 19 }, bs[7] = { 0, 0, 0, 1, 1, 0, 1 }, i;
        g_win.hwnd = hwnd;
        for (i = 0; i < 7; i++) g_win.fonts[i] = win_font(hs[i], bs[i], &g_win.line_h[i]);
        init_app_state();
        SetTimer(hwnd, 1, 50, NULL);
        return 0;
    }
    case WM_SIZE:
        compute_layout(LOWORD(lParam), HIWORD(lParam));
        InvalidateRect(hwnd, NULL, FALSE);
        return 0;
    case WM_ERASEBKGND: return 1;
    case WM_GETMINMAXINFO: {
        MINMAXINFO* m = (MINMAXINFO*)lParam; m->ptMinTrackSize.x = 1200; m->ptMinTrackSize.y = 720; return 0;
    }
    case WM_LBUTTONDOWN:
        SetCapture(hwnd);
        on_mouse_down((int)(short)LOWORD(lParam), (int)(short)HIWORD(lParam), 0);
        InvalidateRect(hwnd, NULL, FALSE); return 0;
    case WM_RBUTTONDOWN:
        SetCapture(hwnd);
        on_mouse_down((int)(short)LOWORD(lParam), (int)(short)HIWORD(lParam), 1);
        InvalidateRect(hwnd, NULL, FALSE); return 0;
    case WM_MOUSEMOVE:
        if (g_app.dragging_canvas || g_app.dragging_3d) {
            on_mouse_move((int)(short)LOWORD(lParam), (int)(short)HIWORD(lParam));
            InvalidateRect(hwnd, NULL, FALSE);
        }
        return 0;
    case WM_LBUTTONUP: case WM_RBUTTONUP:
        if (g_app.dragging_canvas || g_app.dragging_3d) {
            g_app.dragging_canvas = 0; g_app.dragging_3d = 0; ReleaseCapture();
        }
        return 0;
    case WM_CHAR:
        on_char_input((char)wParam);
        InvalidateRect(hwnd, NULL, FALSE); return 0;
    case WM_TIMER:
        if (wParam == 1) {
            int need = 0;
            if (g_app.toast_ticks > 0) { g_app.toast_ticks--; need = 1; }
            if (g_app.auto_train) {
                double avg_l = train_one_epoch();
                nn_forward(); nn_backward(); record_loss(avg_l); sync_edits(); need = 1;
            }
            if (need) InvalidateRect(hwnd, NULL, FALSE);
        }
        return 0;
    case WM_PAINT: {
        PAINTSTRUCT ps;
        HDC hdc = BeginPaint(hwnd, &ps);
        if (g_app.win_w > 0 && g_app.win_h > 0) {
            if (!g_win.mem_dc || g_win.buf_w != g_app.win_w || g_win.buf_h != g_app.win_h) {
                if (g_win.mem_dc) { SelectObject(g_win.mem_dc, g_win.old_bmp); DeleteObject(g_win.mem_bmp); DeleteDC(g_win.mem_dc); }
                g_win.mem_dc = CreateCompatibleDC(hdc);
                g_win.mem_bmp = CreateCompatibleBitmap(hdc, g_app.win_w, g_app.win_h);
                g_win.old_bmp = (HBITMAP)SelectObject(g_win.mem_dc, g_win.mem_bmp);
                g_win.buf_w = g_app.win_w; g_win.buf_h = g_app.win_h;
            }
            g_win.cur_dc = g_win.mem_dc;
            render_all();
            BitBlt(hdc, 0, 0, g_app.win_w, g_app.win_h, g_win.mem_dc, 0, 0, SRCCOPY);
        }
        EndPaint(hwnd, &ps);
        return 0;
    }
    case WM_DESTROY: {
        int i; KillTimer(hwnd, 1);
        if (g_win.mem_dc) { SelectObject(g_win.mem_dc, g_win.old_bmp); DeleteObject(g_win.mem_bmp); DeleteDC(g_win.mem_dc); }
        for (i = 0; i < 7; i++) DeleteObject(g_win.fonts[i]);
        PostQuitMessage(0); return 0;
    }
    }
    return DefWindowProcW(hwnd, msg, wParam, lParam);
}

int WINAPI WinMain(HINSTANCE hInst, HINSTANCE hPrev, LPSTR cmd, int show) {
    WNDCLASSEXW wc; HWND hwnd; MSG msg;
    (void)hPrev; (void)cmd;
    memset(&wc, 0, sizeof(wc));
    wc.cbSize = sizeof(WNDCLASSEXW); wc.lpfnWndProc = WinProc; wc.hInstance = hInst;
    wc.hCursor = LoadCursorW(NULL, IDC_ARROW); wc.hbrBackground = (HBRUSH)(COLOR_WINDOW + 1);
    wc.lpszClassName = L"DigitAICrossWin";
    if (!RegisterClassExW(&wc)) return 1;
    hwnd = CreateWindowExW(0, L"DigitAICrossWin", L"16×16 手書き数字認識AI 多層MLP (Win/Mac/Ubuntu互換)",
        WS_OVERLAPPEDWINDOW, CW_USEDEFAULT, CW_USEDEFAULT, 1380, 780, NULL, NULL, hInst, NULL);
    if (!hwnd) return 1;
    ShowWindow(hwnd, show); UpdateWindow(hwnd);
    while (GetMessageW(&msg, NULL, 0, 0) > 0) { TranslateMessage(&msg); DispatchMessageW(&msg); }
    return (int)msg.wParam;
}

#else
static TTF_Font* load_sys_font(int pt) {
    static const char* paths[] = {
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/fonts-japanese-gothic.ttf",
        "/usr/share/fonts/opentype/ipafont-gothic/ipag.ttf",
        "/System/Library/Fonts/ヒラギノ角ゴシック W3.ttc",
        "/System/Library/Fonts/Hiragino Sans GB.ttc",
        "/Library/Fonts/Arial Unicode.ttf",
        "./font.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
    };
    size_t i;
    for (i = 0; i < sizeof(paths)/sizeof(paths[0]); i++) {
        TTF_Font* f = TTF_OpenFont(paths[i], pt);
        if (f) return f;
    }
    return NULL;
}

int main(int argc, char** argv) {
    int pts[7] = { 10, 12, 12, 13, 15, 14, 17 }, i, w0, h0, running = 1, dirty = 1;
    Uint32 last_t = 0;
    (void)argc; (void)argv;
    if (SDL_Init(SDL_INIT_VIDEO) != 0 || TTF_Init() != 0) return 1;
    g_sdl.win = SDL_CreateWindow("16×16 手書き数字認識AI 多層MLP (Win/Mac/Ubuntu互換)",
        SDL_WINDOWPOS_CENTERED, SDL_WINDOWPOS_CENTERED, 1380, 760, SDL_WINDOW_SHOWN | SDL_WINDOW_RESIZABLE);
    g_sdl.ren = SDL_CreateRenderer(g_sdl.win, -1, SDL_RENDERER_ACCELERATED | SDL_RENDERER_PRESENTVSYNC);
    if (!g_sdl.ren) g_sdl.ren = SDL_CreateRenderer(g_sdl.win, -1, SDL_RENDERER_SOFTWARE);

    for (i = 0; i < 7; i++) {
        g_sdl.fonts[i] = load_sys_font(pts[i]);
        g_sdl.line_h[i] = g_sdl.fonts[i] ? TTF_FontLineSkip(g_sdl.fonts[i]) : pts[i] + 4;
    }
    init_app_state();
    SDL_GetWindowSize(g_sdl.win, &w0, &h0);
    compute_layout(w0, h0);
    SDL_StartTextInput();

    while (running) {
        SDL_Event ev;
        while (SDL_PollEvent(&ev)) {
            if (ev.type == SDL_QUIT) running = 0;
            else if (ev.type == SDL_WINDOWEVENT && ev.window.event == SDL_WINDOWEVENT_SIZE_CHANGED) {
                compute_layout(ev.window.data1, ev.window.data2); dirty = 1;
            } else if (ev.type == SDL_MOUSEBUTTONDOWN) {
                on_mouse_down(ev.button.x, ev.button.y, ev.button.button == SDL_BUTTON_RIGHT); dirty = 1;
            } else if (ev.type == SDL_MOUSEBUTTONUP) {
                g_app.dragging_canvas = 0; g_app.dragging_3d = 0;
            } else if (ev.type == SDL_MOUSEMOTION && (g_app.dragging_canvas || g_app.dragging_3d)) {
                on_mouse_move(ev.motion.x, ev.motion.y); dirty = 1;
            } else if (ev.type == SDL_TEXTINPUT && g_app.active_edit) {
                on_char_input(ev.text.text[0]); dirty = 1;
            } else if (ev.type == SDL_KEYDOWN && g_app.active_edit) {
                if (ev.key.keysym.sym == SDLK_BACKSPACE) { on_char_input('\b'); dirty = 1; }
                else if (ev.key.keysym.sym == SDLK_RETURN || ev.key.keysym.sym == SDLK_KP_ENTER) { on_char_input('\r'); dirty = 1; }
            }
        }
        if (SDL_GetTicks() - last_t > 50) {
            last_t = SDL_GetTicks();
            if (g_app.toast_ticks > 0) { g_app.toast_ticks--; dirty = 1; }
            if (g_app.auto_train) {
                double avg_l = train_one_epoch();
                nn_forward(); nn_backward(); record_loss(avg_l); sync_edits(); dirty = 1;
            }
        }
        if (dirty) { render_all(); SDL_RenderPresent(g_sdl.ren); dirty = 0; }
        SDL_Delay(10);
    }
    SDL_StopTextInput();
    for (i = 0; i < 7; i++) if (g_sdl.fonts[i]) TTF_CloseFont(g_sdl.fonts[i]);
    SDL_DestroyRenderer(g_sdl.ren); SDL_DestroyWindow(g_sdl.win);
    TTF_Quit(); SDL_Quit();
    return 0;
}
#endif
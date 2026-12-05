/* fci_fast.c —— selected CI 的热内核（C 版，ctypes 调用）。
 *
 * 与 Python 版 `fci_selected.py` 同口径的两个操作：
 *   c_hvv  : 在选定行列式集合 V 上装配 H_VV（n×n，列主序）
 *   c_sigma: H·ψ 一次；返回 V 内分量 + V 外 (mask, 值) 列表（附对角能量）
 *
 * 约定（与 fci_general.spin_extend 相同）：
 *   hs[p*m+q]                     同自旋单体
 *   es[((p*m+q)*m+r)*m+s] = ⟨pq|rs⟩_phys
 *   diag = Σ h_pp + ½Σ_{p,q∈D}(⟨pq|pq⟩-⟨pq|qp⟩)
 *   single(i→a) = h_ai + Σ_{j∈D,j≠i}(⟨aj|ij⟩-⟨aj|ji⟩)
 *   double(ij→ab) = ⟨ab|ij⟩-⟨ab|ji⟩
 *
 * 构造：clang -O3 -fPIC -shared -o fci_fast.dylib fci_fast.c -lm
 */
#include <stdint.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#ifdef _OPENMP
#include <omp.h>
#endif

#define MAXM 128

typedef unsigned __int128 det_t;
static double g_amp_thresh = 1e-14;   /* 热浴阈值（|H·c| 尺度） */
static const double *g_qq = 0;        /* Schwarz 因子 Q_pq = sqrt(<pq|pq>) */
static const double *g_est = 0;       /* 转置积分表：((i*m+j)*m+a)*m+b */
void eng_set_qq(const double *q) { g_qq = q; }
static const double *g_coef = 0;      /* 当前迭代的系数 */
static inline double thr_of(long own) {
    if (!g_coef) return g_amp_thresh;
    double ac = g_coef[own]; if (ac < 0) ac = -ac;
    if (ac < 1e-3) ac = 1e-3;
    return g_amp_thresh / ac;
}
void eng_set_coef(const double *c) { g_coef = c; }
void eng_set_amp_threshold(double v) { g_amp_thresh = v; }
#define ONE ((det_t)1)

static inline int pc(det_t x) {
    return __builtin_popcountll((uint64_t)x) + __builtin_popcountll((uint64_t)(x >> 64));
}

/* ---------- 哈希：mask → V 内下标 ---------- */
typedef struct { det_t *keys; int *val; size_t cap, n; } IdxMap;

static size_t np2(size_t x) { size_t p = 1; while (p < x) p <<= 1; return p; }
static inline size_t h64(uint64_t k) {
    k ^= k >> 33; k *= 0xff51afd7ed558ccdULL;
    k ^= k >> 33; k *= 0xc4ceb9fe1a85ec53ULL;
    k ^= k >> 33; return (size_t)k;
}
static inline size_t hdet(det_t k) {
    uint64_t lo = (uint64_t)k, hi = (uint64_t)(k >> 64);
    return h64(lo) ^ (h64(hi + 0x9e3779b97f4a7c15ULL) * 0xff51afd7ed558ccdULL);
}
static void idx_init(IdxMap *m, size_t cap) {
    m->cap = np2(cap * 2 + 16);
    m->keys = (det_t *)malloc(m->cap * sizeof(det_t));
    m->val = (int *)malloc(m->cap * sizeof(int));
    for (size_t i = 0; i < m->cap; i++) m->val[i] = -1;
    m->n = 0;
}
static void idx_free(IdxMap *m) { free(m->keys); free(m->val); }
static void idx_put(IdxMap *m, det_t k, int v) {
    size_t i = hdet(k) & (m->cap - 1);
    while (m->val[i] != -1 && m->keys[i] != k) i = (i + 1) & (m->cap - 1);
    m->keys[i] = k; m->val[i] = v; m->n++;
}
static inline int idx_get(const IdxMap *m, det_t k) {
    size_t i = hdet(k) & (m->cap - 1);
    while (m->val[i] != -1) { if (m->keys[i] == k) return m->val[i]; i = (i + 1) & (m->cap - 1); }
    return -1;
}

/* ---------- 哈希：mask → 累加值 + 对角能量 ---------- */
typedef struct { det_t *keys; double *val; double *diag; uint8_t *used; size_t cap, n; } AccMap;

static void acc_init(AccMap *m, size_t cap) {
    m->cap = np2(cap + 64);
    m->keys = (det_t *)malloc(m->cap * sizeof(det_t));
    m->val = (double *)calloc(m->cap, sizeof(double));
    m->diag = (double *)calloc(m->cap, sizeof(double));
    m->used = (uint8_t *)calloc(m->cap, 1);
    m->n = 0;
}
static void acc_free(AccMap *m) { free(m->keys); free(m->val); free(m->diag); free(m->used); }
static void acc_grow(AccMap *m) {
    size_t oc = m->cap;
    det_t *ok = m->keys; double *ov = m->val, *od = m->diag; uint8_t *ou = m->used;
    m->cap <<= 1;
    m->keys = (det_t *)malloc(m->cap * sizeof(det_t));
    m->val = (double *)calloc(m->cap, sizeof(double));
    m->diag = (double *)calloc(m->cap, sizeof(double));
    m->used = (uint8_t *)calloc(m->cap, 1);
    m->n = 0;
    for (size_t i = 0; i < oc; i++) {
        if (!ou[i]) continue;
        size_t j = hdet(ok[i]) & (m->cap - 1);
        while (m->used[j]) j = (j + 1) & (m->cap - 1);
        m->used[j] = 1; m->keys[j] = ok[i]; m->val[j] = ov[i]; m->diag[j] = od[i]; m->n++;
    }
    free(ok); free(ov); free(od); free(ou);
}
static inline long acc_find(const AccMap *m, det_t k) {
    size_t i = hdet(k) & (m->cap - 1);
    while (m->used[i]) { if (m->keys[i] == k) return (long)i; i = (i + 1) & (m->cap - 1); }
    return -1;
}
static inline void acc_add(AccMap *m, det_t k, double v, double diag) {
    if ((m->n + 1) * 10 >= m->cap * 6) acc_grow(m);
    size_t i = hdet(k) & (m->cap - 1);
    while (m->used[i] && m->keys[i] != k) i = (i + 1) & (m->cap - 1);
    if (!m->used[i]) { m->used[i] = 1; m->keys[i] = k; m->val[i] = 0.0; m->diag[i] = diag; m->n++; }
    m->val[i] += v;
}

static void build_ee(const double *es, int m, double *ee) {
    for (int p = 0; p < m; p++)
        for (int q = 0; q < m; q++)
            ee[(size_t)p * m + q] = es[(((size_t)p * m + q) * m + p) * m + q]
                                  - es[(((size_t)p * m + q) * m + q) * m + p];
}

static inline double diag_of(det_t det, const double *hs, const double *ee, int m) {
    double e = 0.0;
    for (int p = 0; p < m; p++) {
        if (!((int)((det >> p) & 1))) continue;
        e += hs[(size_t)p * m + p];
        for (int q = 0; q < m; q++) {
            if (!((int)((det >> q) & 1))) continue;
            e += 0.5 * ee[(size_t)p * m + q];
        }
    }
    return e;
}

/* ---------- 枚举 H|det> 的连接 ---------- */
/* is_diag=1 时 amp 无意义、由 diag 给出对角能量 */
typedef void (*emit_fn)(void *ctx, det_t mask, double amp, double diag, int is_diag);

static void emit_conn(det_t det, const double *hs, const double *es,
                      const double *ee, int m, emit_fn cb, void *ctx, double amp_thr) {
    int occ[MAXM], vir[MAXM], no = 0, nv = 0;
    for (int p = 0; p < m; p++) { if ((int)((det >> p) & 1)) occ[no++] = p; else vir[nv++] = p; }
    double e0 = 0.0;
    for (int a = 0; a < no; a++) {
        int p = occ[a];
        e0 += hs[(size_t)p * m + p];
        for (int b = 0; b < no; b++) {
            int q = occ[b];
            e0 += 0.5 * ee[(size_t)p * m + q];
        }
    }
    /* A[p] = Σ_{q∈D} ee[p][q]：一次 O(m·nocc)，之后每个连接的子对角 O(1) */
    double *A = (double *)calloc((size_t)m, sizeof(double));
    double S2 = 0.0;
    for (int p = 0; p < m; p++) {
        double acc = 0.0;
        for (int b = 0; b < no; b++) acc += ee[(size_t)p * m + occ[b]];
        A[p] = acc;
    }
    for (int a = 0; a < no; a++) S2 += A[occ[a]];   /* = Σ_{p,q∈D} ee */
    cb(ctx, det, 0.0, e0, 1);
    for (int ii = 0; ii < no; ii++) {
        int i = occ[ii];
        for (int aa = 0; aa < nv; aa++) {
            int a = vir[aa];
            if ((a & 1) != (i & 1)) continue;
            double amp = hs[(size_t)a * m + i];
            for (int jj = 0; jj < no; jj++) {
                int j = occ[jj];
                if (j == i) continue;
                amp += es[(((size_t)a * m + j) * m + i) * m + j]
                     - es[(((size_t)a * m + j) * m + j) * m + i];
            }
            if (amp > -amp_thr && amp < amp_thr) continue;
            det_t d1 = det ^ (ONE << i);
            int s = (pc(det & ((ONE << i) - 1)) + pc(d1 & ((ONE << a) - 1))) & 1;
            double S2c = S2 - 2.0 * A[i] + ee[(size_t)i * m + i]
                       + 2.0 * (A[a] - ee[(size_t)a * m + i]) + ee[(size_t)a * m + a];
            double e1 = e0 - hs[(size_t)i * m + i] + hs[(size_t)a * m + a] + 0.5 * (S2c - S2);
            cb(ctx, d1 | (ONE << a), s ? -amp : amp, e1, 0);
        }
    }
    for (int i1 = 0; i1 < no; i1++) {
        for (int i2 = i1 + 1; i2 < no; i2++) {
            int i = occ[i1], j = occ[i2];
            for (int a1 = 0; a1 < nv; a1++) {
                for (int a2 = a1 + 1; a2 < nv; a2++) {
                    int a = vir[a1], b = vir[a2];
                    if (((i & 1) + (j & 1)) != ((a & 1) + (b & 1))) continue;
                    if (g_qq && g_qq[(size_t)a * m + b] * g_qq[(size_t)i * m + j] < amp_thr) continue;
                    size_t ij = ((size_t)i * m + j) * (size_t)m * m;
                    double amp = g_est[ij + (size_t)a * m + b] - g_est[ij + (size_t)b * m + a];
                    if (amp > -amp_thr && amp < amp_thr) continue;
                    det_t d = det;
                    int s = 0;
                    s ^= pc(d & ((ONE << i) - 1)); d ^= ONE << i;
                    s ^= pc(d & ((ONE << j) - 1)); d ^= ONE << j;
                    s ^= pc(d & ((ONE << b) - 1)); d |= ONE << b;
                    s ^= pc(d & ((ONE << a) - 1)); d |= ONE << a;
                    double S2ij = S2 - 2.0 * A[i] + ee[(size_t)i * m + i]
                                - 2.0 * A[j] + 2.0 * ee[(size_t)j * m + i] + ee[(size_t)j * m + j];
                    double S2c = S2ij
                               + 2.0 * (A[a] - ee[(size_t)a * m + i] - ee[(size_t)a * m + j]) + ee[(size_t)a * m + a]
                               + 2.0 * (A[b] - ee[(size_t)b * m + i] - ee[(size_t)b * m + j]) + ee[(size_t)b * m + b]
                               + 2.0 * ee[(size_t)a * m + b];
                    double e2v = e0 - hs[(size_t)i * m + i] - hs[(size_t)j * m + j]
                               + hs[(size_t)a * m + a] + hs[(size_t)b * m + b] + 0.5 * (S2c - S2);
                    cb(ctx, d, (s & 1) ? -amp : amp, e2v, 0);
                }
            }
        }
    }
    free(A);
}

/* ---------- H_VV ---------- */
typedef struct { const IdxMap *idx; double *H; size_t n, col; } HvvCtx;
static void cb_hvv(void *ctx, det_t mask, double amp, double diag, int is_diag) {
    HvvCtx *c = (HvvCtx *)ctx;
    int k = idx_get(c->idx, mask);
    if (k < 0) return;
    c->H[(size_t)k * c->n + c->col] += is_diag ? diag : amp;
}
typedef struct { const IdxMap *idx; double *out; size_t n, ncol, col0; } ColsCtx;
static void cb_cols(void *ctx, det_t mask, double amp, double diag, int is_diag) {
    ColsCtx *c = (ColsCtx *)ctx;
    int k = idx_get(c->idx, mask);
    if (k < 0) return;
    c->out[(size_t)k * c->ncol + (c->col0 - 0)] += is_diag ? diag : amp;
}

/* 只算第 col0..col0+ncol-1 列（增量装配用），out 为 n×ncol 行主序 */
int c_hvv_cols(const det_t *masks, int n, int col0, int ncol,
               const double *hs, const double *es, int m, double *out) {
    IdxMap idx; idx_init(&idx, (size_t)n);
    for (int i = 0; i < n; i++) idx_put(&idx, masks[i], i);
    double *ee = (double *)malloc((size_t)m * m * sizeof(double));
    build_ee(es, m, ee);
    ColsCtx c = {&idx, out, (size_t)n, (size_t)ncol, (size_t)col0};
    for (int j = col0; j < col0 + ncol; j++) {
        c.col0 = (size_t)(j - col0);
        emit_conn(masks[j], hs, es, ee, m, cb_cols, &c, g_amp_thresh);
    }
    free(ee);
    idx_free(&idx);
    return 0;
}

int c_hvv(const det_t *masks, int n, const double *hs, const double *es, int m, double *H) {
    IdxMap idx; idx_init(&idx, (size_t)n);
    for (int i = 0; i < n; i++) idx_put(&idx, masks[i], i);
    HvvCtx c = {&idx, H, (size_t)n, 0};
    double *ee = (double *)malloc((size_t)m * m * sizeof(double));
    build_ee(es, m, ee);
    for (int j = 0; j < n; j++) { c.col = (size_t)j; emit_conn(masks[j], hs, es, ee, m, cb_hvv, &c, g_amp_thresh); }
    free(ee);
    idx_free(&idx);
    return 0;
}

/* ---------- σ = Hψ ---------- */
typedef struct {
    const IdxMap *idx;      /* broadcast 的 V 下标 */
    double *sig;            /* V 内分量，长度 n */
    AccMap *out;            /* V 外累加 */
    const double *c;        /* 系数 */
    double cj;              /* 当前列系数 */
    const double *hs, *ee; int m;
} SigmaCtx;

static void cb_sigma(void *ctx, det_t mask, double amp, double diag, int is_diag) {
    SigmaCtx *c = (SigmaCtx *)ctx;
    int k = idx_get(c->idx, mask);
    if (k >= 0) { c->sig[k] += (is_diag ? diag : amp) * c->cj; return; }
    AccMap *m = c->out;
    if ((m->n + 1) * 10 >= m->cap * 6) acc_grow(m);
    size_t i = hdet(mask) & (m->cap - 1);
    while (m->used[i] && m->keys[i] != mask) i = (i + 1) & (m->cap - 1);
    if (!m->used[i]) {
        m->used[i] = 1; m->keys[i] = mask; m->val[i] = 0.0;
        m->diag[i] = diag_of(mask, c->hs, c->ee, c->m);
        m->n++;
    }
    m->val[i] += (is_diag ? 0.0 : amp * c->cj);
}

/* 返回 0；out_masks/out_vals/out_diag 由 C malloc，调用 c_free 释放 */
int c_sigma(const det_t *masks, const double *coeffs, int n,
            const double *hs, const double *es, int m,
            double *sigma_in, det_t **out_masks, double **out_vals, double **out_diag,
            size_t *out_n) {
    IdxMap idx; idx_init(&idx, (size_t)n);
    for (int i = 0; i < n; i++) idx_put(&idx, masks[i], i);
    AccMap out; acc_init(&out, (size_t)n * 16 + 64);
    double *ee = (double *)malloc((size_t)m * m * sizeof(double));
    build_ee(es, m, ee);
    SigmaCtx c = {&idx, sigma_in, &out, coeffs, 0.0, hs, ee, m};
    for (int j = 0; j < n; j++) {
        if (coeffs[j] == 0.0) continue;
        c.cj = coeffs[j];
        emit_conn(masks[j], hs, es, ee, m, cb_sigma, &c, g_amp_thresh);
    }
    free(ee);
    *out_n = out.n;
    *out_masks = (det_t *)malloc(out.n * sizeof(det_t));
    *out_vals = (double *)malloc(out.n * sizeof(double));
    *out_diag = (double *)malloc(out.n * sizeof(double));
    size_t w = 0;
    for (size_t i = 0; i < out.cap; i++) {
        if (!out.used[i]) continue;
        (*out_masks)[w] = out.keys[i];
        (*out_vals)[w] = out.val[i];
        (*out_diag)[w] = out.diag[i];
        w++;
    }
    acc_free(&out);
    idx_free(&idx);
    return 0;
}

void c_free(void *p) { free(p); }

/* ---------- 无哈希：把 H|det> 的连接直接倒进数组（供 numpy 端去重） ---------- */
typedef struct { det_t *m; double *v; long n, cap; double cj; int overflow; } DumpCtx;
static void cb_dump(void *ctx, det_t mask, double amp, double diag, int is_diag) {
    DumpCtx *c = (DumpCtx *)ctx;
    if (c->n >= c->cap) { c->overflow = 1; return; }
    c->m[c->n] = mask;
    c->v[c->n] = (is_diag ? diag : amp) * c->cj;
    c->n++;
}
long c_conn_dump(const det_t *masks, const double *coeffs, int n,
                 const double *hs, const double *es, int m,
                 det_t *out_masks, double *out_vals, long cap) {
    double *ee = (double *)malloc((size_t)m * m * sizeof(double));
    build_ee(es, m, ee);
    DumpCtx c = {out_masks, out_vals, 0, cap, 0.0, 0};
    for (int j = 0; j < n; j++) {
        if (coeffs[j] == 0.0) continue;
        c.cj = coeffs[j];
        emit_conn(masks[j], hs, es, ee, m, cb_dump, &c, g_amp_thresh);
        if (c.overflow) break;
    }
    free(ee);
    return c.overflow ? -1 : c.n;
}

/* 批量对角能量（用预计算的 ee 表） */
void c_diag_batch(const det_t *masks, long count,
                  const double *hs, const double *es, int m, double *out) {
    double *ee = (double *)malloc((size_t)m * m * sizeof(double));
    build_ee(es, m, ee);
    for (long i = 0; i < count; i++) out[i] = diag_of(masks[i], hs, ee, m);
    free(ee);
}

/* 多个行列式的连接一次性倒出；lens[j] 给第 j 个源的目标数 */
long c_conn_dump_multi(const det_t *masks, int n,
                       const double *hs, const double *es, int m,
                       det_t *out_masks, double *out_vals, long cap, long *lens) {
    double *ee = (double *)malloc((size_t)m * m * sizeof(double));
    build_ee(es, m, ee);
    DumpCtx c = {out_masks, out_vals, 0, cap, 1.0, 0};
    for (int j = 0; j < n; j++) {
        long start = c.n;
        emit_conn(masks[j], hs, es, ee, m, cb_dump, &c, g_amp_thresh);
        lens[j] = c.n - start;
        if (c.overflow) { free(ee); return -1; }
    }
    free(ee);
    return c.n;
}

/* ================= 引擎：表 + 下标映射 + H/σ（第三轮 C 化） ================= */
typedef struct {
    int m;
    const double *hs, *es, *ee;
    det_t *tab; double *diag; long T, capT;
    long *vpos;            /* 表下标 → V 位置（-1 不在 V） */
    long *vidx;            /* V 位置 → 表下标 */
    long *hash; size_t hcap;   /* 旧：单表（保留给串行路径） */
    int nsh;                   /* 分片数 */
    long **sh; size_t *shcap;  /* 每片独立开链表：存 (下标+1) */
    omp_lock_t *shlk;          /* 每片一把锁 */
    det_t *vmask; long nV, capV;
    long *fidx; double *famp; long *fown; long flatN, capF;
    long built;
    double *sigma;
} Eng;

static long g_max_src = -1;
void eng_set_max_sources(long v) { g_max_src = v; }

static void eng_hash_grow(Eng *e) {
    size_t old = e->hcap; e->hcap = old ? old * 2 : 1024;
    long *h = (long *)calloc(e->hcap, sizeof(long));
    for (size_t i = 0; i < old; i++) {
        long v = e->hash[i];
        if (!v) continue;
        long idx = v - 1;
        size_t j = hdet(e->tab[idx]) & (e->hcap - 1);
        while (h[j]) j = (j + 1) & (e->hcap - 1);
        h[j] = v;
    }
    free(e->hash);
    e->hash = h;
}

static void eng_tab_grow(Eng *e) {
    e->capT = e->capT ? e->capT * 2 : 1024;
    e->tab = (det_t *)realloc(e->tab, e->capT * sizeof(det_t));
    e->diag = (double *)realloc(e->diag, e->capT * sizeof(double));
    e->vpos = (long *)realloc(e->vpos, e->capT * sizeof(long));
    e->sigma = (double *)realloc(e->sigma, e->capT * sizeof(double));
    if (!e->hash) { e->hcap = 1024; e->hash = (long *)calloc(e->hcap, sizeof(long)); }
}

static void eng_shard_init(Eng *e, int nsh) {
    e->nsh = nsh;
    e->sh = (long **)calloc(nsh, sizeof(long *));
    e->shcap = (size_t *)calloc(nsh, sizeof(size_t));
    e->shlk = (omp_lock_t *)calloc(nsh, sizeof(omp_lock_t));
    for (int i = 0; i < nsh; i++) {
        e->shcap[i] = 2048;
        e->sh[i] = (long *)calloc(e->shcap[i], sizeof(long));
        omp_init_lock(&e->shlk[i]);
    }
}

static void eng_shard_grow(Eng *e, int s, size_t need) {
    size_t ncap = e->shcap[s];
    while (ncap < need * 2) ncap <<= 1;
    if (ncap <= e->shcap[s]) return;
    long *h = (long *)calloc(ncap, sizeof(long));
    for (size_t i = 0; i < e->shcap[s]; i++) {
        long v = e->sh[s][i];
        if (!v) continue;
        long idx = v - 1;
        size_t j = hdet(e->tab[idx]) & (ncap - 1);
        while (h[j]) j = (j + 1) & (ncap - 1);
        h[j] = v;
    }
    free(e->sh[s]);
    e->sh[s] = h; e->shcap[s] = ncap;
}

/* 串行预留：把表、对角、vpos 扩到 T+extra，并把每片哈希扩到能容纳 (T+extra)/nsh */
static void eng_reserve(Eng *e, long extra) {
    long need = e->T + extra + 1024;
    if (need > e->capT) {
        long nc = e->capT ? e->capT : 1024;
        while (nc < need) nc <<= 1;
        e->tab = (det_t *)realloc(e->tab, (size_t)nc * sizeof(det_t));
        e->diag = (double *)realloc(e->diag, (size_t)nc * sizeof(double));
        e->vpos = (long *)realloc(e->vpos, (size_t)nc * sizeof(long));
        e->sigma = (double *)realloc(e->sigma, (size_t)nc * sizeof(double));
        e->capT = nc;
    }
    size_t per = (size_t)(need / e->nsh) + 1024;
    for (int i = 0; i < e->nsh; i++) eng_shard_grow(e, i, per);
}

static long eng_tab_insert_par(Eng *e, det_t mask, double diag) {
    size_t hv = hdet(mask);
    int s = (int)(hv % (size_t)e->nsh);
    omp_set_lock(&e->shlk[s]);
    long *h = e->sh[s];
    size_t cap = e->shcap[s];
    size_t j = hv & (cap - 1);
    while (h[j]) {
        long idx = h[j] - 1;
        if (e->tab[idx] == mask) { omp_unset_lock(&e->shlk[s]); return idx; }
        j = (j + 1) & (cap - 1);
    }
    long idx = __sync_fetch_and_add(&e->T, 1);
    e->tab[idx] = mask;
    e->vpos[idx] = -1;
    e->diag[idx] = (diag != 0.0) ? diag : diag_of(mask, e->hs, e->ee, e->m);
    h[j] = idx + 1;
    omp_unset_lock(&e->shlk[s]);
    return idx;
}

static long eng_tab_find_shard(Eng *e, det_t mask) {
    int s = (int)(hdet(mask) % (size_t)e->nsh);
    long *h = e->sh[s];
    size_t cap = e->shcap[s];
    size_t j = hdet(mask) & (cap - 1);
    while (h[j]) {
        long idx = h[j] - 1;
        if (e->tab[idx] == mask) return idx;
        j = (j + 1) & (cap - 1);
    }
    return -1;
}

static long eng_tab_find(Eng *e, det_t mask) {
    if (!e->T) return -1;
    return eng_tab_find_shard(e, mask);
}

static long eng_tab_insert_serial_shard(Eng *e, det_t mask, double diag) {
    eng_reserve(e, 1);
    int s = (int)(hdet(mask) % (size_t)e->nsh);
    long *h = e->sh[s];
    size_t cap = e->shcap[s];
    size_t j = hdet(mask) & (cap - 1);
    while (h[j]) {
        long idx = h[j] - 1;
        if (e->tab[idx] == mask) return idx;
        j = (j + 1) & (cap - 1);
    }
    long idx = e->T++;
    e->tab[idx] = mask;
    e->vpos[idx] = -1;
    e->diag[idx] = (diag != 0.0) ? diag : diag_of(mask, e->hs, e->ee, e->m);
    h[j] = idx + 1;
    return idx;
}

static long eng_tab_insert(Eng *e, det_t mask, double diag) {
    return eng_tab_insert_serial_shard(e, mask, diag);
}

typedef struct { Eng *e; long own; } EngCtx;
/* 并行用的私有缓冲：先按线程收集连接，再串行插入哈希 */
typedef struct { det_t *m; double *a, *d; long *own; long n, cap; } Buf;

static void buf_push(Buf *b, det_t m, double amp, double diag, long own) {
    if (b->n >= b->cap) {
        b->cap = b->cap ? b->cap * 2 : 4096;
        b->m = (det_t *)realloc(b->m, b->cap * sizeof(det_t));
        b->a = (double *)realloc(b->a, b->cap * sizeof(double));
        b->d = (double *)realloc(b->d, b->cap * sizeof(double));
        b->own = (long *)realloc(b->own, b->cap * sizeof(long));
    }
    b->m[b->n] = m; b->a[b->n] = amp; b->d[b->n] = diag; b->own[b->n] = own; b->n++;
}

typedef struct { Buf *b; long own; } BufCtx;

static void cb_buf(void *ctx, det_t mask, double amp, double diag, int is_diag) {
    BufCtx *c = (BufCtx *)ctx;
    buf_push(c->b, mask, is_diag ? diag : amp, diag, c->own);
}

static void cb_eng(void *ctx, det_t mask, double amp, double diag, int is_diag) {
    EngCtx *c = (EngCtx *)ctx;
    Eng *e = c->e;
    long idx = eng_tab_insert(e, mask, diag);
    if (e->flatN >= e->capF) {
        e->capF = e->capF ? e->capF * 2 : 65536;
        e->fidx = (long *)realloc(e->fidx, e->capF * sizeof(long));
        e->famp = (double *)realloc(e->famp, e->capF * sizeof(double));
        e->fown = (long *)realloc(e->fown, e->capF * sizeof(long));
    }
    e->fidx[e->flatN] = idx;
    e->famp[e->flatN] = is_diag ? diag : amp;
    e->fown[e->flatN] = c->own;
    e->flatN++;
}

Eng *eng_new(const double *hs, const double *es, int m) {
    Eng *e = (Eng *)calloc(1, sizeof(Eng));
    {
        double *q = (double *)malloc((size_t)m * m * sizeof(double));
        for (int p = 0; p < m; p++)
            for (int r = 0; r < m; r++) {
                double v = es[(((size_t)p * m + r) * m + p) * m + r];
                q[(size_t)p * m + r] = v > 0 ? sqrt(v) : 0.0;
            }
        g_qq = q;
    }
    {
        size_t mm = (size_t)m * m;
        double *t = (double *)malloc(mm * mm * sizeof(double));
        for (size_t p = 0; p < mm; p++) {
            const double *src = es + p * mm;
            for (size_t r = 0; r < mm; r++) t[r * mm + p] = src[r];
        }
        g_est = t;
    }
    e->m = m; e->hs = hs; e->es = es;
    double *ee = (double *)malloc((size_t)m * m * sizeof(double));
    build_ee(es, m, ee);
    e->ee = ee;
    e->sigma = NULL;
    eng_shard_init(e, 8);
    return e;
}
void eng_free(Eng *e) {
    if (!e) return;
    for (int i = 0; i < e->nsh; i++) { free(e->sh[i]); omp_destroy_lock(&e->shlk[i]); }
    free(e->sh); free(e->shcap); free(e->shlk);
    free((void *)e->ee); free(e->tab); free(e->diag); free(e->vpos); free(e->vidx);
    free(e->hash); free(e->vmask); free(e->fidx); free(e->famp); free(e->fown);
    free(e->sigma); free(e);
}
void eng_add_v(Eng *e, det_t mask) {
    long idx = eng_tab_insert(e, mask, 0.0);
    if (e->vpos[idx] >= 0) return;
    if (e->nV >= e->capV) {
        e->capV = e->capV ? e->capV * 2 : 1024;
        e->vmask = (det_t *)realloc(e->vmask, e->capV * sizeof(det_t));
        e->vidx = (long *)realloc(e->vidx, e->capV * sizeof(long));
    }
    e->vpos[idx] = e->nV;
    e->vmask[e->nV] = mask;
    e->vidx[e->nV] = idx;
    e->nV++;
}
/* 128 位入口：ctypes 不能按值传 __int128，改用 (lo,hi) 指针对 */
void eng_add_v128(Eng *e, const uint64_t *pair) {
    eng_add_v(e, ((det_t)pair[1] << 64) | (det_t)pair[0]);
}

void eng_add_sources(Eng *e) {
    long nnew = e->nV - e->built;
    if (nnew <= 0) return;
    if (g_max_src > 0 && e->built >= g_max_src) { e->built = e->nV; return; }
    if (g_max_src > 0 && e->nV > g_max_src) nnew = g_max_src - e->built;
    if (nnew <= 0) { e->built = e->nV; return; }
    long jend = e->built + nnew;
#ifdef _OPENMP
    int nt = omp_get_max_threads();
    if (nt > 1 && nnew >= 8) {
        /* 先用第一个新行列式估连接数，一次性预留 */
        Buf probe; memset(&probe, 0, sizeof(probe));
        BufCtx pc; pc.b = &probe; pc.own = e->built;
        emit_conn(e->vmask[e->built], e->hs, e->es, e->ee, e->m, cb_buf, &pc, 0.0);  /* 最坏估计，避免预留不足 */
        long deg = probe.n;
        free(probe.m); free(probe.a); free(probe.d); free(probe.own);
        eng_reserve(e, nnew * deg + 1024);
        long needF = e->flatN + nnew * deg + 1024;
        if (needF > e->capF) {
            e->capF = needF * 2;
            e->fidx = (long *)realloc(e->fidx, e->capF * sizeof(long));
            e->famp = (double *)realloc(e->famp, e->capF * sizeof(double));
            e->fown = (long *)realloc(e->fown, e->capF * sizeof(long));
        }
        long j;
#pragma omp parallel for schedule(dynamic, 4) private(j)
        for (j = e->built; j < jend; j++) {
            Buf b; memset(&b, 0, sizeof(b));
            BufCtx c; c.b = &b; c.own = j;
            emit_conn(e->vmask[j], e->hs, e->es, e->ee, e->m, cb_buf, &c, thr_of(j));
            for (long k = 0; k < b.n; k++) {
                long idx = eng_tab_insert_par(e, b.m[k], b.d[k]);
                long slot = __sync_fetch_and_add(&e->flatN, 1);
                e->fidx[slot] = idx;
                e->famp[slot] = b.a[k];
                e->fown[slot] = b.own[k];
            }
            free(b.m); free(b.a); free(b.d); free(b.own);
        }
        e->built = e->nV;
        return;
    }
#endif
    EngCtx c;
    for (long j = e->built; j < jend; j++) {
        c.e = e; c.own = j;
        emit_conn(e->vmask[j], e->hs, e->es, e->ee, e->m, cb_eng, &c, thr_of(j));
    }
    e->built = (e->built + nnew >= e->nV) ? e->nV : e->built + nnew;
}
void eng_build_h(Eng *e, long n, double *H) {
    memset(H, 0, (size_t)n * n * sizeof(double));
    for (long k = 0; k < e->flatN; k++) {
        long tp = e->vpos[e->fidx[k]];
        if (tp < 0) continue;
        H[(size_t)tp * n + e->fown[k]] += e->famp[k];
    }
}
void eng_sigma(Eng *e, const double *coef, long n) {
    memset(e->sigma, 0, (size_t)e->T * sizeof(double));
    (void)n;
    long i;
#pragma omp parallel for schedule(static) private(i)
    for (i = 0; i < e->flatN; i++) {
        double v = e->famp[i] * coef[e->fown[i]];
#pragma omp atomic
        e->sigma[e->fidx[i]] += v;
    }
}

/* ---------- 随机激发采样（C 里做 H，热浴/均匀可用） ---------- */
long c_sample_doubles(const det_t *masks, const double *coeffs, int n,
                      const double *hs, const double *es, int m,
                      long nsample, uint64_t *out_masks, double *out_sigma,
                      double *out_diag, unsigned long seed) {
    double *ee = (double *)malloc((size_t)m * m * sizeof(double));
    build_ee(es, m, ee);
    srand48((long)seed);
    long done = 0, tries = 0, maxtries = nsample * 40L + 1000;
    while (done < nsample && tries < maxtries) {
        tries++;
        int i = (int)(drand48() * n);
        if (i >= n) i = n - 1;
        det_t det = masks[i];
        double ci = coeffs[i];
        int occ[MAXM], vir[MAXM], no = 0, nv = 0;
        for (int p = 0; p < m; p++) {
            if ((det >> p) & 1) occ[no++] = p; else vir[nv++] = p;
        }
        if (no < 2 || nv < 2) continue;
        int i1 = (int)(drand48() * no), i2 = (int)(drand48() * no);
        int a1 = (int)(drand48() * nv), a2 = (int)(drand48() * nv);
        if (i1 >= no) i1 = no - 1;
        if (i2 >= no) i2 = no - 1;
        if (a1 >= nv) a1 = nv - 1;
        if (a2 >= nv) a2 = nv - 1;
        if (i1 == i2 || a1 == a2) continue;
        int p1 = occ[i1], p2 = occ[i2], q1 = vir[a1], q2 = vir[a2];
        if (((p1 & 1) + (p2 & 1)) != ((q1 & 1) + (q2 & 1))) continue;
        double amp = es[(((size_t)q1 * m + q2) * m + p1) * m + p2]
                   - es[(((size_t)q1 * m + q2) * m + p2) * m + p1];
        if (amp > -1e-14 && amp < 1e-14) continue;
        det_t d = det; int sgn = 0;
        sgn ^= pc(d & ((ONE << p1) - 1)); d ^= ONE << p1;
        sgn ^= pc(d & ((ONE << p2) - 1)); d ^= ONE << p2;
        sgn ^= pc(d & ((ONE << q2) - 1)); d |= ONE << q2;
        sgn ^= pc(d & ((ONE << q1) - 1)); d |= ONE << q1;
        double val = (sgn & 1) ? -amp : amp;
        out_masks[2 * done] = (uint64_t)d;
        out_masks[2 * done + 1] = (uint64_t)(d >> 64);
        out_sigma[done] = val * ci;          /* H * c_i */
        out_diag[done] = diag_of(d, hs, ee, m);
        done++;
    }
    free(ee);
    return done;
}


/* ---------- 直接装配 H_VV：<A|H|B>（A,B 相差 0/2/4 个自旋轨道） ---------- */
static double det_element(det_t A, det_t B, const double *hs, const double *es,
                          const double *ee, int m) {
    det_t diff = A ^ B;
    int nd = pc(diff);
    if (nd == 0) return diag_of(A, hs, ee, m);
    if (nd != 2 && nd != 4) return 0.0;
    int p[4], np = 0;
    for (int i = 0; i < m && np < 4; i++) if ((diff >> i) & 1) p[np++] = i;
    if (nd == 2) {
        int i = ((A >> p[0]) & 1) ? p[0] : p[1];
        int a = ((A >> p[0]) & 1) ? p[1] : p[0];
        if (((i ^ a) & 1) != 0) return 0.0;
        double amp = hs[(size_t)a * m + i];
        for (int q = 0; q < m; q++) {
            if (q == i || q == a) continue;
            if (!((A >> q) & 1)) continue;
            amp += es[(((size_t)a * m + q) * m + i) * m + q]
                 - es[(((size_t)a * m + q) * m + q) * m + i];
        }
        det_t d = A; int sg = 0;
        sg ^= pc(d & ((ONE << i) - 1)); d ^= ONE << i;
        sg ^= pc(d & ((ONE << a) - 1)); d |= ONE << a;
        return (sg & 1) ? -amp : amp;
    }
    /* nd == 4：双激发 */
    int i = -1, j = -1, a = -1, b = -1;
    for (int t = 0; t < 4; t++) {
        if ((A >> p[t]) & 1) { if (i < 0) i = p[t]; else j = p[t]; }
        else { if (a < 0) a = p[t]; else b = p[t]; }
    }
    if (((i & 1) + (j & 1)) != ((a & 1) + (b & 1))) return 0.0;
    double amp = es[(((size_t)a * m + b) * m + i) * m + j]
               - es[(((size_t)a * m + b) * m + j) * m + i];
    det_t d = A; int sg = 0;
    sg ^= pc(d & ((ONE << i) - 1)); d ^= ONE << i;
    sg ^= pc(d & ((ONE << j) - 1)); d ^= ONE << j;
    sg ^= pc(d & ((ONE << b) - 1)); d |= ONE << b;
    sg ^= pc(d & ((ONE << a) - 1)); d |= ONE << a;
    return (sg & 1) ? -amp : amp;
}

void eng_build_h_direct(Eng *e, long n, double *H) {
    memset(H, 0, (size_t)n * n * sizeof(double));
    for (long j = 0; j < n; j++) {
        det_t bj = e->vmask[j];
        H[(size_t)j * n + j] = diag_of(bj, e->hs, e->ee, e->m);
        for (long i = 0; i < j; i++) {
            det_t bi = e->vmask[i];
            double v = det_element(bi, bj, e->hs, e->es, e->ee, e->m);
            H[(size_t)i * n + j] = v;
            H[(size_t)j * n + i] = v;
        }
    }
}


/* ---------- 一次完成 σ 与 top-k 选择（跳过 V 内目标） ---------- */
long eng_pt2_select(Eng *e, const double *coef, long n, double E, long k, long *out, double *pt2_out) {
    memset(e->sigma, 0, (size_t)e->T * sizeof(double));
    long i;
#pragma omp parallel for schedule(static) private(i)
    for (i = 0; i < e->flatN; i++) {
        double v = e->famp[i] * coef[e->fown[i]];
#pragma omp atomic
        e->sigma[e->fidx[i]] += v;
    }
    if (k > e->T) k = e->T;
    double *heap = (double *)malloc((size_t)k * sizeof(double));
    long *hidx = (long *)malloc((size_t)k * sizeof(long));
    long hn = 0;
    double total = 0.0;
    for (long j = 0; j < e->T; j++) {
        if (e->vpos[j] >= 0) continue;              /* V 内跳过 */
        double ds = E - e->diag[j];                 /* 带符号分母 */
        double d = ds < 0 ? -ds : ds;
        if (d < 1e-12) continue;
        total += e->sigma[j] * e->sigma[j] / ds;    /* PT2：带符号累加 */
        double w = e->sigma[j] * e->sigma[j] / d;   /* 排序用绝对值 */
        if (hn < k) {
            /* 插入 */
            long t = hn++;
            while (t > 0 && heap[(t - 1) / 2] > w) {
                heap[t] = heap[(t - 1) / 2]; hidx[t] = hidx[(t - 1) / 2]; t = (t - 1) / 2;
            }
            heap[t] = w; hidx[t] = j;
        } else if (w > heap[0]) {
            long t = 0;
            while (1) {
                long c = 2 * t + 1;
                if (c >= hn) break;
                if (c + 1 < hn && heap[c + 1] < heap[c]) c++;
                if (heap[c] >= w) break;
                heap[t] = heap[c]; hidx[t] = hidx[c]; t = c;
            }
            heap[t] = w; hidx[t] = j;
        }
    }
    for (long t = 0; t < hn; t++) out[t] = hidx[t];
    free(heap); free(hidx);
    if (pt2_out) *pt2_out = total;
    return hn;
}

long eng_T(Eng *e) { return e->T; }
long eng_flatN(Eng *e) { return e->flatN; }
long *eng_fidx_ptr(Eng *e) { return e->fidx; }
long *eng_fown_ptr(Eng *e) { return e->fown; }
double *eng_famp_ptr(Eng *e) { return e->famp; }
long eng_nV(Eng *e) { return e->nV; }
double *eng_sigma_ptr(Eng *e) { return e->sigma; }
double *eng_diag_ptr(Eng *e) { return e->diag; }
long *eng_vidx_ptr(Eng *e) { return e->vidx; }
det_t *eng_tab_ptr(Eng *e) { return e->tab; }

/* 从选中空间波函数算自旋轨道 1-RDM：γ_pq = Σ c_D c_D' ⟨D|a†_p a_q|D'⟩ */
void c_rdm_spin(const det_t *masks, const double *coeffs, int n, int m, double *gamma) {
    IdxMap idx; idx_init(&idx, (size_t)n);
    for (int i = 0; i < n; i++) idx_put(&idx, masks[i], i);
    memset(gamma, 0, (size_t)m * m * sizeof(double));
    for (int i = 0; i < n; i++) {
        det_t det = masks[i];
        double ci = coeffs[i];
        for (int q = 0; q < m; q++) {
            if (!((int)((det >> q) & 1))) continue;
            gamma[(size_t)q * m + q] += ci * ci;
            for (int p = 0; p < m; p++) {
                if ((int)((det >> p) & 1)) continue;
                if ((p & 1) != (q & 1)) continue;
                det_t d1 = det ^ (ONE << q);
                int s = (pc(det & ((ONE << q) - 1)) + pc(d1 & ((ONE << p) - 1))) & 1;
                det_t t = d1 | (ONE << p);
                int j = idx_get(&idx, t);
                if (j >= 0) gamma[(size_t)p * m + q] += (s ? -1.0 : 1.0) * ci * coeffs[j];
            }
        }
    }
    idx_free(&idx);
}

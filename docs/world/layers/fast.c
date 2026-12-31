/* The world of prototype/world.py (stage base) and the mind of mind.py, compiled. Same rules, other random numbers.
   valley facts (physics, pits, looks, stocks, flood days) come from the prototype itself; see fast.py. */
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#define K 6
#define NA 12
#define L 5
#define NC 371293            /* 13^5 recipe codes */
#define N 50
#define S 6
#define MM 200
#define MAXP 400
#define T0 6
typedef struct { float B[K][4], B2[K][4], G[K][4], H[K]; } Phys;
typedef struct {
  int T, burn, controller;   /* 0 random 1 oracle 2 rule 3 mind */
  int recall, transfer, kernel, who, sight, when, legacy, head, pit, search, judge;  /* pit 0 look 1 own 2 true; search 0 var 1 book 2 all */
  double trial, tr, corr, pwatch, ywatch;
} Conf;
typedef struct { double food, early, pop, win[3], cpu; int pots, npit, births, deaths; double kinds[4]; double trials, better; } Out;
static const float DOSE[2] = {.6f, 1.3f};
static const int P13[5] = {1, 13, 169, 2197, 28561};
/* ---------- random numbers: one stream for the world, one for the minds */
typedef struct { uint64_t s; } Rng;
static inline uint64_t nx(Rng *r) { uint64_t z = (r->s += 0x9E3779B97F4A7C15ull); z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull; z = (z ^ (z >> 27)) * 0x94D049BB133111EBull; return z ^ (z >> 31); }
static inline double U(Rng *r) { return (nx(r) >> 11) * 0x1.0p-53; }
static inline int I(Rng *r, int n) { return (int)(U(r) * n); }
static inline double Z(Rng *r) { double u = 1 - U(r), v = U(r); return sqrt(-2 * log(u)) * cos(6.283185307179586 * v); }
/* ---------- recipes */
typedef struct { int n; int a[L]; } Rec;
static int code(const Rec *r) { int c = 0; for (int j = 0; j < r->n; j++) c += (r->a[j] + 1) * P13[j]; return c; }
static Rec dec(int c) { Rec r; r.n = 0; while (c) { r.a[r.n++] = c % 13 - 1; c /= 13; } return r; }
static Rec mutate(Rec r, Rng *g) {
  double u = U(g);
  if (r.n && u < .35) { int j = I(g, r.n); r.a[j] ^= 1; }
  else if (r.n && u < .6) { int v = I(g, NA); r.a[I(g, r.n)] = v; }
  else if (r.n > 1 && u < .7) { int j = I(g, r.n - 1), t = r.a[j]; r.a[j] = r.a[j + 1]; r.a[j + 1] = t; }
  else if (u < .9 && r.n < L) { int j = I(g, r.n + 1); for (int k = r.n; k > j; k--) r.a[k] = r.a[k - 1]; r.a[j] = I(g, NA); r.n++; }
  else if (r.n) { int j = I(g, r.n); for (int k = j; k < r.n - 1; k++) r.a[k] = r.a[k + 1]; r.n--; }
  return r;
}
/* ---------- the process */
static inline float foodof(const float *x) { float q = 1 + (x[0]*x[0] + x[1]*x[1] + x[2]*x[2] + x[3]*x[3]) / 3.24f; return .03f + 1 / (q * q); }
static void apply1(const Phys *p, float *x, int a) {
  int k = a / 2; float d = DOSE[a % 2], g = 1 / (1 + expf(-4 * (p->G[k][0]*x[0] + p->G[k][1]*x[1] + p->G[k][2]*x[2] + p->G[k][3]*x[3] - p->H[k])));
  for (int j = 0; j < 4; j++) x[j] += d * (g * p->B[k][j] + (1 - g) * p->B2[k][j]);
}
static void cookn(const Phys *p, float X[4][MM * 4], int n, const Rec *r, float *out) {   /* X is kept; out = food of each condition */
  static float Y[4][MM * 4], g[MM * 4];
  for (int j = 0; j < 4; j++) memcpy(Y[j], X[j], n * sizeof(float));
  for (int s = 0; s < r->n; s++) {
    int k = r->a[s] / 2; float d = DOSE[r->a[s] % 2]; const float *G = p->G[k], *B = p->B[k], *C = p->B2[k]; float H = p->H[k];
    for (int i = 0; i < n; i++) g[i] = -4 * (G[0]*Y[0][i] + G[1]*Y[1][i] + G[2]*Y[2][i] + G[3]*Y[3][i] - H);
    for (int i = 0; i < n; i++) g[i] = 1 / (1 + expf(g[i]));
    for (int j = 0; j < 4; j++) for (int i = 0; i < n; i++) Y[j][i] += d * (g[i] * B[j] + (1 - g[i]) * C[j]);
  }
  for (int i = 0; i < n; i++) { float q = 1 + (Y[0][i]*Y[0][i] + Y[1][i]*Y[1][i] + Y[2][i]*Y[2][i] + Y[3][i]*Y[3][i]) / 3.24f; out[i] = .03f + 1 / (q * q); }
}
/* full search over all recipes, best by food per tick first, leaders re-ranked under the variation of the root */
typedef struct { float v; int c; } VC;
static int topn; static VC top_[L + 1][64]; static int cnt_[L + 1];
static void push(int d, float v, int c) {
  VC *t = top_[d]; int n = cnt_[d];
  if (n == topn && v <= t[n - 1].v) return;
  int j = n < topn ? n : n - 1;
  while (j > 0 && t[j - 1].v < v) { t[j] = t[j - 1]; j--; }
  t[j].v = v; t[j].c = c; if (n < topn) cnt_[d]++;
}
static void deep(const Phys *p, const float *x, int d, int c) {
  push(d, foodof(x), c);
  if (d == L) return;
  for (int k = 0; k < K; k++) {
    float g = 1 / (1 + expf(-4 * (p->G[k][0]*x[0] + p->G[k][1]*x[1] + p->G[k][2]*x[2] + p->G[k][3]*x[3] - p->H[k]))), m[4], y[4];
    for (int j = 0; j < 4; j++) m[j] = g * p->B[k][j] + (1 - g) * p->B2[k][j];
    for (int q = 0; q < 2; q++) { for (int j = 0; j < 4; j++) y[j] = x[j] + DOSE[q] * m[j]; deep(p, y, d + 1, c + (2 * k + q + 1) * P13[d]); }
  }
}
static int cmpvc(const void *a, const void *b) { float x = ((VC *)a)->v, y = ((VC *)b)->v; return x < y ? 1 : x > y ? -1 : 0; }
static int full(const Phys *p, const float *x0, int top, int draws, const float *zz, VC *out) {
  topn = top; memset(cnt_, 0, sizeof cnt_); deep(p, x0, 0, 0); int n = 0; static float X[4][MM * 4], f[MM * 4];
  for (int i = 0; i < draws; i++) for (int j = 0; j < 4; j++) X[j][i] = x0[j] + zz[i * 4 + j];
  for (int d = 0; d <= L; d++) for (int k = 0; k < cnt_[d]; k++) { Rec r = dec(top_[d][k].c); cookn(p, X, draws, &r, f); float m = 0; for (int i = 0; i < draws; i++) m += f[i]; out[n].v = m / draws / (T0 + r.n); out[n++].c = top_[d][k].c; }
  qsort(out, n, sizeof(VC), cmpvc); return n;
}
/* ---------- memory of recipes: one row per pit and recipe */
typedef struct { int n, cap, *pit, *c; double *sw, *sy; int nr, rcap, *rc, *rl; } Mem;
static void clr(Mem *m) { m->n = m->nr = 0; }
static int recix(Mem *m, int c) { for (int j = 0; j < m->nr; j++) if (m->rc[j] == c) return j; return -1; }
static int rowix(Mem *m, int pit, int j) { for (int k = 0; k < m->n; k++) if (m->pit[k] == pit && m->c[k] == j) return k; return -1; }
static void add(Mem *m, int pit, int c, double y, double w) {
  int j = recix(m, c);
  if (j < 0) { if (m->nr == m->rcap) { m->rcap = m->rcap * 2 + 64; m->rc = realloc(m->rc, m->rcap * 4); m->rl = realloc(m->rl, m->rcap * 4); } j = m->nr++; m->rc[j] = c; m->rl[j] = dec(c).n; }
  int k = rowix(m, pit, j);
  if (k < 0) { if (m->n == m->cap) { m->cap = m->cap * 2 + 64; m->pit = realloc(m->pit, m->cap * 4); m->c = realloc(m->c, m->cap * 4); m->sw = realloc(m->sw, m->cap * 8); m->sy = realloc(m->sy, m->cap * 8); } k = m->n++; m->pit[k] = pit; m->c[k] = j; m->sw[k] = m->sy[k] = 0; }
  m->sw[k] += w; m->sy[k] += w * y;
}
/* ---------- everything */
static Conf C; static const Phys *TP, *HP; static Rng gw, gm, gt;
static const float *PX, *PL, *ZB; static const double *PS, *PW; static const int *PF, *PI, *POC; static const double *PIY, *POV;
static int npit, pid[S], alive[N], busy[N], age[N], span[N], hold[N], lsrc[N], qn[N], qp[N], qk[N][L + 2], qa[N][L + 2], t; static double e[N], stock[S], floodat[S], ly[N], made[N]; static float x[N][4]; static Rec rec[N], lrec[N];
static float *tru[S]; static double kern[MAXP][S], door[N]; static Mem mem[N], all;
static float CX[S][4][MM * 4]; static int cn[S], *colix[S], ncol[S], colcap[S]; static float *cols[S];
static int nbook, book[256], nown[S], own[S][512]; static float ownF[S][512][MM], lookB[S][512];
typedef struct { float lw[MM], w[MM], pb[512]; int has, dirty; } Bel; static Bel bel[N + 1][S];
static double W[S][20000], Y[S][20000]; static int *mark, *mval, stampn;
static double truth(int q, int c) {
  float *v = &tru[q][c];
  if (isnan(*v) || *v < 0) { static float X[4][MM * 4], f[MM * 4]; const float *p = PX + 4 * pid[q]; for (int i = 0; i < 24; i++) for (int j = 0; j < 4; j++) X[j][i] = p[j] + ZB[i * 4 + j]; Rec r = dec(c); cookn(TP, X, 24, &r, f); double m = 0; for (int i = 0; i < 24; i++) m += f[i]; *v = m / 24; }
  return *v;
}
static double trate(int q, int c) { return truth(q, c) / (T0 + dec(c).n); }
static int slotof(int p) { for (int q = 0; q < S; q++) if (pid[q] == p) return q; return -1; }
static float *col(int q, int c) {       /* food of recipe c in every imagined root of pit q */
  if (colix[q][c] < 0) {
    if (ncol[q] == colcap[q]) { colcap[q] = colcap[q] * 2 + 256; cols[q] = realloc(cols[q], (size_t)colcap[q] * MM * 4); }
    Rec r = dec(c); static float f[MM * 4]; cookn(HP, CX[q], cn[q], &r, f); memcpy(cols[q] + (size_t)ncol[q] * MM, f, cn[q] * 4); colix[q][c] = ncol[q]++;
  }
  return cols[q] + (size_t)colix[q][c] * MM;
}
static void sees(int q) {               /* imagined roots of a new pit and the recipes thought of there */
  const float *lk = PL + 2 * pid[q]; double pr[4] = {1.3 * 1.8, -1.1 * 1.8, .9 * 1.8, -.8 * 1.8}, v = 1 / (1 / .25 + 1 / .0625); static float X[4][MM * 4], f[MM * 4], V[4][MM * 4];
  if (C.pit == 2 && HP == TP) { cn[q] = 24; for (int i = 0; i < 24; i++) for (int j = 0; j < 4; j++) CX[q][j][i] = PX[4 * pid[q] + j] + ZB[i * 4 + j]; }
  else {
    int n = MM; for (int i = 0; i < n; i++) for (int j = 0; j < 4; j++) X[j][i] = j < 2 ? (pr[j] / .25 + lk[j] / .0625) * v + sqrt(v) * Z(&gt) : pr[j] + .5 * Z(&gt);
    if (C.pit == 2) {                    /* perfect pit sense under imperfect principles: the pictures that best explain the true food of 150 recipes */
      static int g[150]; int ng = 0; for (int k = 0; k < 150; k++) { if (nbook) { if (k < nbook) g[ng++] = nbook <= 150 ? book[k] : book[I(&gt, nbook)]; } else { Rec r; r.n = 1 + I(&gt, L); for (int j = 0; j < r.n; j++) r.a[j] = I(&gt, NA); g[ng++] = code(&r); } }
      double wide[3] = {.5, .2, .1};
      for (int rd = 0; rd < 4; rd++) {
        static VC er[MM * 4]; for (int i = 0; i < n; i++) er[i].v = 0, er[i].c = i;
        for (int k = 0; k < ng; k++) { Rec r = dec(g[k]); float y = log(truth(q, g[k])); cookn(HP, X, n, &r, f); for (int i = 0; i < n; i++) { float d = logf(f[i]) - y; er[i].v -= d * d; } }
        qsort(er, n, sizeof(VC), cmpvc); int m = 24;
        for (int i = 0; i < m; i++) for (int j = 0; j < 4; j++) V[j][i] = X[j][er[i].c];
        if (rd == 3) { n = m; } else { n = m; for (int h = 0; h < 24; h++) for (int i = 0; i < m; i++, n++) for (int j = 0; j < 4; j++) V[j][n] = V[j][i] + wide[rd] * Z(&gt); }
        memcpy(X, V, sizeof X);
      }
    }
    cn[q] = n; for (int i = 0; i < n; i++) for (int j = 0; j < 4; j++) CX[q][j][i] = X[j][i] + .12 * Z(&gt);
  }
  memset(colix[q], 0xFF, NC * 4); ncol[q] = 0; nown[q] = 0;
  if (C.search) for (int k = 0; k < nbook; k++) own[q][nown[q]++] = book[k];
  if (C.search == 2) {
    int nx_ = C.pit == 2 ? 1 : 17, take = C.pit == 2 ? 20 : 6; static VC o[400];
    for (int h = 0; h < nx_; h++) {
      float x0[4]; for (int j = 0; j < 4; j++) { if (h) x0[j] = CX[q][j][h - 1]; else { double m = 0; for (int i = 0; i < cn[q]; i++) m += CX[q][j][i]; x0[j] = m / cn[q]; } }
      int n = full(HP, x0, 40, 16, ZB, o); for (int k = 0; k < take && k < n; k++) { int dup = 0; for (int a = 0; a < nown[q]; a++) dup |= own[q][a] == o[k].c; if (!dup) own[q][nown[q]++] = o[k].c; }
    }
  }
  for (int k = 0; k < nown[q]; k++) { float *c = col(q, own[q][k]), m = 0; memcpy(ownF[q][k], c, cn[q] * 4); for (int i = 0; i < cn[q]; i++) m += c[i]; lookB[q][k] = m / cn[q]; }
}
static void openpit(int q, int first) {
  int p = npit++; pid[q] = p; stock[q] = PS[p] * (first ? PW[p] : 1); floodat[q] = t + PF[p];
  for (int c = 0; c < NC; c++) tru[q][c] = -1;
  for (int i = 0; i <= N; i++) bel[i][q].has = 0;
}
static void opened(int q) {
  int p = pid[q];
  for (int a = 0; a < npit; a++) for (int s = 0; s < S; s++) if (s == q || a == p) {
    double d = 0; if (C.kernel) for (int j = 0; j < 4; j++) { double z = PX[4 * a + j] - PX[4 * pid[s] + j]; d += z * z; } else for (int j = 0; j < 2; j++) { double z = PL[2 * a + j] - PL[2 * pid[s] + j]; d += z * z; }
    kern[a][s] = a == pid[s] ? 1 : .35 * exp(-d / .5);
  }
  if (C.head) sees(q);
}
static void evidence(int i, int how, int p, int c, double y) {
  int q = slotof(p); if (q < 0) return; Bel *b = &bel[i][q]; float *f = col(q, c); int n = cn[q];
  float sd2 = .0225 + ((C.recall && !how) || (C.sight && how) ? .01 : .04 + (how ? .2025 : 0)), ly_ = log(y > 1e-3 ? y : 1e-3);
  if (!b->has) { memset(b->lw, 0, sizeof b->lw); b->has = 1; }
  for (int k = 0; k < n; k++) { float d = ly_ - logf(f[k]); b->lw[k] = .995f * b->lw[k] - d * d / 2 / sd2; }
  b->dirty = 1;
}
typedef struct { double v; int q, c; } Offer;
static int cmpo(const void *a, const void *b) { double u = ((Offer *)a)->v, v = ((Offer *)b)->v; return u < v ? 1 : u > v ? -1 : 0; }
static void value(int i) {
  Mem *m = &mem[i]; for (int q = 0; q < S; q++) { memset(W[q], 0, m->nr * 8); memset(Y[q], 0, m->nr * 8); for (int k = 0; k < m->n; k++) { double w = kern[m->pit[k]][q]; W[q][m->c[k]] += w * m->sw[k]; Y[q][m->c[k]] += w * m->sy[k]; } }
}
#define VAL(q, j) ((Y[q][j] + .2 * .06) / (W[q][j] + .2) / (T0 + m->rl[j]))
static void pick(int i, Offer *b) {     /* the watcher's choice: best known recipe at every open pit, best pit first. value(i) was called */
  Mem *m = &mem[i];
  for (int q = 0; q < S; q++) {
    int ic = PI[pid[q]], il = dec(ic).n; double y = PIY[pid[q]];
    b[q].q = q; b[q].c = ic;
    if (C.transfer && m->nr) { b[q].v = trate(q, ic); for (int j = 0; j < m->nr; j++) { double v = truth(q, m->rc[j]) / (T0 + m->rl[j]); if (v > b[q].v) b[q].v = v, b[q].c = m->rc[j]; } continue; }
    int bj = -1; double bv = -1;
    for (int j = 0; j < m->nr; j++) { double v = VAL(q, j); if (v > bv) bv = v, bj = j; if (m->rc[j] == ic) y = (Y[q][j] + PIY[pid[q]]) / (W[q][j] + 1); }
    b[q].v = y / (T0 + il); if (bj >= 0 && bv > b[q].v) b[q].v = bv, b[q].c = m->rc[bj];
  }
  qsort(b, S, sizeof(Offer), cmpo);
}
static void offers(int i, Offer *b, Offer *pure) {
  Mem *m = &mem[i]; stampn++; for (int j = 0; j < m->nr; j++) mark[m->rc[j]] = stampn, mval[m->rc[j]] = j;
  int tp[S][5], nt = m->nr < 5 ? m->nr : 5; double bq = -1; int vq = 0;
  for (int q = 0; q < S; q++) { double tv[5]; int n = 0; for (int j = 0; j < m->nr; j++) { double v = VAL(q, j); if (n == 5 && v <= tv[4]) continue; int k = n < 5 ? n : 4; while (k > 0 && tv[k - 1] < v) { tv[k] = tv[k - 1]; tp[q][k] = tp[q][k - 1]; k--; } tv[k] = v; tp[q][k] = j; if (n < 5) n++; } if (n && tv[0] > bq) bq = tv[0], vq = q; }
  int var[16], nv = 0;
  if (!C.search) { if (!m->nr || U(&gt) >= .7) vq = I(&gt, S); Rec base = dec(m->nr ? m->rc[tp[vq][0]] : PI[pid[vq]]); for (; nv < 16; nv++) { Rec r = mutate(base, &gt); var[nv] = code(&r); } }
  pure->v = -1;
  for (int q = 0; q < S; q++) {
    Bel *h = &bel[i][q]; int u = C.pit == 1 && h->has, n = cn[q]; const float *pb = lookB[q];
    if (u) { if (h->dirty) { float mx = -1e30, s = 0; for (int k = 0; k < n; k++) mx = h->lw[k] > mx ? h->lw[k] : mx; for (int k = 0; k < n; k++) h->w[k] = expf(h->lw[k] - mx); for (int k = 0; k < n; k++) s += h->w[k]; for (int k = 0; k < n; k++) h->w[k] /= s; for (int a = 0; a < nown[q]; a++) { float z = 0; const float *f = ownF[q][a]; for (int k = 0; k < n; k++) z += h->w[k] * f[k]; h->pb[a] = z; } h->dirty = 0; } pb = h->pb; }
    b[q].q = q; b[q].v = -1; int ne = 1 + nt + (vq == q ? nv : 0);
    for (int a = 0; a < nown[q] + ne; a++) {
      int c, k = a - nown[q]; double pr;
      if (k < 0) { c = own[q][a]; pr = pb[a]; }
      else { static float tmp[MM * 4]; const float *f; c = k == 0 ? PI[pid[q]] : k <= nt ? m->rc[tp[q][k - 1]] : var[k - 1 - nt]; if (k > nt) { Rec r = dec(c); cookn(HP, CX[q], n, &r, tmp); f = tmp; } else f = col(q, c); float z = 0; if (u) for (int g = 0; g < n; g++) z += h->w[g] * f[g]; else { for (int g = 0; g < n; g++) z += f[g]; z /= n; } pr = z; }
      int len = c >= P13[4] ? 5 : c >= P13[3] ? 4 : c >= P13[2] ? 3 : c >= P13[1] ? 2 : c > 0; double v = pr / (T0 + len);
      if (v > pure->v) pure->v = v, pure->q = q, pure->c = c;
      if (mark[c] == stampn) { int j = mval[c]; v = (C.corr * pr + Y[q][j]) / (C.corr + W[q][j]) / (T0 + len); }
      if (v > b[q].v) b[q].v = v, b[q].c = c;
    }
  }
  qsort(b, S, sizeof(Offer), cmpo);
}
static int known(int i, int p, int c) { int j = recix(&mem[i], c); return j >= 0 && rowix(&mem[i], p, j) >= 0; }
static int vary0(int i, int q, Rec r) { Rec z = mutate(r, &gm); for (int h = 0; h < 12; h++) { if (!known(i, pid[q], code(&z))) break; z = mutate(r, &gm); if (h >= 6) z = mutate(z, &gm); } return code(&z); }
static int vary(int i, int q, int c) {
  Rec r = dec(c);
  if (C.trial > 0 && U(&gt) < C.trial) { int b = 0; double bv = -1; for (int k = 0; k < 20; k++) { int z = vary0(i, q, r); double v = trate(q, z); if (v > bv) bv = v, b = z; } return b; }
  return vary0(i, q, r);
}
static void plan(int i, int q, int c) { Rec r = dec(c); qn[i] = r.n + 2; qp[i] = 0; qk[i][0] = 1; qa[i][0] = q; for (int j = 0; j < r.n; j++) qk[i][j + 1] = 2, qa[i][j + 1] = r.a[j]; qk[i][r.n + 1] = 3; qa[i][r.n + 1] = 0; }
static double ntrial, nbetter;
static void decide(int i) {
  if (C.controller == 0) { int q = I(&gm, S); Rec r; r.n = I(&gm, L + 1); for (int j = 0; j < r.n; j++) r.a[j] = I(&gm, NA); plan(i, q, code(&r)); return; }
  if (C.controller == 1) { int b = 0; for (int q = 1; q < S; q++) if (POV[pid[q]] > POV[pid[b]]) b = q; plan(i, b, POC[pid[b]]); return; }
  if (C.controller == 2) { int b = 0; double bv = -1; for (int q = 0; q < S; q++) { double v = PIY[pid[q]] / (T0 + dec(PI[pid[q]]).n); if (v > bv) bv = v, b = q; } plan(i, b, PI[pid[b]]); return; }
  if (U(&gm) < (C.ywatch > 0 && age[i] < 150 ? C.ywatch : C.pwatch * (age[i] < 40 ? 2 : 1))) {
    int c[N], n = 0, w = -1; for (int j = 0; j < N; j++) if (alive[j] && lsrc[j] >= 0 && j != i) c[n++] = j;
    if (n) {
      if (C.who || C.sight) { double bv = -1; for (int k = 0; k < n; k++) if (slotof(lsrc[c[k]]) >= 0 && door[c[k]] > bv) bv = door[c[k]], w = c[k]; }
      if (w < 0) { double be = -1e9; for (int k = 0; k < 6 && k < n; k++) { int z = k + I(&gm, n - k), s = c[z]; c[z] = c[k]; c[k] = s; if (e[s] > be) be = e[s], w = s; } }
      qn[i] = 1; qp[i] = 0; qk[i][0] = 4; qa[i][0] = w; return;
    }
  }
  Offer b[S], pure, me[S]; value(i);
  if (!C.head) pick(i, b);
  else {
    offers(i, b, &pure);
    if (C.judge || C.transfer) {
      pick(i, me); Offer o = b[0]; double v = trate(o.q, o.c), u = trate(me[0].q, me[0].c); if (u > v) v = u, o = me[0];
      if (C.judge && (u = trate(pure.q, pure.c)) > v) v = u, o = pure;
      Offer z[S]; int n = 1; z[0] = o; for (int k = 0; k < S; k++) if (b[k].q != o.q) z[n++] = b[k]; memcpy(b, z, sizeof z);
    }
  }
  double eps = C.tr * (.12 + .5 * pow(.5, age[i] / 180.));
  int q = b[0].q, c = b[0].c;
  if (U(&gm) < eps) {
    int k = (int)(-.1 * log(1 - U(&gm))); if (k > S - 1) k = S - 1;
    int z = vary(i, b[k].q, b[k].c); double u = trate(b[k].q, z), v = trate(q, c); ntrial++; nbetter += u > v;
    if (!C.when || u > v) q = b[k].q, c = z;
  }
  plan(i, q, c);
}
static void learn(int i, int how, int j, int p, int c, double y) {
  int q = slotof(p); double wt = 0;
  if (!how && (C.who || C.sight)) door[i] = q >= 0 ? trate(q, c) : 0;
  if (C.legacy && !how) { add(&all, p, c, y, 1); if (C.head && C.pit == 1) evidence(N, 0, p, c, y); }
  if (C.sight && how) { c = code(&lrec[j]); wt = 10; } else if ((C.recall || C.transfer) && q >= 0) wt = 20;
  if (wt && q >= 0) y = truth(q, c);
  add(&mem[i], p, c, y, wt ? wt : how ? .6 : 1);
  if (C.head && C.pit == 1) evidence(i, how, p, c, y);
}
/* legacy 1: recipes with all their weight and beliefs about pits; 2: recipes, none counting for more than ten pots; 3: beliefs about pits only */
#define CAP(w) (C.legacy == 2 && (w) > 10 ? 10 : (w))
static void newborn(int i) {
  clr(&mem[i]); for (int q = 0; q < S; q++) bel[i][q].has = 0;
  if (!C.legacy) return;
  Mem *a = &all; static double v[200000]; for (int k = 0; k < a->n; k++) v[k] = a->sy[k] / (a->sw[k] + 1);
  if (C.legacy < 3) for (int p = 0; p < npit; p++) {
    if (slotof(p) >= 0) { for (int k = 0; k < a->n; k++) if (a->pit[k] == p) add(&mem[i], p, a->rc[a->c[k]], a->sy[k] / a->sw[k], CAP(a->sw[k])); continue; }
    int tk[10], n = 0; for (int k = 0; k < a->n; k++) if (a->pit[k] == p) { if (n == 10 && v[k] <= v[tk[9]]) continue; int s = n < 10 ? n++ : 9; while (s > 0 && v[tk[s - 1]] < v[k]) { tk[s] = tk[s - 1]; s--; } tk[s] = k; }
    for (int s = 0; s < n; s++) add(&mem[i], p, a->rc[a->c[tk[s]]], a->sy[tk[s]] / a->sw[tk[s]], CAP(a->sw[tk[s]]));
  }
  if (C.head && C.pit == 1 && C.legacy != 2) for (int q = 0; q < S; q++) if (bel[N][q].has) { memcpy(bel[i][q].lw, bel[N][q].lw, sizeof bel[i][q].lw); bel[i][q].has = bel[i][q].dirty = 1; }
}
int best(const Phys *p, const float *x0, int top, int draws, const float *zz, float *v, int *c, int k) { static VC o[400]; int n = full(p, x0, top, draws, zz, o); if (n > k) n = k; for (int i = 0; i < n; i++) v[i] = o[i].v, c[i] = o[i].c; return n; }
void sim(const Conf *cf, uint64_t seed, const Phys *tp, const Phys *hp, int nb, const int *bk, const float *px, const float *pl, const double *ps, const double *pw, const int *pf, const int *pi, const double *piy, const int *poc, const double *pov, const float *zb, Out *o) {
  C = *cf; TP = tp; HP = hp; PX = px; PL = pl; PS = ps; PW = pw; PF = pf; PI = pi; PIY = piy; POC = poc; POV = pov; ZB = zb; nbook = C.search ? nb : 0; for (int k = 0; k < nbook; k++) book[k] = bk[k];
  gw.s = seed * 3 + 1; gm.s = seed * 7919 + 12345; gt.s = seed * 104729 + 99; for (int k = 0; k < 9; k++) nx(&gw), nx(&gm), nx(&gt); gw.s ^= nx(&gt); gm.s ^= nx(&gw);
  if (!mark) { mark = calloc(NC, 4); mval = calloc(NC, 4); for (int q = 0; q < S; q++) tru[q] = malloc(NC * 4), colix[q] = malloc(NC * 4); }
  t = npit = 0; clr(&all); ntrial = nbetter = 0; memset(o, 0, sizeof *o); int T = C.T;
  for (int i = 0; i < N; i++) { alive[i] = 1; e[i] = 1; age[i] = I(&gw, 1000); span[i] = 1000 + I(&gw, 400); busy[i] = 0; hold[i] = lsrc[i] = -1; qn[i] = qp[i] = 0; clr(&mem[i]); lrec[i].n = 0; door[i] = 0; }
  for (int q = 0; q < S; q++) openpit(q, 1);
  for (int q = 0; q < S; q++) opened(q);
  static struct { int i, how, j, p, c; double y; } nw[2 * N];
  for (int tt = 0; tt < T; tt++) {
    int kind[N], arg[N], ok[N], n = 0; double sum = 0;
    for (int i = 0; i < N; i++) { kind[i] = 0; ok[i] = alive[i] && !busy[i]; if (ok[i]) { if (qp[i] >= qn[i]) decide(i); kind[i] = qk[i][qp[i]]; arg[i] = qa[i][qp[i]++]; o->kinds[kind[i] - 1]++; } }
    t++;
    for (int i = 0; i < N; i++) if (busy[i] > 0) busy[i]--;
    for (int i = 0; i < N; i++) if (ok[i]) {
      if (kind[i] == 1) { int q = arg[i]; hold[i] = pid[q]; for (int j = 0; j < 4; j++) x[i][j] = PX[4 * pid[q] + j] + .12 * Z(&gw); rec[i].n = 0; busy[i] = 4; stock[q]--; }
      else if (kind[i] == 2 && hold[i] >= 0 && rec[i].n < L) { apply1(TP, x[i], arg[i]); rec[i].a[rec[i].n++] = arg[i]; }
      else if (kind[i] == 3 && hold[i] >= 0) { double y = foodof(x[i]) * exp(.2 * Z(&gw) - .02); sum += y; o->pots++; e[i] = e[i] + y > 3 ? 3 : e[i] + y; lsrc[i] = hold[i]; lrec[i] = rec[i]; ly[i] = y; hold[i] = -1; nw[n].i = i; nw[n].how = 0; nw[n].j = i; nw[n].p = lsrc[i]; nw[n].c = code(&rec[i]); nw[n++].y = y; }
    }
    for (int i = 0; i < N; i++) if (ok[i] && kind[i] == 4) { int j = arg[i]; if (alive[j] && lsrc[j] >= 0) { Rec r = lrec[j]; for (int s = 0; s < r.n; s++) if (U(&gw) < .25) { int d = r.a[s] % 2 + (U(&gw) < .5 ? 1 : -1); d = d < 0 ? 0 : d > 1 ? 1 : d; r.a[s] = r.a[s] / 2 * 2 + d; } nw[n].i = i; nw[n].how = 1; nw[n].j = j; nw[n].p = lsrc[j]; nw[n].c = code(&r); nw[n++].y = ly[j] * exp(.25 * Z(&gw)); } }
    int dead[N], was[N]; for (int i = 0; i < N; i++) { was[i] = alive[i]; dead[i] = 0; if (alive[i]) { age[i]++; e[i] -= .01; if (e[i] <= 0 || age[i] > span[i]) dead[i] = 1, alive[i] = 0, o->deaths++; } }
    int bn[N], nbn = 0;
    for (int i = 0; i < N; i++) if (!was[i]) { int c[N], m = 0; for (int j = 0; j < N; j++) if (alive[j] && e[j] > 2) c[m++] = j; if (m) { e[c[I(&gw, m)]] -= 1; o->births++; } else if (U(&gw) >= .004) continue; alive[i] = 1; e[i] = 1; age[i] = 0; span[i] = 1000 + I(&gw, 400); busy[i] = 0; hold[i] = lsrc[i] = -1; bn[nbn++] = i; }
    for (int q = 0; q < S; q++) if (stock[q] <= 0 || t >= floodat[q]) { openpit(q, 0); opened(q); }
    for (int k = 0; k < nbn; k++) { qn[bn[k]] = qp[bn[k]] = 0; newborn(bn[k]); }
    if (C.controller == 3) for (int k = 0; k < n; k++) learn(nw[k].i, nw[k].how, nw[k].j, nw[k].p, nw[k].c, nw[k].y);
    if (tt >= C.burn) { o->food += sum; o->win[(tt - C.burn) * 3 / (T - C.burn)] += sum; for (int i = 0; i < N; i++) o->pop += alive[i]; } else o->early += sum;
  }
  o->food /= (double)N * (T - C.burn); o->early /= (double)N * C.burn; o->pop /= T - C.burn; for (int k = 0; k < 3; k++) o->win[k] /= (double)N * (T - C.burn) / 3; o->npit = npit; o->trials = ntrial; o->better = nbetter;
}

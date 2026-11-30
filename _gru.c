#include <math.h>
/* 시원이 뇌(GRU)의 한 걸음 / 앞으로 / 뒤로 계산을 C로(빠르게). numpy 판과 같은 식, 합 순서만 달라 끝자리 반올림 차이가 날 수 있음.
   모든 행렬은 행 우선(row-major), double. */

static inline double sigm(double x) { return 1.0 / (1.0 + exp(-x)); }

/* y[0:m] = A[m x n] @ x (행 간격 lda) */
static inline void mv(const double *A, long lda, const double *x, long m, long n, double *y) {
    for (long i = 0; i < m; i++) {
        const double *a = A + i * lda; double acc = 0.0;
        for (long j = 0; j < n; j++) acc += a[j] * x[j];
        y[i] = acc;
    }
}

/* 한 걸음: a = Wx[:, :De] @ E[prev] + Wx[:, De:] @ s + b ; u = Wh @ h ; GRU ; h *= mask ; 말소리 점수 lg */
void gru_step(const double *Wx, long D, long De, const double *E, long prev, const double *s, const double *b,
              const double *Wh, long H, const double *h, const double *mask,
              const double *Wo, long V, const double *Ws, long Ds, const double *bo, int ws_off, int modal, long ts0, long ts1,
              double *hout, double *lg, double *a, double *u) {
    const double *e = E + prev * De;
    for (long i = 0; i < 3 * H; i++) {
        const double *w = Wx + i * D; double acc = 0.0;
        for (long j = 0; j < De; j++) acc += w[j] * e[j];
        double acc2 = 0.0;
        for (long j = 0; j < D - De; j++) acc2 += w[De + j] * s[j];
        a[i] = acc + acc2 + b[i];
    }
    mv(Wh, H, h, 3 * H, H, u);
    for (long k = 0; k < H; k++) {
        double z = sigm(a[k] + u[k]), r = sigm(a[H + k] + u[H + k]);
        double n = tanh(a[2 * H + k] + r * u[2 * H + k]);
        double hp = (1.0 - z) * n + z * h[k];
        hout[k] = hp * mask[k];
    }
    for (long i = 0; i < V; i++) {
        const double *w = Wo + i * H; double acc = 0.0;
        for (long j = 0; j < H; j++) acc += w[j] * hout[j];
        if (!ws_off) { const double *ws = Ws + i * Ds; double a2 = 0.0; for (long j = 0; j < Ds; j++) a2 += ws[j] * s[j]; acc += a2; }
        lg[i] = acc + bo[i];
    }
    if (modal) for (long i = ts0; i < ts1; i++) lg[i] = -1e9;
}

/* 앞으로(배울 때): A[T x 3H]는 이미 계산됨. */
void gru_forward(const double *A, const double *Wh, const double *h0, const double *mask, long T, long H,
                 double *Z, double *R, double *N, double *Un, double *Hp, double *Hs, double *Mt, double *u) {
    const double *h = h0;
    for (long t = 0; t < T; t++) {
        mv(Wh, H, h, 3 * H, H, u);
        const double *at = A + t * 3 * H;
        for (long k = 0; k < H; k++) {
            double z = sigm(at[k] + u[k]), r = sigm(at[H + k] + u[H + k]);
            double n = tanh(at[2 * H + k] + r * u[2 * H + k]);
            Hp[t * H + k] = h[k];
            double hp = (1.0 - z) * n + z * h[k];
            Mt[t * H + k] = mask[k];
            Z[t * H + k] = z; R[t * H + k] = r; N[t * H + k] = n; Un[t * H + k] = u[2 * H + k];
            Hs[t * H + k] = hp * mask[k];
        }
        h = Hs + t * H;
    }
}

/* 뒤로: dA, dU 채움. */
void gru_backward(const double *dHo, const double *Mt, const double *Z, const double *R, const double *N, const double *Un,
                  const double *Hp, const double *Wh, long T, long H, double *dA, double *dU, double *dh, double *dhn) {
    for (long k = 0; k < H; k++) dhn[k] = 0.0;
    for (long t = T - 1; t >= 0; t--) {
        for (long k = 0; k < H; k++) {
            double d = (dHo[t * H + k] + dhn[k]) * Mt[t * H + k];
            double z = Z[t * H + k], r = R[t * H + k], n = N[t * H + k];
            double dnp = d * (1.0 - z) * (1.0 - n * n);
            double dzp = d * (Hp[t * H + k] - n) * z * (1.0 - z);
            double drp = dnp * Un[t * H + k] * r * (1.0 - r);
            dA[t * 3 * H + k] = dzp; dA[t * 3 * H + H + k] = drp; dA[t * 3 * H + 2 * H + k] = dnp;
            dU[t * 3 * H + k] = dzp; dU[t * 3 * H + H + k] = drp; dU[t * 3 * H + 2 * H + k] = dnp * r;
            dh[k] = d * z;
        }
        /* dhn = dh + Wh^T @ dU[t] */
        for (long k = 0; k < H; k++) dhn[k] = 0.0;
        const double *du = dU + t * 3 * H;
        for (long i = 0; i < 3 * H; i++) {
            const double *w = Wh + i * H; double c = du[i];
            for (long k = 0; k < H; k++) dhn[k] += w[k] * c;
        }
        for (long k = 0; k < H; k++) dhn[k] = dh[k] + dhn[k];
    }
}

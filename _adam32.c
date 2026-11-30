#include <math.h>
/* Adam 한 걸음, 32비트 판(SIWON_F32). numpy 판과 같은 식. */
void adam32(float *g, float *m, float *v, float *p, long n, float sc, float b1, float ob1, float b2, float ob2, float c1, float c2, float lr) {
    for (long j = 0; j < n; j++) {
        float gk = g[j] * sc;
        float mm = m[j] * b1 + ob1 * gk; m[j] = mm;
        float vv = v[j] * b2 + ob2 * gk * gk; v[j] = vv;
        float vh = sqrtf(vv / c2) + 1e-8f;
        p[j] -= (mm / c1) * lr / vh;
    }
}

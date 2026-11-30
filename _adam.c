#include <math.h>
/* Adam 한 걸음(numpy 코드와 같은 순서의 계산 → 결과 비트까지 같음). 2차원 덩어리: 행 nr, 열 nc, 행 간격 rs(원소 수). */
void adam(double *g, double *m, double *v, double *p, long nr, long nc, long rs_g, long rs,
          double sc, double b1, double ob1, double b2, double ob2, double c1, double c2, double lr) {
    for (long r = 0; r < nr; r++) {
        double *gr = g + r * rs_g, *mr = m + r * rs, *vr = v + r * rs, *pr = p + r * rs;
        for (long j = 0; j < nc; j++) {
            double gk = gr[j] * sc;
            double mm = mr[j] * b1; double t1 = ob1 * gk; mm = mm + t1; mr[j] = mm;
            double vv = vr[j] * b2; t1 = ob2 * gk; t1 = t1 * gk; vv = vv + t1; vr[j] = vv;
            double vh = vv / c2; vh = sqrt(vh); vh = vh + 1e-8;
            double mh = mm / c1; mh = mh * lr; mh = mh / vh;
            pr[j] = pr[j] - mh;
        }
    }
}

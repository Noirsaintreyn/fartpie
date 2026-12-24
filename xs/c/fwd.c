/* forward filter for a K-state HMM: logB (T x K, row-major), A (K x K), pi (K) -> filtered P(state_t | data_1..t) (T x K). No look-ahead. */
#include <math.h>
void fwd(const double *logB, const double *A, const double *pi, int T, int K, double *out) {
    double a[16], b[16];
    for (int k = 0; k < K; k++) a[k] = pi[k];
    for (int t = 0; t < T; t++) {
        double mx = -1e300; for (int k = 0; k < K; k++) if (logB[t*K+k] > mx) mx = logB[t*K+k];
        double s = 0;
        for (int j = 0; j < K; j++) {
            double p = 0; if (t == 0) p = a[j]; else for (int i = 0; i < K; i++) p += a[i] * A[i*K+j];
            b[j] = p * exp(logB[t*K+j] - mx); s += b[j];
        }
        for (int k = 0; k < K; k++) { a[k] = s > 0 ? b[k] / s : 1.0 / K; out[t*K+k] = a[k]; }
    }
}

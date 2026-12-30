/* gf2solve.c - Gaussian elimination over GF(2) on 64-bit words (revision, Section 4.4 scalability).
   Build:  gcc -O3 -march=native -shared -fPIC gf2solve.c -o gf2solve.so
   int gf2_solve(uint64_t *M, int n, int words, uint8_t *x)
     M : n rows of `words` 64-bit words holding the augmented matrix [A | b], bit c of a row in word c/64,
         bit position c%64 (LSB first); the right-hand side is column n.
     x : output, n bytes.  Returns the rank of A. */
#include <stdint.h>
#include <string.h>

int gf2_solve(uint64_t *M, int n, int words, uint8_t *x) {
    int r = 0;
    int *piv = (int *)__builtin_alloca(sizeof(int) * (n + 1));
    for (int col = 0; col < n && r < n; col++) {
        int w = col >> 6; uint64_t m = 1ULL << (col & 63);
        int p = -1;
        for (int i = r; i < n; i++) if (M[(size_t)i * words + w] & m) { p = i; break; }
        if (p < 0) continue;
        if (p != r) for (int k = 0; k < words; k++) {
            uint64_t t = M[(size_t)p * words + k]; M[(size_t)p * words + k] = M[(size_t)r * words + k]; M[(size_t)r * words + k] = t; }
        uint64_t *R = M + (size_t)r * words;
        for (int i = 0; i < n; i++) {
            if (i == r) continue;
            uint64_t *Q = M + (size_t)i * words;
            if (Q[w] & m) for (int k = w; k < words; k++) Q[k] ^= R[k];
        }
        piv[r++] = col;
    }
    memset(x, 0, n);
    for (int i = 0; i < r; i++) x[piv[i]] = (M[(size_t)i * words + (n >> 6)] >> (n & 63)) & 1;
    return r;
}

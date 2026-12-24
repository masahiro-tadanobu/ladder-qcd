/* Two-rung gate on block-sparse theta. Offsets < 0 mark absent rung states. */
#include <complex.h>
#include <stdint.h>
typedef double complex z;
typedef int64_t idx;

void gate(idx ngroups, const idx *gl, const idx *gr, const idx *npairs, const idx *const *pairs, const z *const *U,
          const idx *dl, const idx *dr,
          const idx *min_l, const idx *row_in, const idx *min_r, const idx *col_in, const idx *width_in, const z *in,
          const idx *mout_l, const idx *row_out, const idx *mout_r, const idx *col_out, const idx *width_out, z *out)
{
    for (idx g = 0; g < ngroups; g++) {
        const idx l = gl[g], r = gr[g], n = npairs[g], a = dl[l], b = dr[r];
        const idx *p = pairs[g];
        for (idx k = 0; k < n; k++) {
            const idx x = 48*l + p[2*k], y = 48*r + p[2*k+1], m = min_l[x];
            if (m < 0 || m != min_r[y]) continue;
            const z *src = in + row_in[x] + col_in[y];
            for (idx j = 0; j < n; j++) {
                const z u = U[g][j*n + k];
                if (cabs(u) < 1e-15) continue;
                const idx X = 48*l + p[2*j], Y = 48*r + p[2*j+1], M = mout_l[X];
                if (M < 0 || M != mout_r[Y]) continue;
                z *dst = out + row_out[X] + col_out[Y];
                for (idx c = 0; c < a; c++)
                    for (idx d = 0; d < b; d++)
                        dst[c*width_out[M] + d] += u * src[c*width_in[m] + d];
            }
        }
    }
}

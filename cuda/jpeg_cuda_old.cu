/*
 * jpeg_cuda.cu  –  GPU kernels for DCT encode / decode
 *
 * Launch geometry (both kernels):
 *   grid  = dim3(blocks_x, blocks_y)      one block per 8x8 image tile
 *   block = dim3(8, 8)                     one thread per coefficient (u,v)
 *
 * Shared memory layout:
 *   encode_kernel : s_pixels[8][8]  – tile pixels loaded once, reused 64 times
 *   decode_kernel : s_freq[8][8]    – dequantised coeffs loaded once, reused 64 times
 */

#include "jpeg.h"
#include <math.h>
#include <stdio.h>

/* ------------------------------------------------------------------ */
/* Quantisation table in constant memory – broadcast read, zero cost  */
/* ------------------------------------------------------------------ */
__constant__ uint8_t d_Q[8][8] = {
    {16,11,10,16,24,40,51,61},
    {12,12,14,19,26,58,60,55},
    {14,13,16,24,40,57,69,56},
    {14,17,22,29,51,87,80,62},
    {18,22,37,56,68,109,103,77},
    {24,35,55,64,81,104,113,92},
    {49,64,78,87,103,121,120,101},
    {72,92,95,98,112,100,103,99}
};

/* ------------------------------------------------------------------ */
/* ENCODE KERNEL                                                        */
/*                                                                      */
/*  Thread (tx, ty) computes DCT output coefficient F(tx, ty) for the  */
/*  image block at grid position (blockIdx.x, blockIdx.y).             */
/* ------------------------------------------------------------------ */
__global__ void encode_kernel(const uint8_t *img,
                               float         *dct_blocks,
                               int            width,
                               int            blocks_x)
{
    /* which 8x8 block are we? */
    int bx = blockIdx.x;
    int by = blockIdx.y;

    /* which coefficient inside the block? */
    int u = threadIdx.x;   /* row freq    */
    int v = threadIdx.y;   /* column freq */

    /* ---- load the 8x8 pixel tile into shared memory ---- */
    __shared__ float s_pixels[8][8];

    int px = bx * 8 + u;
    int py = by * 8 + v;
    s_pixels[u][v] = (float)img[py * width + px] - 128.0f;

    __syncthreads();

    /* ---- 2-D DCT for coefficient (u, v) ---- */
    float sum = 0.0f;
    for (int x = 0; x < 8; x++) {
        for (int y = 0; y < 8; y++) {
            sum += s_pixels[x][y]
                 * cosf(((2*x + 1) * u * M_PI) / 16.0f)
                 * cosf(((2*y + 1) * v * M_PI) / 16.0f);
        }
    }

    float Cu = (u == 0) ? 0.7071f : 1.0f;
    float Cv = (v == 0) ? 0.7071f : 1.0f;
    float dct_val = 0.25f * Cu * Cv * sum;

    /* ---- quantise and store ---- */
    int idx = (by * blocks_x + bx) * 64 + u * 8 + v;
    dct_blocks[idx] = roundf(dct_val / (float)d_Q[u][v]);
}

/* ------------------------------------------------------------------ */
/* DECODE KERNEL                                                         */
/*                                                                      */
/*  Thread (tx, ty) reconstructs output pixel (tx, ty) for the block   */
/*  at grid position (blockIdx.x, blockIdx.y).                          */
/* ------------------------------------------------------------------ */
__global__ void decode_kernel(const float *dct_blocks,
                               uint8_t     *out,
                               int          width,
                               int          blocks_x)
{
    int bx = blockIdx.x;
    int by = blockIdx.y;

    int x = threadIdx.x;   /* spatial row    */
    int y = threadIdx.y;   /* spatial column */

    /* ---- dequantise into shared memory ---- */
    __shared__ float s_freq[8][8];

    int idx = (by * blocks_x + bx) * 64 + x * 8 + y;
    s_freq[x][y] = dct_blocks[idx] * (float)d_Q[x][y];

    __syncthreads();

    /* ---- 2-D IDCT for pixel (x, y) ---- */
    float sum = 0.0f;
    for (int u = 0; u < 8; u++) {
        for (int v = 0; v < 8; v++) {
            float Cu = (u == 0) ? 0.7071f : 1.0f;
            float Cv = (v == 0) ? 0.7071f : 1.0f;
            sum += Cu * Cv * s_freq[u][v]
                 * cosf(((2*x + 1) * u * M_PI) / 16.0f)
                 * cosf(((2*y + 1) * v * M_PI) / 16.0f);
        }
    }

    float val = 0.25f * sum + 128.0f;

    /* clamp to [0, 255] */
    if (val <   0.f) val =   0.f;
    if (val > 255.f) val = 255.f;

    int px = bx * 8 + x;
    int py = by * 8 + y;
    out[py * width + px] = (uint8_t)(val + 0.5f);
}

/* ------------------------------------------------------------------ */
/* Host-side launch wrappers (called from jpeg.cu)                     */
/* ------------------------------------------------------------------ */
void launch_encode(const uint8_t *d_img,
                   float         *d_dct,
                   int            width,
                   int            blocks_x,
                   int            blocks_y)
{
    dim3 grid(blocks_x, blocks_y);
    dim3 block(8, 8);
    encode_kernel<<<grid, block>>>(d_img, d_dct, width, blocks_x);
    cudaDeviceSynchronize();
}

void launch_decode(const float *d_dct,
                   uint8_t     *d_out,
                   int          width,
                   int          blocks_x,
                   int          blocks_y)
{
    dim3 grid(blocks_x, blocks_y);
    dim3 block(8, 8);
    decode_kernel<<<grid, block>>>(d_dct, d_out, width, blocks_x);
    cudaDeviceSynchronize();
}
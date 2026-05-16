#include "jpeg.h"
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <cuda_runtime.h>
#include <time.h>


// ---------------- QUANT MATRIX ----------------
// __constant__: sits in dedicated constant-memory cache (~8 KB on Ampere).
// All threads in a warp reading the same address hit the cache in one cycle.
// Must be defined at file scope; cannot be inside a function.
__constant__ uint8_t Q[8][8] = {
    {16,11,10,16,24, 40, 51, 61},
    {12,12,14,19,26, 58, 60, 55},
    {14,13,16,24,40, 57, 69, 56},
    {14,17,22,29,51, 87, 80, 62},
    {18,22,37,56,68,109,103, 77},
    {24,35,55,64,81,104,113, 92},
    {49,64,78,87,103,121,120,101},
    {72,92,95,98,112,100,103, 99}
};

// Helper macro — aborts on any CUDA error with file/line info.
#define CUDA_CHECK(call)                                                   \
    do {                                                                   \
        cudaError_t _e = (call);                                           \
        if (_e != cudaSuccess) {                                           \
            fprintf(stderr, "CUDA error %s:%d — %s\n",                    \
                    __FILE__, __LINE__, cudaGetErrorString(_e));           \
            exit(EXIT_FAILURE);                                            \
        }                                                                  \
    } while (0)


// ================================================================
//  DEVICE HELPERS  (__device__ = callable only from GPU kernels)
// ================================================================

// 2-D DCT-II, exactly as the original but decorated for device use.
// 'static' is dropped: CUDA device functions have their own linkage rules.
__device__ void dct8x8(float block[8][8], float out[8][8])
{
    for (int u = 0; u < 8; u++) {
        for (int v = 0; v < 8; v++) {
            float sum = 0.0f;
            for (int x = 0; x < 8; x++) {
                for (int y = 0; y < 8; y++) {
                    sum += block[x][y]
                         * cosf(((2*x + 1) * u * (float)M_PI) / 16.0f)
                         * cosf(((2*y + 1) * v * (float)M_PI) / 16.0f);
                }
            }
            float Cu = (u == 0) ? 0.7071f : 1.0f;
            float Cv = (v == 0) ? 0.7071f : 1.0f;
            out[u][v] = 0.25f * Cu * Cv * sum;
        }
    }
}

// 2-D IDCT-III (inverse), unchanged logic, __device__ decorated.
__device__ void idct8x8(float in[8][8], float out[8][8])
{
    for (int x = 0; x < 8; x++) {
        for (int y = 0; y < 8; y++) {
            float sum = 0.0f;
            for (int u = 0; u < 8; u++) {
                for (int v = 0; v < 8; v++) {
                    float Cu = (u == 0) ? 0.7071f : 1.0f;
                    float Cv = (v == 0) ? 0.7071f : 1.0f;
                    sum += Cu * Cv * in[u][v]
                         * cosf(((2*x + 1) * u * (float)M_PI) / 16.0f)
                         * cosf(((2*y + 1) * v * (float)M_PI) / 16.0f);
                }
            }
            out[x][y] = 0.25f * sum;
        }
    }
}


// ================================================================
//  ENCODE KERNEL
//  __global__ = callable from CPU, runs on GPU.
//  Launch grid: dim3(blocks_x, blocks_y), one CUDA thread per image block.
// ================================================================
// ---------------- ENCODE KERNEL (64 threads) ----------------
__global__ void encode_kernel_1t(const uint8_t *img_data,
                               float        *dct_blocks,
                               int           width,
                               int           blocks_x)
{
    // Each CUDA grid dimension maps to an image-block axis.
    // blockIdx (CUDA) here refers to the CUDA launch grid index,
    // not to be confused with the 8×8 image blocks — bx/by are image coords.
    int bx = blockIdx.x;   // image-block column
    int by = blockIdx.y;   // image-block row

    // Load 8×8 pixel neighbourhood into local (register) storage.
    float block[8][8];
    float dct[8][8];

    for (int x = 0; x < 8; x++) {
        for (int y = 0; y < 8; y++) {
            int px = bx * 8 + x;
            int py = by * 8 + y;
            // Level-shift: centre pixel values around 0 before DCT.
            block[x][y] = (float)img_data[py * width + px] - 128.0f;
        }
    }

    dct8x8(block, dct);

    // Write quantised coefficients to global memory.
    // Flat index identical to the original block_index() helper.
    int idx = (by * blocks_x + bx) * 64;
    for (int u = 0; u < 8; u++)
        for (int v = 0; v < 8; v++)
            dct_blocks[idx + u * 8 + v] = roundf(dct[u][v] / (float)Q[u][v]);
}

// ---------------- ENCODE KERNEL (64 threads) ----------------
__global__ void encode_kernel_64t(const uint8_t *img_data,
                               float        *dct_blocks,
                               int           width,
                               int           blocks_x)
{
    int bx = blockIdx.x;
    int by = blockIdx.y;

    // threadIdx.x = 0..63, map to (u, v) coefficient
    int u = threadIdx.x / 8;
    int v = threadIdx.x % 8;

    // Shared memory: all 64 threads load the block together
    __shared__ float block[8][8];

    // Each thread loads one pixel
    int px = bx * 8 + u;
    int py = by * 8 + v;
    block[u][v] = (float)img_data[py * width + px] - 128.0f;

    __syncthreads(); // wait for all pixels to be loaded

    // Each thread computes one DCT coefficient
    float sum = 0.0f;
    for (int x = 0; x < 8; x++) {
        for (int y = 0; y < 8; y++) {
            sum += block[x][y]
                 * cosf(((2*x + 1) * u * (float)M_PI) / 16.0f)
                 * cosf(((2*y + 1) * v * (float)M_PI) / 16.0f);
        }
    }
    float Cu = (u == 0) ? 0.7071f : 1.0f;
    float Cv = (v == 0) ? 0.7071f : 1.0f;
    float coef = 0.25f * Cu * Cv * sum;

    // Quantise and write
    int idx = (by * blocks_x + bx) * 64;
    dct_blocks[idx + u * 8 + v] = roundf(coef / (float)Q[u][v]);
}


// // ================================================================
// //  DECODE KERNEL
// //  Same launch geometry as encode: dim3(blocks_x, blocks_y), 1 thread/block.
// // ================================================================
// // ---------------- DECODE KERNEL (1 threads) ----------------
__global__ void decode_kernel_1t(const float *dct_blocks,
                               uint8_t     *reconstructed,
                               int          width,
                               int          blocks_x)
{
    int bx = blockIdx.x;
    int by = blockIdx.y;

    float freq[8][8];
    float spatial[8][8];

    int idx = (by * blocks_x + bx) * 64;

    // Dequantise: multiply stored integer coefficients by Q table.
    for (int u = 0; u < 8; u++)
        for (int v = 0; v < 8; v++)
            freq[u][v] = dct_blocks[idx + u * 8 + v] * (float)Q[u][v];

    idct8x8(freq, spatial);

    // Write reconstructed pixels: undo level-shift and clamp to [0, 255].
    for (int x = 0; x < 8; x++) {
        for (int y = 0; y < 8; y++) {
            int px = bx * 8 + x;
            int py = by * 8 + y;
            float val = spatial[x][y] + 128.0f;
            val = fmaxf(0.0f, fminf(255.0f, val));
            reconstructed[py * width + px] = (uint8_t)(val + 0.5f);
        }
    }
}

// ---------------- DECODE KERNEL (64 threads) ----------------
__global__ void decode_kernel_64t(const float *dct_blocks,
                               uint8_t     *reconstructed,
                               int          width,
                               int          blocks_x)
{
    int bx = blockIdx.x;
    int by = blockIdx.y;

    int x = threadIdx.x / 8;
    int y = threadIdx.x % 8;

    // Shared memory: dequantised frequency coefficients
    __shared__ float freq[8][8];

    // Each thread dequantises one coefficient
    int idx = (by * blocks_x + bx) * 64;
    int u = x, v = y;
    freq[u][v] = dct_blocks[idx + u * 8 + v] * (float)Q[u][v];

    __syncthreads(); // wait for all coefficients to be loaded

    // Each thread computes one spatial pixel
    float sum = 0.0f;
    for (int uf = 0; uf < 8; uf++) {
        for (int vf = 0; vf < 8; vf++) {
            float Cu = (uf == 0) ? 0.7071f : 1.0f;
            float Cv = (vf == 0) ? 0.7071f : 1.0f;
            sum += Cu * Cv * freq[uf][vf]
                 * cosf(((2*x + 1) * uf * (float)M_PI) / 16.0f)
                 * cosf(((2*y + 1) * vf * (float)M_PI) / 16.0f);
        }
    }
    float val = 0.25f * sum + 128.0f;
    val = fmaxf(0.0f, fminf(255.0f, val));

    int px = bx * 8 + x;
    int py = by * 8 + y;
    reconstructed[py * width + px] = (uint8_t)(val + 0.5f);
}


// ================================================================
//  HOST-SIDE ENCODE  (CPU function, calls GPU kernel)
// ================================================================
void encode_image(Image *img , int threads)
{
    int blocks_x = img->width  / 8;
    int blocks_y = img->height / 8;
    size_t pixel_bytes = (size_t)img->width * img->height;
    size_t coef_bytes  = (size_t)blocks_x * blocks_y * 64 * sizeof(float);

    // Allocate device buffers.
    uint8_t *d_data;
    float   *d_dct;
    CUDA_CHECK(cudaMalloc(&d_data, pixel_bytes));
    CUDA_CHECK(cudaMalloc(&d_dct,  coef_bytes));

    // Copy input pixels host → device.
    CUDA_CHECK(cudaMemcpy(d_data, img->data, pixel_bytes, cudaMemcpyHostToDevice));

    // Launch: one CUDA-block (= one thread) per 8×8 image-block.
    // Using a 2-D grid makes bx/by mapping trivial.
    dim3 grid(blocks_x, blocks_y);
    if (threads == 1)
    encode_kernel_1t<<<grid, 1>>>(d_data, d_dct, img->width, blocks_x);
    else
    encode_kernel_64t<<<grid, 64>>>(d_data, d_dct, img->width, blocks_x);
    
    //----------------------- 1 thread -------------------------------------
    // encode_kernel<<<grid, threads>>>(d_data, d_dct, img->width, blocks_x);

    //---------------------- 64 threads ------------------------------------
    // encode_kernel<<<grid, 64>>>(d_data, d_dct, img->width, blocks_x);
    CUDA_CHECK(cudaGetLastError());        // catch launch config errors
    CUDA_CHECK(cudaDeviceSynchronize());   // wait for all threads to finish

    // Copy quantised coefficients device → host.
    CUDA_CHECK(cudaMemcpy(img->dct_blocks, d_dct, coef_bytes, cudaMemcpyDeviceToHost));

    cudaFree(d_data);
    cudaFree(d_dct);
}


// ================================================================
//  HOST-SIDE DECODE  (CPU function, calls GPU kernel)
// ================================================================
void decode_image(Image *img , int threads)
{
    int blocks_x = img->width  / 8;
    int blocks_y = img->height / 8;
    size_t pixel_bytes = (size_t)img->width * img->height;
    size_t coef_bytes  = (size_t)blocks_x * blocks_y * 64 * sizeof(float);

    float   *d_dct;
    uint8_t *d_rec;
    CUDA_CHECK(cudaMalloc(&d_dct, coef_bytes));
    CUDA_CHECK(cudaMalloc(&d_rec, pixel_bytes));

    // Coefficients were written by encode (or loaded from disk) — send them over.
    CUDA_CHECK(cudaMemcpy(d_dct, img->dct_blocks, coef_bytes, cudaMemcpyHostToDevice));

    dim3 grid(blocks_x, blocks_y);
    if (threads == 1)
    decode_kernel_1t<<<grid, 1>>>(d_dct, d_rec, img->width, blocks_x);
    else
    decode_kernel_64t<<<grid, 64>>>(d_dct, d_rec, img->width, blocks_x);

    //----------------------- 1 thread -------------------------------------
    // decode_kernel<<<grid, threads>>>(d_dct, d_rec, img->width, blocks_x);
    
    //---------------------- 64 threads ------------------------------------
    // decode_kernel<<<grid, 64>>>(d_dct, d_rec, img->width, blocks_x);

    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaMemcpy(img->reconstructed, d_rec, pixel_bytes, cudaMemcpyDeviceToHost));

    cudaFree(d_dct);
    cudaFree(d_rec);
}

Image* init_image(const char *filename)
{
    TIFF *tif = TIFFOpen(filename, "r");
    if (!tif) return NULL;

    Image *img = (Image*)malloc(sizeof(Image));
    uint32_t raw_width, raw_height;
    TIFFGetField(tif, TIFFTAG_IMAGEWIDTH,  &raw_width);
    TIFFGetField(tif, TIFFTAG_IMAGELENGTH, &raw_height);

    // Round up to nearest multiple of 8 so block grid fits exactly
    img->width  = (raw_width  + 7) & ~7u;
    img->height = (raw_height + 7) & ~7u;

    size_t size = (size_t)img->width * img->height;
    img->data          = (uint8_t*)calloc(size, 1);  // calloc: padding bytes = 0
    img->reconstructed = (uint8_t*)calloc(size, 1);

    int blocks_x = img->width  / 8;
    int blocks_y = img->height / 8;
    img->dct_blocks = (float*)calloc(blocks_x * blocks_y * 64, sizeof(float));

    // Read only the real rows, into the padded buffer
    for (uint32_t y = 0; y < raw_height; y++)
        TIFFReadScanline(tif, &img->data[y * img->width], y, 0);

    TIFFClose(tif);
    return img;
}

void free_image(Image *img)
{
    if (!img) return;
    free(img->data);
    free(img->dct_blocks);
    free(img->reconstructed);
    free(img);
}

void write_tiff(const char *filename, Image *img)
{
    TIFF *out = TIFFOpen(filename, "w");
    TIFFSetField(out, TIFFTAG_IMAGEWIDTH,      img->width);
    TIFFSetField(out, TIFFTAG_IMAGELENGTH,     img->height);
    TIFFSetField(out, TIFFTAG_SAMPLESPERPIXEL, 1);
    TIFFSetField(out, TIFFTAG_BITSPERSAMPLE,   8);
    TIFFSetField(out, TIFFTAG_PHOTOMETRIC,     PHOTOMETRIC_MINISBLACK);
    TIFFSetField(out, TIFFTAG_COMPRESSION,     COMPRESSION_NONE);
    TIFFSetField(out, TIFFTAG_PLANARCONFIG,    PLANARCONFIG_CONTIG);
    for (uint32_t y = 0; y < img->height; y++)
        TIFFWriteScanline(out, &img->reconstructed[y * img->width], y, 0);
    TIFFClose(out);
}

// ---------------- MAIN ----------------
// int main(int argc, char *argv[]) {
//     if (argc != 3) {
//         fprintf(stderr, "Usage: %s input.tiff output.tiff\n", argv[0]);
//         return 1;
//     }

//     Image *img = init_image(argv[1]);
//     if (!img) {
//         fprintf(stderr, "Failed to open %s\n", argv[1]);
//         return 1;
//     }

//     cudaEvent_t start, stop;
//     cudaEventCreate(&start);
//     cudaEventCreate(&stop);

//     cudaEventRecord(start);

//     encode_image(img);
//     decode_image(img);

//     cudaEventRecord(stop);
//     cudaEventSynchronize(stop);

//     float ms = 0.f;
//     cudaEventElapsedTime(&ms, start, stop);
//     printf("GPU pipeline time: %.3f ms\n", ms);

//     cudaEventDestroy(start);
//     cudaEventDestroy(stop);

//     write_tiff(argv[2], img);
//     free_image(img);

//     printf("Done: %s -> %s\n", argv[1], argv[2]);
//     return 0;
// }

// int main(int argc, char *argv[]) {
//     if (argc != 3) {
//         fprintf(stderr, "Usage: %s input_folder output_folder\n", argv[0]);
//         return 1;
//     }

//     const char *in_dir  = argv[1];
//     const char *out_dir = argv[2];

//     // Create output folder if it doesn't exist
//     mkdir(out_dir, 0755);

//     DIR *dir = opendir(in_dir);
//     if (!dir) {
//         fprintf(stderr, "Failed to open folder: %s\n", in_dir);
//         return 1;
//     }

//     cudaEvent_t start, stop;
//     cudaEventCreate(&start);
//     cudaEventCreate(&stop);

//     struct dirent *entry;
//     int count = 0;
//     float total_ms = 0.f;

//     while ((entry = readdir(dir)) != NULL) {
//         // Skip if not a .tiff file
//         const char *name = entry->d_name;
//         size_t len = strlen(name);
//         if (len < 4 || strcmp(name + len - 4, ".tif") != 0)
//             continue;

//         // Build input and output paths
//         char in_path[512], out_path[512];
//         snprintf(in_path,  sizeof(in_path),  "%s/%s", in_dir, name);
//         snprintf(out_path, sizeof(out_path), "%s/%s", out_dir, name);

//         printf("Processing: %s\n", name);

//         Image *img = init_image(in_path);
//         if (!img) {
//             fprintf(stderr, "  Failed to open, skipping.\n");
//             continue;
//         }

//         cudaEventRecord(start);

//         encode_image(img);
//         decode_image(img);

//         cudaEventRecord(stop);
//         cudaEventSynchronize(stop);

//         float ms = 0.f;
//         cudaEventElapsedTime(&ms, start, stop);
//         printf("  GPU pipeline time: %.3f ms\n", ms);

//         total_ms += ms;
//         count++;

//         write_tiff(out_path, img);
//         free_image(img);
//     }

//     closedir(dir);
//     cudaEventDestroy(start);
//     cudaEventDestroy(stop);

//     printf("\nProcessed %d file(s). Total GPU time: %.3f ms  Avg: %.3f ms\n",
//            count, total_ms, count > 0 ? total_ms / count : 0.f);
//     return 0;
// }


// helper: returns current time in milliseconds
static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000.0 + ts.tv_nsec / 1e6;
}


int main(int argc, char *argv[]) {
    if (argc != 4) {
        fprintf(stderr, "Usage: %s input_folder output_folder\n", argv[0]);
        return 1;
    }
    const char *in_dir  = argv[1];
    const char *out_dir = argv[2];
    int threads = atoi(argv[3]);

    if (threads != 1 && threads != 64) {
        fprintf(stderr, "threads must be 1 or 64\n");
        return 1;
    }
    printf("Running with %d thread(s) per block\n\n", threads);
    mkdir(out_dir, 0755);

    DIR *dir = opendir(in_dir);
    if (!dir) {
        fprintf(stderr, "Failed to open folder: %s\n", in_dir);
        return 1;
    }

    cudaEvent_t start, mid, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&mid);
    cudaEventCreate(&stop);

    struct dirent *entry;
    int count = 0;
    float  total_encode_ms = 0.f;
    float  total_decode_ms = 0.f;
    float  total_gpu_ms    = 0.f;
    double total_load_ms   = 0.0;
    double total_write_ms  = 0.0;
    double total_wall_ms   = 0.0;

    while ((entry = readdir(dir)) != NULL) {
        const char *name = entry->d_name;
        size_t len = strlen(name);
        if (len < 4 || strcmp(name + len - 4, ".tif") != 0)
            continue;

        char in_path[512], out_path[512];
        snprintf(in_path,  sizeof(in_path),  "%s/%s", in_dir,  name);
        snprintf(out_path, sizeof(out_path), "%s/%s", out_dir, name);

        // ── 1. TIFF load ──────────────────────────────────────────
        double t0 = now_ms();
        Image *img = init_image(in_path);
        double load_ms = now_ms() - t0;

        if (!img) {
            fprintf(stderr, "  Failed to open %s, skipping.\n", name);
            continue;
        }

        // ── 2. GPU encode + decode ────────────────────────────────
        cudaEventRecord(start);
        encode_image(img,threads);
        cudaEventRecord(mid);
        decode_image(img,threads);
        cudaEventRecord(stop);
        cudaEventSynchronize(stop);

        float encode_ms = 0.f, decode_ms = 0.f;
        cudaEventElapsedTime(&encode_ms, start, mid);
        cudaEventElapsedTime(&decode_ms, mid,   stop);
        float gpu_ms = encode_ms + decode_ms;  // ← was missing, caused wall=0

        // ── 3. TIFF write ─────────────────────────────────────────
        double t1 = now_ms();
        write_tiff(out_path, img);
        double write_ms = now_ms() - t1;

        double wall_ms = load_ms + gpu_ms + write_ms;

        printf("Processing: %s\n",               name);
        printf("  Load:     %7.3f ms\n",          load_ms);
        printf("  Encode:   %7.3f ms\n",          encode_ms);
        printf("  Decode:   %7.3f ms\n",          decode_ms);
        printf("  GPU:      %7.3f ms  (encode + decode)\n", gpu_ms);
        printf("  Write:    %7.3f ms\n",          write_ms);
        printf("  Wall:     %7.3f ms\n",          wall_ms);

        total_encode_ms += encode_ms;
        total_decode_ms += decode_ms;
        total_gpu_ms    += gpu_ms;
        total_load_ms   += load_ms;
        total_write_ms  += write_ms;
        total_wall_ms   += wall_ms;
        count++;

        free_image(img);
    }

    closedir(dir);
    cudaEventDestroy(start);
    cudaEventDestroy(mid);
    cudaEventDestroy(stop);

    if (count > 0) {
        printf("\n=== Totals over %d file(s) ===\n", count);
        printf("  Load:     %8.3f ms  (avg %7.3f ms)\n", total_load_ms,   total_load_ms   / count);
        printf("  Encode:   %8.3f ms  (avg %7.3f ms)\n", total_encode_ms, total_encode_ms / count);
        printf("  Decode:   %8.3f ms  (avg %7.3f ms)\n", total_decode_ms, total_decode_ms / count);
        printf("  GPU:      %8.3f ms  (avg %7.3f ms)\n", total_gpu_ms,    total_gpu_ms    / count);
        printf("  Write:    %8.3f ms  (avg %7.3f ms)\n", total_write_ms,  total_write_ms  / count);
        printf("  Wall:     %8.3f ms  (avg %7.3f ms)\n", total_wall_ms,   total_wall_ms   / count);

        printf("\n=== Time breakdown ===\n");
        printf("  Load:     %5.1f%%\n", 100.0 * total_load_ms   / total_wall_ms);
        printf("  Encode:   %5.1f%%\n", 100.0 * total_encode_ms / total_wall_ms);
        printf("  Decode:   %5.1f%%\n", 100.0 * total_decode_ms / total_wall_ms);
        printf("  GPU:      %5.1f%%\n", 100.0 * total_gpu_ms    / total_wall_ms);
        printf("  Write:    %5.1f%%\n", 100.0 * total_write_ms  / total_wall_ms);
    }

    return 0;
}
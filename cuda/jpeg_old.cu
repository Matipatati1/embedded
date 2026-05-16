/*
 * jpeg.cu  –  host code: I/O, memory management, pipeline entry points
 *
 * What changed from the original jpeg.c:
 *   - init_image  : adds cudaMalloc for d_data, d_dct_blocks, d_reconstructed
 *   - free_image  : adds cudaFree for all device buffers
 *   - encode_image: H→D memcpy then launch_encode()  (no CPU loop)
 *   - decode_image: launch_decode() then D→H memcpy  (no CPU loop)
 *   - main        : timing unchanged, works with new pipeline
 *
 * The CPU dct8x8 / idct8x8 / process_block / reconstruct_block helpers
 * are removed – all that logic now lives in jpeg_cuda.cu.
 */

#include <stdio.h>
#include <stdlib.h>
#include "jpeg.h"

/* ---- forward declarations for the launch wrappers in jpeg_cuda.cu ---- */
void launch_encode(const uint8_t *d_img,
                   float         *d_dct,
                   int            width,
                   int            blocks_x,
                   int            blocks_y);

void launch_decode(const float *d_dct,
                   uint8_t     *d_out,
                   int          width,
                   int          blocks_x,
                   int          blocks_y);

/* ------------------------------------------------------------------ */
/* TIFF LOAD + device allocation                                        */
/* ------------------------------------------------------------------ */
Image *init_image(const char *filename)
{
    TIFF *tif = TIFFOpen(filename, "r");
    if (!tif) return NULL;

    Image *img = (Image *)malloc(sizeof(Image));

    TIFFGetField(tif, TIFFTAG_IMAGEWIDTH,  &img->width);
    TIFFGetField(tif, TIFFTAG_IMAGELENGTH, &img->height);

    size_t npix   = (size_t)img->width * img->height;
    int blocks_x  = img->width  / 8;
    int blocks_y  = img->height / 8;
    size_t ncoeff = (size_t)blocks_x * blocks_y * 64;

    /* ---- host buffers ---- */
    img->data          = (uint8_t *)malloc(npix);
    img->reconstructed = (uint8_t *)malloc(npix);
    img->dct_blocks    = (float   *)calloc(ncoeff, sizeof(float));

    /* ---- device buffers ---- */
    cudaMalloc((void **)&img->d_data,          npix   * sizeof(uint8_t));
    cudaMalloc((void **)&img->d_reconstructed, npix   * sizeof(uint8_t));
    cudaMalloc((void **)&img->d_dct_blocks,    ncoeff * sizeof(float));

    /* ---- read pixels into host buffer ---- */
    for (uint32_t y = 0; y < img->height; y++)
        TIFFReadScanline(tif, &img->data[y * img->width], y, 0);

    TIFFClose(tif);
    return img;
}

/* ------------------------------------------------------------------ */
/* FREE                                                                 */
/* ------------------------------------------------------------------ */
void free_image(Image *img)
{
    if (!img) return;

    /* host */
    free(img->data);
    free(img->reconstructed);
    free(img->dct_blocks);

    /* device */
    cudaFree(img->d_data);
    cudaFree(img->d_reconstructed);
    cudaFree(img->d_dct_blocks);

    free(img);
}

/* ------------------------------------------------------------------ */
/* ENCODE  (host → device → kernel → coeffs stay on device)           */
/* ------------------------------------------------------------------ */
void encode_image(Image *img)
{
    size_t npix = (size_t)img->width * img->height;

    /* upload raw pixels */
    cudaMemcpy(img->d_data, img->data, npix * sizeof(uint8_t),
               cudaMemcpyHostToDevice);

    int blocks_x = img->width  / 8;
    int blocks_y = img->height / 8;

    launch_encode(img->d_data, img->d_dct_blocks,
                  img->width, blocks_x, blocks_y);
}

/* ------------------------------------------------------------------ */
/* DECODE  (coeffs already on device → kernel → device → host)        */
/* ------------------------------------------------------------------ */
void decode_image(Image *img)
{
    int blocks_x = img->width  / 8;
    int blocks_y = img->height / 8;

    launch_decode(img->d_dct_blocks, img->d_reconstructed,
                  img->width, blocks_x, blocks_y);

    /* download reconstructed pixels */
    size_t npix = (size_t)img->width * img->height;
    cudaMemcpy(img->reconstructed, img->d_reconstructed,
               npix * sizeof(uint8_t), cudaMemcpyDeviceToHost);
}

/* ------------------------------------------------------------------ */
/* WRITE TIFF  (unchanged – writes from host reconstructed buffer)     */
/* ------------------------------------------------------------------ */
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

/* ------------------------------------------------------------------ */
/* MAIN                                                                 */
/* ------------------------------------------------------------------ */
int main(int argc, char *argv[])
{
    if (argc != 2) {
        printf("Usage: %s filename.tif\n", argv[0]);
        return 1;
    }

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    char input_path[256];
    char output_path[256];
    snprintf(input_path,  sizeof(input_path),  "images/%s",  argv[1]);
    snprintf(output_path, sizeof(output_path), "output/%s",  argv[1]);

    Image *img = init_image(input_path);
    if (!img) return 1;

    /* time only the GPU pipeline, not file I/O */
    cudaEventRecord(start);

    encode_image(img);
    decode_image(img);

    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    write_tiff(output_path, img);
    free_image(img);

    float ms = 0.f;
    cudaEventElapsedTime(&ms, start, stop);
    printf("GPU pipeline time: %.3f ms\n", ms);

    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    return 0;
}

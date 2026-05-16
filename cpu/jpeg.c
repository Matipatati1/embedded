#include "jpeg.h"

#include <stdio.h>
#include <stdlib.h>
#include <math.h>

// ---------------- QUANT MATRIX ----------------
const uint8_t Q[8][8] = {
    {16,11,10,16,24,40,51,61},
    {12,12,14,19,26,58,60,55},
    {14,13,16,24,40,57,69,56},
    {14,17,22,29,51,87,80,62},
    {18,22,37,56,68,109,103,77},
    {24,35,55,64,81,104,113,92},
    {49,64,78,87,103,121,120,101},
    {72,92,95,98,112,100,103,99}
};

// ---------------- INTERNAL HELPERS ----------------
static int block_index(int bx, int by, int blocks_x) {
    return (by * blocks_x + bx) * 64;
}

// ---------------- DCT ----------------
static void dct8x8(float block[8][8], float out[8][8]) {
    for (int u = 0; u < 8; u++) {
        for (int v = 0; v < 8; v++) {

            float sum = 0.0f;

            for (int x = 0; x < 8; x++) {
                for (int y = 0; y < 8; y++) {
                    sum += block[x][y] *
                        cosf(((2*x + 1) * u * M_PI) / 16.0f) *
                        cosf(((2*y + 1) * v * M_PI) / 16.0f);
                }
            }

            float Cu = (u == 0) ? 0.7071f : 1.0f;
            float Cv = (v == 0) ? 0.7071f : 1.0f;

            out[u][v] = 0.25f * Cu * Cv * sum;
        }
    }
}

// ---------------- IDCT ----------------
static void idct8x8(float in[8][8], float out[8][8]) {
    for (int x = 0; x < 8; x++) {
        for (int y = 0; y < 8; y++) {

            float sum = 0.0f;

            for (int u = 0; u < 8; u++) {
                for (int v = 0; v < 8; v++) {

                    float Cu = (u == 0) ? 0.7071f : 1.0f;
                    float Cv = (v == 0) ? 0.7071f : 1.0f;

                    sum += Cu * Cv * in[u][v] *
                        cosf(((2*x + 1) * u * M_PI) / 16.0f) *
                        cosf(((2*y + 1) * v * M_PI) / 16.0f);
                }
            }

            out[x][y] = 0.25f * sum;
        }
    }
}

// ---------------- TIFF LOAD ----------------
// Image* init_image(const char *filename) {

//     TIFF *tif = TIFFOpen(filename, "r");
//     if (!tif) return NULL;

//     Image *img = malloc(sizeof(Image));

//     TIFFGetField(tif, TIFFTAG_IMAGEWIDTH, &img->width);
//     TIFFGetField(tif, TIFFTAG_IMAGELENGTH, &img->height);

//     size_t size = (size_t)img->width * img->height;

//     img->data = malloc(size);
//     img->reconstructed = malloc(size);

//     int blocks_x = img->width / 8;
//     int blocks_y = img->height / 8;

//     img->dct_blocks = calloc(blocks_x * blocks_y * 64, sizeof(float));

//     for (uint32_t y = 0; y < img->height; y++) {
//         TIFFReadScanline(tif, &img->data[y * img->width], y, 0);
//     }

//     TIFFClose(tif);
//     return img;
// }

// ---------------- TIFF LOAD ----------------
Image* init_image(const char *filename) {
    TIFFSetWarningHandler(NULL);  // suppress unknown tag warnings

    TIFF *tif = TIFFOpen(filename, "r");
    if (!tif) return NULL;

    Image *img = malloc(sizeof(Image));

    uint32_t raw_width, raw_height;
    TIFFGetField(tif, TIFFTAG_IMAGEWIDTH,  &raw_width);
    TIFFGetField(tif, TIFFTAG_IMAGELENGTH, &raw_height);

    // Round up to nearest multiple of 8 to fit block grid exactly
    img->width  = (raw_width  + 7) & ~7u;
    img->height = (raw_height + 7) & ~7u;

    size_t size = (size_t)img->width * img->height;
    img->data          = calloc(size, 1);  // calloc: padding bytes zeroed
    img->reconstructed = calloc(size, 1);

    int blocks_x = img->width  / 8;
    int blocks_y = img->height / 8;
    img->dct_blocks = calloc(blocks_x * blocks_y * 64, sizeof(float));

    // Read only the real rows, padding columns are already zero
    for (uint32_t y = 0; y < raw_height; y++)
        TIFFReadScanline(tif, &img->data[y * img->width], y, 0);

    TIFFClose(tif);
    return img;
}

// ---------------- FREE ----------------
void free_image(Image *img) {
    if (!img) return;
    free(img->data);
    free(img->dct_blocks);
    free(img->reconstructed);
    free(img);
}

// ---------------- ENCODE ----------------
static void process_block(uint8_t *img, Image *image,
                          int width, int bx, int by,
                          int blocks_x) {

    float block[8][8];
    float dct[8][8];

    for (int x = 0; x < 8; x++) {
        for (int y = 0; y < 8; y++) {

            int px = bx * 8 + x;
            int py = by * 8 + y;

            block[x][y] =
                (float)img[py * width + px] - 128.0f;
        }
    }

    dct8x8(block, dct);

    int idx = block_index(bx, by, blocks_x);

    for (int u = 0; u < 8; u++) {
        for (int v = 0; v < 8; v++) {

            image->dct_blocks[idx + u * 8 + v] =
                roundf(dct[u][v] / Q[u][v]);
        }
    }
}

void encode_image(Image *img) {

    int blocks_x = img->width / 8;
    int blocks_y = img->height / 8;

    for (int by = 0; by < blocks_y; by++)
        for (int bx = 0; bx < blocks_x; bx++)
            process_block(img->data, img, img->width, bx, by, blocks_x);
}

// ---------------- DECODE ----------------
static void reconstruct_block(Image *img,
                              int bx, int by,
                              int blocks_x) {

    float freq[8][8];
    float spatial[8][8];

    int idx = block_index(bx, by, blocks_x);

    for (int u = 0; u < 8; u++)
        for (int v = 0; v < 8; v++)
            freq[u][v] = img->dct_blocks[idx + u * 8 + v] * Q[u][v];

    idct8x8(freq, spatial);

    for (int x = 0; x < 8; x++) {
        for (int y = 0; y < 8; y++) {

            int px = bx * 8 + x;
            int py = by * 8 + y;

            float val = spatial[x][y] + 128.0f;

            if (val < 0) val = 0;
            if (val > 255) val = 255;

            img->reconstructed[py * img->width + px] =
                (uint8_t)(val + 0.5f);
        }
    }
}

void decode_image(Image *img) {

    int blocks_x = img->width / 8;
    int blocks_y = img->height / 8;

    for (int by = 0; by < blocks_y; by++)
        for (int bx = 0; bx < blocks_x; bx++)
            reconstruct_block(img, bx, by, blocks_x);
}

// ---------------- WRITE ----------------
void write_tiff(const char *filename, Image *img) {

    TIFF *out = TIFFOpen(filename, "w");

    TIFFSetField(out, TIFFTAG_IMAGEWIDTH, img->width);
    TIFFSetField(out, TIFFTAG_IMAGELENGTH, img->height);
    TIFFSetField(out, TIFFTAG_SAMPLESPERPIXEL, 1);
    TIFFSetField(out, TIFFTAG_BITSPERSAMPLE, 8);
    TIFFSetField(out, TIFFTAG_PHOTOMETRIC, PHOTOMETRIC_MINISBLACK);
    TIFFSetField(out, TIFFTAG_COMPRESSION, COMPRESSION_NONE);
    TIFFSetField(out, TIFFTAG_PLANARCONFIG, PLANARCONFIG_CONTIG);

    for (uint32_t y = 0; y < img->height; y++) {
        TIFFWriteScanline(out,
            &img->reconstructed[y * img->width],
            y, 0);
    }

    TIFFClose(out);
}
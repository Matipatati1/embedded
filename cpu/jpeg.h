#ifndef JPEG_H
#define JPEG_H

#include <stdint.h>
#include <tiffio.h>

// ---------------- CONFIG ----------------
#define BLOCK 8
#define M_PI 3.14159265358979323846

// ---------------- QUANTIZATION ----------------
extern const uint8_t Q[8][8];

// ---------------- IMAGE STRUCT ----------------
typedef struct {
    uint32_t width;
    uint32_t height;

    uint8_t *data;
    float *dct_blocks;
    uint8_t *reconstructed;
} Image;

// ---------------- API ----------------
Image* init_image(const char *filename);
void free_image(Image *img);

void encode_image(Image *img);
void decode_image(Image *img);

void write_tiff(const char *filename, Image *img);

#endif
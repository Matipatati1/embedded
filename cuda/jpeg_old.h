#pragma once

#include <stdint.h>
#include <tiffio.h>
#include <cuda_runtime.h>

typedef struct {
    uint32_t  width;
    uint32_t  height;
    uint8_t  *data;           /* host: original pixels          */
    uint8_t  *reconstructed;  /* host: decoded pixels           */
    float    *dct_blocks;     /* host: quantised DCT coeffs     */

    /* device mirrors */
    uint8_t  *d_data;
    uint8_t  *d_reconstructed;
    float    *d_dct_blocks;
} Image;

/* lifecycle */
Image *init_image(const char *filename);
void   free_image(Image *img);

/* pipeline */
void encode_image(Image *img);   /* CPU launch wrapper */
void decode_image(Image *img);   /* CPU launch wrapper */

/* I/O */
void write_tiff(const char *filename, Image *img);
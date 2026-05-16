#ifndef JPEG_H
#define JPEG_H

#include <stdint.h>
#include <tiffio.h>
#include <cuda_runtime.h>
#include <dirent.h>
#include <string.h>
#include <sys/stat.h>

// ---------------- CONFIG ----------------
#define BLOCK 8

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

// ---------------- IMAGE STRUCT ----------------
typedef struct {
    uint32_t  width;
    uint32_t  height;
    uint8_t  *data;           // host: raw pixels loaded from TIFF
    float    *dct_blocks;     // host: quantised DCT coefficients (result of encode)
    uint8_t  *reconstructed;  // host: decoded pixels (result of decode)
} Image;

// ---------------- API ----------------
Image* init_image(const char *filename);
void   free_image(Image *img);
// jpeg.h
void encode_image(Image *img, int threads);
void decode_image(Image *img, int threads);
void   write_tiff(const char *filename, Image *img);

#endif // JPEG_H

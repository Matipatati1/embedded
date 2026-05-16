// #include <stdio.h>
// #include "jpeg.h"

// int main(int argc, char *argv[]) {

//     if (argc != 2) {
//         printf("Usage: %s filename.tif\n", argv[0]);
//         return 1;
//     }

//     char input_path[256];
//     char output_path[256];

//     snprintf(input_path, sizeof(input_path),
//              "images/%s", argv[1]);

//     snprintf(output_path, sizeof(output_path),
//              "output/%s", argv[1]);

//     Image *img = init_image(input_path);
//     if (!img) return 1;

//     encode_image(img);
//     decode_image(img);

//     write_tiff(output_path, img);

//     free_image(img);
//     return 0;
// }
#define _POSIX_C_SOURCE 199309L
#include <stdio.h>
#include <string.h>
#include <sys/stat.h>
#include <dirent.h>
#include "jpeg.h"
#include <time.h>


static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000.0 + ts.tv_nsec / 1e6;
}

int main(int argc, char *argv[]) {
    if (argc != 3) {
        printf("Usage: %s input_folder output_folder\n", argv[0]);
        return 1;
    }
    const char *in_dir  = argv[1];
    const char *out_dir = argv[2];
    mkdir(out_dir, 0755);

    DIR *dir = opendir(in_dir);
    if (!dir) {
        fprintf(stderr, "Failed to open folder: %s\n", in_dir);
        return 1;
    }

    struct dirent *entry;
    int    count          = 0;
    double total_encode_ms = 0.0;
    double total_decode_ms = 0.0;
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

        // ── 2. Encode ─────────────────────────────────────────────
        t0 = now_ms();
        encode_image(img);
        double encode_ms = now_ms() - t0;

        // ── 3. Decode ─────────────────────────────────────────────
        t0 = now_ms();
        decode_image(img);
        double decode_ms = now_ms() - t0;

        // ── 4. TIFF write ─────────────────────────────────────────
        t0 = now_ms();
        write_tiff(out_path, img);
        double write_ms = now_ms() - t0;

        double wall_ms = load_ms + encode_ms + decode_ms + write_ms;

        printf("Processing: %s\n",                             name);
        printf("  Load:     %7.3f ms\n",                       load_ms);
        printf("  Encode:   %7.3f ms\n",                       encode_ms);
        printf("  Decode:   %7.3f ms\n",                       decode_ms);
        printf("  Write:    %7.3f ms\n",                       write_ms);
        printf("  Wall:     %7.3f ms\n",                       wall_ms);

        total_load_ms   += load_ms;
        total_encode_ms += encode_ms;
        total_decode_ms += decode_ms;
        total_write_ms  += write_ms;
        total_wall_ms   += wall_ms;
        count++;

        free_image(img);
    }

    closedir(dir);

    if (count > 0) {
        printf("\n=== Totals over %d file(s) ===\n", count);
        printf("  Load:     %8.3f ms  (avg %7.3f ms)\n", total_load_ms,   total_load_ms   / count);
        printf("  Encode:   %8.3f ms  (avg %7.3f ms)\n", total_encode_ms, total_encode_ms / count);
        printf("  Decode:   %8.3f ms  (avg %7.3f ms)\n", total_decode_ms, total_decode_ms / count);
        printf("  Write:    %8.3f ms  (avg %7.3f ms)\n", total_write_ms,  total_write_ms  / count);
        printf("  Wall:     %8.3f ms  (avg %7.3f ms)\n", total_wall_ms,   total_wall_ms   / count);

        printf("\n=== Time breakdown ===\n");
        printf("  Load:     %5.1f%%\n", 100.0 * total_load_ms   / total_wall_ms);
        printf("  Encode:   %5.1f%%\n", 100.0 * total_encode_ms / total_wall_ms);
        printf("  Decode:   %5.1f%%\n", 100.0 * total_decode_ms / total_wall_ms);
        printf("  Write:    %5.1f%%\n", 100.0 * total_write_ms  / total_wall_ms);
    }

    return 0;
}
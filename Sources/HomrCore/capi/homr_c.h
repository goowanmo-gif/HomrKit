// C interface of the homr C++ port, for Swift.
// Based on homr (https://github.com/liebharc/homr), licensed under AGPL-3.0 with the homr app
// permission (see LICENSE and LICENSE_EXCEPTION.md).
#pragma once

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/// Folder with the .onnx model files. Call once before homr_recognize.
void homr_set_model_directory(const char* path);

/// Receives progress and diagnostic messages. Pass NULL to log to stderr.
void homr_set_logger(void (*logger)(const char* message));

/// Recognizes one page. pixels: 8 bit BGRA or RGBA (rgba != 0), bytes_per_row may include padding.
/// Returns MusicXML (free with homr_free), or NULL with *error set (free with homr_free).
/// no_staff is set to 1 when the page has no staff (e.g. a title page).
char* homr_recognize(const uint8_t* pixels, int width, int height, int bytes_per_row, int rgba,
                     int* no_staff, char** error);

void homr_free(char* text);

#ifdef __cplusplus
}
#endif

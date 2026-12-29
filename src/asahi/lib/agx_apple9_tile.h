/*
 * Copyright 2026 Asahi Linux Contributors
 * SPDX-License-Identifier: MIT
 */

/* Tile helper programs shared by the OpenGL and Vulkan drivers: background
 * and partial reload, end-of-tile and partial store of the colour targets.
 *
 * The helpers are ordinary fragment shaders. A driver compiles them like an
 * application's, prepares a draw with the full-screen vertex shader and passes
 * only the fragment launch to the kernel; the draw itself is not emitted, as
 * it would mark every tile as non-empty.
 *
 * Resources: texture or image N is colour target N. The reload shader reads
 * uniform buffer 0, one agx_apple9_tile_params per target. */

#ifndef AGX_APPLE9_TILE_H
#define AGX_APPLE9_TILE_H

#include <stdbool.h>
#include <stdint.h>
#include "util/format/u_formats.h"

#ifdef __cplusplus
extern "C" {
#endif

struct nir_shader;
struct nir_shader_compiler_options;

/* Background and partial-load shaders fetch the attachment through the
 * texture unit, then pack its tile representation. EOT uses native PBE block
 * stores; both descriptors retain the allocation's full mip tree. */
struct agx_apple9_tile_key {
   enum pipe_format formats[8];
   unsigned samples, mask, count;
   bool store, layered;
   unsigned array_mask;
   /* Reload only: targets of mask that get a constant instead of the image,
    * see agx_apple9_tile_constants. */
   unsigned clear_mask;
};

struct agx_apple9_tile_params {
   uint32_t level;
   /* Used by targets in array_mask. */
   uint32_t first_layer;
};

/* Uniform buffer 0 when clear_mask is not 0. */
struct agx_apple9_tile_constants {
   struct agx_apple9_tile_params params[8];
   /* A pixel of each target as it is in the tile memory. */
   uint32_t clear[8][4];
};

/* color: 4 floats, or 4 integers for an integer format. */
void agx_apple9_pack_tile_clear(uint32_t out[4], enum pipe_format format,
                                const void *color);

struct nir_shader *
agx_apple9_tile_vertex_shader(const struct nir_shader_compiler_options *options);

struct nir_shader *
agx_apple9_tile_fragment_shader(const struct nir_shader_compiler_options *options,
                                const struct agx_apple9_tile_key *key);

#ifdef __cplusplus
}
#endif

#endif

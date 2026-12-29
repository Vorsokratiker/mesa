/*
 * Copyright 2026 Asahi Linux Contributors
 * SPDX-License-Identifier: MIT
 */

/* Texture, image and sampler records of the Apple9 per-stage resource tables,
 * shared by the OpenGL and Vulkan drivers. The structs take addresses and
 * sizes only; validation of the API state is the caller's job. */

#ifndef AGX_APPLE9_DESCRIPTOR_H
#define AGX_APPLE9_DESCRIPTOR_H

#include <stdbool.h>
#include <stdint.h>
#include "asahi/genxml/agx_pack.h"
#include "compiler/shader_enums.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Direct resource table slot size; sampler payloads occupy only eight bytes. */
#define AGX_APPLE9_TEXTURE_TABLE_STRIDE 32
#define AGX_APPLE9_SAMPLER_TABLE_STRIDE 32

/* Linear sampled textures encode (row_bytes / 16) - 1 in 16 bits. */
#define AGX_APPLE9_MAX_LINEAR_STRIDE (1u << 20)

enum agx_apple9_border {
   AGX_APPLE9_BORDER_TRANSPARENT_BLACK = 0,
   AGX_APPLE9_BORDER_OPAQUE_BLACK = 1,
   AGX_APPLE9_BORDER_OPAQUE_WHITE = 2,
};

/* Zero is a nearest, clamp-to-edge sampler without mipmapping. */
struct agx_apple9_sampler {
   bool min_linear, mag_linear;
   enum agx_mip_filter mip_filter;
   float min_lod, max_lod;
   /* Mirrored clamp to edge has no execution evidence. */
   enum agx_wrap wrap_s, wrap_t, wrap_r;
   unsigned max_anisotropy;
   enum agx_apple9_border border;
   bool seamful_cube;
   /* M4 moved the border and cube seam fields. */
   bool m4;
   bool compare;
   enum compare_func compare_func;
};

struct agx_apple9_texture {
   /* First eight bytes of the older TEXTURE record of the same view: format,
    * swizzle, dimensionality, layout and size are shared with it. */
   const void *header;

   /* Base of the whole allocation (level and layer zero), 16-byte aligned. */
   uint64_t address;

   /* Row stride of a linear texture, zero for GPU-tiled ones. */
   uint32_t linear_stride_B;

   /* Depth of a 3D texture or layer count of an array; otherwise zero or one. */
   uint32_t layers;
   bool page_aligned_layers;

   uint8_t samples;
   /* The allocation has more than one level, whatever the view selects. */
   bool mipmapped;
   uint8_t first_level, last_level;
   bool srgb;
};

struct agx_apple9_image {
   /* First eight bytes of the older PBE record of the same view. */
   const void *header;

   /* First layer of the view. Linear: at the level; GPU-tiled: level zero. */
   uint64_t address;

   /* Size at the level that address points to. */
   uint32_t width, height;

   /* Row stride of a linear image, zero for GPU-tiled ones. */
   uint32_t linear_stride_B;

   /* A layered view, as opposed to one selected layer. GPU-tiled only. */
   bool layered;
   uint32_t layers;
   bool page_aligned_layers;

   uint8_t level, last_level;

   /* The tile word already has the memory channel order of the format. */
   bool packed_tile_format;
};

/* Every function writes a complete 32-byte table slot. */
void agx_apple9_pack_sampler(void *out, const struct agx_apple9_sampler *s);
void agx_apple9_pack_texture(void *out, const struct agx_apple9_texture *t);
void agx_apple9_pack_buffer_texture(void *out, const void *header,
                                    uint64_t address, uint32_t row_stride_B,
                                    bool srgb);
void agx_apple9_pack_image(void *out, const struct agx_apple9_image *image);

#ifdef __cplusplus
}
#endif

#endif

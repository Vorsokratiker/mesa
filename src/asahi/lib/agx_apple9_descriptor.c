/*
 * Copyright 2026 Asahi Linux Contributors
 * SPDX-License-Identifier: MIT
 */

#include "agx_apple9_descriptor.h"

#include <assert.h>
#include <math.h>
#include <string.h>
#include "util/macros.h"
#include "util/u_math.h"

void
agx_apple9_pack_sampler(void *out, const struct agx_apple9_sampler *s)
{
   assert(s->mip_filter <= AGX_MIP_FILTER_LINEAR);
   assert(s->wrap_s <= AGX_WRAP_MIRRORED_CLAMP_TO_EDGE &&
          s->wrap_t <= AGX_WRAP_MIRRORED_CLAMP_TO_EDGE &&
          s->wrap_r <= AGX_WRAP_MIRRORED_CLAMP_TO_EDGE);

   unsigned anisotropy = util_logbase2(
      util_next_power_of_two(CLAMP(s->max_anisotropy, 1, 16)));
   float max_lod = CLAMP(s->max_lod, 0.0f, 14.0f);
   float min_lod = CLAMP(s->min_lod, 0.0f, max_lod);

   /* M4 comparator: predicate group in bits 40..42, sense in bit 39. */
   static const uint16_t comparisons[] = {
      [COMPARE_FUNC_NEVER] = 0x780,   [COMPARE_FUNC_LESS] = 0x500,
      [COMPARE_FUNC_EQUAL] = 0x600,   [COMPARE_FUNC_LEQUAL] = 0x400,
      [COMPARE_FUNC_GREATER] = 0x580, [COMPARE_FUNC_NOTEQUAL] = 0x680,
      [COMPARE_FUNC_GEQUAL] = 0x480,  [COMPARE_FUNC_ALWAYS] = 0x700,
   };

   /* EXP-M4-08: native address codes, independently captured for each axis.
    * They equal the older generation's. Wrapping in hardware preserves
    * filtering across seams. */
   /* Border preset, then cube seam mode: from bit 55 as on older GPUs, and
    * from bit 61 on M4, where the LOD bias takes the old place. */
   const unsigned border_shift = s->m4 ? 29 : 23;
   const uint32_t words[2] = {
      (uint32_t)roundf(min_lod * 64) | ((uint32_t)roundf(max_lod * 8) << 13) |
         (anisotropy << 20) | ((uint32_t)s->mag_linear << 23) |
         ((uint32_t)s->min_linear << 25) | ((uint32_t)s->mip_filter << 27) |
         ((uint32_t)s->wrap_s << 29),
      (uint32_t)s->wrap_t | ((uint32_t)s->wrap_r << 3) |
         (s->compare ? comparisons[s->compare_func] : 0x780) |
         ((uint32_t)s->border << border_shift) |
         ((uint32_t)s->seamful_cube << (border_shift + 2)),
   };

   memset(out, 0, AGX_APPLE9_SAMPLER_TABLE_STRIDE);
   memcpy(out, words, sizeof(words));
}

void
agx_apple9_pack_texture(void *out, const struct agx_apple9_texture *t)
{
   uint8_t *descriptor = out;
   assert(!(t->address & 15));
   assert(t->linear_stride_B <= AGX_APPLE9_MAX_LINEAR_STRIDE);
   assert(!t->linear_stride_B || t->layers <= 1);

   /* Format, swizzle, dimensions and layout share the first 64 bits
    * with Apple8. M4's address starts at bit 64, unlike Apple8's 66. */
   uint32_t header[2];
   memcpy(header, t->header, 8);

   /* First/last-level nibbles in the Apple8 header become Apple9
    * sample/mipmap flags. Apple9's mip count lives separately at +22. */
   header[1] &= 0x00ffffff;
   if (t->samples == 4)
      header[1] |= 1u << 24;
   if (t->mipmapped)
      header[1] |= 1u << 26;

   uint64_t address = t->address >> 4;
   if (t->layers)
      address |= (uint64_t)(t->layers - 1) << 46;
   /* Linear rows use bits 110..125, sharing the tiled depth field.
    * Do not apply the tiled page-alignment flag to this descriptor. */
   if (t->linear_stride_B)
      address |= ((uint64_t)(t->linear_stride_B >> 4) - 1) << 46;
   else if (t->page_aligned_layers)
      address |= UINT64_C(1) << 62;
   if (t->mipmapped)
      address |= UINT64_C(1) << 63;
   /* sRGB remains at bit 108 even though the address moved. */
   if (t->srgb)
      address |= UINT64_C(1) << 44;

   memset(descriptor, 0, AGX_APPLE9_TEXTURE_TABLE_STRIDE);
   memcpy(descriptor, header, sizeof(header));
   memcpy(descriptor + 8, &address, sizeof(address));

   /* Native level views retain the full allocation's dimensions and
    * base address; the first/last levels are separate fields. */
   descriptor[21] = t->first_level << 4;
   descriptor[22] = t->last_level;
}

void
agx_apple9_pack_buffer_texture(void *out, const void *header, uint64_t address,
                               uint32_t row_stride_B, bool srgb)
{
   assert(!(address & 15) && row_stride_B >= 16);
   uint64_t word =
      (address >> 4) | (((uint64_t)(row_stride_B >> 4) - 1) << 46) |
      ((uint64_t)srgb << 44);

   memset(out, 0, AGX_APPLE9_TEXTURE_TABLE_STRIDE);
   memcpy(out, header, 8);
   memcpy((uint8_t *)out + 8, &word, sizeof(word));
}

void
agx_apple9_pack_image(void *out, const struct agx_apple9_image *image)
{
   uint8_t *descriptor = out;
   const bool linear = image->linear_stride_B != 0;
   uint64_t address = image->address >> 4;
   uint32_t header[2];

   memset(descriptor, 0, AGX_APPLE9_TEXTURE_TABLE_STRIDE);
   memcpy(header, image->header, 8);
   header[0] = (header[0] & 0x00ffffff) | ((image->width - 1) << 24);
   header[1] = ((image->width - 1) >> 8) | ((image->height - 1) << 6) |
               (header[1] & 0x01000000);
   /* Packed tile words already follow the format's memory channel
    * order. Unlike RGBA8 tile words, they need no PBE swizzle. */
   if (image->packed_tile_format)
      header[0] = (header[0] & ~0x00ff0000u) | 0x00e40000;
   /* Tiled PBE views retain the complete mip tree, like texture views.
    * The extended descriptor selects the rendered level separately. */
   if (!linear && image->last_level) {
      header[1] |= 1u << 26;
      address |= UINT64_C(1) << 63;
      descriptor[21] = image->level << 4;
      descriptor[22] = image->last_level;
   }
   memcpy(descriptor, header, 8);

   /* Apple9 PBE addresses use 40 bits in 16-byte units. Linear
    * row stride occupies bits 108.., also in 16-byte units. */
   if (linear) {
      address |= ((uint64_t)(image->linear_stride_B >> 4) - 1) << 44;
   } else if (image->layered) {
      address |= (uint64_t)(image->layers - 1) << 44;
      if (image->page_aligned_layers)
         address |= UINT64_C(1) << 60;
   }
   memcpy(descriptor + 8, &address, 8);
}

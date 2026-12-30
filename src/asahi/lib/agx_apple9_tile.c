/*
 * Copyright 2026 Asahi Linux Contributors
 * SPDX-License-Identifier: MIT
 */

#include "agx_apple9_tile.h"

#include "asahi/compiler/agx_compile_apple9.h"
#include "agx_apple9_layout.h"
#include "compiler/nir/nir_builder.h"
#include "compiler/nir/nir_format_convert.h"
#include "util/format/u_format.h"
#include "util/format_srgb.h"

nir_shader *
agx_apple9_tile_vertex_shader(const nir_shader_compiler_options *options)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_VERTEX,
      options, "color reload triangle");
   nir_def *id = nir_load_vertex_id(&b);
   nir_def *x = nir_bcsel(&b, nir_ieq_imm(&b, id, 1),
                         nir_imm_float(&b, 3), nir_imm_float(&b, -1));
   nir_def *y = nir_bcsel(&b, nir_ieq_imm(&b, id, 2),
                         nir_imm_float(&b, 3), nir_imm_float(&b, -1));
   nir_store_output(&b, nir_vec4(&b, x, y, nir_imm_float(&b, 0),
                                nir_imm_float(&b, 1)), nir_imm_int(&b, 0),
      .io_semantics = {.location = VARYING_SLOT_POS}, .write_mask = 15);
   nir_shader_gather_info(b.shader, nir_shader_get_entrypoint(b.shader));
   return b.shader;
}

/* The format in which the reload shader writes a target's pixels. */
static enum pipe_format
reload_format(enum pipe_format format)
{
   format = util_format_linear(agx_apple9_color_tile_format(format));
   return format == PIPE_FORMAT_B8G8R8A8_UNORM ||
                format == PIPE_FORMAT_B8G8R8X8_UNORM
             ? PIPE_FORMAT_R8G8B8A8_UNORM
             : format;
}

void
agx_apple9_pack_tile_clear(uint32_t out[4], enum pipe_format format,
                           const void *color)
{
   float converted[4];
   if (util_format_is_srgb(format)) {
      memcpy(converted, color, sizeof(converted));
      for (unsigned c = 0; c < 3; ++c)
         converted[c] = util_format_linear_to_srgb_float(converted[c]);
      color = converted;
   }
   memset(out, 0, 16);
   util_format_pack_rgba(reload_format(format), out, color, 1);
}

nir_shader *
agx_apple9_tile_fragment_shader(const nir_shader_compiler_options *options,
                                const struct agx_apple9_tile_key *key)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, options,
      key->store ? "color store" : "color reload");
   if (!key->mask) {
      nir_shader_gather_info(b.shader, b.impl);
      return b.shader;
   }
   if (key->store) {
      b.shader->info.num_images = key->count;
      unsigned bytes = 0;
      for (unsigned rt = 0; rt < key->count; ++rt)
         bytes += 4 * agx_apple9_color_words(key->formats[rt]);
      const unsigned utile = agx_apple9_utile_px(key->samples, bytes);
      nir_def *group = nir_load_workgroup_id(&b);
      nir_def *xy = nir_vec2(
         &b, nir_imul_imm(&b, nir_channel(&b, group, 0), utile >= 32 * 16 ? 32 : 16),
         nir_imul_imm(&b, nir_channel(&b, group, 1), utile == 32 * 32 ? 32 : 16));
      unsigned offset = 0;
      for (unsigned rt = 0; rt < key->count; ++rt) {
         if (key->mask & BITFIELD_BIT(rt)) {
            nir_image_store_block_agx(
               &b, nir_imm_int(&b, rt), nir_imm_int(&b, offset),
               key->layered
                  ? nir_vec4(&b, nir_channel(&b, xy, 0), nir_channel(&b, xy, 1),
                              nir_load_layer_id(&b), nir_imm_int(&b, 0))
                  : nir_pad_vec4(&b, xy),
               .image_array = key->layered,
               .format = agx_apple9_color_tile_format(key->formats[rt]),
               .image_dim = key->samples > 1 ? GLSL_SAMPLER_DIM_MS : GLSL_SAMPLER_DIM_2D);
         }
         offset += 4 * agx_apple9_color_words(key->formats[rt]);
      }
   } else {
      b.shader->info.num_ubos = 1;
      nir_def *xy = nir_u2u32(&b, nir_load_pixel_coord(&b));
      unsigned offset = 0;
      for (unsigned rt = 0; rt < key->count; ++rt) {
         unsigned words = agx_apple9_color_words(key->formats[rt]);
         if (key->mask & key->clear_mask & BITFIELD_BIT(rt)) {
            nir_def *pixel = nir_load_ubo(&b, words, 32, nir_imm_int(&b, 0),
               nir_imm_int(&b, offsetof(struct agx_apple9_tile_constants,
                                        clear[rt])),
               .align_mul = 16,
               .range = sizeof(struct agx_apple9_tile_constants));
            nir_store_local_pixel_agx(
               &b, pixel, nir_imm_intN_t(&b, BITFIELD_MASK(key->samples), 16),
               nir_undef(&b, 2, 16), .base = offset,
               .format = agx_apple9_color_raw_format(words),
               .write_mask = BITFIELD_MASK(words));
         } else if (key->mask & BITFIELD_BIT(rt)) {
            bool array = key->array_mask & BITFIELD_BIT(rt);
            nir_def *params = nir_load_ubo(&b, 2, 32, nir_imm_int(&b, 0),
               nir_imm_int(&b, rt * 8), .align_mul = 4, .range = 64);
            nir_def *coords = xy;
            if (array) {
               nir_def *layer = nir_channel(&b, params, 1);
               if (key->layered)
                  layer = nir_iadd(&b, layer, nir_load_layer_id(&b));
               coords = nir_vec3(&b, nir_channel(&b, xy, 0),
                                nir_channel(&b, xy, 1), layer);
            }
            enum pipe_format format = key->formats[rt];
            nir_alu_type type = util_format_is_pure_uint(format) ? nir_type_uint32 :
                                util_format_is_pure_sint(format) ? nir_type_int32 :
                                                                  nir_type_float32;
            enum pipe_format tile_format = reload_format(format);
            for (unsigned sample = 0; sample < key->samples; ++sample) {
               nir_def *color;
               if (key->samples > 1) {
                  color = nir_txf_ms(&b, coords, nir_imm_int(&b, sample),
                     .texture_index = rt, .sampler_index = rt,
                     .dim = GLSL_SAMPLER_DIM_MS, .is_array = array, .dest_type = type);
               } else {
                  color = nir_txf(&b, coords, .lod = nir_channel(&b, params, 0),
                     .texture_index = rt, .sampler_index = rt,
                     .dim = GLSL_SAMPLER_DIM_2D, .is_array = array, .dest_type = type);
               }
               nir_def *packed = nir_format_pack_rgba(&b, tile_format, color);
               /* Narrow tile formats occupy a padded 32-bit word. */
               packed = nir_u2u32(&b, packed);
               nir_store_local_pixel_agx(
                  &b, nir_trim_vector(&b, packed, words),
                  nir_imm_intN_t(&b, 1u << sample, 16), nir_undef(&b, 2, 16),
                  .base = offset, .format = agx_apple9_color_raw_format(words),
                  .write_mask = BITFIELD_MASK(words));
            }
         }
         offset += 4 * words;
      }
   }
   nir_shader_gather_info(b.shader, b.impl);
   return b.shader;
}

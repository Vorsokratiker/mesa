/*
 * Copyright 2026 The Asahi Linux Contributors
 * SPDX-License-Identifier: MIT
 */

/*
 * Storage images on Apple9
 * ------------------------
 *
 * The Apple9 compiler has no instruction to write a single texel. Images are
 * uncompressed here, so the shader computes the address of the texel and
 * converts the format itself. The descriptor holds the layout, which also makes
 * dynamic indices into descriptor arrays possible.
 */

#include "agx_apple9.h"
#include "hk_apple9.h"
#include "hk_descriptor_set_layout.h"
#include "hk_image.h"
#include "hk_image_view.h"
#include "hk_shader.h"

#include "nir_builder.h"
#include "nir_format_convert.h"
#include "util/u_debug.h"

bool
hk_apple9_is_storage_format(enum pipe_format format)
{
   if (!agx_apple9_texture_format_supported(format) ||
       util_format_is_srgb(format) || util_format_is_compressed(format) ||
       util_format_is_depth_or_stencil(format))
      return false;
   if (format == PIPE_FORMAT_R11G11B10_FLOAT)
      return true;

   const struct util_format_description *desc = util_format_description(format);
   if (desc->layout != UTIL_FORMAT_LAYOUT_PLAIN ||
       !util_is_power_of_two_nonzero(desc->block.bits))
      return false;
   /* Shaders name the format, and SPIR-V has none with another order. */
   for (unsigned i = 0; i < desc->nr_channels; ++i) {
      if (desc->swizzle[i] != PIPE_SWIZZLE_X + i)
         return false;
   }
   return format == PIPE_FORMAT_R10G10B10A2_UNORM ||
          format == PIPE_FORMAT_R10G10B10A2_UINT ||
          (desc->is_array && desc->channel[0].size >= 8);
}

void
hk_apple9_fill_storage_image(struct hk_apple9_storage_image *out,
                             const struct hk_image_view *view)
{
   const struct hk_image *image =
      container_of(view->vk.image, struct hk_image, vk);
   const uint8_t plane = view->planes[0].image_plane;
   const struct ail_layout *layout = &image->planes[plane].layout;
   const unsigned level = view->vk.base_mip_level;
   const bool volume = view->vk.view_type == VK_IMAGE_VIEW_TYPE_3D;

   assert(!layout->compressed);
   *out = (struct hk_apple9_storage_image){
      .address = hk_image_base_address(image, plane) +
                 (volume ? 0
                         : (uint64_t)view->vk.base_array_layer *
                              layout->layer_stride_B) +
                 layout->level_offsets_B[level],
      .layer_stride_B = layout->layer_stride_B,
      .size = {u_minify(layout->width_px, level),
               u_minify(layout->height_px, level),
               volume ? u_minify(layout->depth_px, level)
                      : view->vk.layer_count},
   };

   if (layout->tiling == AIL_TILING_LINEAR) {
      out->pitch = ail_get_linear_stride_B(layout, level);
      out->tile_w_log2 = HK_APPLE9_LINEAR;
   } else {
      const struct ail_tile tile = layout->tilesize_el[level];
      out->pitch = DIV_ROUND_UP(layout->stride_el[level], tile.width_el);
      out->tile_w_log2 = util_logbase2(tile.width_el);
      out->tile_h_log2 = util_logbase2(tile.height_el);
   }
}

struct ctx {
   struct hk_apple9_bindings *bindings;
   struct vk_descriptor_set_layout *const *layouts;
};

static nir_def *
load_field(nir_builder *b, nir_def *set, nir_def *offset, unsigned field,
           unsigned comps, unsigned bits)
{
   return nir_load_global_constant_offset(
      b, comps, bits, set, nir_iadd_imm(b, offset, field),
      .align_mul = bits / 8, .access = ACCESS_CAN_SPECULATE);
}

static nir_def *
spread_bits(nir_builder *b, nir_def *x)
{
   static const uint32_t masks[] = {0x00ff00ff, 0x0f0f0f0f, 0x33333333,
                                    0x55555555};
   for (unsigned i = 0; i < 4; ++i)
      x = nir_iand_imm(b, nir_ior(b, x, nir_ishl_imm(b, x, 8 >> i)), masks[i]);
   return x;
}

static nir_def *
low_bits(nir_builder *b, nir_def *x, nir_def *bits)
{
   return nir_iand(
      b, x, nir_iadd_imm(b, nir_ishl(b, nir_imm_int(b, 1), bits), -1));
}

/* As surface_block_B in libagx/copy.cl. */
static nir_def *
texel_address(nir_builder *b, nir_def *set, nir_def *desc, nir_def *coord,
              unsigned blocksize_B)
{
#define FIELD(name) offsetof(struct hk_apple9_storage_image, name)
   nir_def *x = nir_channel(b, coord, 0), *y = nir_channel(b, coord, 1);
   nir_def *pitch = load_field(b, set, desc, FIELD(pitch), 1, 32);
   nir_def *w = load_field(b, set, desc, FIELD(tile_w_log2), 1, 32);
   nir_def *h = load_field(b, set, desc, FIELD(tile_h_log2), 1, 32);

   nir_def *layer = nir_iadd(
      b, load_field(b, set, desc, FIELD(address), 1, 64),
      nir_imul(b, nir_u2u64(b, nir_channel(b, coord, 2)),
               load_field(b, set, desc, FIELD(layer_stride_B), 1, 64)));

   nir_def *linear =
      nir_iadd(b, nir_u2u64(b, nir_imul(b, y, pitch)),
               nir_u2u64(b, nir_imul_imm(b, x, blocksize_B)));

   nir_def *tile = nir_iadd(b, nir_imul(b, nir_ushr(b, y, h), pitch),
                            nir_ushr(b, x, w));
   nir_def *inside =
      nir_ior(b, spread_bits(b, low_bits(b, x, w)),
              nir_ishl_imm(b, spread_bits(b, low_bits(b, y, h)), 1));
   nir_def *block =
      nir_iadd(b, nir_ishl(b, tile, nir_iadd(b, w, h)), inside);
   nir_def *tiled =
      nir_ishl_imm(b, nir_u2u64(b, block), util_logbase2(blocksize_B));

   return nir_iadd(
      b, layer,
      nir_bcsel(b, nir_ieq_imm(b, w, HK_APPLE9_LINEAR), linear, tiled));
}

static nir_def *
load_texel(nir_builder *b, nir_def *address, enum pipe_format format,
           enum gl_access_qualifier access)
{
   const unsigned bytes = util_format_get_blocksize(format);
   const unsigned bits = MIN2(bytes, 4) * 8;
   nir_def *raw = nir_load_global(b, DIV_ROUND_UP(bytes, 4), bits, address,
                                  .align_mul = bytes, .access = access);
   return nir_format_unpack_rgba(b, nir_u2u32(b, raw), format);
}

static void
store_texel(nir_builder *b, nir_def *address, enum pipe_format format,
            nir_def *value, enum gl_access_qualifier access)
{
   const unsigned bytes = util_format_get_blocksize(format);
   const unsigned bits = MIN2(bytes, 4) * 8;
   nir_def *raw = nir_format_pack_rgba(b, format, value);
   raw = nir_trim_vector(b, raw, DIV_ROUND_UP(bytes, 4));
   nir_store_global(b, nir_u2uN(b, raw, bits), address, .align_mul = bytes,
                    .access = access);
}

static bool
lower(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   struct ctx *ctx = data;
   switch (intr->intrinsic) {
   case nir_intrinsic_barrier: {
      /* Images are plain memory from here on. */
      nir_variable_mode modes = nir_intrinsic_memory_modes(intr);
      if (!(modes & nir_var_image))
         return false;
      nir_intrinsic_set_memory_modes(
         intr, (modes & ~nir_var_image) | nir_var_mem_global);
      return true;
   }
   case nir_intrinsic_image_deref_load:
   case nir_intrinsic_image_deref_store:
   case nir_intrinsic_image_deref_atomic:
   case nir_intrinsic_image_deref_atomic_swap:
   case nir_intrinsic_image_deref_size:
      break;
   default:
      return false;
   }

   b->cursor = nir_before_instr(&intr->instr);
   nir_deref_instr *deref = nir_src_as_deref(intr->src[0]);
   nir_def *index = nir_imm_int(b, 0);
   if (deref->deref_type == nir_deref_type_array) {
      index = nir_u2u32(b, deref->arr.index.ssa);
      deref = nir_deref_instr_parent(deref);
   }
   assert(deref->deref_type == nir_deref_type_var);

   const enum glsl_sampler_dim dim = nir_intrinsic_image_dim(intr);
   const bool array = nir_intrinsic_image_array(intr);
   /* Atomics do not carry it. */
   const enum pipe_format format = nir_intrinsic_format(intr) != PIPE_FORMAT_NONE
                                      ? nir_intrinsic_format(intr)
                                      : deref->var->data.image.format;
   const bool size = intr->intrinsic == nir_intrinsic_image_deref_size;
   const bool atomic = intr->intrinsic == nir_intrinsic_image_deref_atomic ||
                       intr->intrinsic == nir_intrinsic_image_deref_atomic_swap;
   const enum gl_access_qualifier access =
      nir_intrinsic_access(intr) & (ACCESS_COHERENT | ACCESS_VOLATILE);

   if (dim == GLSL_SAMPLER_DIM_MS ||
       (!size && !hk_apple9_is_storage_format(format)) ||
       (atomic && util_format_get_blocksize(format) != 4) ||
       (nir_intrinsic_infos[intr->intrinsic].has_dest &&
        intr->def.bit_size != 32)) {
      ctx->bindings->unsupported = true;
      if (debug_get_bool_option("HK_G15_PRINT_FAILED", false)) {
         fprintf(stderr, "Apple9: unsupported storage image access: ");
         nir_print_instr(&intr->instr, stderr);
         fprintf(stderr, "\n");
      }
      if (nir_intrinsic_infos[intr->intrinsic].has_dest)
         nir_def_rewrite_uses(&intr->def,
                              nir_imm_zero(b, intr->def.num_components,
                                           intr->def.bit_size));
      nir_instr_remove(&intr->instr);
      return true;
   }

   const struct hk_descriptor_set_binding_layout *binding =
      &vk_to_hk_descriptor_set_layout(
          ctx->layouts[deref->var->data.descriptor_set])
          ->binding[deref->var->data.binding];
   index = nir_umin(b, index, nir_imm_int(b, binding->array_size - 1));
   nir_def *set =
      nir_load_descriptor_set_agx(b, deref->var->data.descriptor_set);
   nir_def *desc = nir_iadd_imm(b, nir_imul_imm(b, index, binding->stride),
                                binding->offset);
   nir_def *extent = load_field(b, set, desc, FIELD(size), 3, 32);

   if (size) {
      nir_def *layers = nir_channel(b, extent, 2);
      if (dim == GLSL_SAMPLER_DIM_CUBE)
         layers = nir_udiv_imm(b, layers, 6);
      nir_def *out[4] = {nir_channel(b, extent, 0)};
      unsigned n = 1;
      if (dim != GLSL_SAMPLER_DIM_1D && dim != GLSL_SAMPLER_DIM_BUF)
         out[n++] = nir_channel(b, extent, 1);
      if (array || dim == GLSL_SAMPLER_DIM_3D)
         out[n++] = layers;
      while (n < 4)
         out[n++] = nir_imm_int(b, 1);
      nir_def_replace(&intr->def, nir_vec(b, out, intr->def.num_components));
      return true;
   }

   nir_def *in = intr->src[1].ssa;
   nir_def *zero = nir_imm_int(b, 0);
   nir_def *coord;
   if (dim == GLSL_SAMPLER_DIM_1D || dim == GLSL_SAMPLER_DIM_BUF)
      coord = nir_vec3(b, nir_channel(b, in, 0), zero,
                       array ? nir_channel(b, in, 1) : zero);
   else
      coord = nir_vec3(b, nir_channel(b, in, 0), nir_channel(b, in, 1),
                       array || dim == GLSL_SAMPLER_DIM_3D ||
                             dim == GLSL_SAMPLER_DIM_CUBE
                          ? nir_channel(b, in, 2)
                          : zero);

   /* Accesses outside read zero and write nothing. */
   nir_def *inside = nir_ball(b, nir_ult(b, coord, extent));
   nir_def *result = NULL;
   nir_def *outside =
      nir_intrinsic_infos[intr->intrinsic].has_dest
         ? nir_imm_zero(b, intr->def.num_components, 32)
         : NULL;
   nir_push_if(b, inside);
   {
      nir_def *address =
         texel_address(b, set, desc, coord, util_format_get_blocksize(format));
      if (intr->intrinsic == nir_intrinsic_image_deref_load) {
         result = nir_trim_vector(b, load_texel(b, address, format, access),
                                  intr->def.num_components);
      } else if (intr->intrinsic == nir_intrinsic_image_deref_store) {
         store_texel(b, address, format, intr->src[3].ssa, access);
      } else if (intr->intrinsic == nir_intrinsic_image_deref_atomic) {
         result = nir_global_atomic(b, 32, address, intr->src[3].ssa,
                                    .atomic_op = nir_intrinsic_atomic_op(intr));
      } else {
         result = nir_global_atomic_swap(
            b, 32, address, intr->src[3].ssa, intr->src[4].ssa,
            .atomic_op = nir_intrinsic_atomic_op(intr));
      }
   }
   nir_pop_if(b, NULL);

   if (result) {
      result = nir_if_phi(b, result, outside);
      nir_def_rewrite_uses(&intr->def, result);
   }
   nir_instr_remove(&intr->instr);
   return true;
}

void
hk_apple9_lower_storage_images(nir_shader *nir,
                               struct hk_apple9_bindings *bindings,
                               struct vk_descriptor_set_layout *const *layouts)
{
   struct ctx ctx = {.bindings = bindings, .layouts = layouts};
   NIR_PASS(_, nir, nir_shader_intrinsics_pass, lower, nir_metadata_none,
            &ctx);
}

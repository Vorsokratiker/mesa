/*
 * Copyright 2026 The Asahi Linux Contributors
 * SPDX-License-Identifier: MIT
 */

#include "asahi/compiler/agx_compile_apple9.h"
#include "asahi/compiler/agx_nir.h"
#include "agx_bo.h"
#include "agx_g15_compute.h"
#include "hk_apple9.h"
#include "poly/nir/poly_nir.h"
#include "hk_cmd_buffer.h"
#include "hk_device.h"
#include "hk_shader.h"

#include "hk_descriptor_set_layout.h"
#include "nir_builder.h"
#include "nir_builtin_builder.h"
#include "nir_serialize.h"
#include "util/blob.h"
#include "util/u_call_once.h"

/*
 * Descriptors on Apple9
 * ---------------------
 *
 * Older generations push the address of the root table and of each descriptor
 * set into uniform registers. An Apple9 launch instead publishes a table of
 * buffer addresses, which the compiler indexes by binding. So:
 *
 *  - The root table is uniform buffer 0 of the launch, the only entry of the
 *    address table besides threadgroup memory. Push constants, dynamic buffer
 *    addresses, base workgroup and descriptor set addresses are loaded from it.
 *  - Descriptor sets are read through their 64-bit address (load_global).
 *  - Uniform and storage buffers are reached through the 64-bit address in
 *    their descriptor, like the global buffers of an OpenCL kernel.
 *
 * Any number of buffers thus uses one entry of the address table.
 */

static nir_def *
load_root_ubo(nir_builder *b, unsigned comps, unsigned bits, nir_def *offset,
              unsigned align)
{
   return nir_load_ubo(b, comps, bits, nir_imm_int(b, HK_APPLE9_ROOT_BINDING),
                       offset, .align_mul = align, .range_base = 0,
                       .range = sizeof(struct hk_root_descriptor_table),
                       .access = ACCESS_CAN_SPECULATE | ACCESS_CAN_REORDER |
                                 ACCESS_NON_WRITEABLE);
}

static bool
is_root(nir_scalar s)
{
   return nir_scalar_is_intrinsic(s) &&
          nir_scalar_intrinsic_op(s) == nir_intrinsic_load_root_agx;
}

/* root + zext(offset) as a 32-bit offset, or NULL. */
static nir_def *
root_offset(nir_builder *b, nir_def *address)
{
   nir_scalar s = nir_scalar_resolved(address, 0);
   if (is_root(s))
      return nir_imm_int(b, 0);
   if (!nir_scalar_is_alu(s) || nir_scalar_alu_op(s) != nir_op_iadd)
      return NULL;

   for (unsigned i = 0; i < 2; ++i) {
      if (!is_root(nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, i))))
         continue;

      nir_scalar o = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 1 - i));
      if (nir_scalar_is_const(o)) {
         uint64_t value = nir_scalar_as_uint(o);
         return value < sizeof(struct hk_root_descriptor_table)
                   ? nir_imm_int(b, value)
                   : NULL;
      }
      if (nir_scalar_is_alu(o) && nir_scalar_alu_op(o) == nir_op_u2u64) {
         nir_scalar narrow = nir_scalar_chase_alu_src(o, 0);
         if (narrow.def->bit_size == 32)
            return nir_mov_scalar(b, narrow);
      }
   }
   return NULL;
}

static bool
lower_root_load(nir_builder *b, nir_intrinsic_instr *intr, UNUSED void *data)
{
   if (intr->intrinsic != nir_intrinsic_load_global_constant)
      return false;

   b->cursor = nir_before_instr(&intr->instr);
   nir_def *offset = root_offset(b, intr->src[0].ssa);
   if (!offset)
      return false;

   nir_def_replace(&intr->def,
                   load_root_ubo(b, intr->def.num_components,
                                 intr->def.bit_size, offset,
                                 nir_intrinsic_align(intr)));
   return true;
}

/* The address of the root table is its own first member. */
static bool
lower_root_address(nir_builder *b, nir_intrinsic_instr *intr,
                   UNUSED void *data)
{
   unsigned offset;
   if (intr->intrinsic == nir_intrinsic_load_root_agx)
      offset = hk_root_descriptor_offset(root_desc_addr);
   else if (intr->intrinsic == nir_intrinsic_load_descriptor_set_agx)
      offset = hk_root_descriptor_offset(sets) +
               nir_intrinsic_desc_set(intr) * sizeof(uint64_t);
   else
      return false;

   b->cursor = nir_before_instr(&intr->instr);
   nir_def_replace(&intr->def,
                   load_root_ubo(b, 1, 64, nir_imm_int(b, offset), 8));
   return true;
}

void
hk_apple9_preprocess_nir(nir_shader *nir)
{
   NIR_PASS(_, nir, nir_lower_vars_to_ssa);
   NIR_PASS(_, nir, nir_lower_indirect_derefs_to_if_else_trees,
            nir_var_function_temp, 16);
   NIR_PASS(_, nir, nir_split_var_copies);
   NIR_PASS(_, nir, nir_lower_global_vars_to_local);
   NIR_PASS(_, nir, nir_lower_var_copies);
   NIR_PASS(_, nir, nir_opt_dce);

   NIR_PASS(_, nir, nir_lower_alu_to_scalar, NULL, NULL);
   NIR_PASS(_, nir, nir_lower_frexp);
   NIR_PASS(_, nir, nir_lower_alu);
   NIR_PASS(_, nir, nir_lower_load_const_to_scalar);
   NIR_PASS(_, nir, nir_lower_flrp, 16 | 32 | 64, false);
   NIR_PASS(_, nir, nir_lower_all_phis_to_scalar);

   bool progress;
   do {
      progress = false;
      NIR_PASS(progress, nir, nir_lower_vars_to_ssa);
      NIR_PASS(progress, nir, nir_opt_copy_prop);
      NIR_PASS(progress, nir, nir_opt_remove_phis);
      NIR_PASS(progress, nir, nir_opt_dce);
      NIR_PASS(progress, nir, nir_opt_dead_cf);
      NIR_PASS(progress, nir, nir_opt_cse);
      NIR_PASS(progress, nir, nir_opt_algebraic);
      NIR_PASS(progress, nir, nir_opt_constant_folding);
      NIR_PASS(progress, nir, nir_opt_undef);
      NIR_PASS(progress, nir, nir_opt_loop_unroll);
   } while (progress);

   NIR_PASS(_, nir, nir_opt_deref);
   NIR_PASS(_, nir, nir_lower_vars_to_ssa);
   nir->info.io_lowered = true;
}

static void
lower_root(nir_shader *nir)
{
   NIR_PASS(_, nir, nir_shader_intrinsics_pass, lower_root_load,
            nir_metadata_control_flow, NULL);
   NIR_PASS(_, nir, nir_shader_intrinsics_pass, lower_root_address,
            nir_metadata_control_flow, NULL);
   NIR_PASS(_, nir, nir_opt_cse);
   NIR_PASS(_, nir, nir_opt_dce);
}

static nir_shader_compiler_options graphics_options;

static void
init_graphics_options(void)
{
   /* What the OpenGL driver changes for Apple9. */
   graphics_options = agx_nir_options;
   graphics_options.disable_inter_shader_code_motion = true;
   graphics_options.lower_pack_unorm_2x16 = false;
   graphics_options.lower_pack_unorm_4x8 = false;
   graphics_options.lower_unpack_unorm_2x16 = false;
   graphics_options.lower_unpack_unorm_4x8 = false;
   graphics_options.lower_unpack_snorm_2x16 = false;
   graphics_options.lower_unpack_snorm_4x8 = false;
}

const nir_shader_compiler_options *
hk_apple9_graphics_nir_options(void)
{
   static util_once_flag once = UTIL_ONCE_FLAG_INIT;
   util_call_once(&once, init_graphics_options);
   return &graphics_options;
}

static bool
lower_draw_param(nir_builder *b, nir_intrinsic_instr *intr, UNUSED void *data)
{
   unsigned binding = HK_APPLE9_DRAW_PARAMS_BINDING, offset;
   switch (intr->intrinsic) {
   case nir_intrinsic_load_base_vertex:
   case nir_intrinsic_load_first_vertex:
      offset = 0;
      break;
   case nir_intrinsic_load_base_instance:
      offset = 4;
      break;
   case nir_intrinsic_load_draw_id:
      /* Not in the command of an indirect draw. */
      binding = HK_APPLE9_DRAW_ID_BINDING;
      offset = 0;
      break;
   default:
      return false;
   }

   b->cursor = nir_before_instr(&intr->instr);
   nir_def *value =
      nir_load_ubo(b, 1, 32, nir_imm_int(b, binding),
                   nir_imm_int(b, offset), .align_mul = 4,
                   .range_base = offset, .range = 4);
   nir_def_replace(&intr->def, nir_u2uN(b, value, intr->def.bit_size));
   return true;
}

/* Before hk_nir_lower_descriptors, which takes them from uniform registers. */
void
hk_apple9_lower_draw_params(nir_shader *nir)
{
   NIR_PASS(_, nir, nir_shader_intrinsics_pass, lower_draw_param,
            nir_metadata_control_flow, NULL);
}

/* The binding may have a mutable type. */
static bool
is_input_attachment(const nir_variable *var)
{
   const enum glsl_sampler_dim dim =
      glsl_get_sampler_dim(glsl_without_array(var->type));
   return dim == GLSL_SAMPLER_DIM_SUBPASS || dim == GLSL_SAMPLER_DIM_SUBPASS_MS;
}

static int
find_slot(nir_deref_instr *deref, struct vk_descriptor_set_layout *const *layouts,
          struct hk_apple9_binding *slots, uint8_t *count, unsigned max)
{
   unsigned index = 0;
   if (deref->deref_type == nir_deref_type_array) {
      if (!nir_src_is_const(deref->arr.index))
         return -1;
      index = nir_src_as_uint(deref->arr.index);
      deref = nir_deref_instr_parent(deref);
   }
   if (deref->deref_type != nir_deref_type_var)
      return -1;

   const unsigned set = deref->var->data.descriptor_set;
   const struct hk_descriptor_set_binding_layout *binding =
      &vk_to_hk_descriptor_set_layout(layouts[set])
          ->binding[deref->var->data.binding];
   index = MIN2(index, binding->array_size - 1);
   const uint32_t offset = binding->offset + index * binding->stride;

   for (unsigned i = 0; i < *count; ++i) {
      if (slots[i].set == set && slots[i].offset_B == offset)
         return i;
   }
   if (*count >= max)
      return -1;
   slots[*count].set = set;
   slots[*count].offset_B = offset;
   return (*count)++;
}

struct texture_ctx {
   struct hk_apple9_bindings *bindings;
   struct vk_descriptor_set_layout *const *layouts;
   bool robust, custom_border;
};

static const struct hk_descriptor_set_binding_layout *
get_binding(const struct texture_ctx *ctx, const nir_variable *var)
{
   return &vk_to_hk_descriptor_set_layout(
              ctx->layouts[var->data.descriptor_set])
              ->binding[var->data.binding];
}

static bool
lower_texture_slot(nir_builder *b, nir_tex_instr *tex, void *data)
{
   struct texture_ctx *ctx = data;
   struct hk_apple9_bindings *bindings = ctx->bindings;
   nir_def *texture = nir_steal_tex_src(tex, nir_tex_src_texture_deref);
   nir_def *sampler = nir_steal_tex_src(tex, nir_tex_src_sampler_deref);
   nir_def *plane = nir_steal_tex_src(tex, nir_tex_src_plane);
   if (!texture)
      return false;

   if (tex->op == nir_texop_lod || tex->op == nir_texop_tg4 ||
       nir_tex_instr_src_index(tex, nir_tex_src_offset) >= 0)
      bindings->uses_sampler_state = true;

   int slot = find_slot(nir_def_as_deref(texture), ctx->layouts,
                        bindings->textures, &bindings->texture_count,
                        ARRAY_SIZE(bindings->textures));
   int sampler_slot = 0;
   if (sampler) {
      sampler_slot = find_slot(nir_def_as_deref(sampler), ctx->layouts,
                               bindings->samplers, &bindings->sampler_count,
                               ARRAY_SIZE(bindings->samplers));
   }
   if (slot >= 0) {
      nir_variable *var =
         nir_deref_instr_get_variable(nir_def_as_deref(texture));
      bindings->textures[slot].input =
         var && is_input_attachment(var);
   }
   if (slot < 0 || sampler_slot < 0 ||
       (plane && nir_src_as_uint(nir_src_for_ssa(plane))))
      bindings->unsupported = true;
   tex->texture_index = MAX2(slot, 0);
   tex->sampler_index = MAX2(sampler_slot, 0);
   return true;
}

/* The hardware moves the coordinates of a fetch to the edge. */
static bool
lower_robust_fetch(nir_builder *b, nir_tex_instr *tex, void *data)
{
   const struct hk_apple9_bindings *bindings = data;
   /* The compiler checks buffers. Input attachments are read inside. */
   if ((tex->op != nir_texop_txf && tex->op != nir_texop_txf_ms) ||
       tex->sampler_dim == GLSL_SAMPLER_DIM_BUF ||
       (!bindings->heap &&
        (tex->texture_index >= bindings->texture_count ||
         bindings->textures[tex->texture_index].input)))
      return false;

   b->cursor = nir_before_instr(&tex->instr);
   const int coord_src = nir_tex_instr_src_index(tex, nir_tex_src_coord);
   const int offset_src = nir_tex_instr_src_index(tex, nir_tex_src_offset);
   const int lod_src = nir_tex_instr_src_index(tex, nir_tex_src_lod);
   nir_def *coord = tex->src[coord_src].src.ssa;
   if (offset_src >= 0) {
      nir_def *offset = tex->src[offset_src].src.ssa;
      for (unsigned c = 0; c < offset->num_components; ++c)
         coord = nir_vector_insert_imm(
            b, coord,
            nir_iadd(b, nir_channel(b, coord, c), nir_channel(b, offset, c)),
            c);
   }
   nir_def *size = nir_build_texture_query(
      b, tex, nir_texop_txs, tex->coord_components, nir_type_int32, false,
      tex->op == nir_texop_txf);
   nir_def *inside =
      nir_ball(b, nir_ult(b, nir_trim_vector(b, coord, tex->coord_components),
                          size));
   if (tex->op == nir_texop_txf && lod_src >= 0) {
      nir_def *levels = nir_build_texture_query(
         b, tex, nir_texop_query_levels, 1, nir_type_int32, false, false);
      inside =
         nir_iand(b, inside, nir_ult(b, tex->src[lod_src].src.ssa, levels));
   }
   const bool floating =
      nir_alu_type_get_base_type(tex->dest_type) == nir_type_float;
   nir_def *outside =
      agx_nir_apple9_outside_texel(b, tex, floating);
   outside = nir_trim_vector(b, outside, tex->def.num_components);
   if (tex->def.bit_size == 16)
      outside = floating ? nir_f2f16(b, outside) : nir_u2u16(b, outside);

   b->cursor = nir_after_instr(&tex->instr);
   nir_def *result = nir_bcsel(b, inside, &tex->def, outside);
   nir_def_rewrite_uses_after(&tex->def, result);
   return true;
}

static bool
needs_heap(nir_shader *nir, const struct texture_ctx *ctx)
{
   const VkDescriptorBindingFlags late =
      VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT |
      VK_DESCRIPTOR_BINDING_UPDATE_UNUSED_WHILE_PENDING_BIT |
      VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT |
      VK_DESCRIPTOR_BINDING_VARIABLE_DESCRIPTOR_COUNT_BIT;
   struct hk_apple9_bindings slots = {0};
   /* For tests */
   const bool all = debug_get_bool_option("HK_G15_HEAP", false);

   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_tex)
               continue;
            nir_tex_instr *tex = nir_instr_as_tex(instr);
            for (unsigned i = 0; i < tex->num_srcs; ++i) {
               const bool sampler =
                  tex->src[i].src_type == nir_tex_src_sampler_deref;
               if (!sampler && tex->src[i].src_type != nir_tex_src_texture_deref)
                  continue;
               nir_deref_instr *deref = nir_src_as_deref(tex->src[i].src);
               nir_variable *var = nir_deref_instr_get_variable(deref);
               if (!var)
                  continue;
               if (all || (get_binding(ctx, var)->flags & late))
                  return true;
               if (find_slot(deref, ctx->layouts,
                             sampler ? slots.samplers : slots.textures,
                             sampler ? &slots.sampler_count
                                     : &slots.texture_count,
                             HK_APPLE9_MAX_TEXTURES) < 0)
                  return true;
            }
         }
      }
   }
   return false;
}

static nir_def *
load_heap_desc(nir_builder *b, const struct texture_ctx *ctx, nir_def *src,
               unsigned field, unsigned comps, nir_def **address)
{
   nir_deref_instr *deref = nir_def_as_deref(src);
   const nir_variable *var = nir_deref_instr_get_variable(deref);
   const struct hk_descriptor_set_binding_layout *binding =
      get_binding(ctx, var);
   nir_def *index = deref->deref_type == nir_deref_type_array
                       ? deref->arr.index.ssa
                       : nir_imm_int(b, 0);
   if (ctx->robust)
      index = nir_umin(b, index, nir_imm_int(b, binding->array_size - 1));

   nir_def *set = nir_load_descriptor_set_agx(b, var->data.descriptor_set);
   nir_def *offset = nir_iadd_imm(
      b, nir_imul_imm(b, index, binding->stride), binding->offset);
   if (address)
      *address = nir_iadd(b, set, nir_u2u64(b, offset));
   return nir_load_global_constant_offset(
      b, comps, 32, set, nir_iadd_imm(b, offset, field), .align_mul = 4,
      .access = ACCESS_CAN_SPECULATE);
}

#define DESC(field) offsetof(struct hk_apple9_image_descriptor, field)

static nir_def *
sampler_handle(nir_builder *b, nir_def *index, nir_def *bias)
{
   return nir_vec2(
      b, nir_iand_imm(b, index, BITFIELD_MASK(HK_APPLE9_SAMPLER_HEAP_BITS)),
      bias);
}

/* The state that other shaders are compiled for, see
 * agx_nir_lower_apple9_sampler_state, is in bits of the descriptor. */
static bool
lower_texture_heap(nir_builder *b, nir_tex_instr *tex, void *data)
{
   const struct texture_ctx *ctx = data;
   b->cursor = nir_before_instr(&tex->instr);
   nir_def *texture = nir_steal_tex_src(tex, nir_tex_src_texture_deref);
   nir_def *sampler = nir_steal_tex_src(tex, nir_tex_src_sampler_deref);
   nir_def *plane = nir_steal_tex_src(tex, nir_tex_src_plane);
   if (!texture)
      return false;
   if (plane && nir_src_as_uint(nir_src_for_ssa(plane)))
      ctx->bindings->unsupported = true;

   const bool input =
      is_input_attachment(
         nir_deref_instr_get_variable(nir_def_as_deref(texture)));
   ctx->bindings->heap_inputs |= input;

   nir_def *address;
   nir_def *word =
      load_heap_desc(b, ctx, texture, DESC(texture), 1, &address);
   nir_def *info = nir_iadd_imm(b, address, DESC(info));
   nir_tex_instr_add_src(
      tex, nir_tex_src_texture_handle,
      nir_vec3(b,
               nir_iand_imm(b, word, BITFIELD_MASK(HK_APPLE9_TEXTURE_HEAP_BITS)),
               nir_unpack_64_2x32_split_x(b, info),
               nir_unpack_64_2x32_split_y(b, info)));
   tex->texture_index = tex->sampler_index = 0;
   tex->texture_non_uniform = tex->sampler_non_uniform = false;

   if (!sampler || !nir_tex_instr_need_sampler(tex)) {
      if (ctx->robust && !input)
         lower_robust_fetch(b, tex, ctx->bindings);
      return true;
   }

   static_assert(DESC(lod_bias) == DESC(sampler_word) + 4, "one load");
   nir_def *state =
      load_heap_desc(b, ctx, sampler, DESC(sampler_word), 2, NULL);
   nir_def *flags = nir_channel(b, state, 0), *bias = nir_channel(b, state, 1);
   nir_tex_instr_add_src(tex, nir_tex_src_sampler_handle,
                         sampler_handle(b, flags, bias));

   const int cmp = nir_tex_instr_src_index(tex, nir_tex_src_comparator);
   if (cmp >= 0) {
      nir_def *ref = tex->src[cmp].src.ssa;
      nir_src_rewrite(
         &tex->src[cmp].src,
         nir_bcsel(b, nir_test_mask(b, word, HK_APPLE9_TEXTURE_CLAMP_REFERENCE),
                   nir_fsat(b, ref), ref));
   }

   if ((tex->op == nir_texop_tex || tex->op == nir_texop_txl) && cmp < 0 &&
       !tex->is_array &&
       (tex->sampler_dim == GLSL_SAMPLER_DIM_1D ||
        tex->sampler_dim == GLSL_SAMPLER_DIM_2D)) {
      nir_def *coord = nir_steal_tex_src(tex, nir_tex_src_coord);
      nir_push_if(b, nir_test_mask(b, flags, HK_APPLE9_SAMPLER_UNNORMALIZED));
      nir_def *scaled[2];
      for (unsigned c = 0; c < coord->num_components; ++c) {
         nir_def *size =
            nir_u2f32(b, agx_nir_apple9_texture_info(b, tex, c));
         scaled[c] = nir_fdiv(b, nir_channel(b, coord, c),
                              nir_f2fN(b, size, coord->bit_size));
      }
      nir_def *vec = nir_vec(b, scaled, coord->num_components);
      nir_pop_if(b, NULL);
      nir_tex_instr_add_src(tex, nir_tex_src_coord,
                            nir_if_phi(b, vec, coord));
   }

   if (tex->op == nir_texop_lod) {
      b->cursor = nir_after_instr(&tex->instr);
      nir_def *level = nir_channel(b, &tex->def, 0);
      nir_def *nearest = nir_fadd_imm(
         b, nir_fceil(b, nir_fadd_imm(b, level, 0.5)), -1.0);
      level = nir_bcsel(b, nir_test_mask(b, flags, HK_APPLE9_SAMPLER_MIP_NEAREST),
                        nearest, level);
      nir_def_rewrite_uses_after(
         &tex->def, nir_vec2(b, level, nir_channel(b, &tex->def, 1)));
      return true;
   }

   /* As agx_nir_lower_custom_border, which leaves out comparisons, too. */
   if (ctx->custom_border && cmp < 0) {
      b->cursor = nir_after_instr(&tex->instr);
      /* Stands for the result, behind the control flow. */
      nir_def *uses = nir_mov(b, &tex->def);
      nir_def_rewrite_uses_after(&tex->def, uses);
      b->cursor = nir_after_instr(&tex->instr);
      const nir_alu_type type = nir_alu_type_get_base_type(tex->dest_type);
      nir_push_if(b, nir_test_mask(b, flags, HK_APPLE9_SAMPLER_CUSTOM_BORDER));
      nir_def *border =
         load_heap_desc(b, ctx, sampler, DESC(border), 4, NULL);
      border = tex->op == nir_texop_tg4
                  ? nir_replicate(b, nir_channel(b, border, tex->component),
                                  tex->def.num_components)
                  : nir_trim_vector(b, border, tex->def.num_components);
      border = nir_convert_to_bit_size(b, border, type, tex->def.bit_size);
      nir_tex_instr *white =
         nir_instr_as_tex(nir_instr_clone(b->shader, &tex->instr));
      nir_def *handle = sampler_handle(
         b, nir_ushr_imm(b, flags, HK_APPLE9_SAMPLER_WHITE_SHIFT), bias);
      nir_builder_instr_insert(b, &white->instr);
      nir_src_rewrite(&white->src[nir_tex_instr_src_index(
                                     white, nir_tex_src_sampler_handle)].src,
                      handle);
      /* The first border is zero, the second one. */
      nir_def *mixed =
         type == nir_type_float
            ? nir_fadd(b, &tex->def,
                       nir_fmul(b, nir_fsub(b, &white->def, &tex->def), border))
            : nir_bcsel(b, nir_ine(b, &tex->def, &white->def), border,
                        &tex->def);
      nir_pop_if(b, NULL);
      nir_def_replace(uses, nir_if_phi(b, mixed, &tex->def));
   }
   return true;
}
#undef DESC

void
hk_apple9_lower_textures(nir_shader *nir, struct hk_apple9_bindings *bindings,
                         struct vk_descriptor_set_layout *const *layouts,
                         bool robust, bool custom_border)
{
   struct texture_ctx ctx = {
      .bindings = bindings,
      .layouts = layouts,
      .robust = robust,
      .custom_border = custom_border,
   };
   NIR_PASS(_, nir, nir_opt_constant_folding);
   if (needs_heap(nir, &ctx)) {
      bindings->heap = true;
      /* Before the reference of a comparison is clamped */
      const nir_lower_tex_options options = {.lower_txp = ~0u};
      NIR_PASS(_, nir, nir_lower_tex, &options);
      NIR_PASS(_, nir, nir_shader_tex_pass, lower_texture_heap,
               nir_metadata_none, &ctx);
      return;
   }

   NIR_PASS(_, nir, nir_shader_tex_pass, lower_texture_slot,
            nir_metadata_control_flow, &ctx);
   if (robust)
      NIR_PASS(_, nir, nir_shader_tex_pass, lower_robust_fetch,
               nir_metadata_control_flow, bindings);
}

/* The layer of a fragment is that of the tile, whatever the vertex shader
 * calls it. The compiler routes the vertex output to the rasterizer. */
static bool
lower_layer(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   b->cursor = nir_before_instr(&intr->instr);
   switch (intr->intrinsic) {
   case nir_intrinsic_load_input:
      if (b->shader->info.stage != MESA_SHADER_FRAGMENT ||
          nir_intrinsic_io_semantics(intr).location != VARYING_SLOT_LAYER)
         return false;
      break;
   default:
      return false;
   }
   nir_def_replace(&intr->def,
                   nir_u2uN(b, nir_load_layer_id(b), intr->def.bit_size));
   return true;
}

static VkResult
store_nir(struct hk_device *dev, nir_shader *nir, struct hk_shader *shader)
{
   struct blob blob;
   blob_init(&blob);
   nir_serialize(&blob, nir, true /* strip */);
   if (blob.out_of_memory) {
      blob_finish(&blob);
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
   }

   size_t size;
   void *data;
   blob_finish_get_buffer(&blob, &data, &size);
   shader->code_ptr = data;
   shader->code_size = size;
   return VK_SUCCESS;
}

VkResult
hk_apple9_store_graphics(struct hk_device *dev, nir_shader *nir,
                         struct hk_shader *shader)
{
   lower_root(nir);
   NIR_PASS(_, nir, nir_shader_intrinsics_pass, lower_layer,
            nir_metadata_control_flow, NULL);
   if (nir->info.stage == MESA_SHADER_VERTEX) {
      /* maintenance5; dropped where nothing draws points. */
      NIR_PASS(_, nir, nir_lower_default_point_size);
      /* As in hk_lower_hw_vs: pointSizeRange. */
      NIR_PASS(_, nir, nir_lower_point_size, 1.0f, 511.95f);
      if (nir->info.cull_distance_array_size) {
         NIR_PASS(_, nir, nir_lower_io_to_scalar, nir_var_shader_out, NULL,
                  NULL);
         NIR_PASS(_, nir, agx_nir_lower_cull_distance_vs);
      }
   }
   nir_shader_gather_info(nir, nir_shader_get_entrypoint(nir));

   if (debug_get_bool_option("HK_G15_PRINT_FAILED", false) &&
       shader->info.bindings.unsupported) {
      nir_print_shader(nir, stderr);
      fprintf(stderr, "Apple9 refused: bindings\n");
   }
   if (shader->info.bindings.unsupported) {
      return vk_errorf(dev, VK_ERROR_FEATURE_NOT_PRESENT,
                       "G15: multi-plane format");
   }
   shader->info.writes_memory = nir->info.writes_memory;
   if (nir->info.stage == MESA_SHADER_FRAGMENT) {
      shader->info.fs_colors =
         (nir->info.outputs_written >> FRAG_RESULT_DATA0) & 0xff;
      if (nir->info.outputs_written & BITFIELD64_BIT(FRAG_RESULT_COLOR))
         shader->info.fs_colors |= 1;
      shader->info.fs_early_tests = nir->info.fs.early_fragment_tests;
      shader->info.fs_kills =
         nir->info.fs.uses_discard ||
         (nir->info.outputs_written & BITFIELD64_BIT(FRAG_RESULT_SAMPLE_MASK));
      shader->info.fs_writes_zs =
         nir->info.outputs_written & (BITFIELD64_BIT(FRAG_RESULT_DEPTH) |
                                      BITFIELD64_BIT(FRAG_RESULT_STENCIL));
      shader->info.fs_linear = nir->info.linear_varyings;
      shader->info.fs_flat = nir->info.inputs_read &
                             ~nir->info.linear_varyings &
                             ~nir->info.perspective_varyings;
   }

   return store_nir(dev, nir, shader);
}

static bool
lower_poly_address(nir_builder *b, nir_intrinsic_instr *intr, UNUSED void *data)
{
   if (intr->intrinsic != nir_intrinsic_load_ro_sink_address_poly)
      return false;
   b->cursor = nir_before_instr(&intr->instr);
   nir_def_replace(&intr->def, nir_imm_int64(b, AGX_ZERO_PAGE_ADDRESS));
   return true;
}

/* Of the vertex shader of the hardware, too, if it follows other stages. */
void
hk_apple9_lower_poly_sysvals(nir_shader *nir)
{
   /* From the vertex parameters: the root table has the outputs of the vertex
    * shader, which is not always the stage before. */
   NIR_PASS(_, nir, poly_nir_lower_sysvals);
   NIR_PASS(_, nir, nir_shader_intrinsics_pass, lower_poly_address,
            nir_metadata_control_flow, NULL);
   NIR_PASS(_, nir, nir_shader_intrinsics_pass, lower_draw_param,
            nir_metadata_control_flow, NULL);
   /* Any stage but a vertex shader takes everything from the root table. */
   NIR_PASS(_, nir, hk_lower_uvs_index, MESA_SHADER_COMPUTE, 0);
   lower_root(nir);
}

void
hk_apple9_lower_prerast(nir_shader *nir, unsigned local_size)
{
   nir->info.stage = MESA_SHADER_COMPUTE;
   memset(&nir->info.cs, 0, sizeof(nir->info.cs));
   nir->info.workgroup_size_variable = false;
   nir->info.workgroup_size[0] = local_size;
   nir->info.workgroup_size[1] = nir->info.workgroup_size[2] = 1;
   nir->xfb_info = NULL;

   hk_apple9_lower_poly_sysvals(nir);
   NIR_PASS(_, nir, nir_opt_dead_cf);
   NIR_PASS(_, nir, nir_opt_dce);
}

/* Whether the shader does anything visible, including through instructions the
 * Apple9 compiler does not know. */
static bool
has_side_effects(nir_shader *nir)
{
   nir_foreach_block(block, nir_shader_get_entrypoint(nir)) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         const nir_intrinsic_op op = nir_instr_as_intrinsic(instr)->intrinsic;
         if (op != nir_intrinsic_barrier &&
             op != nir_intrinsic_store_shared &&
             op != nir_intrinsic_store_scratch &&
             op != nir_intrinsic_shared_atomic &&
             op != nir_intrinsic_shared_atomic_swap &&
             !(nir_intrinsic_infos[op].flags & NIR_INTRINSIC_CAN_ELIMINATE))
            return true;
      }
   }
   return false;
}

VkResult
hk_apple9_store_prerast(struct hk_device *dev, nir_shader *nir,
                        struct hk_shader *shader, unsigned local_size)
{
   if (shader->info.bindings.unsupported) {
      return vk_errorf(dev, VK_ERROR_FEATURE_NOT_PRESENT,
                       "G15: multi-plane format");
   }
   shader->b.info.workgroup_size[0] = local_size;
   shader->b.info.workgroup_size[1] = shader->b.info.workgroup_size[2] = 1;

   if (nir->info.stage != MESA_SHADER_VERTEX) {
      hk_apple9_lower_prerast(nir, local_size);
      nir_shader_gather_info(nir, nir_shader_get_entrypoint(nir));
   }
   shader->info.apple9.empty = !has_side_effects(nir);
   return store_nir(dev, nir, shader);
}

VkResult
hk_apple9_compile_compute(struct hk_device *dev, nir_shader *nir,
                          struct hk_shader *shader)
{
   lower_root(nir);

   const struct hk_apple9_bindings *bindings = &shader->info.bindings;
   if (bindings->unsupported) {
      return vk_errorf(dev, VK_ERROR_FEATURE_NOT_PRESENT,
                       "G15: multi-plane format, or an image without a "
                       "format");
   }
   if (bindings->texture_count || bindings->heap) {
      nir_shader_gather_info(nir, nir_shader_get_entrypoint(nir));
      if (!has_side_effects(nir)) {
         shader->info.apple9.empty = true;
         return VK_SUCCESS;
      }
      shader->info.apple9.textures = true;
      /* Dispatches count threads with it. */
      static_assert(sizeof(shader->b.info.workgroup_size) ==
                       sizeof(nir->info.workgroup_size), "same type");
      memcpy(shader->b.info.workgroup_size, nir->info.workgroup_size,
             sizeof(nir->info.workgroup_size));
      return store_nir(dev, nir, shader);
   }

   struct agx_apple9_compute_profile *profile = &shader->info.apple9.profile;
   const char *reason = NULL;
   if (!agx_compile_apple9_tiny(nir, &shader->b, profile, &reason)) {
      if (reason && strstr(reason, "requires at least one SSBO store") &&
          !has_side_effects(nir)) {
         /* Nothing it computes is visible; dispatches do nothing. */
         shader->info.apple9.empty = true;
         return VK_SUCCESS;
      }
      if (debug_get_bool_option("HK_G15_PRINT_FAILED", false)) {
         nir_print_shader(nir, stderr);
         fprintf(stderr, "Apple9 compile failed: %s\n",
                 reason ?: "unknown reason");
      }
      return vk_errorf(dev, VK_ERROR_FEATURE_NOT_PRESENT,
                       "Apple9 compute compile failed: %s",
                       reason ?: "unknown reason");
   }

   bool textures = shader->b.info.apple9_texture_mask ||
                   shader->b.info.apple9_sampler_mask ||
                   shader->b.info.apple9_image_mask;
   bool interface = profile->resource_binding_count > 0;
   for (unsigned i = 0; i < profile->resource_binding_count; ++i) {
      if (profile->resource_kind[i] == AGX_APPLE9_COMPUTE_RESOURCE_SHARED)
         continue;
      interface &=
         profile->resource_kind[i] == AGX_APPLE9_COMPUTE_RESOURCE_UBO &&
         profile->resource_binding[i] == HK_APPLE9_ROOT_BINDING;
   }

   if ((!interface || !agx_g15_compute_shader_supported(profile)) &&
       debug_get_bool_option("HK_G15_PRINT_FAILED", false)) {
      fprintf(stderr, "Apple9 compute launch: abi %d, atomic frame %u:",
              profile->abi, profile->atomic_frame_size);
      for (unsigned i = 0; i < profile->resource_binding_count; ++i)
         fprintf(stderr, " %u@%u", profile->resource_kind[i],
                 profile->resource_binding[i]);
      fprintf(stderr, "\n");
   }
   if (textures || !interface || !agx_g15_compute_shader_supported(profile)) {
      free(shader->b.binary);
      shader->b.binary = NULL;
      return vk_errorf(dev, VK_ERROR_FEATURE_NOT_PRESENT,
                       "Apple9 compute shader needs a launch that is not "
                       "supported yet (%s)",
                       textures     ? "textures"
                       : !interface ? "resource interface"
                                    : "profile");
   }
   return VK_SUCCESS;
}

VkResult
hk_apple9_upload_shader(struct hk_device *dev, struct hk_shader *shader)
{
   if (shader->info.stage != MESA_SHADER_COMPUTE ||
       shader->info.apple9.empty || shader->info.apple9.textures)
      return VK_SUCCESS;

   size_t size = shader->b.info.binary_size;
   shader->bo =
      agx_bo_create(&dev->dev, size, 0,
                    AGX_BO_EXEC | AGX_BO_LOW_VA | AGX_BO_WRITEBACK,
                    "Apple9 shader");
   if (!shader->bo)
      return vk_error(dev, VK_ERROR_OUT_OF_DEVICE_MEMORY);

   memcpy(agx_bo_map(shader->bo), shader->b.binary, size);
   agx_bo_note_cpu_write(shader->bo, 0, size);
   return VK_SUCCESS;
}

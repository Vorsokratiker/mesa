/* Copyright 2026 The Asahi Linux Contributors
 * SPDX-License-Identifier: MIT
 */
#include "compiler/nir/nir_builder.h"
#include "gallium/include/pipe/p_defines.h"
#include "agx_compile_apple9.h"

static bool
lower_texture_lod(nir_builder *b, nir_instr *instr, UNUSED void *data)
{
   if (instr->type != nir_instr_type_tex)
      return false;

   nir_tex_instr *tex = nir_instr_as_tex(instr);
   if (tex->op != nir_texop_txl && tex->op != nir_texop_txb &&
       tex->op != nir_texop_txf)
      return false;

   /* A separate source type makes this pass idempotent and prevents later
    * selection from treating packed integer bits as a floating-point LOD. */
   if (nir_tex_instr_src_index(tex, nir_tex_src_backend1) >= 0)
      return false;
   int source = nir_tex_instr_src_index(
      tex, tex->op == nir_texop_txb ? nir_tex_src_bias : nir_tex_src_lod);
   if (source < 0 || tex->src[source].src.ssa->bit_size != 32 ||
       tex->src[source].src.ssa->num_components != 1)
      return false;

   b->cursor = nir_before_instr(instr);
   nir_def *lod = tex->src[source].src.ssa;
   nir_def *packed;
   if (tex->op == nir_texop_txf) {
      /* Integer levels occupy the integral part of the same signed Q6 field. */
      packed = nir_ishl_imm(b, lod, 22);
   } else {
      /* Preserve the established clamp order and floor, including negative
       * fractional inputs. Expose the entire conversion before preamble
       * extraction, so uniform LOD and bias do not repeat it in the main. */
      uint32_t fp_math_ctrl = b->fp_math_ctrl;
      b->fp_math_ctrl = nir_fp_no_fast_math;
      nir_def *clamped = nir_fmin(
         b, nir_fmax(b, lod, nir_imm_float(b, -32.0f)),
         nir_imm_float(b, 2047.0f / 64.0f));
      nir_def *fixed = nir_f2i32(b, nir_ffloor(b, nir_fmul_imm(b, clamped, 64.0f)));
      packed = nir_ishl_imm(b, nir_iand_imm(b, fixed, 0xfff), 16);
      b->fp_math_ctrl = fp_math_ctrl;
   }
   int offset = nir_tex_instr_src_index(tex, nir_tex_src_backend2);
   if (offset >= 0)
      packed = nir_ior(b, packed, tex->src[offset].src.ssa);
   nir_src_rewrite(&tex->src[source].src, packed);
   tex->src[source].src_type = nir_tex_src_backend1;
   if (offset >= 0)
      nir_tex_instr_remove_src(tex, offset);
   return true;
}

bool
agx_nir_lower_apple9_texture_lod(nir_shader *shader)
{
   return nir_shader_instructions_pass(shader, lower_texture_lod,
                                       nir_metadata_control_flow, NULL);
}

int
agx_apple9_constant_texture_offset(const nir_tex_instr *tex)
{
   int source = nir_tex_instr_src_index(tex, nir_tex_src_offset);
   if (source < 0)
      return -1;
   nir_def *offset = tex->src[source].src.ssa;
   unsigned packed = 0;
   for (unsigned c = 0; c < offset->num_components; ++c) {
      nir_scalar s = nir_scalar_resolved(offset, c);
      if (c >= 3 || !nir_scalar_is_const(s))
         return -1;
      int64_t value = nir_scalar_as_int(s);
      if (value < -8 || value > 7)
         return -1;
      packed |= (value & 0xf) << (4 * c);
   }
   return packed;
}

/* An offset from a register is in the word that also has the layer and the
 * level, bias or, for gradients, only the layer. */
static void
lower_offset_word(nir_builder *b, nir_tex_instr *tex)
{
   b->cursor = nir_before_instr(&tex->instr);
   nir_def *offset = nir_steal_tex_src(tex, nir_tex_src_offset);
   nir_def *x = nir_iand_imm(b, nir_channel(b, offset, 0), 0xf);
   nir_def *word = nir_ishl_imm(b, x, 12);
   if (offset->num_components > 1)
      word = nir_ior(b, word,
                     nir_ishl_imm(b, nir_channel(b, offset, 1), 28));
   nir_tex_instr_add_src(tex, nir_tex_src_backend2, word);
   tex->backend_flags |= AGX_APPLE9_TEXTURE_OFFSET_WORD;

   if (tex->op == nir_texop_tex) {
      const bool implicit = b->shader->info.stage == MESA_SHADER_FRAGMENT;
      tex->op = implicit ? nir_texop_txb : nir_texop_txl;
      nir_tex_instr_add_src(tex, implicit ? nir_tex_src_bias : nir_tex_src_lod,
                            nir_imm_float(b, 0));
   }
}

/* The instruction itself takes constant offsets, and others of 2D textures.
 * This is for 3D textures.
 * A texel offset is applied separately at each selected mip level, before
 * wrapping and filtering. Express that contract with ordinary NIR fetches;
 * the backend supplies its private nearest sampler for those fetches. */
nir_def *
agx_nir_apple9_texture_info(nir_builder *b, const nir_tex_instr *tex,
                            unsigned field)
{
   const int handle = nir_tex_instr_src_index(tex, nir_tex_src_texture_handle);
   if (handle >= 0) {
      nir_def *base = nir_pack_64_2x32(
         b, nir_channels(b, tex->src[handle].src.ssa, 0x6));
      return nir_load_global(b, 1, 32, nir_iadd_imm(b, base, field * 4),
                             .align_mul = 4,
                             .access = ACCESS_NON_WRITEABLE |
                                       ACCESS_CAN_REORDER |
                                       ACCESS_CAN_SPECULATE);
   }
   return nir_load_ubo(
      b, 1, 32, nir_imm_int(b, AGX_APPLE9_GRAPHICS_SYSVAL_BINDING),
      nir_imm_int(b, AGX_APPLE9_TEXTURE_INFO_OFFSET +
                        tex->texture_index * AGX_APPLE9_TEXTURE_INFO_STRIDE +
                        field * 4),
      .align_mul = 4, .range = 4);
}

static nir_def *
wrap_texel(nir_builder *b, nir_def *i, nir_def *size, unsigned wrap)
{
   if (wrap == PIPE_TEX_WRAP_REPEAT)
      return nir_imod(b, i, size);
   if (wrap == PIPE_TEX_WRAP_MIRROR_REPEAT) {
      nir_def *period = nir_ishl_imm(b, size, 1);
      nir_def *j = nir_imod(b, i, period);
      return nir_imin(b, j, nir_isub(b, nir_iadd_imm(b, period, -1), j));
   }
   if (wrap == PIPE_TEX_WRAP_MIRROR_CLAMP_TO_EDGE)
      i = nir_bcsel(b, nir_ilt_imm(b, i, 0), nir_inot(b, i), i);
   return nir_iclamp(b, i, nir_imm_int(b, 0), nir_iadd_imm(b, size, -1));
}

static nir_def *
compare_depth(nir_builder *b, nir_def *ref, nir_def *depth, unsigned func)
{
   nir_def *test;
   switch (func) {
   case PIPE_FUNC_NEVER:
      return nir_imm_float(b, 0);
   case PIPE_FUNC_ALWAYS:
      return nir_imm_float(b, 1);
   case PIPE_FUNC_LESS:
      test = nir_flt(b, ref, depth);
      break;
   case PIPE_FUNC_LEQUAL:
      test = nir_fge(b, depth, ref);
      break;
   case PIPE_FUNC_GREATER:
      test = nir_flt(b, depth, ref);
      break;
   case PIPE_FUNC_GEQUAL:
      test = nir_fge(b, ref, depth);
      break;
   case PIPE_FUNC_EQUAL:
      test = nir_feq(b, ref, depth);
      break;
   default:
      test = nir_fneu(b, ref, depth);
      break;
   }
   return nir_b2f32(b, test);
}

struct offset_sample {
   nir_tex_instr *tex;
   const struct agx_apple9_sampler_key *state;
   unsigned dims;
   nir_def *coord, *offset, *comparator, *layer;
   nir_def *base_size[3];
};

static nir_def *
fetch(nir_builder *b, const struct offset_sample *s, nir_def *coord,
      nir_def *lod, nir_def *outside)
{
   nir_tex_instr *txf = nir_tex_instr_create(b->shader, 2);
   txf->op = nir_texop_txf;
   txf->sampler_dim = s->tex->sampler_dim;
   txf->is_array = s->tex->is_array;
   txf->texture_index = s->tex->texture_index;
   txf->sampler_index = s->tex->sampler_index;
   txf->coord_components = coord->num_components;
   txf->dest_type = s->tex->dest_type;
   txf->src[0] = (nir_tex_src){.src_type = nir_tex_src_coord,
                               .src = nir_src_for_ssa(coord)};
   txf->src[1] =
      (nir_tex_src){.src_type = nir_tex_src_lod, .src = nir_src_for_ssa(lod)};
   nir_def_init(&txf->instr, &txf->def,
                s->tex->is_shadow ? 4 : s->tex->def.num_components, 32);
   nir_builder_instr_insert(b, &txf->instr);
   nir_def *texel = &txf->def;
   if (outside) {
      nir_def *border[4];
      for (unsigned c = 0; c < texel->num_components; ++c)
         border[c] = nir_imm_int(b, fui(s->state->border[c]));
      texel = nir_bcsel(b, outside, nir_vec(b, border, texel->num_components),
                        texel);
   }
   if (s->tex->is_shadow)
      return compare_depth(b, s->comparator, nir_channel(b, texel, 0),
                           s->state->compare_func);
   return texel;
}

static nir_def *
filter_level(nir_builder *b, const struct offset_sample *s, nir_def *lod,
             bool linear)
{
   nir_def *size[3], *base[3], *weight[3];
   for (unsigned c = 0; c < s->dims; ++c) {
      size[c] =
         nir_imax(b, nir_ushr(b, s->base_size[c], lod), nir_imm_int(b, 1));
      nir_def *p =
         nir_fmul(b, nir_channel(b, s->coord, c), nir_u2f32(b, size[c]));
      if (linear)
         p = nir_fadd_imm(b, p, -0.5);
      nir_def *floor = nir_ffloor(b, p);
      base[c] = nir_iadd(b, nir_f2i32(b, floor), nir_channel(b, s->offset, c));
      weight[c] = nir_fsub(b, p, floor);
   }
   unsigned count = linear ? 1u << s->dims : 1;
   nir_def *taps[8];
   for (unsigned tap = 0; tap < count; ++tap) {
      nir_def *coord[4], *outside = NULL;
      for (unsigned c = 0; c < s->dims; ++c) {
         nir_def *i = nir_iadd_imm(b, base[c], (tap >> c) & 1);
         if (s->state->wrap[c] == PIPE_TEX_WRAP_CLAMP_TO_BORDER) {
            nir_def *out = nir_uge(b, i, size[c]);
            outside = outside ? nir_ior(b, outside, out) : out;
         }
         coord[c] = wrap_texel(b, i, size[c], s->state->wrap[c]);
      }
      if (s->tex->is_array)
         coord[s->dims] = s->layer;
      taps[tap] =
         fetch(b, s, nir_vec(b, coord, s->dims + s->tex->is_array), lod,
               outside);
   }
   /* Pair adjacent X taps, then Y and Z; no fixed registers or sampled values
    * escape this ordinary SSA filtering expression. */
   for (unsigned c = 0; linear && c < s->dims; ++c) {
      count /= 2;
      for (unsigned i = 0; i < count; ++i)
         taps[i] = nir_flrp(b, taps[2 * i], taps[2 * i + 1], weight[c]);
   }
   return taps[0];
}

static nir_def *
first_level(nir_builder *b, const struct offset_sample *s, nir_def *lod,
            nir_def *lambda)
{
   bool min = s->state->min_filter == PIPE_TEX_FILTER_LINEAR;
   bool mag = s->state->mag_filter == PIPE_TEX_FILTER_LINEAR;
   if (min == mag)
      return filter_level(b, s, lod, min);
   nir_push_if(b, nir_fge(b, nir_imm_float(b, 0), lambda));
   nir_def *magnified = filter_level(b, s, lod, mag);
   nir_push_else(b, NULL);
   nir_def *minified = filter_level(b, s, lod, min);
   nir_pop_if(b, NULL);
   return nir_if_phi(b, magnified, minified);
}

static nir_def *
sample_lod(nir_builder *b, const struct offset_sample *s)
{
   nir_tex_instr *tex = s->tex;
   int explicit_lod = nir_tex_instr_src_index(tex, nir_tex_src_lod);
   nir_def *lod;
   if (explicit_lod >= 0) {
      lod = tex->src[explicit_lod].src.ssa;
   } else if (tex->op != nir_texop_txd &&
              b->shader->info.stage != MESA_SHADER_FRAGMENT) {
      lod = nir_imm_float(b, 0);
   } else {
      nir_def *dx, *dy;
      if (tex->op == nir_texop_txd) {
         dx = tex->src[nir_tex_instr_src_index(tex, nir_tex_src_ddx)].src.ssa;
         dy = tex->src[nir_tex_instr_src_index(tex, nir_tex_src_ddy)].src.ssa;
      } else {
         nir_def *spatial = nir_trim_vector(b, s->coord, s->dims);
         dx = nir_ddx(b, spatial);
         dy = nir_ddy(b, spatial);
      }
      nir_def *xx = nir_imm_float(b, 0), *yy = nir_imm_float(b, 0);
      for (unsigned c = 0; c < s->dims; ++c) {
         nir_def *scale = nir_u2f32(b, s->base_size[c]);
         nir_def *x = nir_fmul(b, nir_channel(b, dx, c), scale);
         nir_def *y = nir_fmul(b, nir_channel(b, dy, c), scale);
         xx = nir_fadd(b, xx, nir_fmul(b, x, x));
         yy = nir_fadd(b, yy, nir_fmul(b, y, y));
      }
      lod = nir_fmul_imm(b, nir_flog2(b, nir_fmax(b, xx, yy)), 0.5);
   }
   int bias = nir_tex_instr_src_index(tex, nir_tex_src_bias);
   if (bias >= 0)
      lod = nir_fadd(b, lod, tex->src[bias].src.ssa);
   lod = nir_fadd_imm(b, lod, s->state->lod_bias);
   return nir_fclamp(b, lod, nir_imm_float(b, s->state->min_lod),
                     nir_imm_float(b, s->state->max_lod));
}

/* The sample instruction takes normalized coordinates only. */
bool
agx_nir_lower_apple9_unnormalized(nir_builder *b, nir_tex_instr *tex, void *data)
{
   const struct agx_apple9_sampler_key *key = data;
   int index = nir_tex_instr_src_index(tex, nir_tex_src_coord);
   if (index < 0 || !nir_tex_instr_need_sampler(tex) ||
       tex->sampler_index >= 32 || !key[tex->sampler_index].unnormalized)
      return false;

   b->cursor = nir_before_instr(&tex->instr);
   nir_def *coord = tex->src[index].src.ssa;
   nir_def *out[4];
   for (unsigned c = 0; c < coord->num_components; ++c) {
      out[c] = nir_fdiv(b, nir_channel(b, coord, c),
                        nir_u2f32(b, agx_nir_apple9_texture_info(b, tex, c)));
   }
   nir_src_rewrite(&tex->src[index].src,
                   nir_vec(b, out, coord->num_components));
   return true;
}

bool
agx_nir_lower_apple9_texture_offsets(nir_shader *nir,
                                     const struct agx_apple9_sampler_key key[32],
                                     const char **reason)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_builder b = nir_builder_create(impl);
   bool progress = false;
   nir_foreach_block_safe(block, impl) {
      nir_foreach_instr_safe(instr, block) {
         if (instr->type != nir_instr_type_tex)
            continue;
         nir_tex_instr *tex = nir_instr_as_tex(instr);
         int offset = nir_tex_instr_src_index(tex, nir_tex_src_offset);
         if (offset < 0 || tex->op == nir_texop_txf ||
             tex->op == nir_texop_tg4 ||
             agx_apple9_constant_texture_offset(tex) >= 0)
            continue;
         if (tex->sampler_dim == GLSL_SAMPLER_DIM_2D) {
            lower_offset_word(&b, tex);
            progress = true;
            continue;
         }
         if (agx_apple9_has_texture_handle(tex)) {
            *reason = "Apple9 offset filtering needs the sampler's state";
            return false;
         }
         if (tex->texture_index >= 32 || tex->sampler_index >= 32 ||
             (tex->sampler_dim != GLSL_SAMPLER_DIM_2D &&
              tex->sampler_dim != GLSL_SAMPLER_DIM_3D)) {
            *reason =
               "Apple9 offset filtering requires a bound 2D, array, or 3D texture";
            return false;
         }
         struct offset_sample s = {
            .tex = tex,
            .state = &key[tex->sampler_index],
            .dims = tex->sampler_dim == GLSL_SAMPLER_DIM_3D ? 3 : 2,
            .coord =
               tex->src[nir_tex_instr_src_index(tex, nir_tex_src_coord)].src.ssa,
            .offset = tex->src[offset].src.ssa};
         for (unsigned c = 0; c < s.dims; ++c) {
            unsigned wrap = s.state->wrap[c];
            if (wrap != PIPE_TEX_WRAP_REPEAT &&
                wrap != PIPE_TEX_WRAP_MIRROR_REPEAT &&
                wrap != PIPE_TEX_WRAP_CLAMP_TO_EDGE &&
                wrap != PIPE_TEX_WRAP_MIRROR_CLAMP_TO_EDGE &&
                wrap != PIPE_TEX_WRAP_CLAMP_TO_BORDER) {
               *reason =
                  "Apple9 offset filtering does not have this wrap mode";
               return false;
            }
         }
         b.cursor = nir_before_instr(instr);
         for (unsigned c = 0; c < s.dims; ++c)
            s.base_size[c] = agx_nir_apple9_texture_info(&b, tex, c);
         if (tex->is_array) {
            s.layer = nir_f2i32(
               &b,
               nir_ffloor(
                  &b, nir_fadd_imm(&b, nir_channel(&b, s.coord, s.dims), 0.5)));
            s.layer = nir_iclamp(
               &b, s.layer, nir_imm_int(&b, 0),
               nir_iadd_imm(&b, agx_nir_apple9_texture_info(&b, tex, 2), -1));
         }
         if (tex->is_shadow)
            s.comparator =
               tex->src[nir_tex_instr_src_index(tex, nir_tex_src_comparator)]
                  .src.ssa;
         nir_def *lambda = sample_lod(&b, &s);
         nir_def *last =
            nir_iadd_imm(&b, agx_nir_apple9_texture_info(&b, tex, 3), -1);
         nir_def *level =
            nir_fclamp(&b, lambda, nir_imm_float(&b, 0), nir_i2f32(&b, last));
         nir_def *lod =
            s.state->mip_filter == PIPE_TEX_MIPFILTER_NONE ? nir_imm_int(&b, 0)
            : s.state->mip_filter == PIPE_TEX_MIPFILTER_NEAREST
               ? nir_imax(&b,
                          nir_iadd_imm(
                             &b,
                             nir_f2i32(&b, nir_fceil(&b, nir_fadd_imm(&b, level,
                                                                      0.5))),
                             -1),
                          nir_imm_int(&b, 0))
               : nir_f2i32(&b, nir_ffloor(&b, level));
         nir_def *value = first_level(&b, &s, lod, lambda);
         if (s.state->mip_filter == PIPE_TEX_MIPFILTER_LINEAR) {
            nir_def *next = nir_imin(&b, nir_iadd_imm(&b, lod, 1), last);
            nir_def *second = filter_level(
               &b, &s, next, s.state->min_filter == PIPE_TEX_FILTER_LINEAR);
            value = nir_flrp(&b, value, second, nir_ffract(&b, level));
         }
         nir_def_rewrite_uses(&tex->def, value);
         nir_instr_remove(instr);
         progress = true;
      }
   }
   nir->info.flrp_lowered = false;
   nir_progress(progress, impl, nir_metadata_none);
   return true;
}

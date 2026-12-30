/*
 * Copyright 2026 The Asahi Linux Contributors
 * SPDX-License-Identifier: MIT
 */

/* Render passes and draws on Apple9. The records are those of the OpenGL
 * driver (agx_draw_vbo and agx_apple9_reload_color): every draw is one PPP
 * record, one launch per stage and one VDM packet. Whatever is not listed here
 * fails the command buffer; no draw is dropped silently. */

#include "agx_apple9.h"
#include "agx_apple9_tile.h"
#include "agx_g15_graphics.h"
#include "agx_helpers.h"
#include "hk_apple9.h"
#include "poly/nir/poly_nir.h"
#include "hk_buffer.h"
#include "hk_buffer_view.h"
#include "hk_cmd_buffer.h"
#include "hk_device.h"
#include "hk_image.h"
#include "hk_image_view.h"
#include "hk_sampler.h"
#include "hk_shader.h"

#include "asahi/compiler/agx_compile_apple9.h"
#include "nir_builder.h"
#include "nir_serialize.h"
#include "util/blob.h"
#include "util/os_file.h"
#include "vk_blend.h"
#include "vk_graphics_state.h"
#include "util/u_atomic.h"
#include "hk_physical_device.h"
#include "hk_instance.h"

/* Uniform buffer with the first vertex (base vertex of an indexed draw), the
 * base instance at 4 and the draw index at 8. */
struct draw_params {
   uint32_t first_vertex, base_instance;
};

static void PRINTFLIKE(2, 3)
unsupported(struct hk_cmd_buffer *cmd, const char *format, ...)
{
   char message[256];
   va_list args;
   va_start(args, format);
   vsnprintf(message, sizeof(message), format, args);
   va_end(args);

   if (debug_get_bool_option("HK_G15_PRINT_FAILED", false))
      fprintf(stderr, "Apple9 render: %s\n", message);
   vk_command_buffer_set_error(&cmd->vk,
                               vk_errorf(hk_cmd_buffer_device(cmd),
                                         VK_ERROR_FEATURE_NOT_PRESENT, "%s",
                                         message));
}

/*
 * Shader variants. Machine code depends on the vertex layout, the target
 * formats and, for a fragment shader, on the outputs of the vertex shader, so
 * it is made at the first draw, as in the OpenGL driver.
 */
struct hk_apple9_variant {
   struct hk_apple9_variant *next;
   struct agx_apple9_render_stage stage;
   struct agx_apple9_compute_profile profile; /* compute only */
   size_t key_size;
   uint8_t key[];
};

struct vertex_key {
   struct agx_apple9_vertex_layout layout;
   struct agx_apple9_sampler_key samplers[32];
};

struct fragment_key {
   struct agx_apple9_varying_layout varyings;
   unsigned nr_targets;
   struct agx_apple9_blend blend[HK_MAX_RTS];
   struct agx_apple9_sampler_key samplers[32];
   /* Depth and stencil tests after the shader, see reads_written_zs(). */
   bool late_zs;
   /* The same for shaders that store, see store_own_z(). */
   bool own_z;
   /* Occlusion queries, see count_samples(). */
   enum agx_visibility_mode query;
   bool query_only;
   uint8_t query_samples; /* of ms.sample_mask */
   /* Pipeline statistics */
   bool count_invocations;
};

struct compute_key {
   struct agx_apple9_sampler_key samplers[32];
   /* A vertex shader before other stages, with its attributes */
   bool vertex;
   struct agx_apple9_vertex_layout layout;
};

/* Programs of the driver itself, kept by the device. */
enum internal_program {
   PROGRAM_TILE_VS,
   PROGRAM_TILE_FS,
   PROGRAM_EMPTY_FS,
};

struct internal_key {
   enum internal_program program;
   struct agx_apple9_tile_key tile;
   struct fragment_key fs;
};

static void
free_variants(struct hk_device *dev, struct hk_apple9_variant *v)
{
   while (v) {
      struct hk_apple9_variant *next = v->next;
      agx_bo_unreference(&dev->dev, v->stage.bo);
      free((void *)v->stage.binary);
      free(v);
      v = next;
   }
}

void
hk_apple9_finish_shader(struct hk_device *dev, struct hk_shader *shader)
{
   free_variants(dev, shader->apple9_variants);
   shader->apple9_variants = NULL;
}

static const struct agx_apple9_sampler fetch_sampler;

VkResult
hk_apple9_init_device(struct hk_device *dev)
{
   simple_mtx_init(&dev->apple9.lock, mtx_plain);
   if (!hk_is_apple9(&dev->dev))
      return VK_SUCCESS;

   VkResult result = hk_descriptor_table_init(
      dev, &dev->apple9.textures, AGX_APPLE9_TEXTURE_TABLE_STRIDE,
      1 << HK_APPLE9_TEXTURE_HEAP_BITS, 1 << HK_APPLE9_TEXTURE_HEAP_BITS);
   if (result == VK_SUCCESS)
      result = hk_descriptor_table_init(
         dev, &dev->apple9.samplers, AGX_APPLE9_SAMPLER_TABLE_STRIDE,
         1 << HK_APPLE9_SAMPLER_HEAP_BITS, 1 << HK_APPLE9_SAMPLER_HEAP_BITS);

   uint32_t index;
   uint8_t record[AGX_APPLE9_TEXTURE_TABLE_STRIDE];
   static_assert(sizeof(record) == AGX_APPLE9_SAMPLER_TABLE_STRIDE, "for both");
   if (result == VK_SUCCESS) {
      struct agx_texture_packed header;
      agx_set_null_texture(&header);
      agx_apple9_pack_texture(record, &(struct agx_apple9_texture){
                                         .header = &header,
                                         .address = AGX_ZERO_PAGE_ADDRESS,
                                      });
      result = hk_apple9_add_texture(dev, record, &index);
      assert(result != VK_SUCCESS || index == 0);
   }
   if (result == VK_SUCCESS) {
      agx_apple9_pack_sampler(record, &fetch_sampler);
      result = hk_apple9_add_sampler(dev, record, &index);
      assert(result != VK_SUCCESS || index == 0);
   }
   if (result != VK_SUCCESS)
      hk_apple9_finish_device(dev);
   return result;
}

VkResult
hk_apple9_add_texture(struct hk_device *dev, const void *record,
                      uint32_t *index)
{
   return hk_descriptor_table_add(dev, &dev->apple9.textures, record,
                                  AGX_APPLE9_TEXTURE_TABLE_STRIDE, index);
}

void
hk_apple9_remove_texture(struct hk_device *dev, uint32_t index)
{
   if (index)
      hk_descriptor_table_remove(dev, &dev->apple9.textures, index);
}

VkResult
hk_apple9_add_sampler(struct hk_device *dev, const void *record,
                      uint32_t *index)
{
   return hk_descriptor_table_add(dev, &dev->apple9.samplers, record,
                                  AGX_APPLE9_SAMPLER_TABLE_STRIDE, index);
}

void
hk_apple9_remove_sampler(struct hk_device *dev, uint32_t index)
{
   if (index)
      hk_descriptor_table_remove(dev, &dev->apple9.samplers, index);
}

void
hk_apple9_finish_device(struct hk_device *dev)
{
   free_variants(dev, dev->apple9.programs);
   if (dev->apple9.no_target)
      agx_va_free(&dev->dev, dev->apple9.no_target, true);
   if (dev->apple9.heap)
      agx_va_free(&dev->dev, dev->apple9.heap, true);
   if (dev->apple9.heap_indices)
      agx_va_free(&dev->dev, dev->apple9.heap_indices, true);
   if (dev->apple9.textures.bo)
      hk_descriptor_table_finish(dev, &dev->apple9.textures);
   if (dev->apple9.samplers.bo)
      hk_descriptor_table_finish(dev, &dev->apple9.samplers);
   simple_mtx_destroy(&dev->apple9.lock);
}

/* The kernel driver wants a writable colour target in every render. Without
 * one, no tile program writes it: a range of the largest size, all of it the
 * same page. */
static uint64_t
no_target_address(struct hk_device *dev)
{
   simple_mtx_lock(&dev->apple9.lock);
   if (!dev->apple9.no_target) {
      struct agx_va *va =
         agx_va_alloc(&dev->dev, AGX_G15_GRAPHICS_MAX_TARGET_BYTES,
                      AIL_PAGESIZE, 0, 0);
      if (va && agx_bo_bind(&dev->dev, dev->dev.scratch_bo, va->addr,
                            va->size_B, 0,
                            DRM_ASAHI_BIND_READ | DRM_ASAHI_BIND_WRITE |
                               DRM_ASAHI_BIND_SINGLE_PAGE)) {
         agx_va_free(&dev->dev, va, false);
         va = NULL;
      }
      dev->apple9.no_target = va;
   }
   uint64_t address = dev->apple9.no_target ? dev->apple9.no_target->addr : 0;
   simple_mtx_unlock(&dev->apple9.lock);
   return address;
}

static struct hk_apple9_variant *
find_variant(struct hk_apple9_variant *list, const void *key, size_t key_size)
{
   for (struct hk_apple9_variant *v = list; v; v = v->next) {
      if (v->key_size == key_size && !memcmp(v->key, key, key_size))
         return v;
   }
   return NULL;
}

/* A discard that never happens. The hardware tests after such a shader. */
static void
force_late_zs(nir_shader *nir)
{
   /* uses_discard may be left from a discard that was optimized away. */
   if (nir->info.fs.early_fragment_tests ||
       (nir->info.outputs_written & (BITFIELD64_BIT(FRAG_RESULT_DEPTH) |
                                     BITFIELD64_BIT(FRAG_RESULT_STENCIL))))
      return;

   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_builder b = nir_builder_at(nir_after_impl(impl));
   nir_def *x = nir_channel(&b, nir_load_frag_coord(&b), 0);
   /* NIR knows that it is not negative. */
   nir_demote_if(&b, nir_fgt_imm(&b, x, 100000.0));
   nir->info.fs.uses_discard = true;
   BITSET_SET(nir->info.system_values_read, SYSTEM_VALUE_FRAG_COORD);
   nir_progress(true, impl, nir_metadata_control_flow);
}

/* The stores of a fragment happen even if it fails the tests. The hardware
 * drops no fragment before the shader if that writes the depth. */
static void
store_own_z(nir_shader *nir)
{
   const uint64_t depth = BITFIELD64_BIT(FRAG_RESULT_DEPTH);
   if (nir->info.outputs_written & depth)
      return;

   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_lower_returns(nir);
   nir_builder b = nir_builder_at(nir_after_impl(impl));
   nir_store_output(&b, nir_load_frag_coord_z(&b), nir_imm_int(&b, 0),
                    .write_mask = 1,
                    .src_type = nir_type_float32,
                    .io_semantics = {.location = FRAG_RESULT_DEPTH,
                                     .num_slots = 1});
   nir->info.outputs_written |= depth;
   nir_progress(true, impl, nir_metadata_control_flow);
}

struct query_state {
   const struct fragment_key *key;
   nir_variable *dead; /* samples */
   bool atomics;
};

/* Leaves of a shader what decides about its samples. */
static bool
keep_coverage(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   struct query_state *state = data;
   const unsigned samples = MAX2(state->key->blend[0].samples, 1);
   nir_def *dead = NULL;
   b->cursor = nir_before_instr(&intr->instr);

   switch (intr->intrinsic) {
   case nir_intrinsic_demote:
      dead = nir_imm_int(b, 0xff);
      break;
   case nir_intrinsic_demote_if:
      dead = nir_bcsel(b, intr->src[0].ssa, nir_imm_int(b, 0xff),
                       nir_imm_int(b, 0));
      break;
   case nir_intrinsic_demote_samples:
      dead = nir_u2u32(b, intr->src[0].ssa);
      break;
   case nir_intrinsic_store_output: {
      const unsigned location = nir_intrinsic_io_semantics(intr).location;
      if (location == FRAG_RESULT_SAMPLE_MASK) {
         dead = nir_inot(b, nir_u2u32(b, nir_channel(b, intr->src[0].ssa, 0)));
      } else if ((location == FRAG_RESULT_DATA0 ||
                  location == FRAG_RESULT_COLOR) &&
                 !nir_intrinsic_io_semantics(intr).dual_source_blend_index &&
                 state->key->blend[0].alpha_to_coverage) {
         const unsigned first = nir_intrinsic_component(intr);
         if (first > 3 || first + intr->num_components < 4 ||
             !(nir_intrinsic_write_mask(intr) & BITFIELD_BIT(3 - first)))
            break;
         /* As the epilogue of the compiler does it */
         nir_def *alpha = nir_fsat(
            b, nir_f2f32(b, nir_channel(b, intr->src[0].ssa, 3 - first)));
         nir_def *count =
            nir_f2u32(b, nir_fadd_imm(b, nir_fmul_imm(b, alpha, samples), 0.5));
         dead = nir_ineg(b, nir_ishl(b, nir_imm_int(b, 1), count));
      }
      break;
   }
   case nir_intrinsic_store_global:
   case nir_intrinsic_store_global_2x32:
   case nir_intrinsic_store_ssbo:
      break;
   case nir_intrinsic_global_atomic:
   case nir_intrinsic_global_atomic_swap:
   case nir_intrinsic_global_atomic_2x32:
   case nir_intrinsic_global_atomic_swap_2x32:
   case nir_intrinsic_ssbo_atomic:
   case nir_intrinsic_ssbo_atomic_swap:
      if (!nir_def_is_unused(&intr->def)) {
         state->atomics = true;
         return false;
      }
      break;
   default:
      return false;
   }

   if (dead)
      nir_store_var(b, state->dead,
                    nir_ior(b, nir_load_var(b, state->dead), dead), 1);
   nir_instr_remove(&intr->instr);
   return true;
}

/* The counter of the hardware writes late, even after the end of a render, and
 * can crash the firmware. So the shader counts the samples that it runs for:
 * the hardware tests them before. If the shader removes samples, the tests come
 * after it. For these there is a draw before the real one, which does not
 * write anything but the count. */
static const char *
count_samples(nir_shader *nir, const struct fragment_key *key)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_lower_returns(nir);
   nir_builder b = nir_builder_at(nir_before_impl(impl));
   struct query_state state = {.key = key};
   /* Then the tests, and the count, are before the shader. */
   const bool early = nir->info.fs.early_fragment_tests;

   if (key->query_only) {
      state.dead =
         nir_local_variable_create(impl, glsl_uint_type(), "dead samples");
      nir_store_var(&b, state.dead, nir_imm_int(&b, 0), 1);
      bool progress;
      do {
         state.atomics = progress = false;
         NIR_PASS(progress, nir, nir_shader_intrinsics_pass, keep_coverage,
                  nir_metadata_control_flow, &state);
         NIR_PASS(progress, nir, nir_opt_dce);
      } while (progress);
      if (state.atomics)
         return "atomics in a shader that discards, in an occlusion query";
      nir->info.fs.uses_discard = false;
      nir->info.fs.early_fragment_tests = false;
      nir->info.outputs_written = 0;
   }

   b = nir_builder_at(nir_after_impl(impl));
   const unsigned samples = MAX2(key->blend[0].samples, 1);
   nir_def *mask = nir_iand_imm(&b, nir_load_sample_mask_in(&b),
                                key->query_samples & BITFIELD_MASK(samples));
   if (state.dead && !early)
      mask = nir_iand(&b, mask, nir_inot(&b, nir_load_var(&b, state.dead)));

   nir_push_if(&b, nir_ine_imm(&b, mask, 0));
   {
      nir_def *address = nir_load_ubo(
         &b, 1, 64, nir_imm_int(&b, HK_APPLE9_ROOT_BINDING),
         nir_imm_int(&b, hk_root_descriptor_offset(draw.occlusion_query)),
         .align_mul = 8, .range = ~0);
      if (key->query == AGX_VISIBILITY_MODE_COUNTING) {
         nir_global_atomic(&b, 32, address, nir_bit_count(&b, mask),
                           .atomic_op = nir_atomic_op_iadd);
      } else {
         nir_store_global(&b, nir_imm_int(&b, 1), address);
      }
   }
   nir_pop_if(&b, NULL);
   BITSET_SET(nir->info.system_values_read, SYSTEM_VALUE_SAMPLE_MASK_IN);
   nir->info.writes_memory = true;
   nir_progress(true, impl, nir_metadata_none);
   return NULL;
}

/* Helper invocations do not count. */
static void
count_invocations(nir_shader *nir)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_builder b = nir_builder_at(nir_before_impl(impl));

   nir_push_if(&b, nir_ine_imm(&b, nir_load_sample_mask_in(&b), 0));
   {
      nir_def *address = nir_load_ubo(
         &b, 1, 64, nir_imm_int(&b, HK_APPLE9_ROOT_BINDING),
         nir_imm_int(&b, hk_root_descriptor_offset(draw.fs_statistic)),
         .align_mul = 8, .range = ~0);
      nir_global_atomic(&b, 32, address, nir_imm_int(&b, 1),
                        .atomic_op = nir_atomic_op_iadd);
   }
   nir_pop_if(&b, NULL);
   BITSET_SET(nir->info.system_values_read, SYSTEM_VALUE_SAMPLE_MASK_IN);
   nir->info.writes_memory = true;
   nir_progress(true, impl, nir_metadata_none);
}

/* agx_nir_lower_cull_distance_vs writes a flag per half-space: 1 if the vertex
 * is inside. A primitive is culled if one is 0 at all vertices, so it is 0 at
 * the pixel and does not change around it. */
static void
lower_cull_flags(nir_shader *nir, const struct agx_apple9_varying_layout *in)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_builder b = nir_builder_at(nir_before_impl(impl));
   nir_def *culled = NULL;

   for (unsigned i = 0; i < 8; ++i) {
      const unsigned slot = VARYING_SLOT_CULL_PRIMITIVE + i / 4;
      if (!(in->mask[slot] & BITFIELD_BIT(i & 3)))
         continue;
      nir_def *flag = nir_load_interpolated_input(
         &b, 1, 32,
         nir_load_barycentric_pixel(&b, 32,
                                    .interp_mode = INTERP_MODE_NOPERSPECTIVE),
         nir_imm_int(&b, 0), .component = i & 3,
         .dest_type = nir_type_float32,
         .io_semantics = {.location = slot, .num_slots = 1});
      nir_def *zero = nir_iand(
         &b, nir_feq_imm(&b, flag, 0),
         nir_iand(&b, nir_feq_imm(&b, nir_ddx(&b, flag), 0),
                  nir_feq_imm(&b, nir_ddy(&b, flag), 0)));
      culled = culled ? nir_ior(&b, culled, zero) : zero;
      nir->info.inputs_read |= BITFIELD64_BIT(slot);
   }
   if (!culled)
      return;

   nir_demote_if(&b, culled);
   nir->info.fs.uses_discard = true;
   nir->info.fs.needs_coarse_quad_helper_invocations = true;
   BITSET_SET(nir->info.system_values_read,
              SYSTEM_VALUE_BARYCENTRIC_LINEAR_PIXEL);
   nir_progress(true, impl, nir_metadata_control_flow);
}

/* A vertex shader may be there for its stores only. The hardware wants a
 * position: one that is outside. */
static void
add_position(nir_shader *nir)
{
   if (nir->info.outputs_written & VARYING_BIT_POS)
      return;

   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_lower_returns(nir);
   nir_builder b = nir_builder_at(nir_after_impl(impl));
   nir_store_output(&b, nir_imm_vec4(&b, -2.0, -2.0, -2.0, 1.0),
                    nir_imm_int(&b, 0), .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics = {.location = VARYING_SLOT_POS,
                                     .num_slots = 1});
   nir->info.outputs_written |= VARYING_BIT_POS;
   nir_progress(true, impl, nir_metadata_control_flow);
}

static bool
lower_null_texture(nir_builder *b, nir_tex_instr *tex, void *data)
{
   const struct agx_apple9_sampler_key *keys = data;
   if (tex->texture_index >= 32 ||
       !(keys[tex->texture_index].flags & AGX_APPLE9_NULL_TEXTURE))
      return false;
   b->cursor = nir_before_instr(&tex->instr);
   nir_def_replace(&tex->def, nir_imm_zero(b, tex->def.num_components,
                                           tex->def.bit_size));
   return true;
}

static bool
lower_zero_base_id(nir_builder *b, nir_intrinsic_instr *intr, UNUSED void *data)
{
   if (intr->intrinsic != nir_intrinsic_load_vertex_id_zero_base)
      return false;
   b->cursor = nir_before_instr(&intr->instr);
   nir_def_replace(&intr->def,
                   nir_channel(b, nir_load_global_invocation_id(b, 32), 0));
   return true;
}

static bool
lower_software_vertex(nir_shader *nir,
                      const struct agx_apple9_vertex_layout *layout)
{
   if (!agx_nir_lower_apple9_vertex_inputs(nir, layout, true))
      return false;
   NIR_PASS(_, nir, poly_nir_lower_sw_vs);
   NIR_PASS(_, nir, nir_shader_intrinsics_pass, lower_zero_base_id,
            nir_metadata_control_flow, NULL);
   hk_apple9_lower_prerast(nir, HK_APPLE9_VS_GROUP_SIZE);
   return true;
}

static bool
drop_primitive_id(nir_builder *b, nir_intrinsic_instr *intr, UNUSED void *data)
{
   if (intr->intrinsic != nir_intrinsic_store_output ||
       nir_intrinsic_io_semantics(intr).location != VARYING_SLOT_PRIMITIVE_ID)
      return false;
   nir_instr_remove(&intr->instr);
   return true;
}

/* Takes ownership of nir. */
static VkResult
compile_variant(struct hk_device *dev, nir_shader *nir,
                const struct vertex_key *vs, const struct fragment_key *fs,
                const void *key, size_t key_size,
                struct hk_apple9_variant **list, struct hk_apple9_variant **out)
{
   /* Otherwise a compute shader. */
   const bool graphics = vs || fs;
   struct agx_apple9_compute_profile profile = {0};
   static uint64_t serial;
   struct agx_shader_part part = {0};
   struct agx_apple9_texture_mapping mapping;
   const char *reason = NULL;
   /* HK_G15_DUMP_SHADERS=DIR: the NIR as text and serialized, the key and the
    * machine code of each variant */
   const char *dump = debug_get_option("HK_G15_DUMP_SHADERS", NULL);
   struct blob dump_blob;
   char *dump_text = NULL;
   if (dump) {
      blob_init(&dump_blob);
      nir_serialize(&dump_blob, nir, false);
      dump_text = nir_shader_as_str(nir, NULL);
   }
   if (fs)
      lower_cull_flags(nir, &fs->varyings);
   if (fs && fs->late_zs)
      force_late_zs(nir);
   if (nir->info.stage == MESA_SHADER_VERTEX && vs &&
       !(vs->layout.outputs_flat & BITFIELD64_BIT(VARYING_SLOT_PRIMITIVE_ID))) {
      NIR_PASS(_, nir, nir_shader_intrinsics_pass, drop_primitive_id,
               nir_metadata_control_flow, NULL);
      nir->info.outputs_written &= ~BITFIELD64_BIT(VARYING_SLOT_PRIMITIVE_ID);
   }
   if (nir->info.stage == MESA_SHADER_VERTEX && vs)
      add_position(nir);
   if (fs && fs->own_z)
      store_own_z(nir);
   if (fs && fs->query)
      reason = count_samples(nir, fs);
   if (fs && fs->count_invocations)
      count_invocations(nir);
   const struct agx_apple9_sampler_key *samplers =
      fs   ? fs->samplers
      : vs ? vs->samplers
           : ((const struct compute_key *)key)->samplers;
   NIR_PASS(_, nir, nir_shader_tex_pass, lower_null_texture,
            nir_metadata_control_flow, (void *)samplers);
   bool ok =
      !reason &&
      agx_nir_lower_apple9_sampler_state(nir, samplers, &mapping, &reason);

   if (ok && !graphics && ((const struct compute_key *)key)->vertex &&
       !lower_software_vertex(nir, &((const struct compute_key *)key)->layout)) {
      reason = "vertex attributes";
      ok = false;
   }

   if (!ok) {
      /* reported below */
   } else if (fs) {
      const nir_lower_single_sampled_options options = {0};
      if (fs->blend[0].samples <= 1)
         NIR_PASS(_, nir, nir_lower_single_sampled, &options);
      ok = agx_compile_apple9_fragment_mrt(nir, &fs->varyings, fs->blend,
                                           fs->nr_targets, &part, &reason);
   } else if (!graphics) {
      ok = agx_compile_apple9_tiny(nir, &part, &profile, &reason);
      if (ok && !agx_g15_compute_shader_supported(&profile)) {
         free(part.binary);
         reason = "launch profile";
         ok = false;
      }
   } else {
      ok = agx_compile_apple9_vertex_inputs(nir, &vs->layout, &part, &reason);
   }

   if (!ok) {
      if (debug_get_bool_option("HK_G15_PRINT_FAILED", false)) {
         nir_print_shader(nir, stderr);
         fprintf(stderr, "Apple9 compile failed: %s\n",
                 reason ?: "unknown reason");
      }
      ralloc_free(nir);
      return vk_errorf(dev, VK_ERROR_FEATURE_NOT_PRESENT,
                       "Apple9 %s compile failed: %s",
                       fs   ? "fragment"
                       : vs ? "vertex"
                            : "compute",
                       reason ?: "unknown reason");
   }
   ralloc_free(nir);

   struct hk_apple9_variant *v = calloc(1, sizeof(*v) + key_size);
   if (!v) {
      free(part.binary);
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
   }

   const struct agx_shader_info *info = &part.info;
   v->profile = profile;
   v->stage = (struct agx_apple9_render_stage){
      .program_id = p_atomic_inc_return(&serial),
      .binary = part.binary,
      .binary_size = info->binary_size,
      .preamble_offset = info->apple9_preamble_offset,
      .preamble_size = info->apple9_preamble_size,
      .scratch_size = info->scratch_size,
      .atomic_frame_size = info->apple9_atomic_frame_size,
      .publication_count = info->apple9_publication_count,
      .publication_count_valid = true,
      .ubo_mask = info->apple9_ubo_mask,
      .resource_count = info->apple9_resource_count,
      .resource_ssbo_mask = info->apple9_resource_ssbo_mask,
      .resource_write_mask = info->apple9_resource_write_mask,
      .reads_tile = info->apple9_reads_tile,
      .varying_components = info->apple9_varyings.count,
      .varyings = info->apple9_varyings,
      .apple9_linear_mask = info->apple9_linear_mask,
      .apple9_flat_mask = info->apple9_flat_mask,
      .apple9_reads_z = info->apple9_reads_z,
      .apple9_reads_w = info->apple9_reads_w,
      .texture_mask = info->apple9_texture_mask,
      .image_mask = info->apple9_image_mask,
      .sampler_mask = info->apple9_sampler_mask,
      .texture_mapping = mapping,
      .uses_texel_fetch = info->apple9_uses_texel_fetch,
   };
   static_assert(sizeof(v->stage.resource_binding) ==
                    sizeof(info->apple9_resource_binding), "same table");
   memcpy(v->stage.resource_binding, info->apple9_resource_binding,
          sizeof(v->stage.resource_binding));

   if (fs) {
      v->stage.reads_point_coord = info->apple9_reads_point_coord;
      v->stage.reads_primitive_id = info->apple9_reads_primitive_id;
      v->stage.render_targets = fs->nr_targets;
      v->stage.uses_discard = info->apple9_uses_discard;
      v->stage.actual_discard = info->apple9_actual_discard;
      v->stage.writes_depth =
         info->depth_layout != FRAG_DEPTH_LAYOUT_UNCHANGED;
      v->stage.early_fragment_tests = info->early_fragment_tests;
      v->stage.disable_tri_merging = info->disable_tri_merging;
   } else if (vs) {
      v->stage.position_components = 4;
      v->stage.writes_point_size = info->apple9_writes_point_size;
      v->stage.writes_layer_viewport = info->writes_layer_viewport;
      v->stage.clip_distance_count = info->apple9_clip_distance_count;
   }

   if (dump) {
      const char *stage = fs ? "fs" : vs ? "vs" : "cs";
      const struct {
         const char *ext;
         const void *data;
         size_t size;
      } files[] = {
         {"txt", dump_text, strlen(dump_text)},
         {"nir", dump_blob.data, dump_blob.size},
         {"key", key, key_size},
         {"bin", v->stage.binary, v->stage.binary_size},
      };
      for (unsigned i = 0; i < ARRAY_SIZE(files); ++i) {
         char path[512];
         snprintf(path, sizeof(path), "%s/%u.%s.%s", dump,
                  (unsigned)v->stage.program_id, stage, files[i].ext);
         FILE *f = fopen(path, "wb");
         if (f) {
            fwrite(files[i].data, 1, files[i].size, f);
            fclose(f);
         }
      }
      blob_finish(&dump_blob);
      ralloc_free(dump_text);
   }
   v->stage.bo = agx_bo_create(&dev->dev, v->stage.binary_size, 0,
                               AGX_BO_EXEC | AGX_BO_LOW_VA | AGX_BO_WRITEBACK,
                               "Apple9 shader");
   if (!v->stage.bo) {
      free(part.binary);
      free(v);
      return vk_error(dev, VK_ERROR_OUT_OF_DEVICE_MEMORY);
   }
   memcpy(agx_bo_map(v->stage.bo), v->stage.binary, v->stage.binary_size);
   agx_bo_note_cpu_write(v->stage.bo, 0, v->stage.binary_size);

   v->key_size = key_size;
   memcpy(v->key, key, key_size);
   v->next = *list;
   *list = v;
   *out = v;
   return VK_SUCCESS;
}

static void *
read_file(const char *base, const char *ext, size_t *size)
{
   char path[512];
   snprintf(path, sizeof(path), "%s.%s", base, ext);
   return os_read_file(path, size);
}

/* HK_G15_REPLAY_SHADERS=FILE,...: compile shaders of HK_G15_DUMP_SHADERS again,
 * without the extension of the files, and leave the program. */
void
hk_apple9_replay_shaders(struct hk_device *dev, const char *names)
{
   char *copy = strdup(names), *save = NULL;
   for (char *name = strtok_r(copy, ",", &save); name;
        name = strtok_r(NULL, ",", &save)) {
      size_t nir_size, key_size;
      void *data = read_file(name, "nir", &nir_size);
      void *key = read_file(name, "key", &key_size);
      const bool fs = strstr(name, ".fs"), vs = strstr(name, ".vs");
      if (!data || !key ||
          key_size != (fs   ? sizeof(struct fragment_key)
                       : vs ? sizeof(struct vertex_key)
                            : sizeof(struct compute_key))) {
         fprintf(stderr, "replay %s: cannot read\n", name);
         continue;
      }
      struct blob_reader reader;
      blob_reader_init(&reader, data, nir_size);
      nir_shader *nir = nir_deserialize(
         NULL, fs || vs ? hk_apple9_graphics_nir_options() : &agx_nir_options,
         &reader);
      struct hk_apple9_variant *list = NULL, *v = NULL;
      const VkResult result = compile_variant(
         dev, nir, vs ? key : NULL, fs ? key : NULL, key, key_size, &list, &v);
      fprintf(stderr, "replay %s: result %d, %u bytes\n", name, result,
              v ? (unsigned)v->stage.binary_size : 0);
      const char *out = debug_get_option("HK_G15_REPLAY_OUT", NULL);
      if (v && out) {
         FILE *f = fopen(out, "wb");
         if (f) {
            fwrite(v->stage.binary, 1, v->stage.binary_size, f);
            fclose(f);
         }
      }
      free_variants(dev, list);
      free(data);
      free(key);
   }
   free(copy);
   exit(0);
}

static VkResult
get_variant(struct hk_device *dev, struct hk_shader *shader,
            const struct vertex_key *vs, const struct fragment_key *fs,
            const struct compute_key *cs, struct hk_apple9_variant **out)
{
   const void *key = fs ? (const void *)fs : vs ? (const void *)vs : cs;
   size_t key_size = fs ? sizeof(*fs) : vs ? sizeof(*vs) : sizeof(*cs);
   VkResult result = VK_SUCCESS;

   simple_mtx_lock(&shader->linked.lock);
   *out = find_variant(shader->apple9_variants, key, key_size);
   if (!*out) {
      struct blob_reader reader;
      blob_reader_init(&reader, shader->code_ptr, shader->code_size);
      nir_shader *nir =
         nir_deserialize(NULL,
                         cs ? &agx_nir_options
                            : hk_apple9_graphics_nir_options(),
                         &reader);
      result = compile_variant(dev, nir, vs, fs, key, key_size,
                               &shader->apple9_variants, out);
   }
   simple_mtx_unlock(&shader->linked.lock);
   return result;
}

static VkResult
get_internal(struct hk_device *dev, enum internal_program program,
             const struct agx_apple9_tile_key *tile,
             const struct agx_apple9_varying_layout *varyings,
             const struct fragment_key *query,
             const struct agx_apple9_render_stage **out)
{
   struct internal_key key;
   memset(&key, 0, sizeof(key));
   key.program = program;
   if (program == PROGRAM_EMPTY_FS) {
      key.fs = *query;
   } else if (program != PROGRAM_TILE_VS) {
      key.fs.varyings = *varyings;
      key.tile = *tile;
      key.fs.nr_targets = tile->count;
      for (unsigned rt = 0; rt < tile->count; ++rt) {
         struct agx_apple9_blend *blend = &key.fs.blend[rt];
         blend->format = tile->formats[rt];
         blend->samples = tile->samples;
         blend->colormask = tile->mask & BITFIELD_BIT(rt) ? 0xf : 0;
         blend->rgb_src = blend->alpha_src = PIPE_BLENDFACTOR_ONE;
         blend->rgb_dst = blend->alpha_dst = PIPE_BLENDFACTOR_ZERO;
      }
   }

   VkResult result = VK_SUCCESS;
   simple_mtx_lock(&dev->apple9.lock);
   struct hk_apple9_variant *v =
      find_variant(dev->apple9.programs, &key, sizeof(key));
   if (!v) {
      const nir_shader_compiler_options *options =
         hk_apple9_graphics_nir_options();
      nir_shader *nir;
      if (program == PROGRAM_TILE_VS) {
         nir = agx_apple9_tile_vertex_shader(options);
      } else if (program == PROGRAM_EMPTY_FS) {
         nir_builder b = nir_builder_init_simple_shader(
            MESA_SHADER_FRAGMENT, options, "empty");
         nir = b.shader;
      } else {
         nir = agx_apple9_tile_fragment_shader(options, tile);
      }

      struct vertex_key vs;
      memset(&vs, 0, sizeof(vs));
      vs.layout.ignore_point_size = true;
      result = compile_variant(dev, nir, &vs,
                               program == PROGRAM_TILE_VS ? NULL : &key.fs,
                               &key, sizeof(key), &dev->apple9.programs, &v);
   }
   simple_mtx_unlock(&dev->apple9.lock);
   *out = v ? &v->stage : NULL;
   return result;
}

/*
 * Memory
 */
void
hk_apple9_init_pools(struct hk_cmd_buffer *cmd)
{
   if (cmd->apple9_pool.dev)
      return;

   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   agx_pool_init(&cmd->apple9_pool, &dev->dev, "Apple9 launch records",
                 AGX_BO_LOW_VA | AGX_BO_WRITEBACK, false);
   agx_pool_init(&cmd->apple9_context_pool, &dev->dev, "Apple9 render state",
                 AGX_BO_CONTEXT | AGX_BO_WRITEBACK, false);
}

struct agx_ptr
hk_apple9_alloc_vdm(struct hk_cmd_buffer *cmd, size_t size)
{
   hk_apple9_init_pools(cmd);
   return agx_pool_alloc_aligned(&cmd->apple9_context_pool, size, 1024);
}

/* Starts with the barrier that the OpenGL driver found necessary: G15 keeps
 * resources of the render before in its caches. The stream always ends in a
 * terminator, which the next draw replaces. */
void
hk_apple9_init_vdm(struct hk_cmd_buffer *cmd, struct hk_cs *cs)
{
   /* The command buffer's memory may have been reset since the last draw. */
   memset(cmd->apple9_tables, 0, sizeof(cmd->apple9_tables));

   uint8_t *out = cs->current;
   agx_push(out, VDM_BARRIER_G16, cfg) {
      cfg.unk_0 = true;
      cfg.unk_1 = true;
      cfg.unk_4 = true;
   }
   cs->current = out;
   agx_vdm_terminate(cs->current);
   cs->ppp_multisamplectl = hk_default_sample_positions(1);
   /* Records refer to the scissor array of their stream. */
   cmd->apple9_has_previous = false;
}

/* Index buffers are addressed relative to the 4 GiB window of the shader
 * cores, so their memory is mapped a second time, there. */
static uint64_t
low_address(struct hk_device *dev, struct hk_buffer *buffer)
{
   if (!buffer->bo)
      return 0;

   uint64_t start = ROUND_DOWN_TO(buffer->bo_offset, AIL_PAGESIZE);
   uint64_t end =
      MIN2(align64(buffer->bo_offset + buffer->vk.size, AIL_PAGESIZE),
           buffer->bo->size);

   simple_mtx_lock(&dev->apple9.lock);
   if (!buffer->low_va) {
      struct agx_va *va = agx_va_alloc(&dev->dev, end - start, AIL_PAGESIZE,
                                       AGX_VA_USC, 0);
      if (va && agx_bo_bind(&dev->dev, buffer->bo, va->addr, end - start, start,
                            DRM_ASAHI_BIND_READ)) {
         agx_va_free(&dev->dev, va, false);
         va = NULL;
      }
      buffer->low_va = va;
   }
   uint64_t address = buffer->low_va ? buffer->low_va->addr : 0;
   simple_mtx_unlock(&dev->apple9.lock);

   return address ? address + (buffer->bo_offset - start) : 0;
}

/* The programs that allocate from the heap do not stop at its end. Their offsets
 * and sizes have 32 bits, so what follows the heap in the next 8 GiB is the
 * scratch page: an overflow gives wrong geometry rather than a GPU fault.
 *
 * The hardware reads indices from a second mapping in its 4 GiB window. */
bool
hk_apple9_map_heap(struct hk_device *dev)
{
   struct agx_bo *bo = dev->heap;
   const uint64_t reserved = 8ull << 30;
   const uint32_t rw = DRM_ASAHI_BIND_READ | DRM_ASAHI_BIND_WRITE;

   struct agx_va *va =
      agx_va_alloc(&dev->dev, reserved, AIL_PAGESIZE, 0, 0);
   if (!va)
      return false;
   if (agx_bo_bind(&dev->dev, bo, va->addr, bo->size, 0, rw) ||
       agx_bo_bind(&dev->dev, dev->dev.scratch_bo, va->addr + bo->size,
                   reserved - bo->size, 0, rw | DRM_ASAHI_BIND_SINGLE_PAGE)) {
      agx_va_free(&dev->dev, va, true);
      return false;
   }

   struct agx_va *low =
      agx_va_alloc(&dev->dev, bo->size, AIL_PAGESIZE, AGX_VA_USC, 0);
   if (!low || agx_bo_bind(&dev->dev, bo, low->addr, bo->size, 0,
                           DRM_ASAHI_BIND_READ)) {
      if (low)
         agx_va_free(&dev->dev, low, false);
      agx_va_free(&dev->dev, va, true);
      return false;
   }
   dev->apple9.heap = va;
   dev->apple9.heap_indices = low;
   return true;
}

void
hk_apple9_bind_index_buffer(struct hk_cmd_buffer *cmd, struct hk_buffer *buffer,
                            uint64_t offset)
{
   struct hk_index_buffer_state *index = &cmd->state.gfx.index;
   if (!buffer || !index->buffer.range)
      return;

   uint64_t address = low_address(hk_cmd_buffer_device(cmd), buffer);
   if (!address) {
      vk_command_buffer_set_error(
         &cmd->vk, vk_errorf(cmd, VK_ERROR_OUT_OF_DEVICE_MEMORY,
                             "index buffer could not be mapped for the G15"));
      index->buffer.range = 0;
      return;
   }
   index->buffer.addr = address + offset;
}

/*
 * Render passes
 */
static void
init_record(struct agx_apple9_uniform_draw *record, float x, float y, float w,
            float h, float z, float depth)
{
   memset(record, 0, sizeof(*record));
   record->flatshade_first = true;
   record->object_type = AGX_OBJECT_TYPE_TRIANGLE;
   record->viewport_translate[0] = x + 0.5f * w;
   record->viewport_translate[1] = y + 0.5f * h;
   record->viewport_translate[2] = z;
   record->viewport_scale[0] = 0.5f * w;
   record->viewport_scale[1] = 0.5f * h;
   record->viewport_scale[2] = depth;
}

/* Integer fetches still use the sampler's level range. */
static const struct agx_apple9_sampler fetch_sampler = {
   .mip_filter = AGX_MIP_FILTER_NEAREST,
   .max_lod = 14,
};

/* A missing target takes up one word. */
static enum pipe_format
tile_format(enum pipe_format format)
{
   return format == PIPE_FORMAT_NONE ? PIPE_FORMAT_R8G8B8A8_UNORM
                                     : util_format_linear(format);
}

/* Fragment launch of a background or end-of-tile program. The hardware starts
 * it once per tile; its triangle is not drawn. */
static uint32_t
prepare_tile_program(struct hk_cmd_buffer *cmd,
                     const struct agx_apple9_tile_key *tile, uint64_t params,
                     uint8_t images[][AGX_APPLE9_TEXTURE_TABLE_STRIDE])
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   const struct hk_render_registers *cr = &cmd->state.gfx.render.cr;
   const struct agx_apple9_render_stage *vs, *fs = NULL;
   const char *name = tile->store ? "store" : "reload";

   VkResult result = get_internal(dev, PROGRAM_TILE_VS, NULL, NULL, NULL, &vs);
   if (result == VK_SUCCESS)
      result = get_internal(dev, PROGRAM_TILE_FS, tile, &vs->varyings, NULL,
                            &fs);
   if (result != VK_SUCCESS) {
      vk_command_buffer_set_error(&cmd->vk, result);
      return 0;
   }

   struct agx_apple9_render_pipeline pipeline;
   if (!agx_apple9_link_render_pipeline(&pipeline, *vs, *fs) ||
       fs->sampler_mask ||
       fs->texture_mask != (tile->store ? 0 : tile->mask & ~tile->clear_mask) ||
       fs->image_mask != (tile->store ? tile->mask : 0)) {
      unsupported(cmd, "Apple9 tile %s program does not link", name);
      return 0;
   }
   pipeline.samples = tile->samples;
   /* sRGB targets are converted in the shader. */
   for (unsigned rt = 0; rt < tile->count; ++rt)
      pipeline.color_formats[rt] = tile_format(tile->formats[rt]);

   struct agx_apple9_uniform_draw record;
   init_record(&record, 0, 0, cr->width, cr->height, 0, 1);
   record.scissor_max[0] = cr->width;
   record.scissor_max[1] = cr->height;

   /* The shader counts only the textures and images it uses. */
   const unsigned used = fs->texture_mask | fs->image_mask;
   if (used) {
      uint8_t table[HK_MAX_RTS][AGX_APPLE9_TEXTURE_TABLE_STRIDE];
      unsigned count = 0;
      u_foreach_bit(rt, used)
         memcpy(table[count++], images[rt], sizeof(table[0]));
      record.texture_table[1] =
         hk_pool_upload(cmd, table, count * sizeof(table[0]), 64);
   }
   if (fs->uses_texel_fetch) {
      uint8_t sampler[AGX_APPLE9_SAMPLER_TABLE_STRIDE];
      agx_apple9_pack_sampler(sampler, &fetch_sampler);
      record.sampler_table[1] = hk_pool_upload(cmd, sampler, sizeof(sampler), 64);
   }

   record.buffer_count[1] = fs->resource_count;
   for (unsigned i = 0; i < fs->resource_count; ++i) {
      if (fs->resource_binding[i] != 0 || !params) {
         unsupported(cmd, "Apple9 tile %s program needs buffer %u", name,
                     fs->resource_binding[i]);
         return 0;
      }
      record.buffers[1][i] = params;
   }
   agx_apple9_upload_buffer_table(&cmd->apple9_pool, &record, NULL, 1);

   if (vs->resource_count ||
       !agx_apple9_prepare_draw(&dev->dev, &cmd->apple9_pool,
                                &cmd->apple9_context_pool, &pipeline, &record,
                                NULL)) {
      unsupported(cmd, "Apple9 tile %s program was refused", name);
      return 0;
   }
   return record.launch[1];
}

static struct hk_image *
view_image(const struct hk_image_view *view)
{
   return container_of(view->vk.image, struct hk_image, vk);
}

/* One level with enough layers for the render. The render is as large as the
 * largest attachment; the hardware clips the others to their size. */
static bool
target_view(const struct hk_image_view *view, unsigned plane, unsigned width,
            unsigned height, unsigned layers, unsigned samples)
{
   const struct vk_image *image = view->vk.image;
   const struct ail_layout *layout = &view_image(view)->planes[plane].layout;
   const unsigned level = view->vk.base_mip_level;
   return image->samples == samples && view->vk.layer_count >= layers &&
          !layout->compressed &&
          (layout->tiling == AIL_TILING_GPU ||
           (image->mip_levels == 1 && image->array_layers == 1)) &&
          (layout->tiling == AIL_TILING_GPU ||
           (layout->width_px == width && layout->height_px == height)) &&
          !view_image(view)->planes[plane].sparse_map;
}

/* Always the last plane, possibly the only one. */
static unsigned
stencil_plane(const struct hk_image_view *view)
{
   return view_image(view)->plane_count - 1;
}

static bool
zs_view(const struct hk_image_view *view, unsigned plane, unsigned width,
        unsigned height, unsigned layers, unsigned samples)
{
   const struct ail_layout *layout = &view_image(view)->planes[plane].layout;
   /* The hardware counts the distance of the layers in pages. */
   const unsigned level = view->vk.base_mip_level;
   return target_view(view, plane, width, height, layers, samples) &&
          u_minify(layout->width_px, level) == width &&
          u_minify(layout->height_px, level) == height &&
          (layers == 1 || layout->page_aligned_layers) &&
          layout->tiling == AIL_TILING_GPU;
}

/* Colour formats that are proven as targets. */
bool
hk_apple9_is_target_format(enum pipe_format format, bool linear)
{
   format = util_format_linear(format);
   return format == PIPE_FORMAT_R8G8B8A8_UNORM ||
          format == PIPE_FORMAT_B8G8R8A8_UNORM ||
          ((agx_g15_extra_rt_format(format) ||
            agx_apple9_more_rt_format(format)) &&
           (!linear || util_format_get_blocksize(format) == 4));
}

/* The tile layout of the Apple9 programs: whole words, in API order. */
static bool
set_tile_layout(const struct agx_device *dev,
                struct agx_tilebuffer_layout *tib,
                const enum pipe_format *formats, unsigned count)
{
   unsigned bytes = 0;
   for (unsigned rt = 0; rt < count; ++rt) {
      tib->_offset_B[rt] = bytes;
      tib->spilled[rt] = false;
      bytes += 4 * agx_apple9_color_words(formats[rt]);
   }
   tib->sample_size_B = ALIGN_POT(bytes, 8);
   tib->tile_size = agx_apple9_utile_px(tib->nr_samples, bytes);
   return tib->tile_size == (tib->nr_samples == 4 ? 32 * 16 : 32 * 32) ||
          (tib->tile_size && dev->params.render_max_pixel_bytes >= 128);
}

bool
hk_apple9_begin_rendering(struct hk_cmd_buffer *cmd,
                          const VkRenderingInfo *info, bool incomplete)
{
   struct hk_rendering_state *render = &cmd->state.gfx.render;
   /* Without a target there is one that is never written. */
   const unsigned count = MAX2(render->color_att_count, 1);
   const unsigned width = render->cr.width, height = render->cr.height;
   const unsigned layers = render->cr.layers;

   /* Without attachments, draws decide: see set_free_samples(). */
   const unsigned samples = MAX2(render->tilebuffer.nr_samples, 1);
   render->tilebuffer.nr_samples = samples;

   hk_apple9_init_pools(cmd);

   if (!agx_g15_graphics_target_supported(
          width, height, 1, samples, 0, 0, 0, 0,
          agx_g15_graphics_target_stride(width) * height, true, false)) {
      unsupported(cmd, "%ux%u render is not supported on G15 yet", width,
                  height);
      return false;
   }
   /* A resumed render gets its first control stream from the first draw, and
    * that one loads all targets. */
   if (layers != 1 &&
       layers > hk_cmd_buffer_device(cmd)->dev.params.render_max_layers) {
      unsupported(cmd, "the kernel takes no render with %u layers", layers);
      return false;
   }

   struct agx_apple9_tile_key tile;
   memset(&tile, 0, sizeof(tile));
   tile.samples = samples;
   tile.count = count;
   tile.layered = layers > 1;
   struct agx_apple9_tile_constants constants;
   memset(&constants, 0, sizeof(constants));
   uint8_t source[HK_MAX_RTS][AGX_APPLE9_TEXTURE_TABLE_STRIDE] = {0};
   uint8_t destination[HK_MAX_RTS][AGX_APPLE9_TEXTURE_TABLE_STRIDE] = {0};
   unsigned clear_mask = 0;

   for (unsigned rt = 0; rt < count; ++rt) {
      struct hk_image_view *view = render->color_att[rt].iview;
      if (!view)
         continue;
      const struct ail_layout *layout = &view_image(view)->planes[0].layout;
      const enum pipe_format format = hk_format_to_pipe_format(view->vk.format);
      const bool linear = layout->tiling == AIL_TILING_LINEAR;
      if (view->plane_count != 1 || !target_view(view, 0, width, height, layers, samples) ||
          !agx_g15_graphics_target_supported(
             width, height, 1, samples, 0, 0, 0,
             linear ? layout->linear_stride_B : 0,
             layout->size_B, hk_apple9_is_target_format(format, linear),
             linear)) {
         unsupported(cmd, "%ux%u %s image cannot be a G15 colour target yet",
                     width, height, util_format_short_name(format));
         return false;
      }

      const VkRenderingAttachmentInfo *color = &info->pColorAttachments[rt];
      const unsigned level = view->vk.base_mip_level;
      constants.params[rt].level = level;
      tile.formats[rt] = format;
      tile.mask |= BITFIELD_BIT(rt);
      if (tile.layered)
         tile.array_mask |= BITFIELD_BIT(rt);
      if (color->loadOp == VK_ATTACHMENT_LOAD_OP_CLEAR) {
         clear_mask |= BITFIELD_BIT(rt);
         agx_apple9_pack_tile_clear(constants.clear[rt], format,
                                    &color->clearValue.color);
      }

      const struct agx_apple9_texture texture = {
         .header = tile.layered ? &view->planes[0].layered_background
                                : &view->planes[0].background,
         .address = hk_image_base_address(view_image(view), 0) +
                    ail_get_layer_offset_B(layout, view->vk.base_array_layer),
         .linear_stride_B = linear ? layout->linear_stride_B : 0,
         .layers = layers,
         .page_aligned_layers = layout->page_aligned_layers,
         .samples = samples,
         .mipmapped = layout->levels > 1,
         .last_level = layout->levels - 1,
      };
      const struct agx_apple9_image image = {
         .header = tile.layered ? &view->planes[0].layered_eot
                                : &view->planes[0].eot,
         .address = texture.address,
         /* The records keep the whole mip tree and select the level. */
         .width = layout->width_px,
         .height = layout->height_px,
         .level = level,
         .last_level = texture.last_level,
         .linear_stride_B = texture.linear_stride_B,
         .layered = tile.layered,
         .layers = layers,
         .page_aligned_layers = layout->page_aligned_layers,
         .packed_tile_format =
            agx_apple9_color_is_packed(agx_apple9_color_tile_format(format)),
      };
      agx_apple9_pack_texture(source[rt], &texture);
      agx_apple9_pack_image(destination[rt], &image);
   }
   if (!set_tile_layout(&hk_cmd_buffer_device(cmd)->dev, &render->tilebuffer,
                        tile.formats, count)) {
      unsupported(cmd, "%u bytes per sample in all colour targets are not "
                       "supported on G15 with %u samples (kernel limit: %u "
                       "bytes per pixel)",
                  render->tilebuffer.sample_size_B, samples,
                  hk_cmd_buffer_device(cmd)->dev.params.render_max_pixel_bytes);
      return false;
   }

   const struct hk_image_view *z = render->depth_att.iview;
   const struct hk_image_view *stencil = render->stencil_att.iview;
   if (z) {
      const enum pipe_format format = view_image(z)->planes[0].layout.format;
      if (!zs_view(z, 0, width, height, layers, samples) ||
          (format != PIPE_FORMAT_Z32_FLOAT && format != PIPE_FORMAT_Z16_UNORM)) {
         unsupported(cmd, "depth buffer cannot be used on G15 yet");
         return false;
      }
   }
   if (stencil &&
       !zs_view(stencil, stencil_plane(stencil), width, height, layers,
                samples)) {
      unsupported(cmd, "stencil buffer cannot be used on G15 yet");
      return false;
   }
   /* The caller clears a part of the targets with a draw. */
   if (incomplete)
      clear_mask = 0;

   const uint64_t params = hk_pool_upload(cmd, &constants, sizeof(constants), 64);
   struct hk_render_registers *cr = &render->cr;

   cr->bg.partial.usc = prepare_tile_program(cmd, &tile, params, source);
   if (clear_mask) {
      tile.clear_mask = clear_mask;
      cr->bg.main.usc = prepare_tile_program(cmd, &tile, params, source);
      tile.clear_mask = 0;
   } else {
      cr->bg.main.usc = cr->bg.partial.usc;
   }
   tile.store = true;
   cr->eot.partial.usc = prepare_tile_program(cmd, &tile, 0, destination);
   cr->eot.main.usc = cr->eot.partial.usc;
   return cr->bg.main.usc && cr->bg.partial.usc && cr->eot.main.usc;
}

/*
 * Draws
 */
static enum agx_primitive
hw_primitive(enum mesa_prim prim)
{
   switch (prim) {
   case MESA_PRIM_POINTS:
      return AGX_PRIMITIVE_POINTS;
   case MESA_PRIM_LINES:
      return AGX_PRIMITIVE_LINES;
   case MESA_PRIM_LINE_STRIP:
      return AGX_PRIMITIVE_LINE_STRIP;
   case MESA_PRIM_TRIANGLE_STRIP:
      return AGX_PRIMITIVE_TRIANGLE_STRIP;
   case MESA_PRIM_TRIANGLE_FAN:
      return AGX_PRIMITIVE_TRIANGLE_FAN;
   default:
      /* The runtime gives rectangles as two triangles. */
      return AGX_PRIMITIVE_TRIANGLES;
   }
}

static enum agx_object_type
object_type(enum mesa_prim prim)
{
   switch (prim) {
   case MESA_PRIM_POINTS:
      return AGX_OBJECT_TYPE_POINT_SPRITE_UV01;
   case MESA_PRIM_LINES:
   case MESA_PRIM_LINE_STRIP:
      return AGX_OBJECT_TYPE_LINE;
   default:
      return AGX_OBJECT_TYPE_TRIANGLE;
   }
}

static const char *
unsupported_state(struct hk_cmd_buffer *cmd, const struct agx_draw *draw)
{
   const struct hk_graphics_state *gfx = &cmd->state.gfx;
   const struct vk_dynamic_graphics_state *dyn =
      &cmd->vk.dynamic_graphics_state;

   if (!gfx->render.cr.eot.main.usc)
      return "render pass";
   if (!gfx->shaders[MESA_SHADER_VERTEX])
      return "pipeline without a vertex shader";
   const bool prerast = gfx->shaders[MESA_SHADER_TESS_EVAL] ||
                        gfx->shaders[MESA_SHADER_GEOMETRY];
   if (!prerast &&
       dyn->ia.primitive_topology > VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN &&
       dyn->ia.primitive_topology != VK_PRIMITIVE_TOPOLOGY_META_RECT_LIST_MESA)
      return "primitive topology";
   /* Without rasterization, pipelines leave this out. */
   const bool discard = hk_rast_discard(cmd);
   if (!discard && MAX2(dyn->ms.rasterization_samples, 1) !=
                      gfx->render.tilebuffer.nr_samples)
      return "sample count other than that of the targets";
   if (!dyn->vp.viewport_count && !hk_rast_discard(cmd))
      return "number of viewports";
   if (dyn->ds.depth.bounds_test.enable) {
      struct hk_device *dev = hk_cmd_buffer_device(cmd);
      if (!hk_physical_device_instance(hk_device_physical(dev))
              ->drirc.misc.fake_depth_bounds)
         return "depth bounds test";

      static bool warned;
      if (!p_atomic_xchg(&warned, true))
         vk_logw(VK_LOG_OBJS(dev), "the depth bounds test is ignored (%f to %f)",
                 dyn->ds.depth.bounds_test.min, dyn->ds.depth.bounds_test.max);
   }
   for (unsigned rt = 0; rt < gfx->render.color_att_count; ++rt) {
      if (dyn->cal.color_map[rt] != rt)
         return "colour attachment map";
   }
   return NULL;
}

/* The first vertex of each triangle of a fan differs from Vulkan's. Flat inputs
 * come from it. */
bool
hk_apple9_fan_needs_gs(struct hk_cmd_buffer *cmd)
{
   const struct vk_dynamic_graphics_state *dyn =
      &cmd->vk.dynamic_graphics_state;
   struct hk_api_shader *fs = cmd->state.gfx.shaders[MESA_SHADER_FRAGMENT];

   return dyn->ia.primitive_topology == VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN &&
          dyn->rs.provoking_vertex ==
             VK_PROVOKING_VERTEX_MODE_FIRST_VERTEX_EXT &&
          fs && hk_only_variant(fs)->info.fs_flat;
}

static enum pipe_format
target_format(const struct hk_graphics_state *gfx, unsigned rt)
{
   const struct hk_image_view *view = gfx->render.color_att[rt].iview;
   return view ? hk_format_to_pipe_format(view->vk.format) : PIPE_FORMAT_NONE;
}

static void
fill_blend(const struct vk_dynamic_graphics_state *dyn,
           struct agx_apple9_blend *blend, unsigned rt, enum pipe_format format,
           unsigned samples)
{
   const struct vk_color_blend_attachment_state *cb = &dyn->cb.attachments[rt];

   blend->format = format;
   blend->samples = samples;
   blend->single_sample_mask = true;
   blend->disabled_samples = ~dyn->ms.sample_mask & BITFIELD_MASK(samples);
   blend->alpha_to_coverage = dyn->ms.alpha_to_coverage_enable;
   blend->alpha_to_one = dyn->ms.alpha_to_one_enable &&
                         !util_format_is_pure_integer(format);
   blend->rgb_func = blend->alpha_func = PIPE_BLEND_ADD;
   blend->rgb_src = blend->alpha_src = PIPE_BLENDFACTOR_ONE;
   blend->rgb_dst = blend->alpha_dst = PIPE_BLENDFACTOR_ZERO;
   if (format == PIPE_FORMAT_NONE || rt >= dyn->cb.attachment_count ||
       !(dyn->cb.color_write_enables & BITFIELD_BIT(rt)))
      return;

   blend->colormask = cb->write_mask;
   if (dyn->cb.logic_op_enable) {
      blend->logicop_enable = true;
      blend->logicop_func = vk_logic_op_to_pipe(dyn->cb.logic_op);
   } else if (cb->blend_enable) {
      blend->rgb_func = vk_blend_op_to_pipe(cb->color_blend_op);
      blend->rgb_src = vk_blend_factor_to_pipe(cb->src_color_blend_factor);
      blend->rgb_dst = vk_blend_factor_to_pipe(cb->dst_color_blend_factor);
      blend->alpha_func = vk_blend_op_to_pipe(cb->alpha_blend_op);
      blend->alpha_src = vk_blend_factor_to_pipe(cb->src_alpha_blend_factor);
      blend->alpha_dst = vk_blend_factor_to_pipe(cb->dst_alpha_blend_factor);
   }
}

static const char *
fill_vertex_layout(struct hk_cmd_buffer *cmd, const struct hk_shader *vs,
                   struct agx_apple9_vertex_layout *layout)
{
   const struct vk_features *features =
      &hk_cmd_buffer_device(cmd)->vk.enabled_features;
   struct hk_descriptor_state *desc = &cmd->state.gfx.descriptors;
   const struct vk_dynamic_graphics_state *dyn =
      &cmd->vk.dynamic_graphics_state;

   layout->draw_params_ubo = HK_APPLE9_DRAW_PARAMS_BINDING;
   /* Later stages take no attributes. */
   if (vs->info.stage != MESA_SHADER_VERTEX)
      return NULL;

   layout->check_elements =
      features->robustBufferAccess || features->nullDescriptor ||
      features->pipelineRobustness;
   if (layout->check_elements) {
      layout->count_ubo = HK_APPLE9_ROOT_BINDING;
      layout->count_offset = hk_root_descriptor_offset(draw.attrib_clamps);
   }

   unsigned slot = 0;
   u_foreach_bit(a, vs->info.vs.attribs_read) {
      if (slot >= ARRAY_SIZE(layout->format))
         return "number of vertex attributes";
      if (!(dyn->vi->attributes_valid & BITFIELD_BIT(a))) {
         /* VK_DEFAULT_VERTEX_ATTRIBUTE_VALUE_ZERO_ZERO_ZERO_ONE_KHR */
         layout->format[slot++] = PIPE_FORMAT_NONE;
         continue;
      }

      const unsigned binding = dyn->vi->attributes[a].binding;
      const enum pipe_format format =
         vk_format_to_pipe_format(dyn->vi->attributes[a].format);
      if (binding >= 32 || !agx_apple9_vertex_format_supported(format))
         return "vertex format";

      layout->format[slot] = format;
      layout->buffer[slot] = binding;
      layout->stride[slot] = dyn->vi_binding_strides[binding];
      /* The fetch adds this to the buffer address rounded down to a word. */
      layout->offset[slot] = dyn->vi->attributes[a].offset +
                             (cmd->state.gfx.vb[binding].addr & 3);
      if (dyn->vi->bindings[binding].input_rate ==
          VK_VERTEX_INPUT_RATE_INSTANCE) {
         layout->divisor[slot] = dyn->vi->bindings[binding].divisor;
         /* All instances read the element of the first one. */
         if (!layout->divisor[slot])
            layout->divisor[slot] = UINT32_MAX;
      }

      if (layout->check_elements) {
         const uint64_t range =
            cmd->state.gfx.vb[binding].addr ? cmd->state.gfx.vb[binding].range : 0;
         const uint64_t end = (uint64_t)dyn->vi->attributes[a].offset +
                              util_format_get_blocksize(format);
         const uint32_t stride = layout->stride[slot];
         const uint32_t count = range < end ? 0
                                : !stride   ? UINT32_MAX
                                            : MIN2((range - end) / stride + 1,
                                                   UINT32_MAX);
         if (desc->root.draw.attrib_clamps[slot] != count) {
            desc->root.draw.attrib_clamps[slot] = count;
            desc->root_dirty = true;
         }
      }
      slot++;
   }
   return NULL;
}

static const char *
fill_vertex_key(struct hk_cmd_buffer *cmd, const struct hk_shader *vs,
                const struct hk_shader *fs, struct vertex_key *key)
{
   const struct vk_dynamic_graphics_state *dyn =
      &cmd->vk.dynamic_graphics_state;
   struct agx_apple9_vertex_layout *layout = &key->layout;

   memset(key, 0, sizeof(*key));
   layout->clip_distance_enable = 0xff;
   layout->clip_halfz = dyn->vp.depth_clip_negative_one_to_one;
   layout->ignore_point_size = hk_rast_prim(cmd) != MESA_PRIM_POINTS &&
                               dyn->rs.polygon_mode != VK_POLYGON_MODE_POINT;
   if (fs) {
      layout->outputs_flat = fs->info.fs_flat;
      layout->outputs_linear = fs->info.fs_linear;
   }
   layout->outputs_linear |=
      BITFIELD64_RANGE(VARYING_SLOT_CULL_PRIMITIVE, 2);
   return fill_vertex_layout(cmd, vs, layout);
}

VkResult
hk_apple9_get_compute(struct hk_device *dev, struct hk_shader *shader,
                      const struct agx_apple9_sampler_key samplers[32],
                      const struct agx_apple9_render_stage **stage,
                      const struct agx_apple9_compute_profile **profile)
{
   struct compute_key key;
   memset(&key, 0, sizeof(key));
   if (samplers) {
      memcpy(key.samplers, samplers, sizeof(key.samplers));
   } else {
      for (unsigned i = 0; i < ARRAY_SIZE(key.samplers); ++i)
         key.samplers[i].seamless_cube_map = true;
   }

   struct hk_apple9_variant *v = NULL;
   VkResult result = get_variant(dev, shader, NULL, NULL, &key, &v);
   if (result == VK_SUCCESS) {
      *stage = &v->stage;
      *profile = &v->profile;
   }
   return result;
}

/* Images and samplers of one stage. */
struct stage_textures {
   const struct hk_image_view *views[16];
   const struct hk_buffer_view *buffers[16];
   uint16_t inputs; /* views that are input attachments */
   const struct hk_sampler *samplers[16];
   /* Instead, the tables of the device */
   bool heap, heap_inputs;
};

static const char *
read_descriptors(const struct hk_descriptor_state *desc,
                 const struct hk_shader *shader, struct stage_textures *out,
                 struct agx_apple9_sampler_key keys[32])
{
   const struct hk_apple9_bindings *bindings = &shader->info.bindings;

   if (bindings->heap) {
      /* All other state is in the descriptors, for the shader. */
      out->heap = true;
      out->heap_inputs = bindings->heap_inputs;
      keys[0].seamless_cube_map = true;
      return NULL;
   }

   for (unsigned i = 0; i < bindings->texture_count + bindings->sampler_count;
        ++i) {
      const bool is_sampler = i >= bindings->texture_count;
      const unsigned slot = is_sampler ? i - bindings->texture_count : i;
      const unsigned set = is_sampler ? bindings->samplers[slot].set
                                      : bindings->textures[slot].set;
      const unsigned offset = is_sampler ? bindings->samplers[slot].offset_B
                                         : bindings->textures[slot].offset_B;
      const uint8_t *data = desc->sets[set]   ? desc->sets[set]->mapped_ptr
                            : desc->push[set] ? desc->push[set]->data
                                              : NULL;
      if (!data)
         return "missing descriptor set";

      struct hk_apple9_image_descriptor d;
      memcpy(&d, data + offset, sizeof(d));
      if (is_sampler) {
         /* Only a shader that does not use it may leave it out. */
         if (!d.sampler)
            continue;
         out->samplers[slot] = d.sampler;
         const struct agx_apple9_sampler_key *state = &d.sampler->apple9_key;
         /* The flags of a texture share the word. */
         const uint32_t flags = keys[slot].flags | state->flags;
         if (bindings->uses_sampler_state || state->flags)
            keys[slot] = *state;
         keys[slot].flags = flags;
         keys[slot].seamless_cube_map = state->seamless_cube_map;
         keys[slot].unnormalized = d.sampler->apple9_key.unnormalized;
      } else {
         if (d.buffer) {
            out->buffers[slot] = d.buffer;
            continue;
         }
         if (!d.view) {
            keys[slot].flags |= AGX_APPLE9_NULL_TEXTURE;
            continue;
         }
         out->views[slot] = d.view;
         if (bindings->textures[slot].input)
            out->inputs |= BITFIELD_BIT(slot);
         if (d.view->vk.format == VK_FORMAT_D16_UNORM)
            keys[slot].flags |= AGX_APPLE9_CLAMP_SHADOW_REFERENCE;
      }
   }
   return NULL;
}

static uint64_t
upload_table(struct hk_cmd_buffer *cmd, unsigned stage, unsigned kind,
             const void *data, uint32_t size)
{
   __typeof__(cmd->apple9_tables[0][0]) *last =
      &cmd->apple9_tables[stage][kind];
   if (!size)
      return 0;
   if (last->address && last->size == size && !memcmp(last->data, data, size))
      return last->address;

   last->address = hk_pool_upload(cmd, data, size, 64);
   if (hk_cmd_buffer_device(cmd)->dev.apple9_trace) {
      for (unsigned i = 0; i < size / 4; ++i) {
         if (i % 8 == 0)
            fprintf(stderr, "%sAPPLE9_%s stage=%u slot=%u", i ? "\n" : "",
                    kind ? "SAMPLER" : "TEXTURE", stage, i / 8);
         fprintf(stderr, " %08x", ((const uint32_t *)data)[i]);
      }
      fprintf(stderr, "\n");
   }
   last->size = size;
   memcpy(last->data, data, size);
   return last->address;
}

static void
bind_textures(struct hk_cmd_buffer *cmd, const struct agx_apple9_render_stage *rs,
              const struct stage_textures *textures, unsigned stage,
              uint64_t *texture_table, uint64_t *sampler_table)
{
   if (textures->heap) {
      const struct hk_device *dev = hk_cmd_buffer_device(cmd);
      *texture_table = dev->apple9.textures.bo->va->addr;
      *sampler_table = dev->apple9.samplers.bo->va->addr;
      return;
   }

   uint8_t table[17][AGX_APPLE9_TEXTURE_TABLE_STRIDE];
   unsigned count = 0;
   u_foreach_bit(i, rs->texture_mask) {
      memcpy(table[count++],
             textures->buffers[i] ? textures->buffers[i]->apple9_texture
             /* A cube by faces is an array of layers, like an input. */
             : (textures->inputs | rs->texture_mapping.seamful_cubes) &
                     BITFIELD_BIT(i)
                ? textures->views[i]->apple9_input
                : textures->views[i]->apple9_texture,
             AGX_APPLE9_TEXTURE_TABLE_STRIDE);
   }
   *texture_table =
      upload_table(cmd, stage, 0, table, count * AGX_APPLE9_TEXTURE_TABLE_STRIDE);

   static_assert(AGX_APPLE9_SAMPLER_TABLE_STRIDE ==
                    AGX_APPLE9_TEXTURE_TABLE_STRIDE, "one buffer for both");
   count = 0;
   u_foreach_bit(i, rs->sampler_mask) {
      const bool white = rs->texture_mapping.white_samplers & BITFIELD_BIT(i);
      const struct hk_sampler *sampler =
         textures->samplers[white ? rs->texture_mapping.samplers[i] : i];
      if (!sampler) {
         agx_apple9_pack_sampler(table[count++], &fetch_sampler);
         continue;
      }
      memcpy(table[count++],
             white ? sampler->apple9_white : sampler->apple9_record,
             AGX_APPLE9_SAMPLER_TABLE_STRIDE);
   }
   if (rs->uses_texel_fetch) {
      agx_apple9_pack_sampler(table[count++], &fetch_sampler);
   }
   *sampler_table =
      upload_table(cmd, stage, 1, table, count * AGX_APPLE9_SAMPLER_TABLE_STRIDE);
}

/* Whether a draw writes the depth or stencil image that its shader reads as an
 * input attachment. The hardware stores a tile's depth once its tests are done,
 * so with early tests a slow shader reads what its own draw wrote. */
static bool
reads_written_zs(const struct hk_graphics_state *gfx,
                 const struct vk_dynamic_graphics_state *dyn,
                 const struct stage_textures *textures)
{
   const struct hk_image_view *z = gfx->render.depth_att.iview;
   const struct hk_image_view *s = gfx->render.stencil_att.iview;
   /* Which images it reads is not known. */
   if (textures->heap_inputs)
      return (z && dyn->ds.depth.write_enable) ||
             (s && dyn->ds.stencil.test_enable);
   u_foreach_bit(i, textures->inputs) {
      const struct vk_image *image = textures->views[i]->vk.image;
      if ((z && z->vk.image == image && dyn->ds.depth.write_enable) ||
          (s && s->vk.image == image && dyn->ds.stencil.test_enable))
         return true;
   }
   return false;
}

static bool
own_z(const struct hk_graphics_state *gfx,
      const struct vk_dynamic_graphics_state *dyn, const struct hk_shader *fs)
{
   return fs && fs->info.writes_memory && !fs->info.fs_early_tests &&
          ((gfx->render.depth_att.iview && dyn->ds.depth.test_enable) ||
           (gfx->render.stencil_att.iview && dyn->ds.stencil.test_enable));
}

static bool
never_passes(const struct hk_graphics_state *gfx,
             const struct vk_dynamic_graphics_state *dyn)
{
   return gfx->render.depth_att.iview && dyn->ds.depth.test_enable &&
          dyn->ds.depth.compare_op == VK_COMPARE_OP_NEVER;
}

static uint64_t
upload_sysvals(struct hk_cmd_buffer *cmd, const struct stage_textures *textures)
{
   const struct vk_dynamic_graphics_state *dyn =
      &cmd->vk.dynamic_graphics_state;
   struct agx_ptr ptr = hk_pool_alloc(cmd, sizeof(struct agx_apple9_sysvals), 16);
   if (!ptr.cpu)
      return 0;
   struct agx_apple9_sysvals *out = ptr.cpu;
   memset(out, 0, sizeof(*out));
   memcpy(out->blend_constant, dyn->cb.blend_constants,
          sizeof(out->blend_constant));
   for (unsigned i = 0; i < ARRAY_SIZE(textures->views); ++i) {
      if (textures->views[i])
         out->textures[i] = textures->views[i]->apple9_info;
      else if (textures->buffers[i]) {
         out->textures[i].width = textures->buffers[i]->vk.elements;
         out->textures[i].outside_ones = hk_apple9_outside_ones(
            hk_format_to_pipe_format(textures->buffers[i]->vk.format), NULL);
      }
      if (textures->samplers[i])
         out->sampler_bias[i] = textures->samplers[i]->apple9_key.lod_bias;
   }
   return ptr.gpu;
}

bool
hk_apple9_bind_compute_textures(struct hk_cmd_buffer *cmd,
                                struct hk_shader *shader,
                                struct hk_apple9_compute_textures *out)
{
   struct stage_textures textures = {0};
   struct agx_apple9_sampler_key keys[32];
   memset(keys, 0, sizeof(keys));
   for (unsigned i = 0; i < ARRAY_SIZE(keys); ++i)
      keys[i].seamless_cube_map = true;

   const char *reason = read_descriptors(&cmd->state.cs.descriptors, shader,
                                         &textures, keys);
   if (reason) {
      unsupported(cmd, "%s in a dispatch", reason);
      return false;
   }

   VkResult result = hk_apple9_get_compute(hk_cmd_buffer_device(cmd), shader,
                                           keys, &out->stage, &out->profile);
   if (result != VK_SUCCESS) {
      vk_command_buffer_set_error(&cmd->vk, result);
      return false;
   }
   if (out->stage->image_mask) {
      unsupported(cmd, "this image in a dispatch is not supported on G15 yet");
      return false;
   }

   bind_textures(cmd, out->stage, &textures, 2, &out->textures, &out->samplers);
   out->sysvals = upload_sysvals(cmd, &textures);
   if (!out->sysvals || (out->stage->texture_mask && !out->textures)) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_DEVICE_MEMORY);
      return false;
   }
   return true;
}

/* The buffer behind a uniform buffer binding of a graphics stage, or 0 after an
 * error. draw is that of the application. */
static uint64_t
buffer_address(struct hk_cmd_buffer *cmd, const struct agx_draw *draw,
               unsigned draw_id, unsigned binding, bool vertex,
               const struct stage_textures *textures)
{
   struct hk_graphics_state *gfx = &cmd->state.gfx;
   uint64_t address = 0;

   if (binding == HK_APPLE9_ROOT_BINDING) {
      address = gfx->root;
   } else if (binding == AGX_APPLE9_GRAPHICS_SYSVAL_BINDING) {
      address = upload_sysvals(cmd, textures);
   } else if (binding == HK_APPLE9_DRAW_PARAMS_BINDING &&
              agx_is_indirect(draw->b)) {
      /* In the draw command itself. */
      static_assert(offsetof(struct draw_params, first_vertex) == 0 &&
                       offsetof(struct draw_params, base_instance) == 4,
                    "order of the draw commands");
      address = draw->b.ptr +
                (draw->indexed
                    ? offsetof(VkDrawIndexedIndirectCommand, vertexOffset)
                    : offsetof(VkDrawIndirectCommand, firstVertex));
   } else if (binding == HK_APPLE9_DRAW_PARAMS_BINDING) {
      const struct draw_params params = {
         .first_vertex = draw->indexed ? draw->index_bias : draw->start,
         .base_instance = draw->start_instance,
      };
      address = hk_pool_upload(cmd, &params, sizeof(params), 16);
   } else if (binding == HK_APPLE9_DRAW_ID_BINDING) {
      address = hk_pool_upload(cmd, &draw_id, sizeof(draw_id), 16);
   } else if (vertex && binding >= 32 && binding < 32 + AGX_MAX_VBUFS) {
      address = gfx->vb[binding - 32].addr;
      address = address ? address & ~3ull : AGX_ZERO_PAGE_ADDRESS;
   } else {
      unsupported(cmd, "buffer binding %u on G15", binding);
      return 0;
   }
   if (!address)
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_DEVICE_MEMORY);
   return address;
}

static bool
bind_buffers(struct hk_cmd_buffer *cmd, const struct agx_draw *draw,
             unsigned draw_id, const struct agx_apple9_render_stage *rs,
             const struct stage_textures *textures, unsigned stage,
             struct agx_apple9_uniform_draw *record)
{
   if (rs->image_mask || rs->resource_ssbo_mask) {
      unsupported(cmd, "storage images are not supported on G15 yet");
      return false;
   }

   record->buffer_count[stage] = rs->resource_count;
   for (unsigned i = 0; i < rs->resource_count; ++i) {
      const uint64_t address = buffer_address(
         cmd, draw, draw_id, rs->resource_binding[i], !stage, textures);
      if (!address)
         return false;
      record->buffers[stage][i] = address;
   }
   agx_apple9_upload_buffer_table(
      &cmd->apple9_pool, record,
      cmd->apple9_has_previous ? &cmd->apple9_previous : NULL, stage);
   return true;
}

/* Viewport and scissor of number i; returns the scissor for the hardware. */
static struct agx_scissor_packed
read_viewport(const struct vk_dynamic_graphics_state *dyn, unsigned i,
              int width, int height, struct agx_apple9_viewport *out)
{
   const VkViewport vp =
      i < dyn->vp.viewport_count ? dyn->vp.viewports[i] : (VkViewport){0};

   *out = (struct agx_apple9_viewport){
      .translate = {vp.x + 0.5f * vp.width, vp.y + 0.5f * vp.height,
                    vp.minDepth},
      .scale = {0.5f * vp.width, 0.5f * vp.height, vp.maxDepth - vp.minDepth},
   };

   int minx = CLAMP(MIN2(vp.x, vp.x + vp.width), 0, width);
   int miny = CLAMP(MIN2(vp.y, vp.y + vp.height), 0, height);
   int maxx = CLAMP(MAX2(vp.x, vp.x + vp.width), 0, width);
   int maxy = CLAMP(MAX2(vp.y, vp.y + vp.height), 0, height);
   if (dyn->vp.scissor_count) {
      const VkRect2D *s = &dyn->vp.scissors[MIN2(i, dyn->vp.scissor_count - 1)];
      minx = MAX2(minx, s->offset.x);
      miny = MAX2(miny, s->offset.y);
      maxx = MIN2(maxx, (int64_t)s->offset.x + s->extent.width);
      maxy = MIN2(maxy, (int64_t)s->offset.y + s->extent.height);
   }
   /* An empty scissor is min > max for the hardware. */
   minx = MIN2(minx, width);
   miny = MIN2(miny, height);
   if (minx < maxx && miny < maxy) {
      out->scissor_min[0] = minx;
      out->scissor_min[1] = miny;
      out->scissor_max[0] = maxx;
      out->scissor_max[1] = maxy;
   } else {
      minx = miny = 1;
      maxx = maxy = 0;
   }

   struct agx_scissor_packed scissor;
   agx_pack(&scissor, SCISSOR, cfg) {
      cfg.min_x = minx;
      cfg.min_y = miny;
      cfg.max_x = maxx;
      cfg.max_y = maxy;
      cfg.min_z =
         dyn->rs.depth_clamp_enable ? MIN2(vp.minDepth, vp.maxDepth) : 0.0f;
      cfg.max_z =
         dyn->rs.depth_clamp_enable ? MAX2(vp.minDepth, vp.maxDepth) : 1.0f;
   }
   return scissor;
}

/* Returns the viewports for a shader that chooses among them, or 0. */
static uint32_t
set_viewport(struct hk_cmd_buffer *cmd, struct hk_cs *cs, bool all,
             struct agx_apple9_uniform_draw *record)
{
   const struct vk_dynamic_graphics_state *dyn =
      &cmd->vk.dynamic_graphics_state;
   const unsigned number = all ? AGX_APPLE9_MAX_VIEWPORTS : 1;
   struct agx_apple9_viewport vp[AGX_APPLE9_MAX_VIEWPORTS];
   struct agx_scissor_packed scissor[AGX_APPLE9_MAX_VIEWPORTS];

   for (unsigned i = 0; i < number; ++i)
      scissor[i] = read_viewport(dyn, i, cs->cr.width, cs->cr.height, &vp[i]);

   init_record(record, 0, 0, 0, 0, 0, 0);
   memcpy(record->viewport_translate, vp[0].translate, sizeof(vp[0].translate));
   memcpy(record->viewport_scale, vp[0].scale, sizeof(vp[0].scale));
   memcpy(record->scissor_min, vp[0].scissor_min, sizeof(vp[0].scissor_min));
   memcpy(record->scissor_max, vp[0].scissor_max, sizeof(vp[0].scissor_max));

   /* Reuse the last entries if they are the same. */
   static_assert(sizeof(scissor[0]) == AGX_SCISSOR_LENGTH, "array of them");
   const unsigned size = number * AGX_SCISSOR_LENGTH;
   if (cs->scissor.size < size ||
       memcmp((const uint8_t *)cs->scissor.data + cs->scissor.size - size,
              scissor, size))
      memcpy(util_dynarray_grow_bytes(&cs->scissor, 1, size), scissor, size);
   record->scissor_index = (cs->scissor.size - size) / AGX_SCISSOR_LENGTH;
   if (hk_cmd_buffer_device(cmd)->dev.apple9_trace)
      fprintf(stderr, "APPLE9_SCISSOR index=%u %d,%d..%d,%d\n",
              record->scissor_index, record->scissor_min[0],
              record->scissor_min[1], record->scissor_max[0],
              record->scissor_max[1]);
   return all ? agx_apple9_upload_viewports(&cmd->apple9_context_pool, vp) : 0;
}

/* With DBIAS_IS_INT, which is the same for a whole render, the hardware adds
 * the constant to the depth as it is. */
static bool
depth_bias_is_int(const struct hk_cmd_buffer *cmd)
{
   return cmd->state.gfx.render.depth_att.vk_format == VK_FORMAT_D16_UNORM ||
          cmd->vk.dynamic_graphics_state.rs.depth_bias.representation ==
             VK_DEPTH_BIAS_REPRESENTATION_LEAST_REPRESENTABLE_VALUE_FORCE_UNORM_EXT;
}

/* As with floats, one unit is two steps, to make a difference at every depth,
 * unless the application wants it exact. */
static float
depth_bias_unit(const struct hk_cmd_buffer *cmd)
{
   if (!depth_bias_is_int(cmd))
      return 1.0f;

   const unsigned bits =
      cmd->state.gfx.render.depth_att.vk_format == VK_FORMAT_D16_UNORM ? 16 : 24;
   const bool exact = cmd->vk.dynamic_graphics_state.rs.depth_bias.exact;
   return 1.0f / (1u << (exact ? bits : bits - 1));
}

static void
set_raster_state(struct hk_cmd_buffer *cmd, struct hk_cs *cs,
                 struct agx_apple9_uniform_draw *record)
{
   const struct vk_dynamic_graphics_state *dyn =
      &cmd->vk.dynamic_graphics_state;
   const bool has_depth = cs->cr.depth.buffer != 0;
   const bool z_test = has_depth && dyn->ds.depth.test_enable;
   const bool discard = hk_rast_discard(cmd);

   const bool has_stencil = cs->cr.stencil.buffer != 0;
   const bool s_test = has_stencil && dyn->ds.stencil.test_enable;

   record->depth_control = 0x200 | (1u << 16) |
                           (has_depth || has_stencil ? 0 : 1u << 18) |
                           (s_test ? 3u << 18 : 0) |
                           (discard ? 1u << 21 : 0);

   record->object_type = object_type(hk_rast_prim(cmd));

   if (dyn->rs.depth_bias.enable &&
       record->object_type == AGX_OBJECT_TYPE_TRIANGLE) {
      struct agx_depth_bias_packed bias;
      agx_pack(&bias, DEPTH_BIAS, cfg) {
         cfg.slope_scale = dyn->rs.depth_bias.slope_factor;
         cfg.clamp = dyn->rs.depth_bias.clamp;
         cfg.depth_bias =
            dyn->rs.depth_bias.constant_factor * depth_bias_unit(cmd);
      }
      unsigned count = cs->depth_bias.size / AGX_DEPTH_BIAS_LENGTH;
      const uint8_t *entries = cs->depth_bias.data;
      if (!count || memcmp(entries + (count - 1) * AGX_DEPTH_BIAS_LENGTH, &bias,
                           AGX_DEPTH_BIAS_LENGTH)) {
         memcpy(
            util_dynarray_grow_bytes(&cs->depth_bias, 1, AGX_DEPTH_BIAS_LENGTH),
            &bias, AGX_DEPTH_BIAS_LENGTH);
         count++;
      }
      record->depth_bias_index = count - 1;
      record->depth_control |= 1u << 17;
   }

   struct agx_cull_packed cull;
   agx_pack(&cull, CULL, cfg) {
      cfg.cull_front = dyn->rs.cull_mode & VK_CULL_MODE_FRONT_BIT;
      cfg.cull_back = dyn->rs.cull_mode & VK_CULL_MODE_BACK_BIT;
      cfg.front_face_ccw = dyn->rs.front_face != VK_FRONT_FACE_CLOCKWISE;
      if (cmd->state.gfx.shaders[MESA_SHADER_TESS_EVAL] &&
          !cmd->state.gfx.shaders[MESA_SHADER_GEOMETRY]) {
         cfg.front_face_ccw ^= cmd->state.gfx.tess.info.ccw;
         cfg.front_face_ccw ^= dyn->ts.domain_origin ==
                               VK_TESSELLATION_DOMAIN_ORIGIN_LOWER_LEFT;
      }
      cfg.flat_shading_vertex = AGX_PPP_VERTEX_0;
      cfg.depth_clip = vk_rasterization_state_depth_clip_enable(&dyn->rs);
      cfg.depth_clamp = !cfg.depth_clip;
      cfg.rasterizer_discard = discard;
      /* Coverage from the pixel centre for all samples */
      cfg.primitive_msaa =
         record->object_type == AGX_OBJECT_TYPE_LINE &&
         dyn->rs.line.mode == VK_LINE_RASTERIZATION_MODE_BRESENHAM_KHR;
   }
   static_assert(sizeof(cull) == sizeof(record->raster_control), "one word");
   memcpy(&record->raster_control, &cull, sizeof(cull));

   /* Vulkan and the hardware number the comparisons alike. */
   const unsigned func =
      z_test ? dyn->ds.depth.compare_op : VK_COMPARE_OP_ALWAYS;
   for (unsigned face = 0; face < 2; ++face) {
      const struct vk_stencil_test_face_state *f =
         face ? &dyn->ds.stencil.back : &dyn->ds.stencil.front;
      struct agx_fragment_stencil_packed stencil;
      /* The operations are numbered alike, too: see translate_stencil_op. */
      agx_pack(&stencil, FRAGMENT_STENCIL, cfg) {
         cfg.compare = s_test ? (enum agx_zs_func)f->op.compare
                              : AGX_ZS_FUNC_ALWAYS;
         cfg.write_mask = !s_test                        ? 0xff
                          : dyn->ds.stencil.write_enable ? f->write_mask
                                                         : 0;
         cfg.read_mask = s_test ? f->compare_mask : 0xff;
         cfg.depth_pass = (enum agx_stencil_op)(s_test ? f->op.pass : 0);
         cfg.depth_fail = (enum agx_stencil_op)(s_test ? f->op.depth_fail : 0);
         cfg.stencil_fail = (enum agx_stencil_op)(s_test ? f->op.fail : 0);
      }
      record->depth_face[face] =
         (agx_pack_line_width(dyn->rs.line.width) << 8) | (func << 24) |
         /* Vulkan and the hardware number the modes alike. */
         (object_type(hk_rast_prim(cmd)) == AGX_OBJECT_TYPE_TRIANGLE
             ? dyn->rs.polygon_mode << 18 : 0) |
         (z_test && dyn->ds.depth.write_enable ? 0 : 1u << 21) |
         (s_test ? f->reference & 0xff : 0);
      memcpy(&record->stencil[face], &stencil, 4);
   }
}

void
hk_apple9_dispatch_prerast(struct hk_cmd_buffer *cmd, struct hk_shader *s,
                           struct agx_grid grid, struct agx_workgroup local)
{
   if (s->info.apple9.empty)
      return;

   struct stage_textures textures = {0};
   struct compute_key key;
   memset(&key, 0, sizeof(key));
   for (unsigned i = 0; i < ARRAY_SIZE(key.samplers); ++i)
      key.samplers[i].seamless_cube_map = true;

   const char *reason = read_descriptors(&cmd->state.gfx.descriptors, s,
                                         &textures, key.samplers);
   key.vertex = s->info.stage == MESA_SHADER_VERTEX;
   if (!reason && key.vertex)
      reason = fill_vertex_layout(cmd, s, &key.layout);
   if (reason) {
      unsupported(cmd, "%s: not supported on G15 yet", reason);
      return;
   }

   struct hk_apple9_variant *v = NULL;
   VkResult result =
      get_variant(hk_cmd_buffer_device(cmd), s, NULL, NULL, &key, &v);
   if (result != VK_SUCCESS) {
      vk_command_buffer_set_error(&cmd->vk, result);
      return;
   }
   if (v->stage.image_mask) {
      unsupported(cmd, "this image is not supported on G15 yet");
      return;
   }

   struct hk_apple9_compute_launch launch = {
      .bo = v->stage.bo,
      .profile = &v->profile,
   };
   for (unsigned i = 0; i < v->profile.resource_binding_count; ++i) {
      if (v->profile.resource_kind[i] == AGX_APPLE9_COMPUTE_RESOURCE_SHARED) {
         launch.addresses[i] = AGX_APPLE9_COMPUTE_SHARED_ROOT;
         continue;
      }
      launch.addresses[i] = buffer_address(
         cmd, &cmd->apple9_api_draw, cmd->apple9_draw_id,
         v->profile.resource_binding[i], key.vertex, &textures);
      if (!launch.addresses[i])
         return;
   }
   bind_textures(cmd, &v->stage, &textures, 2, &launch.textures,
                 &launch.samplers);
   if (v->stage.texture_mask && !launch.textures) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_DEVICE_MEMORY);
      return;
   }
   hk_apple9_launch(cmd, &cmd->current_cs.pre_gfx, &launch, grid, local);
}

/* Whether the shaders of any stage store. */
static bool
vertex_stages_store(struct hk_graphics_state *gfx)
{
   static const mesa_shader_stage stages[] = {
      MESA_SHADER_VERTEX, MESA_SHADER_TESS_CTRL, MESA_SHADER_TESS_EVAL,
      MESA_SHADER_GEOMETRY};
   for (unsigned i = 0; i < ARRAY_SIZE(stages); ++i) {
      if (!gfx->shaders[stages[i]])
         continue;
      hk_foreach_variant(gfx->shaders[stages[i]], shader) {
         if (shader->info.writes_memory)
            return true;
      }
   }
   return false;
}

/* Without attachments, the pipelines choose the number of samples. */
static void
set_free_samples(struct hk_cmd_buffer *cmd)
{
   struct hk_rendering_state *render = &cmd->state.gfx.render;
   const struct vk_dynamic_graphics_state *dyn =
      &cmd->vk.dynamic_graphics_state;
   const unsigned samples = MAX2(dyn->ms.rasterization_samples, 1);

   if (hk_rast_discard(cmd) ||
       samples == render->tilebuffer.nr_samples || render->depth_att.iview ||
       render->stencil_att.iview)
      return;
   for (unsigned rt = 0; rt < render->color_att_count; ++rt) {
      if (render->color_att[rt].iview)
         return;
   }

   /* The number is that of a whole render. */
   if (cmd->current_cs.gfx)
      hk_cmd_buffer_end_graphics(cmd);
   const VkRenderingInfo nothing = {0};
   render->tilebuffer.nr_samples = samples;
   hk_apple9_begin_rendering(cmd, &nothing, false);
}

struct draw_pass {
   const struct agx_apple9_render_stage *fragment;
   struct agx_apple9_render_pipeline pipeline;
   struct fragment_key key;
   /* The depth test fails for every fragment */
   bool never;
   bool query_only;
};

static void
emit_draw(struct hk_cmd_buffer *cmd, struct hk_cs *cs, uint16_t draw_id,
          struct agx_draw draw, bool prerast,
          const struct agx_apple9_render_stage *vertex,
          const struct stage_textures *vs_textures,
          const struct stage_textures *fs_textures,
          const struct draw_pass *pass)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   struct hk_graphics_state *gfx = &cmd->state.gfx;
   const struct vk_dynamic_graphics_state *dyn =
      &cmd->vk.dynamic_graphics_state;
   const struct agx_apple9_render_stage *fragment = pass->fragment;
   const enum mesa_prim prim = hk_rast_prim(cmd);
   const struct hk_shader *vs = hk_bound_hw_vs(gfx);
   const struct hk_shader *fs =
      gfx->shaders[MESA_SHADER_FRAGMENT] && !hk_rast_discard(cmd)
         ? hk_only_variant(gfx->shaders[MESA_SHADER_FRAGMENT])
         : NULL;
   const bool indirect = agx_is_indirect(draw.b);

   cs->apple9_writes_memory |=
      vs->info.writes_memory || (fs && fs->info.writes_memory) ||
      pass->key.query;

   struct agx_apple9_uniform_draw record;
   struct agx_apple9_render_pipeline pipeline = pass->pipeline;
   pipeline.viewports =
      set_viewport(cmd, cs, vertex->varyings.mask[VARYING_SLOT_VIEWPORT],
                   &record);
   record.flatshade_first =
      dyn->rs.provoking_vertex == VK_PROVOKING_VERTEX_MODE_FIRST_VERTEX_EXT;
   set_raster_state(cmd, cs, &record);
   /* An opaque draw removes what is behind it, so it has to write the whole
    * pixel. */
   record.reads_tile = fragment->reads_tile;
   /* It must not remove fragments whose shader stores, either. */
   const bool stores = (fs && fs->info.writes_memory) || pass->key.query;
   record.reads_tile |= stores || cs->apple9_keep_hidden;
   cs->apple9_keep_hidden |= stores;
   if (debug_get_bool_option("HK_G15_PRINT_JOBS", false)) {
      char line[256];
      const int n = snprintf(
         line, sizeof(line),
         "draw: vs %u (%u B) fs %u (%u B, scratch %u)%s%s%s%s%s%s z %s%u%s "
         "blend %u verts %u x %u\n",
         (unsigned)vertex->program_id, (unsigned)vertex->binary_size,
         (unsigned)fragment->program_id, (unsigned)fragment->binary_size,
         fragment->scratch_size, fs && fs->info.writes_memory ? " stores" : "",
         fs && fs->info.fs_early_tests ? " early" : "",
         fs && fs->info.fs_kills ? " kills" : "",
         pass->key.own_z ? " own_z" : "", pass->key.late_zs ? " late_zs" : "",
         record.reads_tile ? " reads_tile" : "",
         gfx->render.depth_att.iview && dyn->ds.depth.test_enable ? "" : "off ",
         dyn->ds.depth.compare_op, dyn->ds.depth.write_enable ? " write" : "",
         dyn->cb.attachments[0].blend_enable, indirect ? 0 : draw.b.count[0],
         indirect ? 0 : draw.b.count[1]);
      char *log = realloc(cs->apple9_log, cs->apple9_log_size + n + 1);
      if (log) {
         memcpy(log + cs->apple9_log_size, line, n + 1);
         cs->apple9_log = log;
         cs->apple9_log_size += n;
      }
   }
   if (pass->query_only) {
      /* The draw after this one writes depth and stencil. */
      for (unsigned face = 0; face < 2; ++face) {
         struct agx_fragment_stencil_packed packed;
         memcpy(&packed, &record.stencil[face], sizeof(packed));
         agx_unpack(NULL, &packed, FRAGMENT_STENCIL, stencil);
         stencil.depth_pass = stencil.depth_fail = stencil.stencil_fail =
            AGX_STENCIL_OP_KEEP;
         agx_pack(&packed, FRAGMENT_STENCIL, cfg) {
            cfg = stencil;
         }
         memcpy(&record.stencil[face], &packed, sizeof(packed));
         record.depth_face[face] |= 1u << 21;
      }
   }
   if (pass->never) {
      /* The hardware drops these draws, whatever the shader does. Let all
       * pass instead, without an effect but that of a failed depth test. */
      for (unsigned face = 0; face < 2; ++face) {
         struct agx_fragment_stencil_packed packed;
         static_assert(sizeof(packed) == sizeof(record.stencil[face]), "word");
         memcpy(&packed, &record.stencil[face], sizeof(packed));
         agx_unpack(NULL, &packed, FRAGMENT_STENCIL, stencil);
         stencil.depth_pass = stencil.depth_fail;
         agx_pack(&packed, FRAGMENT_STENCIL, cfg) {
            cfg = stencil;
         }
         memcpy(&record.stencil[face], &packed, sizeof(packed));
         record.depth_face[face] |= VK_COMPARE_OP_ALWAYS << 24 | 1u << 21;
      }
   }
   for (unsigned rt = 0; rt < pass->key.nr_targets; ++rt) {
      if (pass->key.blend[rt].format != PIPE_FORMAT_NONE)
         record.reads_tile |= pass->key.blend[rt].colormask != 0xf ||
                              !fs || !(fs->info.fs_colors & BITFIELD_BIT(rt));
   }
   record.uses_discard = fragment->uses_discard;
   record.writes_depth = fragment->writes_depth;
   record.disable_tri_merging = fragment->disable_tri_merging;

   if (!bind_buffers(cmd, &draw, draw_id, vertex, vs_textures, 0, &record) ||
       !bind_buffers(cmd, &draw, draw_id, fragment, fs_textures, 1, &record))
      return;
   bind_textures(cmd, vertex, vs_textures, 0, &record.texture_table[0],
                 &record.sampler_table[0]);
   bind_textures(cmd, fragment, fs_textures, 1, &record.texture_table[1],
                 &record.sampler_table[1]);

   pipeline.samples = gfx->render.tilebuffer.nr_samples;
   /* sRGB targets are converted in the shader. */
   for (unsigned rt = 0; rt < pass->key.nr_targets; ++rt) {
      const struct hk_image_view *view = gfx->render.color_att[rt].iview;
      pipeline.color_formats[rt] = tile_format(target_format(gfx, rt));
      if (view)
         pipeline.color_targets[rt] = hk_image_base_address(view_image(view), 0);
   }
   pipeline.flatshade_first = record.flatshade_first;
   pipeline.primitive = hw_primitive(prim);

   const unsigned count = indirect ? 0 : draw.b.count[0];
   const unsigned instances = indirect ? 0 : draw.b.count[1];
   if (draw.indexed && prerast) {
      const unsigned size = agx_index_size_to_B(draw.index_size);
      pipeline.index_size = size;
      pipeline.index_buffer = draw.index_buffer + (uint64_t)draw.start * size;
      pipeline.index_extent = draw.index_buffer_range_B;
      pipeline.primitive_restart = draw.restart;
      pipeline.restart_index = draw.restart ? u_uintN_max(size * 8) : 0;
   } else if (draw.indexed) {
      const struct hk_index_buffer_state *index = &gfx->index;
      const unsigned size = agx_index_size_to_B(index->size);
      const uint64_t start = indirect ? 0 : (uint64_t)draw.start * size;
      pipeline.index_size = size;
      if (start < index->buffer.range) {
         pipeline.index_buffer = index->buffer.addr + start;
         pipeline.index_extent =
            indirect ? index->buffer.range
                     : MIN2(index->buffer.range - start, (uint64_t)count * size);
      } else {
         /* Every index reads zero, also in a missing index buffer. The hardware
          * takes care of that behind the first word. */
         struct agx_ptr zero =
            agx_pool_alloc_aligned(&cmd->apple9_pool, 4, 4);
         if (!zero.cpu) {
            vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_DEVICE_MEMORY);
            return;
         }
         memset(zero.cpu, 0, 4);
         pipeline.index_buffer = zero.gpu;
         pipeline.index_extent = 4;
      }
      pipeline.primitive_restart = draw.restart;
      pipeline.restart_index = draw.restart ? index->restart : 0;
   }

   if (!agx_apple9_prepare_draw(
          &dev->dev, &cmd->apple9_pool, &cmd->apple9_context_pool, &pipeline,
          &record, cmd->apple9_has_previous ? &cmd->apple9_previous : NULL)) {
      const struct agx_apple9_render_stage *refused =
         !agx_g15_graphics_stage_allowed(vertex, false)     ? vertex
         : !agx_g15_graphics_stage_allowed(fragment, true) ? fragment
                                                            : NULL;
      if (refused)
         unsupported(cmd,
                     "%s shader outside what is proven on G15 (%u bytes of "
                     "scratch, %u of preamble, %u resources, stores %#x)",
                     refused == vertex ? "vertex" : "fragment",
                     refused->scratch_size, refused->preamble_size,
                     refused->resource_count, refused->resource_write_mask);
      else
         unsupported(cmd, "draw state outside what is proven on G15");
      return;
   }
   cmd->apple9_previous = record;
   cmd->apple9_has_previous = true;
   pipeline.ppp = record.ppp;
   pipeline.vertex_launch = record.launch[0] / 0x40;
   /* Native vertex launch configuration, not an address. */
   pipeline.pipeline_word = 0x01000000;

   hk_ensure_cs_has_space(cmd, cs, 0x200);
   uint8_t *start = cs->current;
   uint8_t *end =
      indirect ? agx_apple9_emit_indirect_draw(start, &pipeline, draw.b.ptr)
               : agx_apple9_emit_direct_draw(
                    start, &pipeline, count, instances,
                    draw.indexed ? draw.index_bias : draw.start);
   if (dev->dev.apple9_trace) {
      fprintf(stderr, "APPLE9_VDM bytes=");
      for (const uint8_t *p = start; p < end; ++p)
         fprintf(stderr, "%02x", *p);
      fprintf(stderr, "\n");
   }

   /* Stay at the terminator, see hk_apple9_init_vdm. */
   cs->current = end - sizeof(uint32_t);
   cs->stats.calls++;
   cs->stats.cmds++;
   cs->apple9_prims +=
      u_decomposed_prims_for_vertices(prim, count) *
      (uint64_t)instances;
   /* An unknown number: as for a large draw. */
   if (indirect)
      cs->apple9_prims += dev->dev.g15_long_list_prims + 1;
}

void
hk_apple9_draw(struct hk_cmd_buffer *cmd, unsigned draw_id,
               struct agx_draw draw)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   struct hk_graphics_state *gfx = &cmd->state.gfx;
   struct hk_descriptor_state *desc = &gfx->descriptors;
   const struct vk_dynamic_graphics_state *dyn =
      &cmd->vk.dynamic_graphics_state;

   if (!gfx->shaders[MESA_SHADER_VERTEX]) {
      unsupported(cmd, "pipeline without a vertex shader on G15");
      return;
   }
   set_free_samples(cmd);
   const bool prerast = hk_apple9_needs_prerast(cmd, draw);
   const enum mesa_prim prim = hk_rast_prim(cmd);
   struct hk_shader *vs = hk_bound_hw_vs(gfx);
   struct hk_shader *fs =
      gfx->shaders[MESA_SHADER_FRAGMENT] && !hk_rast_discard(cmd)
         ? hk_only_variant(gfx->shaders[MESA_SHADER_FRAGMENT])
         : NULL;

   /* Nothing of it is visible: queries are refused where they begin. */
   const bool stores = vertex_stages_store(gfx);
   bool counts_prims = false;
   for (unsigned i = 0; i < ARRAY_SIZE(gfx->prims_query); ++i)
      counts_prims |= gfx->prims_query[i] != 0;
   if (!cmd->in_meta)
      hk_apple9_count_input(cmd, draw);
   if (hk_rast_discard(cmd) && !cmd->state.gfx.xfb_enabled &&
       !stores &&
       !(prerast && (desc->root.draw.pipeline_stats_flags || counts_prims)))
      return;

   const char *reason = unsupported_state(cmd, &draw);
   if (reason) {
      unsupported(cmd, "%s: not supported on G15 yet", reason);
      return;
   }

   /* No primitive, and the vertex shader has no side effects. */
   const enum agx_object_type object = object_type(prim);
   if (!agx_is_indirect(draw.b) && !stores && !prerast &&
       draw.b.count[0] < (object == AGX_OBJECT_TYPE_TRIANGLE ? 3
                          : object == AGX_OBJECT_TYPE_LINE   ? 2
                                                             : 1))
      return;

   struct vertex_key vs_key;
   struct stage_textures vs_textures = {0}, fs_textures = {0};
   /* A draw for an occlusion query may come before the one of the application,
    * see count_samples(). */
   struct draw_pass passes[2];
   unsigned nr_passes = 0;
   struct fragment_key fs_key;
   memset(&fs_key, 0, sizeof(fs_key));
   reason = fill_vertex_key(cmd, vs, fs, &vs_key);
   if (!reason)
      reason = read_descriptors(&gfx->descriptors, vs, &vs_textures, vs_key.samplers);
   if (!reason && fs)
      reason = read_descriptors(&gfx->descriptors, fs, &fs_textures, fs_key.samplers);
   if (!reason && prerast) {
      /* This writes to the root table. */
      struct agx_apple9_vertex_layout layout = {0};
      reason = fill_vertex_layout(cmd, hk_bound_sw_vs(gfx), &layout);
   }
   if (reason) {
      unsupported(cmd, "%s: not supported on G15 yet", reason);
      return;
   }
   const struct agx_apple9_render_stage *vertex;
   struct hk_apple9_variant *v = NULL;
   VkResult result = get_variant(dev, vs, &vs_key, NULL, NULL, &v);
   if (result != VK_SUCCESS) {
      vk_command_buffer_set_error(&cmd->vk, result);
      return;
   }
   vertex = &v->stage;
   fs_key.varyings = vertex->varyings;
   fs_key.nr_targets = MAX2(gfx->render.color_att_count, 1);
   for (unsigned rt = 0; rt < fs_key.nr_targets; ++rt)
      fill_blend(dyn, &fs_key.blend[rt], rt, target_format(gfx, rt),
                 gfx->render.tilebuffer.nr_samples);

   const enum agx_visibility_mode query =
      hk_rast_discard(cmd) ? AGX_VISIBILITY_MODE_NONE
                                        : gfx->occlusion.mode;
   bool split = false;
   if (query) {
      split = fs_key.blend[0].disabled_samples ||
              fs_key.blend[0].alpha_to_coverage ||
              (fs && (fs->info.fs_kills || fs->info.writes_memory));
      if (fs && fs->info.fs_writes_zs && !fs->info.fs_early_tests) {
         unsupported(cmd, "occlusion query of a shader that writes depth or "
                          "stencil: not supported on G15 yet");
         return;
      }
      if (split && !prerast && vs->info.writes_memory) {
         unsupported(cmd, "occlusion query of a vertex shader that stores and "
                          "a fragment shader that discards: not supported on "
                          "G15 yet");
         return;
      }
   }
   if (split) {
      struct draw_pass *pass = &passes[nr_passes++];
      memset(pass, 0, sizeof(*pass));
      pass->key = fs_key;
      pass->query_only = true;
      for (unsigned rt = 0; rt < fs_key.nr_targets; ++rt) {
         pass->key.blend[rt].colormask = 0;
         pass->key.blend[rt].disabled_samples = 0;
      }
      pass->key.query = query;
      pass->key.query_only = true;
      pass->key.query_samples = dyn->ms.sample_mask;
   }
   {
      struct draw_pass *pass = &passes[nr_passes++];
      memset(pass, 0, sizeof(*pass));
      pass->key = fs_key;
      pass->key.late_zs = fs && reads_written_zs(gfx, dyn, &fs_textures);
      pass->key.own_z = own_z(gfx, dyn, fs);
      pass->key.count_invocations =
         fs && (gfx->descriptors.root.draw.pipeline_stats_flags &
                VK_QUERY_PIPELINE_STATISTIC_FRAGMENT_SHADER_INVOCATIONS_BIT);
      pass->never = pass->key.own_z && never_passes(gfx, dyn);
      for (unsigned rt = 0; pass->never && rt < fs_key.nr_targets; ++rt)
         pass->key.blend[rt].colormask = 0;
      if (query && !split) {
         pass->key.query = query;
         pass->key.query_samples = 0xff;
      }
   }
   for (unsigned i = 0; i < nr_passes; ++i) {
      struct draw_pass *pass = &passes[i];
      if (fs) {
         result = get_variant(dev, fs, NULL, &pass->key, NULL, &v);
         pass->fragment = v ? &v->stage : NULL;
      } else if (pass->key.query || pass->key.blend[0].disabled_samples) {
         /* Counts samples or removes those outside of the sample mask. */
         result = get_internal(dev, PROGRAM_EMPTY_FS, NULL, NULL, &pass->key,
                               &pass->fragment);
      } else {
         /* A tile program without targets is an empty shader. */
         struct agx_apple9_tile_key empty;
         memset(&empty, 0, sizeof(empty));
         empty.samples = gfx->render.tilebuffer.nr_samples;
         empty.count = fs_key.nr_targets;
         for (unsigned rt = 0; rt < empty.count; ++rt)
            empty.formats[rt] = fs_key.blend[rt].format;
         result = get_internal(dev, PROGRAM_TILE_FS, &empty, &vertex->varyings,
                               NULL, &pass->fragment);
      }
      if (result != VK_SUCCESS) {
         vk_command_buffer_set_error(&cmd->vk, result);
         return;
      }
      if (gfx->shaders[MESA_SHADER_GEOMETRY] &&
          gfx->shaders[MESA_SHADER_GEOMETRY]->is_passthrough &&
          pass->fragment->reads_primitive_id) {
         /* The rasterizer would count the primitives of an instance. */
         unsupported(cmd, "gl_PrimitiveID in a fragment shader with transform "
                          "feedback, adjacency or a fan: not supported on G15 "
                          "yet");
         return;
      }
      if (!agx_apple9_link_render_pipeline(&pass->pipeline, *vertex,
                                           *pass->fragment)) {
         unsupported(cmd, "Apple9 shaders do not link");
         return;
      }
   }

   struct hk_cs *cs = hk_cmd_buffer_get_cs(cmd, false /* compute */);
   if (cs && dyn->rs.depth_bias.enable &&
       !u_tristate_set(&cs->cr.dbias_is_int, depth_bias_is_int(cmd))) {
      perf_debug(cmd, "Splitting control stream due to depth bias");
      hk_cmd_buffer_end_graphics(cmd);
      cs = hk_cmd_buffer_get_cs(cmd, false /* compute */);
      if (cs)
         u_tristate_set(&cs->cr.dbias_is_int, depth_bias_is_int(cmd));
   }
   if (!cs) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_DEVICE_MEMORY);
      return;
   }

   if (desc->push_dirty)
      hk_cmd_buffer_flush_push_descriptors(cmd, desc);
   if (desc->root_dirty || !gfx->root) {
      gfx->root = hk_cmd_buffer_upload_root(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS);
      desc->root_dirty = false;
   }

   if (prerast) {
      cmd->apple9_api_draw = draw;
      cmd->apple9_draw_id = draw_id;
      draw = hk_apple9_launch_prerast(cmd, draw);
      if (!agx_is_indirect(draw.b) && (!draw.b.count[0] || !draw.b.count[1]))
         return;
      if (vk_command_buffer_get_record_result(&cmd->vk) != VK_SUCCESS)
         return;
      /* The compute shaders had all other side effects. Transform feedback is
       * written by the hardware vertex shader. */
      if (hk_rast_discard(cmd) && !vs->info.writes_memory)
         return;
   }
   for (unsigned i = 0; i < nr_passes; ++i)
      emit_draw(cmd, cs, draw_id, draw, prerast, vertex, &vs_textures,
                &fs_textures, &passes[i]);
}

/*
 * Submission
 */
void
hk_apple9_fill_render(struct hk_device *dev, const struct hk_cs *cs,
                      struct drm_asahi_cmd_render *c,
                      struct drm_asahi_attachment att[HK_MAX_RTS + 3],
                      unsigned *att_count)
{
   memset(c, 0, sizeof(*c));
   c->vdm_ctrl_stream_base = cs->addr;
   c->ppp_ctrl = 0x202;
   c->width_px = cs->cr.width;
   c->height_px = cs->cr.height;
   c->layers = cs->cr.layers;
   c->isp_bgobjvals = cs->cr.isp_bgobjvals;

   *att_count = 0;
   for (unsigned rt = 0; rt < ARRAY_SIZE(cs->apple9_color); ++rt) {
      if (cs->apple9_color[rt].size)
         att[(*att_count)++] = cs->apple9_color[rt];
   }
   /* The kernel compares the first one with the size of the render. The order
    * has no other meaning. */
   const uint64_t whole =
      agx_g15_graphics_target_stride(cs->cr.width) * cs->cr.height;
   for (unsigned i = 1; i < *att_count; ++i) {
      if (att[i].size > att[0].size)
         SWAP(att[0], att[i]);
   }
   if (!*att_count || att[0].size < whole) {
      if (*att_count)
         att[*att_count] = att[0];
      ++*att_count;
      att[0] = (struct drm_asahi_attachment){
         .pointer = no_target_address(dev),
         .size = whole,
      };
   }
   if (cs->cr.depth.buffer || cs->cr.stencil.buffer) {
      agx_pack(&c->isp_zls_pixels, CR_ISP_ZLS_PIXELS, cfg) {
         cfg.x = cs->cr.width;
         cfg.y = cs->cr.height;
      }
   }
   if (cs->cr.depth.buffer) {
      c->isp_bgobjdepth = cs->cr.isp_bgobjdepth;
      c->depth.base = cs->cr.depth.buffer;
      c->depth.stride = cs->cr.depth.stride;
      att[(*att_count)++] = cs->apple9_depth;
   }
   if (cs->cr.stencil.buffer) {
      c->stencil.base = cs->cr.stencil.buffer;
      c->stencil.stride = cs->cr.stencil.stride;
      att[(*att_count)++] = cs->apple9_stencil;
   }
   if (cs->cr.dbias_is_int == U_TRISTATE_YES)
      c->flags |= DRM_ASAHI_RENDER_DBIAS_IS_INT;
   memcpy(&c->zls_ctrl, &cs->cr.zls_control, sizeof(c->zls_ctrl));

   agx_tilebuffer_set_drm_cmd(c, &cs->tib);
   c->samples = cs->tib.nr_samples;
   c->sample_size_B = cs->tib.sample_size_B;
   c->ppp_multisamplectl = hk_default_sample_positions(c->samples);

   const float tan_60 = 1.732051f;
   c->isp_merge_upper_x = fui(tan_60 / cs->cr.width);
   c->isp_merge_upper_y = fui(tan_60 / cs->cr.height);

   c->bg.usc = cs->cr.bg.main.usc;
   c->eot.usc = cs->cr.eot.main.usc;
   c->partial_bg.usc = cs->cr.bg.partial.usc;
   c->partial_eot.usc = cs->cr.eot.partial.usc;

   c->isp_scissor_base = cs->uploaded_scissor;
   c->isp_dbias_base = cs->uploaded_zbias;

   c->ts_frag.end.handle = cs->timestamp.end.handle;
   c->ts_frag.end.offset = cs->timestamp.end.offset_B;

   if (cs->cr.process_empty_tiles)
      c->flags |= DRM_ASAHI_RENDER_PROCESS_EMPTY_TILES;
   if (dev->dev.debug & AGX_DBG_NOCLUSTER)
      c->flags |= DRM_ASAHI_RENDER_NO_VERTEX_CLUSTERING;
   /* As the OpenGL driver: lists that can grow past what the fragment pass
    * reads without help. */
   if (cs->stats.cmds > 1 || cs->apple9_prims > dev->dev.g15_long_list_prims)
      c->flags |= DRM_ASAHI_RENDER_G15_LONG_LISTS;
}

static struct drm_asahi_attachment
attachment(const struct hk_image_view *view, unsigned plane)
{
   if (!view)
      return (struct drm_asahi_attachment){0};
   const struct ail_layout *layout = &view_image(view)->planes[plane].layout;
   return (struct drm_asahi_attachment){
      .pointer = hk_image_base_address(view_image(view), plane),
      .size = layout->size_B,
   };
}

/* The images outlive the command buffer, the views may not. */
void
hk_apple9_set_attachments(struct hk_cs *cs,
                          const struct hk_rendering_state *render)
{
   for (unsigned rt = 0; rt < render->color_att_count; ++rt)
      cs->apple9_color[rt] = attachment(render->color_att[rt].iview, 0);
   cs->apple9_depth = attachment(render->depth_att.iview, 0);
   if (render->stencil_att.iview)
      cs->apple9_stencil = attachment(render->stencil_att.iview,
                                      stencil_plane(render->stencil_att.iview));
}

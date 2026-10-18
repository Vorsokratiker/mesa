/* SPDX-License-Identifier: MIT */
#include "agx_compile_apple9.h"
#include "compiler/nir/nir_builder.h"
#include "gallium/drivers/asahi/agx_apple9.h"
#include <stdio.h>
#include <stdlib.h>

int
main(int argc, char **argv)
{
   if (argc != 2)
      return 2;
   glsl_type_singleton_init_or_ref();
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "fs_progress");
   b.shader->info.io_lowered = true;
   b.shader->info.num_ssbos = 1;
   nir_def *bary = nir_load_barycentric_pixel(&b, 32,
                                             .interp_mode = INTERP_MODE_SMOOTH);
   nir_def *index = nir_load_interpolated_input(
      &b, 1, 32, bary, nir_imm_int(&b, 0),
      .io_semantics = {.location = VARYING_SLOT_VAR0, .num_slots = 1},
      .dest_type = nir_type_float32);
   nir_def *pixel = nir_load_pixel_coord(&b);
   nir_push_if(&b, nir_iand(&b,
      nir_ieq_imm(&b, nir_channel(&b, pixel, 0), 34),
      nir_ieq_imm(&b, nir_channel(&b, pixel, 1), 34)));
   nir_def *offset = nir_ishl_imm(&b, nir_f2u32(&b,
                                 nir_fadd_imm(&b, index, 0.5f)), 2);
   nir_store_ssbo(&b, nir_imm_int(&b, 1), nir_imm_int(&b, 0), offset,
                  .write_mask = 1, .align_mul = 4);
   nir_pop_if(&b, NULL);
   nir_def *colour = nir_load_interpolated_input(
      &b, 4, 32, bary, nir_imm_int(&b, 0),
      .io_semantics = {.location = VARYING_SLOT_VAR1, .num_slots = 1},
      .dest_type = nir_type_float32);
   nir_store_output(&b, colour, nir_imm_int(&b, 0),
      .write_mask = 15, .src_type = nir_type_float32,
      .io_semantics = {.location = FRAG_RESULT_DATA0, .num_slots = 1});
   nir_shader_gather_info(b.shader, nir_shader_get_entrypoint(b.shader));
   nir_validate_shader(b.shader, "FS progress fixture");
   struct agx_shader_part compiled = {0};
   const char *reason = NULL;
   bool ok = agx_compile_apple9_fragment(b.shader, &compiled, &reason);
   if (!ok) {
      fprintf(stderr, "FS_PROGRESS_COMPILE_FAIL %s\n", reason);
   } else {
      FILE *file = fopen(argv[1], "wb");
      ok = file && fwrite(compiled.binary, 1, compiled.info.binary_size, file) ==
                   compiled.info.binary_size;
      if (file) ok = fclose(file) == 0 && ok;
      const struct agx_shader_info *i = &compiled.info;
      printf("FS_PROGRESS_COMPILED bytes=%u scratch=%u resources=%u ssbo=%#x writes=%#x binding0=%u publication=%u preamble=%u merge_disabled=%u\n",
         i->binary_size, i->scratch_size, i->apple9_resource_count,
         i->apple9_resource_ssbo_mask, i->apple9_resource_write_mask,
         i->apple9_resource_binding[0], i->apple9_publication_count,
         i->apple9_preamble_size, i->disable_tri_merging);
      struct agx_apple9_render_stage stage = {
         .binary = compiled.binary, .binary_size = i->binary_size,
         .publication_count_valid = true,
         .publication_count = i->apple9_publication_count,
         .preamble_size = i->apple9_preamble_size,
         .scratch_size = i->scratch_size,
         .render_targets = 1, .varying_components = 5,
         .resource_count = i->apple9_resource_count,
         .resource_ssbo_mask = i->apple9_resource_ssbo_mask,
         .resource_write_mask = i->apple9_resource_write_mask,
      };
      memcpy(stage.resource_binding, i->apple9_resource_binding,
             sizeof(stage.resource_binding));
      unsetenv("ASAHI_G15_FS_PROGRESS");
      bool gates = !agx_g15_graphics_stage_allowed(&stage, true);
      setenv("ASAHI_G15_ALLOW", "all", 1);
      gates &= !agx_g15_graphics_stage_allowed(&stage, true);
      setenv("ASAHI_G15_FS_PROGRESS", "1", 1);
      gates &= agx_g15_graphics_stage_allowed(&stage, true) &&
               stage.resource_ssbo_mask == 1 && stage.resource_write_mask == 1;
      /* The GLSL frontend introduces a UBO at API binding zero as well.
       * Resource masks index compact table slots, not API binding numbers. */
      struct agx_apple9_render_stage with_ubo = stage;
      with_ubo.resource_count = 2;
      with_ubo.resource_binding[1] = 0;
      with_ubo.resource_ssbo_mask = with_ubo.resource_write_mask = 2;
      gates &= agx_g15_graphics_stage_allowed(&with_ubo, true) &&
               with_ubo.resource_ssbo_mask == 2 && with_ubo.resource_write_mask == 2;
      with_ubo.resource_binding[1] = 1;
      gates &= !agx_g15_graphics_stage_allowed(&with_ubo, true);
      with_ubo.resource_binding[1] = 0;
      with_ubo.resource_write_mask = 3;
      gates &= !agx_g15_graphics_stage_allowed(&with_ubo, true);
      stage.resource_binding[0] = 1;
      gates &= !agx_g15_graphics_stage_allowed(&stage, true);
      stage.resource_binding[0] = 0;
      stage.resource_write_mask = 3;
      gates &= !agx_g15_graphics_stage_allowed(&stage, true);
      stage.resource_write_mask = 1;
      stage.resource_ssbo_mask = 3;
      gates &= !agx_g15_graphics_stage_allowed(&stage, true);
      stage.resource_ssbo_mask = 1;
      stage.image_mask = 1;
      gates &= !agx_g15_graphics_stage_allowed(&stage, true);
      stage.image_mask = 0;
      gates &= !agx_g15_graphics_stage_allowed(&stage, false);
      setenv("ASAHI_G15_FS_PROGRESS", "0", 1);
      gates &= !agx_g15_graphics_stage_allowed(&stage, true);
      printf("FS_PROGRESS_GATES %s default_off=1 allow_all_off=1 diagnostic_on=1 bad_binding_off=1 extra_write_off=1 extra_ssbo_off=1 images_off=1 vertex_off=1 explicit_zero_off=1 metadata_preserved=1 frontend_ubo_on=1 compact_bad_binding_off=1 ubo_write_off=1\n",
             gates ? "PASS" : "FAIL");
      ok = ok && gates;
      ok = ok && !i->scratch_size && i->apple9_resource_ssbo_mask == 1 &&
           i->apple9_resource_write_mask == 1 && i->apple9_resource_binding[0] == 0;
   }
   free(compiled.binary);
   ralloc_free(b.shader);
   glsl_type_singleton_decref();
   return ok ? 0 : 1;
}

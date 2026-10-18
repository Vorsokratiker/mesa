/* SPDX-License-Identifier: MIT */
#include "agx_compile_apple9.h"
#include "compiler/nir/nir_builder.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static bool
write_binary(const char *path, const struct agx_shader_part *compiled)
{
   FILE *file = fopen(path, "wb");
   if (!file)
      return false;
   bool ok = fwrite(compiled->binary, 1, compiled->info.binary_size, file) ==
             compiled->info.binary_size;
   return fclose(file) == 0 && ok;
}

static bool
write_metadata(const char *path, const struct agx_shader_info *info,
               const struct agx_apple9_compute_profile *profile, const char *fixture)
{
   FILE *file = fopen(path, "w");
   if (!file)
      return false;
   fprintf(file,
           "{\n  \"schema\": \"g15-compiled-runtime-fixture-raw-v1\",\n"
           "  \"target_execution\": false,\n"
           "  \"fixture\": {\"name\": \"%s\", \"stage\": \"compute\", "
           "\"local_size\": [1,1,1], \"num_ssbos\": 1, \"binding\": 0, "
           "\"align_mul\": 4, \"output_offset_bytes\": 64},\n"
           "  \"info\": {\"binary_size\": %u, \"main_size\": %u, "
           "\"nr_gprs\": %u, \"scratch_size\": %u, \"local_size\": %u, "
           "\"workgroup_size\": [%u,%u,%u], \"apple9_publication_count\": %u, "
           "\"apple9_preamble_offset\": %u, \"apple9_preamble_size\": %u},\n"
           "  \"profile\": {\"abi\": %u, \"resource_binding_count\": %u,\n",
           fixture, info->binary_size, info->main_size, (unsigned)info->nr_gprs,
           info->scratch_size, (unsigned)info->local_size,
           (unsigned)info->workgroup_size[0], (unsigned)info->workgroup_size[1],
           (unsigned)info->workgroup_size[2],
           (unsigned)info->apple9_publication_count, info->apple9_preamble_offset,
           info->apple9_preamble_size, (unsigned)profile->abi,
           (unsigned)profile->resource_binding_count);
   fprintf(file, "    \"resource_binding\": [");
   for (unsigned i = 0; i < profile->resource_binding_count; ++i)
      fprintf(file, "%s%u", i ? "," : "", (unsigned)profile->resource_binding[i]);
   fprintf(file, "], \"resource_kind\": [");
   for (unsigned i = 0; i < profile->resource_binding_count; ++i)
      fprintf(file, "%s%u", i ? "," : "", (unsigned)profile->resource_kind[i]);
   fprintf(file,
           "], \"resource_read_mask\": %u, \"resource_write_mask\": %u, "
           "\"writes_global\": %s, \"variable_local_size\": %s, "
           "\"local_size\": [%u,%u,%u], "
           "\"required_threadgroup_memory_bytes\": %u, \"scratch_size\": %u, "
           "\"preamble_offset\": %u, \"preamble_size\": %u, "
           "\"atomic_frame_size\": %u, \"publication_count\": %u}\n}\n",
           profile->resource_read_mask, profile->resource_write_mask,
           profile->writes_global ? "true" : "false",
           profile->variable_local_size ? "true" : "false",
           profile->local_size[0], profile->local_size[1], profile->local_size[2],
           profile->required_threadgroup_memory_bytes, profile->scratch_size,
           profile->preamble_offset, profile->preamble_size,
           (unsigned)profile->atomic_frame_size,
           (unsigned)profile->publication_count);
   bool ok = !ferror(file);
   return fclose(file) == 0 && ok;
}

static void
build_vector(nir_builder *b)
{
   nir_def *input = nir_load_ssbo(b, 4, 32, nir_imm_int(b, 0),
                                  nir_imm_int(b, 0), .align_mul = 4);
   nir_def *value = nir_iadd_imm(b, nir_imul_imm(b, input, 3), 7);
   nir_store_ssbo(b, value, nir_imm_int(b, 0), nir_imm_int(b, 64),
                  .write_mask = 15, .align_mul = 4);
}

static void
build_branch_loop(nir_builder *b)
{
   nir_def *binding = nir_imm_int(b, 0);
   nir_def *limit = nir_umin(b, nir_load_ssbo(b, 1, 32, binding,
      nir_imm_int(b, 0), .align_mul = 4), nir_imm_int(b, 8));
   nir_def *selector = nir_load_ssbo(b, 1, 32, binding,
      nir_imm_int(b, 4), .align_mul = 4);
   nir_def *seed = nir_load_ssbo(b, 1, 32, binding,
      nir_imm_int(b, 8), .align_mul = 4);
   nir_variable *index = nir_local_variable_create(b->impl, glsl_uint_type(), "i");
   nir_variable *sum = nir_local_variable_create(b->impl, glsl_uint_type(), "sum");
   nir_store_var(b, index, nir_imm_int(b, 0), 1);
   nir_store_var(b, sum, seed, 1);
   nir_loop *loop = nir_push_loop(b);
   loop->control = nir_loop_control_dont_unroll;
   nir_def *i = nir_load_var(b, index);
   nir_break_if(b, nir_uge(b, i, limit));
   nir_def *offset = nir_iadd_imm(b, nir_ishl_imm(b, i, 2), 16);
   nir_def *value = nir_load_ssbo(b, 1, 32, binding, offset, .align_mul = 4);
   nir_push_if(b, nir_ine_imm(b, nir_iand_imm(b, nir_ixor(b, value, selector), 1), 0));
   nir_store_var(b, sum, nir_iadd(b, nir_load_var(b, sum),
      nir_iadd_imm(b, nir_imul_imm(b, value, 3), 7)), 1);
   nir_store_ssbo(b, nir_imm_int(b, 1), binding, nir_imm_int(b, 72), .align_mul = 4);
   nir_push_else(b, NULL);
   nir_store_var(b, sum, nir_ixor(b, nir_load_var(b, sum),
      nir_iadd_imm(b, value, 0x9e3779b9)), 1);
   nir_store_ssbo(b, nir_imm_int(b, 2), binding, nir_imm_int(b, 72), .align_mul = 4);
   nir_pop_if(b, NULL);
   nir_store_var(b, index, nir_iadd_imm(b, i, 1), 1);
   nir_pop_loop(b, loop);
   nir_store_ssbo(b, nir_load_var(b, sum), binding,
                  nir_imm_int(b, 64), .align_mul = 4);
   nir_store_ssbo(b, nir_load_var(b, index), binding,
                  nir_imm_int(b, 68), .align_mul = 4);
}

int
main(int argc, char **argv)
{
   if (argc != 5 || (strcmp(argv[1], "vector") && strcmp(argv[1], "branch-loop")) ||
       !strcmp(argv[2], argv[3]) || !strcmp(argv[2], argv[4]) || !strcmp(argv[3], argv[4])) {
      fprintf(stderr, "usage: %s vector|branch-loop BODY.bin INPUT.nir METADATA.json\n", argv[0]);
      return EXIT_FAILURE;
   }
   glsl_type_singleton_init_or_ref();
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "apple9_runtime_%s", argv[1]);
   b.shader->info.workgroup_size[0] = 1;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   b.shader->info.workgroup_size_variable = false;
   b.shader->info.num_ssbos = 1;
   if (!strcmp(argv[1], "vector"))
      build_vector(&b);
   else
      build_branch_loop(&b);
   nir_validate_shader(b.shader, "authored runtime fixture input");
   FILE *file = fopen(argv[3], "w");
   bool ok = file != NULL;
   if (file) {
      nir_print_shader(b.shader, file);
      ok = !ferror(file);
      ok = fclose(file) == 0 && ok;
   }
   struct agx_shader_part compiled = {0};
   struct agx_apple9_compute_profile profile = {0};
   const char *reason = NULL;
   if (ok)
      ok = agx_compile_apple9_tiny(b.shader, &compiled, &profile, &reason);
   if (!ok)
      fprintf(stderr, "Apple9 fixture failed: %s\n", reason ? reason : "output file error");
   else
      ok = write_binary(argv[2], &compiled) &&
           write_metadata(argv[4], &compiled.info, &profile, argv[1]);
   free(compiled.binary);
   ralloc_free(b.shader);
   glsl_type_singleton_decref();
   return ok ? EXIT_SUCCESS : EXIT_FAILURE;
}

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
               const struct agx_apple9_compute_profile *profile)
{
   FILE *file = fopen(path, "w");
   if (!file)
      return false;
   fprintf(file,
           "{\n  \"schema\": \"g15-compiled-write1337-raw-v1\",\n"
           "  \"target_execution\": false,\n"
           "  \"fixture\": {\"stage\": \"compute\", \"local_size\": [1,1,1], "
           "\"num_ssbos\": 1, \"binding\": 0, \"offset_bytes\": 0, "
           "\"align_mul\": 4, \"value\": \"0x44a72000\"},\n"
           "  \"info\": {\"binary_size\": %u, \"main_size\": %u, "
           "\"nr_gprs\": %u, \"scratch_size\": %u, \"local_size\": %u, "
           "\"workgroup_size\": [%u,%u,%u], \"apple9_publication_count\": %u, "
           "\"apple9_preamble_offset\": %u, \"apple9_preamble_size\": %u},\n"
           "  \"profile\": {\"abi\": %u, \"resource_binding_count\": %u,\n",
           info->binary_size, info->main_size, (unsigned)info->nr_gprs,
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

int
main(int argc, char **argv)
{
   if (argc != 4 || !strcmp(argv[1], argv[2]) || !strcmp(argv[1], argv[3]) ||
       !strcmp(argv[2], argv[3])) {
      fprintf(stderr, "usage: %s OUTPUT.bin INPUT.nir METADATA.json\n", argv[0]);
      return EXIT_FAILURE;
   }
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "apple9_write1337");
   b.shader->info.workgroup_size[0] = 1;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   b.shader->info.workgroup_size_variable = false;
   b.shader->info.num_ssbos = 1;
   nir_store_ssbo(&b, nir_imm_intN_t(&b, UINT32_C(0x44a72000), 32),
                  nir_imm_int(&b, 0), nir_imm_int(&b, 0), .align_mul = 4);
   nir_validate_shader(b.shader, "authored write1337 input");
   FILE *nir_file = fopen(argv[2], "w");
   if (!nir_file) {
      perror(argv[2]);
      ralloc_free(b.shader);
      return EXIT_FAILURE;
   }
   nir_print_shader(b.shader, nir_file);
   bool nir_ok = !ferror(nir_file);
   if (fclose(nir_file) || !nir_ok) {
      perror(argv[2]);
      ralloc_free(b.shader);
      return EXIT_FAILURE;
   }
   struct agx_shader_part compiled = {0};
   struct agx_apple9_compute_profile profile = {0};
   const char *reason = NULL;
   bool ok = agx_compile_apple9_tiny(b.shader, &compiled, &profile, &reason);
   if (!ok)
      fprintf(stderr, "Apple9 compilation failed: %s\n", reason ? reason : "unknown");
   else
      ok = write_binary(argv[1], &compiled) &&
           write_metadata(argv[3], &compiled.info, &profile);
   free(compiled.binary);
   ralloc_free(b.shader);
   return ok ? EXIT_SUCCESS : EXIT_FAILURE;
}

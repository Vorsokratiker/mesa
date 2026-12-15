/*
 * Copyright 2023 Rose Hudson
 * Copyright 2022 Amazon.com, Inc. or its affiliates.
 * Copyright 2018 Intel Corporation
 * SPDX-License-Identifier: MIT
 */

#include <assert.h>
#include <stdio.h>

#include "asahi/compiler/agx_debug.h"
#include "compiler/shader_enums.h"
#define XXH_INLINE_ALL
#include "util/blob.h"
#include "util/build_id.h"
#include "util/disk_cache.h"
#include "util/mesa-blake3.h"
#include "util/xxhash.h"
#include "agx_bo.h"
#include "agx_device.h"
#include "agx_disk_cache.h"
#include "agx_state.h"

/* Flags that are allowed and do not disable the disk cache */
#define ALLOWED_FLAGS (AGX_DBG_NO16 | AGX_DBG_NOCOMPRESS)

/**
 * Compute a disk cache key for the given uncompiled shader and shader key.
 */
static void
agx_disk_cache_compute_key(struct disk_cache *cache,
                           const struct agx_uncompiled_shader *uncompiled,
                           const union asahi_shader_key *shader_key,
                           cache_key cache_key)
{
   uint8_t data[sizeof(uncompiled->nir_blake3) + sizeof(*shader_key)];
   int hash_size = sizeof(uncompiled->nir_blake3);
   int key_size;
   if (uncompiled->type == MESA_SHADER_VERTEX ||
       uncompiled->type == MESA_SHADER_TESS_EVAL)
      key_size = sizeof(shader_key->vs);
   else if (uncompiled->type == MESA_SHADER_FRAGMENT)
      key_size = sizeof(shader_key->fs);
   else
      key_size = 0;

   memcpy(data, uncompiled->nir_blake3, hash_size);

   if (key_size)
      memcpy(data + hash_size, shader_key, key_size);

   disk_cache_compute_key(cache, data, hash_size + key_size, cache_key);
}

static void
write_shader(struct blob *blob, const struct agx_compiled_shader *binary,
             bool is_root_gs)
{
   blob_write_bytes(blob, &binary->b.info, sizeof(binary->b.info));

   if (binary->b.info.binary_size) {
      blob_write_bytes(blob, binary->b.binary, binary->b.info.binary_size);
   }

   blob_write_bytes(blob, &binary->uvs, sizeof(binary->uvs));
   blob_write_bytes(blob, &binary->attrib_components_read,
                    sizeof(binary->attrib_components_read));
   blob_write_bytes(blob, &binary->epilog_key, sizeof(binary->epilog_key));
   blob_write_uint32(blob, binary->push_range_count);
   blob_write_bytes(blob, binary->push,
                    sizeof(binary->push[0]) * binary->push_range_count);

   if (is_root_gs) {
      blob_write_bytes(blob, &binary->gs, sizeof(binary->gs));
      write_shader(blob, binary->pre_gs, false);

      blob_write_uint8(blob, binary->gs_copy != NULL);
      if (binary->gs_copy)
         write_shader(blob, binary->gs_copy, false);

      blob_write_uint8(blob, binary->gs_count != NULL);
      if (binary->gs_count)
         write_shader(blob, binary->gs_count, false);
   }
}

static struct agx_compiled_shader *
read_shader(struct agx_screen *screen, struct blob_reader *blob,
            const struct agx_uncompiled_shader *uncompiled, bool is_root)
{
   struct agx_compiled_shader *binary = CALLOC_STRUCT(agx_compiled_shader);
   binary->stage = uncompiled->type;
   binary->so = uncompiled;

   blob_copy_bytes(blob, &binary->b.info, sizeof(binary->b.info));
   size_t size = binary->b.info.binary_size;

   if (uncompiled->type == MESA_SHADER_VERTEX ||
       uncompiled->type == MESA_SHADER_TESS_EVAL ||
       uncompiled->type == MESA_SHADER_FRAGMENT) {

      binary->b.binary = malloc(size);
      blob_copy_bytes(blob, binary->b.binary, size);

      if (size) {
         binary->bo = agx_bo_create(&screen->dev, size, 0,
                                    AGX_BO_EXEC | AGX_BO_LOW_VA, "Executable");
         memcpy(agx_bo_map(binary->bo), binary->b.binary, size);
      }
   } else if (size) {
      binary->bo = agx_bo_create(&screen->dev, size, 0,
                                 AGX_BO_EXEC | AGX_BO_LOW_VA, "Executable");
      blob_copy_bytes(blob, agx_bo_map(binary->bo), size);
   }

   blob_copy_bytes(blob, &binary->uvs, sizeof(binary->uvs));
   blob_copy_bytes(blob, &binary->attrib_components_read,
                   sizeof(binary->attrib_components_read));
   blob_copy_bytes(blob, &binary->epilog_key, sizeof(binary->epilog_key));
   binary->push_range_count = blob_read_uint32(blob);
   blob_copy_bytes(blob, binary->push,
                   sizeof(binary->push[0]) * binary->push_range_count);

   if (is_root && uncompiled->type == MESA_SHADER_GEOMETRY) {
      blob_copy_bytes(blob, &binary->gs, sizeof(binary->gs));
      binary->pre_gs = read_shader(screen, blob, uncompiled, false);

      if (blob_read_uint8(blob))
         binary->gs_copy = read_shader(screen, blob, uncompiled, false);

      if (blob_read_uint8(blob))
         binary->gs_count = read_shader(screen, blob, uncompiled, false);
   }

   return binary;
}

/**
 * Store the given compiled shader in the disk cache.
 *
 * This should only be called on newly compiled shaders.  No checking is
 * done to prevent repeated stores of the same shader.
 */
void
agx_disk_cache_store(struct disk_cache *cache,
                     const struct agx_uncompiled_shader *uncompiled,
                     const union asahi_shader_key *key,
                     const struct agx_compiled_shader *binary)
{
#ifdef ENABLE_SHADER_CACHE
   if (!cache)
      return;

   cache_key cache_key;
   agx_disk_cache_compute_key(cache, uncompiled, key, cache_key);

   struct blob blob;
   blob_init(&blob);

   write_shader(&blob, binary, uncompiled->type == MESA_SHADER_GEOMETRY);

   disk_cache_put(cache, cache_key, blob.data, blob.size, NULL);
   blob_finish(&blob);
#endif
}

/**
 * Search for a compiled shader in the disk cache.
 */
struct agx_compiled_shader *
agx_disk_cache_retrieve(struct agx_screen *screen,
                        const struct agx_uncompiled_shader *uncompiled,
                        const union asahi_shader_key *key)
{
#ifdef ENABLE_SHADER_CACHE
   struct disk_cache *cache = screen->disk_cache;
   if (!cache)
      return NULL;

   cache_key cache_key;
   agx_disk_cache_compute_key(cache, uncompiled, key, cache_key);

   size_t size;
   void *buffer = disk_cache_get(cache, cache_key, &size);
   if (!buffer)
      return NULL;

   struct blob_reader blob;
   blob_reader_init(&blob, buffer, size);

   struct agx_compiled_shader *binary =
      read_shader(screen, &blob, uncompiled, true);

   free(buffer);
   return binary;
#else
   return NULL;
#endif
}

#ifdef ENABLE_SHADER_CACHE
extern char **environ;

/* The key covers the early NIR and the compiler switches in the environment.
 * Returns false if a switch that prints during compilation is set.
 */
static bool
apple9_compute_key(struct disk_cache *cache,
                   const struct agx_uncompiled_shader *uncompiled,
                   cache_key cache_key)
{
   struct mesa_blake3 ctx;
   blake3_hash hash;
   uint64_t env = 0;

   for (char **e = environ; e && *e; ++e) {
      if (!strncmp(*e, "AGX_APPLE9_", 11) ||
          !strncmp(*e, "ASAHI_G15_PRINT_NIR=", 20) ||
          !strncmp(*e, "ASAHI_G15_REJECT_DEBUG=", 23))
         return false;
      /* Independent of the order of the variables. */
      if (!strncmp(*e, "ASAHI_G15_", 10))
         env += XXH64(*e, strlen(*e), 0);
   }

   _mesa_blake3_init(&ctx);
   _mesa_blake3_update(&ctx, "apple9-compute-1", 16);
   _mesa_blake3_update(&ctx, &env, sizeof(env));
   _mesa_blake3_update(&ctx, uncompiled->early_serialized_nir.data,
                       uncompiled->early_serialized_nir.size);
   _mesa_blake3_final(&ctx, hash);
   disk_cache_compute_key(cache, hash, sizeof(hash), cache_key);
   return true;
}
#endif

void
agx_disk_cache_store_apple9_compute(struct disk_cache *cache,
                                    const struct agx_uncompiled_shader *uncompiled,
                                    const struct agx_compiled_shader *binary)
{
#ifdef ENABLE_SHADER_CACHE
   cache_key key;
   if (!cache || binary->apple9_noop || !binary->b.binary ||
       !binary->b.info.binary_size ||
       !apple9_compute_key(cache, uncompiled, key))
      return;

   struct blob blob;
   blob_init(&blob);
   blob_write_bytes(&blob, &binary->b.info, sizeof(binary->b.info));
   blob_write_bytes(&blob, &binary->apple9_compute_profile,
                    sizeof(binary->apple9_compute_profile));
   blob_write_uint8(&blob, binary->apple9_has_variable_shared_mem);
   blob_write_bytes(&blob, binary->b.binary, binary->b.info.binary_size);
   if (!blob.out_of_memory)
      disk_cache_put(cache, key, blob.data, blob.size, NULL);
   blob_finish(&blob);
#endif
}

struct agx_compiled_shader *
agx_disk_cache_retrieve_apple9_compute(struct agx_screen *screen,
                                       const struct agx_uncompiled_shader *uncompiled)
{
#ifdef ENABLE_SHADER_CACHE
   struct disk_cache *cache = screen->disk_cache;
   cache_key key;
   if (!cache || !apple9_compute_key(cache, uncompiled, key))
      return NULL;

   size_t size;
   void *buffer = disk_cache_get(cache, key, &size);
   if (!buffer)
      return NULL;

   struct blob_reader blob;
   blob_reader_init(&blob, buffer, size);

   struct agx_compiled_shader *binary = CALLOC_STRUCT(agx_compiled_shader);
   blob_copy_bytes(&blob, &binary->b.info, sizeof(binary->b.info));
   blob_copy_bytes(&blob, &binary->apple9_compute_profile,
                   sizeof(binary->apple9_compute_profile));
   binary->apple9_has_variable_shared_mem = blob_read_uint8(&blob);

   size_t code_size = binary->b.info.binary_size;
   const void *code = blob_read_bytes(&blob, code_size);
   if (blob.overrun || blob.current != blob.end || !code_size)
      goto fail;

   binary->b.binary = malloc(code_size);
   binary->bo = agx_bo_create(&screen->dev, code_size, 0,
                              AGX_BO_EXEC | AGX_BO_LOW_VA | AGX_BO_WRITEBACK,
                              "Apple9 compute body");
   if (!binary->b.binary || !binary->bo)
      goto fail;
   memcpy(binary->b.binary, code, code_size);
   memcpy(agx_bo_map(binary->bo), code, code_size);
   agx_bo_note_cpu_write(binary->bo, 0, code_size);

   for (unsigned i = 0; i < 32; ++i)
      binary->apple9_compute_textures.samplers[i] = i;
   binary->apple9_tiny = true;
   binary->stage = MESA_SHADER_COMPUTE;
   binary->so = uncompiled;
   free(buffer);
   return binary;

fail:
   if (binary->bo)
      agx_bo_unreference(&screen->dev, binary->bo);
   free(binary->b.binary);
   FREE(binary);
   free(buffer);
#endif
   return NULL;
}

/**
 * Initialise the on-disk shader cache.
 */
void
agx_disk_cache_init(struct agx_screen *screen)
{
#ifdef ENABLE_SHADER_CACHE
   if (agx_get_compiler_debug() || (screen->dev.debug & ~ALLOWED_FLAGS))
      return;

   const char *renderer = screen->pscreen.get_name(&screen->pscreen);

   const struct build_id_note *note =
      build_id_find_nhdr_for_addr(agx_disk_cache_init);
   assert(note && build_id_length(note) == BUILD_ID_EXPECTED_HASH_LENGTH);

   const uint8_t *id_sha1 = build_id_data(note);
   assert(id_sha1);

   char timestamp[BLAKE3_HEX_LEN];
   _mesa_sha1_format(timestamp, id_sha1);

   uint64_t driver_flags = screen->dev.debug;
   screen->disk_cache = disk_cache_create(renderer, timestamp, driver_flags);
#endif
}

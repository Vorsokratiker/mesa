/*
 * Copyright 2026 The Asahi Linux Contributors
 * SPDX-License-Identifier: MIT
 */

#include "agx_apple9.h"
#include "agx_bg_eot.h"
#include "hk_apple9.h"
#include "hk_cmd_buffer.h"
#include "hk_device.h"
#include "hk_shader.h"

/* The kernel takes one contiguous stream of up to 64 KiB, so a full stream is
 * followed by a second submission rather than by a stream link. */
struct hk_cs *
hk_apple9_get_cdm(struct hk_cmd_buffer *cmd, struct hk_cs **ptr)
{
   struct hk_cs *old = *ptr;
   const size_t needed = AGX_APPLE9_COMPUTE_CDM_RECORD_SIZE +
                         AGX_CDM_STREAM_TERMINATE_LENGTH;

   if (!old || (uint8_t *)old->end - (uint8_t *)old->current >= needed)
      return hk_cmd_buffer_get_cs_general(cmd, ptr, true);

   *ptr = NULL;
   struct hk_cs *cs = hk_cmd_buffer_get_cs_general(cmd, ptr, true);
   if (!cs) {
      *ptr = old;
      return NULL;
   }

   /* Directly after the full stream, whose place in the order it takes. Writes
    * queued for the end of the stream move along. */
   list_del(&cs->node);
   list_add(&cs->node, &old->node);
   cs->imm_writes = old->imm_writes;
   old->imm_writes = (struct util_dynarray){0};
   return cs;
}

void
hk_apple9_launch(struct hk_cmd_buffer *cmd, struct hk_cs **ptr,
                 const struct hk_apple9_compute_launch *in,
                 struct agx_grid grid, struct agx_workgroup local)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   const struct agx_apple9_compute_profile *profile = in->profile;
   struct agx_bo *bo = in->bo;

   if (grid.mode == AGX_CDM_MODE_DIRECT && grid.count[0] && grid.count[1] &&
       grid.count[2] && debug_get_bool_option("HK_G15_INDIRECT_LOCAL", false)) {
      /* For tests: the same grid through memory */
      const uint32_t words[6] = {grid.count[0], grid.count[1], grid.count[2],
                                 local.x, local.y, local.z};
      const uint64_t address = hk_pool_upload(cmd, words, sizeof(words), 4);
      if (address)
         grid = agx_grid_indirect_local(address);
   }

   /* In memory: group counts, or thread counts and the local size. */
   const bool indirect = grid.mode != AGX_CDM_MODE_DIRECT;
   const bool indirect_local = grid.mode == AGX_CDM_MODE_INDIRECT_LOCAL;
   if (!indirect && (!grid.count[0] || !grid.count[1] || !grid.count[2]))
      return;

   struct hk_cs *cs = hk_apple9_get_cdm(cmd, ptr);
   if (!cs) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_DEVICE_MEMORY);
      return;
   }

   hk_apple9_init_pools(cmd);

   struct agx_apple9_compute_geometry geometry = {
      .mode = AGX_APPLE9_COMPUTE_GEOMETRY_DIRECT,
      .local = {local.x, local.y, local.z},
   };
   if (indirect) {
      geometry.mode = AGX_APPLE9_COMPUTE_GEOMETRY_INDIRECT;
      /* No program asks for the number of groups if the grid has threads. */
      geometry.group_counts = grid.ptr;
   } else {
      memcpy(geometry.threads, grid.count, sizeof(geometry.threads));
   }
   uint64_t launch;
   size_t size = 0;
   if (agx_apple9_prepare_compute_dispatch(
          &dev->dev, &cmd->apple9_pool, bo, profile, in->addresses,
          profile->resource_binding_count, in->textures, in->samplers,
          &geometry,
          profile->preamble_size ? bo->va->addr + profile->preamble_offset : 0,
          &launch))
      size = agx_apple9_emit_dispatch(cs->current, launch, &geometry,
                                      indirect ? grid.ptr : 0, indirect_local,
                                      profile);
   if (!size) {
      vk_command_buffer_set_error(
         &cmd->vk, vk_errorf(dev, VK_ERROR_UNKNOWN,
                             "Apple9 dispatch state could not be encoded"));
      return;
   }

   /* The record ends in a full barrier. */
   cs->current = (uint8_t *)cs->current + size;
   cs->stats.cmds++;
}

static void
dispatch(struct hk_cmd_buffer *cmd, struct hk_cs **ptr, struct agx_bo *bo,
         const struct agx_apple9_compute_profile *profile, uint64_t root,
         struct agx_grid grid, struct agx_workgroup local,
         const struct hk_apple9_compute_textures *textures)
{
   struct hk_apple9_compute_launch launch = {
      .bo = bo,
      .profile = profile,
      .textures = textures ? textures->textures : 0,
      .samplers = textures ? textures->samplers : 0,
   };
   if (!root) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_DEVICE_MEMORY);
      return;
   }
   for (unsigned i = 0; i < profile->resource_binding_count; ++i) {
      launch.addresses[i] =
         profile->resource_kind[i] == AGX_APPLE9_COMPUTE_RESOURCE_SHARED
            ? AGX_APPLE9_COMPUTE_SHARED_ROOT
         : textures && profile->resource_binding[i] ==
                          AGX_APPLE9_GRAPHICS_SYSVAL_BINDING
            ? textures->sysvals
            : root;
   }
   hk_apple9_launch(cmd, ptr, &launch, grid, local);
}

void
hk_apple9_dispatch(struct hk_cmd_buffer *cmd, struct hk_cs **ptr,
                   struct hk_shader *s, struct agx_grid grid,
                   struct agx_workgroup local)
{
   if (s->info.apple9.empty)
      return;
   assert(local.x && local.y && local.z);

   uint64_t root =
      hk_cmd_buffer_upload_root(cmd, VK_PIPELINE_BIND_POINT_COMPUTE);
   if (s->info.apple9.textures) {
      struct hk_apple9_compute_textures textures = {0};
      if (hk_apple9_bind_compute_textures(cmd, s, &textures))
         dispatch(cmd, ptr, textures.stage->bo, textures.profile, root, grid,
                  local, &textures);
      return;
   }

   dispatch(cmd, ptr, s->bo, &s->info.apple9.profile, root, grid, local, NULL);
}

void
hk_apple9_dispatch_precomp(struct hk_cmd_buffer *cmd, struct hk_cs **ptr,
                           const struct agx_precompiled_shader *prog,
                           struct agx_grid grid, uint64_t data)
{
   dispatch(cmd, ptr, prog->bo, &prog->apple9_profile, data, grid,
            prog->b.workgroup, NULL);
}

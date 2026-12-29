/* Copyright 2026 Asahi Linux Contributors
 * SPDX-License-Identifier: MIT
 */
#include "agx_apple9_launch.h"
#include "asahi/lib/agx_apple9_layout.h"
#include "asahi/compiler/agx_apple9_encoding.h"
#include "asahi/compiler/agx_apple9_profile.h"

#include <string.h>

static void
write16(uint8_t *p, uint16_t value)
{
   p[0] = value;
   p[1] = value >> 8;
}

bool
agx_apple9_launch_threadgroup_memory_supported(uint32_t bytes, bool g15)
{
   /* G15: 128 B to 32 KiB executed (128 B, 1, 8 and 32 KiB shown exact by
    * encoding a smaller size than the shader uses). Others: the M4 sizes
    * with execution evidence, 128 to 1024 bytes. */
   uint32_t max = g15 ? 32768 : 1024;
   return bytes == 0 ||
          (bytes >= 128 && bytes <= max && !(bytes & (bytes - 1)));
}

size_t
agx_apple9_launch_call_offset(enum agx_apple9_launch_stage stage,
                              unsigned resource_count)
{
   if (stage == AGX_APPLE9_LAUNCH_VERTEX || stage == AGX_APPLE9_LAUNCH_FRAGMENT)
      return 68;
   if (stage != AGX_APPLE9_LAUNCH_COMPUTE || !resource_count ||
       resource_count > AGX_APPLE9_COMPUTE_DIRECT_MAX_RESOURCES)
      return 0;
   unsigned roots = resource_count + AGX_APPLE9_COMPUTE_VISIBLE_ARGUMENT_BASE;
   return 26 + 14 * ((roots + 1) / 2);
}

static void
encode_allocation(uint8_t out[8], enum agx_apple9_launch_stage stage,
                  const struct agx_apple9_launch_parameters *params)
{
   memset(out, 0, 8);
   out[0] = 0x77;
   out[2] = 0x2a;
   out[3] = 0x41;
   if (stage == AGX_APPLE9_LAUNCH_COMPUTE && params->threadgroup_memory_bytes) {
      /* (bytes << 2) | 0x80, 24 bits: the size continues into byte 6
       * (32 KiB = 0x20080 executes as 32 KiB on G15). */
      uint32_t v = (params->threadgroup_memory_bytes << 2) | 0x80;
      write16(out + 4, v);
      out[6] = v >> 16;
   } else if (stage == AGX_APPLE9_LAUNCH_FRAGMENT) {
      unsigned units = (params->tile_bytes + 7) / 8;
      const unsigned utile =
         agx_apple9_utile_px(params->samples, params->tile_bytes);
      if (params->samples == 4)
         out[2] = 0xaa;
      out[3] = (utile == 32 * 32 ? 0x40 : 0) + (params->samples == 1) +
               2 * units;
      out[4] = utile == 32 * 32 ? 0x4b : utile == 32 * 16 ? 0x43 : 0x41;
   }
}

static void
encode_compact_target(uint8_t out[10], uint32_t entry_offset)
{
   /* EXP200: the header and fixed control fields were constructed from live
    * bit-forcing/clearing tests with authored shaders, including multi-frame
    * returned-atomic checks. Reserved/modifier bits are zero. The two control
    * bits below remain required: clearing byte 7 bit 1 times out; clearing
    * byte 8 bit 7 can suppress a later dispatch. Their individual scheduling
    * semantics are not yet established. See README.apple9-launchers.md. */
   uint32_t entry = 2 * entry_offset + 0x2a;
   memset(out, 0, 10);
   write16(out, 0x177);
   out[2] = entry;
   out[3] = entry >> 8;
   out[4] = entry >> 16;
   out[7] = 2;
   out[8] = 0x80;
}

static bool
target_valid(const struct agx_apple9_launch_parameters *params)
{
   switch (params->target_format) {
   case AGX_APPLE9_LAUNCH_TARGET_COMPACT:
      return params->entry_offset <= AGX_APPLE9_ENTRY_MAX_OFFSET &&
             !(params->entry_offset & 1);
   case AGX_APPLE9_LAUNCH_TARGET_G15_ABSOLUTE:
      /* The fixed base and u32 offset bound the sum to the 4-GiB window
       * without overflow. Native VS entries demonstrate 64-byte alignment. */
      return params->shader_base == (UINT64_C(1) << 40) &&
             !(params->entry_offset & 63);
   default:
      return false;
   }
}

static void
encode_target(uint8_t out[10], enum agx_apple9_launch_stage stage,
              const struct agx_apple9_launch_parameters *params)
{
   if (params->target_format == AGX_APPLE9_LAUNCH_TARGET_COMPACT) {
      encode_compact_target(out, params->entry_offset);
      return;
   }

   uint64_t target = params->shader_base + params->entry_offset;
   memset(out, 0, 10);
   write16(out, 0x177);
   out[2] = 0x2a | (((target >> 6) & 1) << 7);
   for (unsigned byte = 0; byte < 5; ++byte)
      out[3 + byte] = (target >> 7) >> (8 * byte);
   /* Captured native controls, separate from the address ending at byte 7. */
   out[8] = stage == AGX_APPLE9_LAUNCH_VERTEX ? 0 : 4;
}

static void
encode_frame(uint8_t out[10], const struct agx_apple9_launch_parameters *params)
{
   /* A publication unit holds two 32-bit slots. The independent A/B extents
    * support scratch and returned atomics. No further shared setup is needed. */
   memset(out, 0, 10);
   out[0] = 0xf7;
   out[2] = 0x2a;
   write16(out + 3, ((params->publication_count + 1) / 2) << 7);
   write16(out + 5, params->frame_extent_a);
   write16(out + 7, params->frame_extent_b);
}

bool
agx_apple9_launch_build(uint8_t *out, size_t capacity,
                        enum agx_apple9_launch_stage stage,
                        const struct agx_apple9_launch_parameters *params)
{
   if (!out || !params || (unsigned)stage > AGX_APPLE9_LAUNCH_COMPUTE)
      return false;
   bool compute = stage == AGX_APPLE9_LAUNCH_COMPUTE;
   size_t size = compute ? AGX_APPLE9_COMPUTE_LAUNCH_SIZE
                         : AGX_APPLE9_GRAPHICS_LAUNCH_SIZE;
   if (capacity < size || !target_valid(params) ||
       params->publication_count > 1022 ||
       (params->threadgroup_memory_bytes &&
        (!compute || !agx_apple9_launch_threadgroup_memory_supported(
                        params->threadgroup_memory_bytes,
                        params->target_format ==
                           AGX_APPLE9_LAUNCH_TARGET_G15_ABSOLUTE))) ||
       (compute && !agx_apple9_launch_call_offset(stage, params->resource_count)) ||
       (stage == AGX_APPLE9_LAUNCH_FRAGMENT &&
        ((params->samples != 1 && params->samples != 2 &&
          params->samples != 4) ||
         !agx_apple9_utile_px(params->samples, params->tile_bytes))))
      return false;

   /* Build privately so even an encoder failure cannot publish partial code. */
   uint8_t program[AGX_APPLE9_COMPUTE_LAUNCH_SIZE] = {0};
   const unsigned root = 2, pending = 18;
   /* Table loads use a full address in a GPR pair. They have no compact
    * USC-relative pointer field or 512-MiB placement restriction. */
   agx_apple9_encode_literal32(program, root, params->resource_table);
   agx_apple9_encode_literal32(program + 8, root + 1,
                               params->resource_table >> 32);
   unsigned at = 16;
   unsigned words = compute
      ? agx_apple9_compute_root_words(params->resource_count)
      : AGX_APPLE9_GRAPHICS_ROOT_WORDS;
   unsigned roots = words / 2;
   for (int i = (roots - 1) & ~1; i >= 0; i -= 2) {
      if (!agx_apple9_encode_pointer_load(program + at, pending + 2 * i, root,
                                          i, i + 2 <= roots ? 2 : 1))
         return false;
      at += 14;
   }
   encode_allocation(program + at, stage, params);
   at += 8;
   encode_target(program + at, stage, params);
   at += 10;
   encode_frame(program + at, params);
   at += 10;
   for (unsigned i = 0; i < words; ++i) {
      if (!agx_apple9_encode_argument_word(program + at, i, pending + i,
                                           i == 0))
         return false;
      at += 4;
   }
   if (params->preamble_address) {
      /* Keep compiled setup in the persistent shader BO. Recopying a long
       * body into every launch record defeats instruction-cache reuse. */
      if (((params->preamble_address | params->launch_address) & 1) ||
          params->launch_address < params->shader_base ||
          params->preamble_address < params->shader_base ||
          params->launch_address - params->shader_base > UINT32_MAX - at ||
          params->preamble_address - params->shader_base > UINT32_MAX)
         return false;
      int64_t displacement =
         (int64_t)(params->preamble_address - params->shader_base) -
         (int64_t)(params->launch_address - params->shader_base + at);
      if (!agx_apple9_encode_branch(program + at, true, displacement))
         return false;
      at += 10;
   }
   /* The preamble's STOP, or this STOP when no setup remains, completes the
    * argument context and starts the selected main shader. */
   write16(program + at, 0x0e);
   at += 4;
   if (at > size)
      return false;
   memcpy(out, program, at);
   memset(out + at, 0, capacity - at);
   return true;
}

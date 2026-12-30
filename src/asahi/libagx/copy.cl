/*
 * Copyright 2024 Valve Corporation
 * SPDX-License-Identifier: MIT
 */
#include "compiler/libcl/libcl.h"

KERNEL(32)
libagx_fill(global uint32_t *address, uint32_t value)
{
   assert((((uintptr_t)address) & 0x3) == 0);

   address[cl_global_id.x] = value;
}

KERNEL(32)
libagx_copy_uint4(global uint4 *dest, global uint4 *src)
{
   assert((((uintptr_t)dest) & 0xf) == 0);
   assert((((uintptr_t)src) & 0xf) == 0);

   dest[cl_global_id.x] = src[cl_global_id.x];
}

KERNEL(16)
libagx_copy_uchar(global uint8_t *dest, global uint8_t *src)
{
   dest[cl_global_id.x] = src[cl_global_id.x];
}

KERNEL(32)
libagx_fill_uint4(global uint4 *address, uint layer_stride_uint4, uint a,
                  uint b, uint c, uint d)
{
   uint offs = cl_global_id.x + cl_global_id.y * layer_stride_uint4;
   address[offs] = (uint4)(a, b, c, d);
}

/* Copy texels between two surfaces, each a buffer or linear image, or a level
 * of an uncompressed tiled image. Coordinates count blocks. A tiled surface has
 * tiles of (1 << tile_w_log2) x (1 << tile_h_log2) blocks in rows of `pitch`
 * tiles; a linear one has rows of `pitch` bytes and tile_w_log2 = ~0. The
 * samples of a multisampled texel are one block.
 */
static uint
surface_spread_bits(uint x)
{
   x = (x | (x << 8)) & 0x00ff00ff;
   x = (x | (x << 4)) & 0x0f0f0f0f;
   x = (x | (x << 2)) & 0x33333333;
   return (x | (x << 1)) & 0x55555555;
}

static uint64_t
surface_block_B(uint64_t base, uint64_t layer_stride_B, uint pitch,
                uint tile_w_log2, uint tile_h_log2, uint3 coord,
                uint blocksize_log2)
{
   uint64_t layer = base + coord.z * layer_stride_B;

   if (tile_w_log2 == ~0u) {
      return layer + (uint64_t)coord.y * pitch +
             ((uint64_t)coord.x << blocksize_log2);
   }

   uint tile = (coord.y >> tile_h_log2) * pitch + (coord.x >> tile_w_log2);
   uint inside = surface_spread_bits(coord.x & ((1u << tile_w_log2) - 1)) |
                 (surface_spread_bits(coord.y & ((1u << tile_h_log2) - 1)) << 1);
   uint64_t block =
      ((uint64_t)tile << (tile_w_log2 + tile_h_log2)) + inside;

   return layer + (block << blocksize_log2);
}

KERNEL2D(8, 8)
libagx_copy_surface(uint64_t dst, uint64_t dst_layer_stride_B, uint dst_pitch,
                    uint dst_tile_w_log2, uint dst_tile_h_log2, uint dst_x,
                    uint dst_y, uint64_t src, uint64_t src_layer_stride_B,
                    uint src_pitch, uint src_tile_w_log2, uint src_tile_h_log2,
                    uint src_x, uint src_y, uint blocksize_log2__7)
{
   uint3 id = (uint3)(cl_global_id.x, cl_global_id.y, cl_global_id.z);
   uint64_t d = surface_block_B(dst, dst_layer_stride_B, dst_pitch,
                                dst_tile_w_log2, dst_tile_h_log2,
                                id + (uint3)(dst_x, dst_y, 0),
                                blocksize_log2__7);
   uint64_t s = surface_block_B(src, src_layer_stride_B, src_pitch,
                                src_tile_w_log2, src_tile_h_log2,
                                id + (uint3)(src_x, src_y, 0),
                                blocksize_log2__7);

   if (blocksize_log2__7 == 0)
      *(global uchar *)d = *(global uchar *)s;
   else if (blocksize_log2__7 == 1)
      *(global ushort *)d = *(global ushort *)s;
   else if (blocksize_log2__7 == 2)
      *(global uint *)d = *(global uint *)s;
   else if (blocksize_log2__7 == 3)
      *(global uint2 *)d = *(global uint2 *)s;
   else {
      for (uint i = 0; i < (1u << (blocksize_log2__7 - 4)); ++i)
         ((global uint4 *)d)[i] = ((global uint4 *)s)[i];
   }
}

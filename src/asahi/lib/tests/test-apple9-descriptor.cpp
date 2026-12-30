/*
 * Copyright 2026 Asahi Linux Contributors
 * SPDX-License-Identifier: MIT
 */

#include <array>
#include <cstring>
#include <gtest/gtest.h>

#include "asahi/lib/agx_apple9_descriptor.h"

/* The expected words are those of the OpenGL driver before the records were
 * split out of it, which its rendering tests qualified on hardware. */
using Record = std::array<uint32_t, 8>;

static const uint64_t header = UINT64_C(0x00123456789abcde);
static const uint64_t address = UINT64_C(0x1234567890);

template <typename T>
static Record
pack(void (*function)(void *, const T *), const T &state)
{
   Record out;
   out.fill(0xcccccccc);
   function(out.data(), &state);
   return out;
}

TEST(Apple9Descriptor, Sampler)
{
   struct agx_apple9_sampler s = {};
   s.mip_filter = AGX_MIP_FILTER_NEAREST;
   s.max_lod = 14;
   EXPECT_EQ(pack(agx_apple9_pack_sampler, s), (Record{0x080e0000, 0x780}));

   s.min_linear = s.mag_linear = true;
   s.mip_filter = AGX_MIP_FILTER_LINEAR;
   s.min_lod = 1.5f;
   s.max_lod = 8;
   s.wrap_s = AGX_WRAP_REPEAT;
   s.wrap_t = AGX_WRAP_MIRRORED_REPEAT;
   s.wrap_r = AGX_WRAP_CLAMP_TO_BORDER;
   s.max_anisotropy = 16;
   s.border = AGX_APPLE9_BORDER_OPAQUE_WHITE;
   s.seamful_cube = s.compare = true;
   s.compare_func = COMPARE_FUNC_LEQUAL;
   EXPECT_EQ(pack(agx_apple9_pack_sampler, s), (Record{0x32c80060, 0x0300041a}));
   s.m4 = true;
   EXPECT_EQ(pack(agx_apple9_pack_sampler, s), (Record{0x32c80060, 0xc000041a}));
}

TEST(Apple9Descriptor, Texture)
{
   struct agx_apple9_texture t = {};
   t.header = &header;
   t.address = address;
   t.page_aligned_layers = true;
   t.linear_stride_B = 1024;
   EXPECT_EQ(pack(agx_apple9_pack_texture, t),
             (Record{0x789abcde, 0x00123456, 0x23456789, 0x000fc001}));

   t.linear_stride_B = 0;
   t.layers = 6;
   t.samples = 4;
   t.mipmapped = true;
   t.first_level = 2;
   t.last_level = 5;
   t.srgb = true;
   EXPECT_EQ(pack(agx_apple9_pack_texture, t),
             (Record{0x789abcde, 0x05123456, 0x23456789, 0xc0015001, 0,
                     0x00052000}));
}

TEST(Apple9Descriptor, Image)
{
   struct agx_apple9_image i = {};
   i.header = &header;
   i.address = address;
   i.width = 1920;
   i.height = 1080;
   i.layered = i.page_aligned_layers = true;
   i.layers = 3;
   i.level = 1;
   i.last_level = 4;
   EXPECT_EQ(pack(agx_apple9_pack_image, i),
             (Record{0x7f9abcde, 0x04010dc7, 0x23456789, 0x90002001, 0,
                     0x00041000}));

   i = {};
   i.header = &header;
   i.address = address;
   i.width = i.height = 256;
   i.linear_stride_B = 1024;
   i.packed_tile_format = true;
   EXPECT_EQ(pack(agx_apple9_pack_image, i),
             (Record{0xffe4bcde, 0x00003fc0, 0x23456789, 0x0003f001}));
}

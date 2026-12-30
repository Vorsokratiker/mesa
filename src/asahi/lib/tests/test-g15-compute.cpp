/* Copyright 2026 Vartia LLC
 * SPDX-License-Identifier: MIT
 */
#include <cstring>
#include "gtest/gtest.h"
extern "C" {
#include "asahi/lib/agx_g15_compute.h"
#include "asahi/lib/agx_g15_graphics.h"
#include "util/vma.h"
}

static drm_asahi_params_global
g15_params()
{
   drm_asahi_params_global p = {};
   p.gpu_generation = 15;
   p.features = DRM_ASAHI_FEATURE_SOFT_FAULTS;
   p.max_commands_per_submission = 1;
   p.usc_window_start = AGX_G15_USC_USER_MIN;
   p.usc_window_end = AGX_G15_USC_END;
   return p;
}

TEST(G15Compute, LegacyParamsPrefixPreservesOtherDevices)
{
   static_assert(offsetof(drm_asahi_params_global, usc_window_start) == 592);
   static_assert(offsetof(drm_asahi_params_global, render_max_layers) == 624);
   static_assert(offsetof(drm_asahi_params_global, end_timestamps) == 632);
   static_assert(sizeof(drm_asahi_params_global) == 640);
   static_assert(offsetof(drm_asahi_params_global, render_context_start) == 608);
   for (unsigned generation : {13, 14, 16, 17}) {
      auto p = g15_params();
      p.gpu_generation = generation;
      p.features = UINT64_MAX; /* Existing non-G15 feature policy is unchanged. */
      p.usc_window_start = p.usc_window_end = 0;
      drm_asahi_params_global reply = {};
      memcpy(&reply, &p, 592); /* An actual legacy-sized reply, zero-filled tail. */
      EXPECT_EQ(reply.usc_window_start, 0u);
      EXPECT_EQ(reply.usc_window_end, 0u);
      for (bool requested : {false, true}) {
         bool selected = true;
         EXPECT_TRUE(agx_g15_compute_select(&reply, 592, requested, false, &selected));
         EXPECT_FALSE(selected);
         EXPECT_FALSE(agx_g15_compute_select(&p, 591, requested, false, &selected));
      }
   }
}

TEST(G15Compute, OptInRequiresCompleteKnownNativeContract)
{
   auto p = g15_params();
   bool selected = false;
   ASSERT_TRUE(agx_g15_compute_select(&p, 608, true, false, &selected));
   EXPECT_TRUE(selected);
   for (size_t size : {size_t(0), size_t(592), size_t(600), size_t(607)})
      EXPECT_FALSE(agx_g15_compute_select(&p, size, true, false, &selected));
   EXPECT_FALSE(agx_g15_compute_select(&p, 608, false, false, &selected));
   EXPECT_TRUE(agx_g15_compute_select(&p, 608, true, true, &selected)); /* VM */
   p.max_attachments = 1;
   EXPECT_FALSE(agx_g15_compute_select(&p, 608, true, false, &selected));
   p.max_attachments = 0;
   p.max_commands_per_submission = 2;
   EXPECT_FALSE(agx_g15_compute_select(&p, 608, true, false, &selected));
   p.max_commands_per_submission = 1;
   for (uint64_t features : {UINT64_C(0), UINT64_C(3), UINT64_MAX}) {
      p.features = features;
      EXPECT_FALSE(agx_g15_compute_select(&p, 608, true, false, &selected));
      EXPECT_FALSE(selected);
   }
}

TEST(G15Compute, BadOrExhaustedWindowRejectsSelection)
{
   auto reject = [](uint64_t start, uint64_t end) {
      auto p = g15_params();
      p.usc_window_start = start;
      p.usc_window_end = end;
      bool selected = true;
      EXPECT_FALSE(agx_g15_compute_select(&p, 608, true, false, &selected));
      EXPECT_FALSE(selected);
   };
   reject(0, 0);
   reject(AGX_G15_USC_USER_MIN - AGX_G15_PAGE_SIZE, AGX_G15_USC_END);
   reject(AGX_G15_USC_USER_MIN + AGX_G15_PAGE_SIZE, AGX_G15_USC_END);
   reject(AGX_G15_USC_USER_MIN, AGX_G15_USC_END + AGX_G15_PAGE_SIZE);
   reject(AGX_G15_USC_USER_MIN, AGX_G15_USC_END - 1);
   reject(AGX_G15_USC_END, AGX_G15_USC_USER_MIN);
   reject(AGX_G15_USC_USER_MIN, AGX_G15_USC_USER_MIN);
   reject(AGX_G15_USC_USER_MIN,
          AGX_G15_USC_USER_MIN + AGX_APPLE9_ENTRY_ARENA_SIZE);
}

TEST(G15Compute, RealVmaArenaGuardAndLocalFreeRemainBounded)
{
   util_vma_heap usc, entries;
   const uint64_t reserved = AGX_APPLE9_ENTRY_ARENA_SIZE + AGX_G15_PAGE_SIZE;
   util_vma_heap_init(&usc, AGX_G15_USC_USER_MIN, reserved);
   usc.alloc_high = false;
   uint64_t arena = util_vma_heap_alloc(&usc, reserved, AGX_APPLE9_ENTRY_ARENA_SIZE);
   ASSERT_EQ(arena, AGX_G15_USC_USER_MIN);
   EXPECT_EQ(util_vma_heap_alloc(&usc, AGX_G15_PAGE_SIZE, AGX_G15_PAGE_SIZE), 0u);
   util_vma_heap_init(&entries, AGX_APPLE9_ENTRY_HEADER_SIZE,
                      AGX_APPLE9_ENTRY_ARENA_SIZE - AGX_APPLE9_ENTRY_HEADER_SIZE);
   entries.alloc_high = false;
   uint32_t block = util_vma_heap_alloc(&entries, AGX_APPLE9_ENTRY_BLOCK_SIZE, 64);
   ASSERT_EQ(block, 0x340u);
   uint32_t local = block + AGX_APPLE9_ENTRY_CODE_OFFSET, target = 0;
   ASSERT_TRUE(agx_apple9_entry_target_offset(AGX_G15_USC_BASE, arena, local, &target));
   EXPECT_EQ(target, 0x100003c0u);
   util_vma_heap_free(&entries, local - AGX_APPLE9_ENTRY_CODE_OFFSET,
                      AGX_APPLE9_ENTRY_BLOCK_SIZE);
   EXPECT_EQ(util_vma_heap_alloc(&entries, AGX_APPLE9_ENTRY_BLOCK_SIZE, 64), block);
   util_vma_heap_finish(&entries);
   util_vma_heap_free(&usc, arena, reserved);
   EXPECT_EQ(util_vma_heap_alloc(&usc, reserved, AGX_APPLE9_ENTRY_ARENA_SIZE), arena);
   util_vma_heap_finish(&usc);
}

TEST(G15Compute, EntryConversionPreservesCompactAndRejectsWithoutWriting)
{
   uint32_t target = 0;
   ASSERT_TRUE(agx_apple9_entry_target_offset(AGX_G15_USC_BASE, AGX_G15_USC_BASE,
                                             0x3c0, &target));
   EXPECT_EQ(target, 0x3c0u);
   for (auto arena : {AGX_G15_USC_BASE - 64, AGX_G15_USC_BASE + 1,
                      AGX_G15_USC_END, UINT64_MAX - 63}) {
      target = 0xface;
      EXPECT_FALSE(agx_apple9_entry_target_offset(AGX_G15_USC_BASE, arena, 0x3c0, &target));
      EXPECT_EQ(target, 0xfaceu);
   }
   for (uint32_t local : {1u, 63u, AGX_APPLE9_ENTRY_ARENA_SIZE}) {
      target = 0xface;
      EXPECT_FALSE(agx_apple9_entry_target_offset(AGX_G15_USC_BASE,
                                                 AGX_G15_USC_USER_MIN, local, &target));
      EXPECT_EQ(target, 0xfaceu);
   }
}

TEST(G15Compute, AdmitsQualifiedShadersAndRejectsTheRest)
{
   agx_apple9_compute_profile p = {};
   p.abi = AGX_APPLE9_COMPUTE_ABI_DIRECT_BUFFERS;
   p.resource_binding_count = 1;
   p.resource_kind[0] = AGX_APPLE9_COMPUTE_RESOURCE_SSBO;
   p.resource_write_mask = 1;
   /* The authored write1337 compiler result has SSBO write_mask=1 and
    * writes_global=false; the latter describes raw global stores. */
   p.writes_global = false;
   p.local_size[0] = p.local_size[1] = p.local_size[2] = 1;
   ASSERT_TRUE(agx_g15_compute_shader_supported(&p));
   p.resource_read_mask = 1;
   EXPECT_TRUE(agx_g15_compute_shader_supported(&p));
   auto good = p;

   /* Qualified one after the other since the first profile. */
   for (unsigned field = 0; field < 13; ++field) {
      SCOPED_TRACE(field);
      p = good;
      switch (field) {
      case 0: p.resource_binding_count = 2; break;
      case 1: p.resource_binding[0] = 1; break;
      case 2: p.resource_kind[0] = AGX_APPLE9_COMPUTE_RESOURCE_UBO; break;
      case 3: p.resource_read_mask = 2; break;
      case 4: p.resource_write_mask = 0; break;
      case 5: p.variable_local_size = true; break;
      case 6: p.local_size[0] = 1024; break;
      case 7: p.required_threadgroup_memory_bytes = 128; break;
      case 8: p.scratch_size = 16; break;
      case 9: p.preamble_size = 2; break;
      case 10: p.atomic_frame_size = 4; break;
      case 11: p.writes_global = true; break;
      case 12: p.abi = AGX_APPLE9_COMPUTE_ABI_DESCRIPTOR_TABLES; break;
      }
      EXPECT_TRUE(agx_g15_compute_shader_supported(&p));
   }

   EXPECT_FALSE(agx_g15_compute_shader_supported(nullptr));
   for (unsigned field = 0; field < 5; ++field) {
      SCOPED_TRACE(field);
      p = good;
      switch (field) {
      case 0: p.abi = (enum agx_apple9_compute_abi)(
                 AGX_APPLE9_COMPUTE_ABI_DESCRIPTOR_TABLES + 1); break;
      case 1: p.resource_binding_count = 0; break;
      case 2: p.resource_binding_count = AGX_APPLE9_COMPUTE_MAX_RESOURCES + 1; break;
      case 3:
         p.resource_kind[0] = (enum agx_apple9_compute_resource_kind)(
            AGX_APPLE9_COMPUTE_RESOURCE_SHARED + 1);
         break;
      case 4: p.local_size[0] = 1025; break;
      }
      EXPECT_FALSE(agx_g15_compute_shader_supported(&p));
   }
}

static drm_asahi_params_global
g15_graphics_params()
{
   auto p = g15_params();
   p.vm_start = AGX_G15_CONTEXT_BASE;
   p.vm_end = UINT64_C(0x6000000000);
   p.render_context_start = AGX_G15_CONTEXT_USER_MIN;
   p.render_context_end = AGX_G15_CONTEXT_END;
   return p;
}

TEST(G15Graphics, RequiresExplicitModeAndActual624ByteTail)
{
   auto p = g15_graphics_params();
   bool selected = false;
   ASSERT_TRUE(agx_g15_graphics_select(&p, sizeof(p), true, false, false, &selected));
   ASSERT_TRUE(selected);
   EXPECT_FALSE(agx_g15_graphics_select(&p, sizeof(p), true, true, false, &selected));
   EXPECT_FALSE(selected);
   EXPECT_TRUE(agx_g15_graphics_select(&p, sizeof(p), true, false, true, &selected)); /* VM */
   for (size_t size : {size_t(592), size_t(608), size_t(616), size_t(623)})
      EXPECT_FALSE(agx_g15_graphics_select(&p, size, true, false, false, &selected));
   drm_asahi_params_global old_reply = {};
   memcpy(&old_reply, &p, 608);
   /* GET_PARAMS leaves requested size unchanged: zero tail must fail. */
   EXPECT_FALSE(agx_g15_graphics_select(&old_reply, 624, true, false, false, &selected));
   EXPECT_FALSE(selected);
   EXPECT_TRUE(agx_g15_compute_select(&old_reply, 608, true, false, &selected));
   EXPECT_TRUE(selected);
   EXPECT_TRUE(agx_g15_graphics_select(&old_reply, 608, false, true, false, &selected));
   EXPECT_FALSE(selected);
   for (unsigned gen : {13, 14, 16, 17}) {
      p.gpu_generation = gen;
      EXPECT_TRUE(agx_g15_graphics_select(&p, 592, true, false, false, &selected));
      EXPECT_FALSE(selected);
   }
}

TEST(G15Graphics, RejectsBadContextAndInheritedComputeContracts)
{
   auto good = g15_graphics_params();
   for (unsigned field = 0; field < 11; ++field) {
      auto p = good;
      switch (field) {
      case 0: p.render_context_start = 0; break;
      case 1: p.render_context_start -= AGX_G15_PAGE_SIZE; break;
      case 2: p.render_context_end += AGX_G15_PAGE_SIZE; break;
      case 3: p.render_context_start += 1; break;
      case 4: p.render_context_end -= 1; break;
      case 5: p.render_context_end = p.render_context_start; break;
      case 6: p.render_context_end = p.render_context_start + AGX_G15_PAGE_SIZE; break;
      case 7: p.vm_start = p.render_context_start + AGX_G15_PAGE_SIZE; break;
      case 8: p.vm_end = p.render_context_end - AGX_G15_PAGE_SIZE; break;
      case 9: p.features = UINT64_MAX; break;
      case 10: p.max_commands_per_submission = 2; break;
      }
      bool selected = true;
      EXPECT_FALSE(agx_g15_graphics_select(&p, 624, true, false, false, &selected));
      EXPECT_FALSE(selected);
   }
}

TEST(G15Graphics, TargetLimits)
{
   auto check = [](unsigned w, unsigned h, unsigned layers, unsigned samples,
                   unsigned level, unsigned first, unsigned last, uint64_t stride,
                   uint64_t size, bool rgba8, bool linear) {
      return agx_g15_graphics_target_supported(w, h, layers, samples, level,
                                              first, last, stride, size, rgba8, linear);
   };
   ASSERT_TRUE(check(128,128,1,1,0,0,0,512,65536,true,true));
   EXPECT_TRUE(check(160,160,1,1,0,0,0,640,102400,true,true));
   EXPECT_TRUE(check(256,256,1,1,0,0,0,1024,262144,true,true));
   EXPECT_TRUE(check(200,120,1,1,0,0,0,896,107520,true,true));
   EXPECT_TRUE(check(1,1,1,1,0,0,0,128,128,true,true));
   EXPECT_FALSE(check(200,120,1,1,0,0,0,800,96000,true,true));
   EXPECT_TRUE(check(257,128,1,1,0,0,0,1152,147456,true,true));
   EXPECT_TRUE(check(8192,8192,1,1,0,0,0,32768,0x10000000,true,true));
   EXPECT_FALSE(check(8193,128,1,1,0,0,0,32896,4210688,true,true));
   EXPECT_FALSE(check(128,8193,1,1,0,0,0,512,4194816,true,true));
   EXPECT_FALSE(check(0,128,1,1,0,0,0,0,0,true,true));
   EXPECT_FALSE(check(128,128,2,1,0,0,0,512,65536,true,true));
   EXPECT_FALSE(check(128,128,1,2,0,0,0,512,65536,true,true));
   EXPECT_FALSE(check(128,128,1,1,1,0,0,512,65536,true,true));
   /* A level above 0 only for GPU-tiled targets (no linear stride). */
   EXPECT_TRUE(check(64,64,1,1,1,0,0,0,0,true,false));
   EXPECT_FALSE(check(128,128,1,1,0,1,1,512,65536,true,true));
   EXPECT_FALSE(check(128,128,1,1,0,0,0,1024,65536,true,true));
   EXPECT_FALSE(check(128,128,1,1,0,0,0,512,65535,true,true));
   EXPECT_FALSE(check(128,128,1,1,0,0,0,512,65536,false,true));
   /* GPU-tiled targets carry no linear stride; 2x and 4x only there. */
   EXPECT_TRUE(check(128,128,1,1,0,0,0,512,65536,true,false));
   EXPECT_TRUE(check(128,128,1,4,0,0,0,0,262144,true,false));
   EXPECT_FALSE(check(128,128,1,8,0,0,0,0,524288,true,false));
   EXPECT_FALSE(check(128,128,1,1,0,0,0,0,0x10000001,true,false));
}

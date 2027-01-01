/*
 * Copyright 2026 Asahi Linux Contributors
 * SPDX-License-Identifier: MIT
 */

#ifndef AGX_APPLE9_H
#define AGX_APPLE9_H

#include "asahi/lib/agx_env.h"
#include <assert.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include "util/format/u_formats.h"

#include "asahi/lib/agx_apple9_descriptor.h"
#include "asahi/lib/agx_apple9_layout.h"
#include "asahi/compiler/agx_apple9_profile.h"
#include "asahi/compiler/agx_compile.h"
#include "asahi/compiler/agx_compile_apple9.h"
#include "asahi/lib/agx_apple9_layout.h"

#ifdef __cplusplus
extern "C" {
#endif

bool agx_apple9_texture_format_supported(enum pipe_format format);

struct agx_device;
struct agx_bo;
struct agx_pool;
struct agx_apple9_graphics;

struct agx_apple9_render_stage {
   /* Stable compiled-object identity; zero for externally supplied stages. */
   uint64_t program_id;
   /* Owned by the compiled shader; each using batch retains a BO reference. */
   struct agx_bo *bo;
   const uint8_t *binary;
   size_t binary_size;
   uint32_t preamble_offset, preamble_size;
   uint32_t ubo_mask;
   uint32_t scratch_size;
   uint32_t atomic_frame_size;
   uint16_t publication_count;
   bool publication_count_valid;
   uint32_t resource_ssbo_mask, resource_write_mask;
   uint8_t resource_count;
   uint8_t resource_binding[AGX_APPLE9_MAX_GRAPHICS_BUFFERS];
   uint32_t texture_mask, sampler_mask, image_mask;
   struct agx_apple9_texture_mapping texture_mapping;
   bool uses_texel_fetch;
   bool uses_discard;
   bool actual_discard;
   bool writes_depth;
   bool early_fragment_tests;
   bool reads_tile;
   bool disable_tri_merging;
   /* Mesa's transform-feedback capture variant of a vertex shader: its
    * only buffer stores are the XFB targets bound at AGX_APPLE9_XFB_PARAMS. */
   bool xfb_capture;

   /* Scalar interface counts used by the bounded Apple9 stage linker. */
   uint8_t position_components;
   uint8_t varying_components;
   struct agx_apple9_varying_layout varyings;
   struct agx_apple9_interp_mask apple9_linear_mask, apple9_flat_mask;
   bool apple9_reads_z;
   bool apple9_reads_w;
   bool reads_primitive_id;
   bool writes_point_size;
   bool writes_layer_viewport;
   uint8_t clip_distance_count;
   bool reads_point_coord;
   uint8_t render_targets;
};

/* Colour targets per render: up to 8 by default, ASAHI_G15_MRT=n caps it
 * at n (1 restores single-target rendering). Fragment shaders (the API's and
 * Mesa's tile reload/store programs) may write as many. The tile-buffer size
 * goes to the kernel in sample_size_B (blocks per utile, 3D 0x10051, kernel
 * 0018), which admits at most 32 KiB per utile: 32 bytes per pixel, over
 * all samples, in the 32x32 utiles of 1x and 2x, and 64 in the 32x16 utiles
 * of 4x MSAA (kernel 0022; 16 bytes per sample, 4x RGBA32F). */
static inline unsigned
agx_g15_max_tile_bytes(unsigned samples)
{
   return samples == 4 ? 64 : 32;
}

static inline unsigned
agx_g15_max_cbufs(void)
{
   static int n = -1;
   if (n < 0) {
      const char *env = AGX_ENV("ASAHI_G15_MRT");
      n = env ? atoi(env) : 8;
      n = n < 1 ? 1 : n > 8 ? 8 : n;
   }
   return n;
}

static inline bool
agx_g15_graphics_stage_supported(const struct agx_apple9_render_stage *s,
                                  bool fragment)
{
   if (!s)
      return false;

   /* Graphics roots carry API UBOs, vertex buffers and the private sysval
    * buffer. Keep buffer stores and SSBOs outside the G15 graphics profile.
    * The graphics compiler's image mask describes fragment block exports. */
   bool resources = s->resource_count <= AGX_APPLE9_MAX_GRAPHICS_BUFFERS;
   /* The driver's sysval UBO tables at bindings 240+ (draw parameters for
    * instance/base vertex, ...). The submission path already binds them;
    * only this gate excluded them. On by default (piglit: no regression,
    * Firefox and Chrome need them); ASAHI_G15_ALLOW_SYSVAL_TABLES=0 turns
    * them off. */
   const char *sysval_env = AGX_ENV("ASAHI_G15_ALLOW_SYSVAL_TABLES");
   const bool sysval_tables = !(sysval_env && !strcmp(sysval_env, "0"));
   for (unsigned i = 0; resources && i < s->resource_count; ++i) {
      unsigned b = s->resource_binding[i];
      if (sysval_tables && b >= 240 && b < 240 + 16)
         continue;
      resources = b <= AGX_APPLE9_GRAPHICS_SYSVAL_BINDING &&
                  (!fragment || b < 32 ||
                   b == AGX_APPLE9_GRAPHICS_SYSVAL_BINDING);
   }
   return s->binary && s->binary_size && s->publication_count_valid &&
          s->preamble_size <= AGX_APPLE9_MAX_PREAMBLE_BYTES &&
          !s->scratch_size && resources &&
          !s->resource_ssbo_mask && !s->resource_write_mask &&
          (fragment ||
           (!s->texture_mask && !s->sampler_mask && !s->image_mask)) &&
          s->varying_components <= AGX_APPLE9_MAX_VARYING_COMPONENTS &&
          !s->apple9_linear_mask.lo && !s->apple9_linear_mask.hi &&
          !s->apple9_flat_mask.lo && !s->apple9_flat_mask.hi &&
          !s->actual_discard && (!s->uses_discard || s->writes_depth) &&
          (fragment || !s->writes_depth) &&
          !(s->writes_depth && s->early_fragment_tests) &&
          !s->reads_tile && !s->apple9_reads_z && !s->reads_primitive_id &&
          !s->writes_point_size && !s->writes_layer_viewport &&
          !s->reads_point_coord &&
          s->position_components == (fragment ? 0 : 4) &&
          (fragment ? s->render_targets >= 1 &&
                      s->render_targets <= agx_g15_max_cbufs()
                    : s->render_targets == 0);
}

static inline bool
agx_g15_feature_allowed(const char *allow, const char *feature)
{
   if (!allow)
      return false;
   if (!strcmp(allow, "all"))
      return true;

   const size_t feature_len = strlen(feature);
   for (const char *token = allow; *token;) {
      const char *end = strchr(token, ',');
      const size_t token_len = end ? (size_t)(end - token) : strlen(token);
      if (token_len == feature_len && !strncmp(token, feature, feature_len))
         return true;
      if (!end)
         break;
      token = end + 1;
   }
   return false;
}

/* Colour formats beyond RGBA8/BGRA8 on G15 render targets. The tile buffer
 * stores R8/RG8/A8/RGB10A2 as one 32-bit word, as RGBA8 (qualified with
 * render-and-readback tests against llvmpipe and piglit's fbo-*-formats),
 * RGBA16F as two and RGBA32F as four, sized for the kernel by sample_size_B. On by default;
 * ASAHI_G15_RT_FORMATS=none turns them off, a list (r8, rg8, a8, rgb10a2,
 * rgba16f, rgba32f) admits only those. */
static inline bool
agx_g15_extra_rt_format(enum pipe_format format)
{
   const char *list = AGX_ENV("ASAHI_G15_RT_FORMATS");
   const char *name = NULL;
   switch (format) {
   case PIPE_FORMAT_R8_UNORM: name = "r8"; break;
   case PIPE_FORMAT_R8G8_UNORM: name = "rg8"; break;
   case PIPE_FORMAT_A8_UNORM: name = "a8"; break;
   case PIPE_FORMAT_R10G10B10A2_UNORM:
   case PIPE_FORMAT_B10G10R10A2_UNORM: name = "rgb10a2"; break;
   /* 8 bytes per pixel: GPU-tiled targets only (see agx_pipe.c). */
   case PIPE_FORMAT_R16G16B16A16_FLOAT:
   case PIPE_FORMAT_R16G16B16X16_FLOAT: name = "rgba16f"; break;
   /* 16 bytes per pixel, four tile words: GPU-tiled targets only. */
   case PIPE_FORMAT_R32G32B32A32_FLOAT: name = "rgba32f"; break;
   default: break;
   }
   if (!name)
      return false;
   return !list || agx_g15_feature_allowed(list, name);
}

/* Formats that the tile programs and the fragment compiler know besides those
 * of agx_g15_extra_rt_format. */
static inline bool
agx_apple9_more_rt_format(enum pipe_format format)
{
   switch (format) {
   /* Kept as half floats in the tile. */
   case PIPE_FORMAT_B5G6R5_UNORM:
   case PIPE_FORMAT_B5G5R5A1_UNORM:
   case PIPE_FORMAT_R16_FLOAT:
   case PIPE_FORMAT_R16G16_FLOAT:
   case PIPE_FORMAT_R32_FLOAT:
   case PIPE_FORMAT_R32G32_FLOAT:
   case PIPE_FORMAT_R11G11B10_FLOAT:
   case PIPE_FORMAT_R8_SNORM:
   case PIPE_FORMAT_R8G8_SNORM:
   case PIPE_FORMAT_R8G8B8A8_SNORM:
   case PIPE_FORMAT_R16_UNORM:
   case PIPE_FORMAT_R16G16_UNORM:
   case PIPE_FORMAT_R16G16B16A16_UNORM:
   case PIPE_FORMAT_R16_SNORM:
   case PIPE_FORMAT_R16G16_SNORM:
   case PIPE_FORMAT_R16G16B16A16_SNORM:
   case PIPE_FORMAT_R10G10B10A2_UINT:
   case PIPE_FORMAT_R8_UINT:
   case PIPE_FORMAT_R8G8_UINT:
   case PIPE_FORMAT_R8G8B8A8_UINT:
   case PIPE_FORMAT_R16_UINT:
   case PIPE_FORMAT_R16G16_UINT:
   case PIPE_FORMAT_R16G16B16A16_UINT:
   case PIPE_FORMAT_R32_UINT:
   case PIPE_FORMAT_R32G32_UINT:
   case PIPE_FORMAT_R32G32B32A32_UINT:
   case PIPE_FORMAT_R8_SINT:
   case PIPE_FORMAT_R8G8_SINT:
   case PIPE_FORMAT_R8G8B8A8_SINT:
   case PIPE_FORMAT_R16_SINT:
   case PIPE_FORMAT_R16G16_SINT:
   case PIPE_FORMAT_R16G16B16A16_SINT:
   case PIPE_FORMAT_R32_SINT:
   case PIPE_FORMAT_R32G32_SINT:
   case PIPE_FORMAT_R32G32B32A32_SINT:
      return true;
   default:
      return false;
   }
}

/* The same for the OpenGL driver: "more" in ASAHI_G15_RT_FORMATS. */
static inline bool
agx_g15_more_rt_format(enum pipe_format format)
{
   const char *list = AGX_ENV("ASAHI_G15_RT_FORMATS");
   return agx_apple9_more_rt_format(format) &&
          (!list || agx_g15_feature_allowed(list, "more"));
}

/* The G15 gate actually applied: fragment shaders that read the tile
 * (blending, logic ops) are admitted unless ASAHI_G15_ALLOW names a list
 * without blend (or none). Qualified discard and non-perspective
 * interpolation and qualified vertex textures follow the same default-on
 * policy. */
static inline bool
agx_g15_graphics_stage_allowed(const struct agx_apple9_render_stage *s,
                               bool fragment)
{
   if (!s)
      return false;

   const char *allow = AGX_ENV("ASAHI_G15_ALLOW");
   struct agx_apple9_render_stage t = *s;

   if (t.reads_tile &&
       (!allow || agx_g15_feature_allowed(allow, "blend")))
      t.reads_tile = false;

   if (t.actual_discard &&
       (!allow || agx_g15_feature_allowed(allow, "discard"))) {
      t.actual_discard = false;
      t.uses_discard = false;
   }

   if ((t.apple9_linear_mask.lo || t.apple9_linear_mask.hi) &&
       (!allow || agx_g15_feature_allowed(allow, "linear")))
      t.apple9_linear_mask = (struct agx_apple9_interp_mask){0};

   /* Flat-shaded varyings, on by default like the other gated features
    * (piglit: 17 flat-shading tests fixed, none regressed). ASAHI_G15_ALLOW=none
    * or a list without "flat" turns them off. */
   if ((t.apple9_flat_mask.lo || t.apple9_flat_mask.hi) &&
       (!allow || agx_g15_feature_allowed(allow, "flat")))
      t.apple9_flat_mask = (struct agx_apple9_interp_mask){0};

   /* Texture and sampler tables are stage-generic in the Apple9 launch ABI.
    * Keep vertex sampling opt-in until the exact-image hardware qualification
    * is complete. Images remain outside the bounded graphics profile. */
   if (!fragment && !t.image_mask &&
       (t.texture_mask || t.sampler_mask) &&
       (!allow || agx_g15_feature_allowed(allow, "vertex_texture"))) {
      t.texture_mask = 0;
      t.sampler_mask = 0;
   }

   /* Points: the size written by the vertex shader and gl_PointCoord. Same
    * encoding as on M4, run on a J613 through Vulkan. ASAHI_G15_POINTS=0 turns
    * them off. */
   const char *points = AGX_ENV("ASAHI_G15_POINTS");
   if (!(points && !strcmp(points, "0"))) {
      t.writes_point_size = false;
      t.reads_point_coord = false;
   }

   /* gl_FragCoord.z and gl_PrimitiveID, one coefficient each. Both are run on
    * a J613 through Vulkan. ASAHI_G15_FRAGMENT_INPUTS=0 admits none. */
   const char *inputs = AGX_ENV("ASAHI_G15_FRAGMENT_INPUTS");
   if (!(inputs && !strcmp(inputs, "0"))) {
      t.apple9_reads_z = false;
      t.reads_primitive_id = false;
   }

   /* The layer written by the vertex shader: only the Vulkan driver has
    * renders with layers, and only if the kernel takes them. */
   if (!fragment)
      t.writes_layer_viewport = false;

   /* Register spills: as in compute, the frame sizes in the launch record are
    * all it takes. ASAHI_G15_GRAPHICS_SCRATCH=0 turns them off. */
   const char *scratch = AGX_ENV("ASAHI_G15_GRAPHICS_SCRATCH");
   if (!(scratch && !strcmp(scratch, "0")) &&
       t.scratch_size <= AGX_APPLE9_MAX_SCRATCH_BYTES &&
       !(t.scratch_size & 15))
      t.scratch_size = 0;

   /* Transform feedback: the capture variant of a vertex shader stores its
    * outputs to the XFB target buffers. Only that variant may store (piglit:
    * 7 transform-feedback tests fixed, none worse, no GPU fault). On by
    * default; ASAHI_G15_XFB=0 turns it off. */
   const char *xfb = AGX_ENV("ASAHI_G15_XFB");
   if (!fragment && t.xfb_capture && !(xfb && !strcmp(xfb, "0"))) {
      t.resource_ssbo_mask = 0;
      t.resource_write_mask = 0;
   }

   /* G2 diagnostic only: one writable fragment SSBO at API binding zero.
    * Clear only the gate copy; submission retains the real BO write mask. */
   const char *progress = AGX_ENV("ASAHI_G15_FS_PROGRESS");
   unsigned ssbo = t.resource_ssbo_mask;
   bool one_ssbo = ssbo && !(ssbo & (ssbo - 1));
   unsigned slot = one_ssbo ? __builtin_ctz(ssbo) : 32;
   if (fragment && progress && !strcmp(progress, "1") &&
       slot < t.resource_count && t.resource_binding[slot] == 0 &&
       one_ssbo && t.resource_write_mask == ssbo &&
       !t.texture_mask && !t.sampler_mask && !t.image_mask &&
       !t.writes_depth && !t.actual_discard && !t.reads_tile) {
      t.resource_ssbo_mask = 0;
      t.resource_write_mask = 0;
   }

   return agx_g15_graphics_stage_supported(&t, fragment);
}

struct agx_apple9_render_pipeline {
   /* Vertex fetch is lowered into the API vertex program. */
   struct agx_apple9_render_stage vertex;
   struct agx_apple9_render_stage fragment;

   /* Color surfaces in draw-buffer order; absent attachments have address 0. */
   uint64_t color_targets[8];
   enum pipe_format color_formats[8];
   uint8_t samples;

   /* Batch-owned PPP record, relative to the render-context aperture. */
   uint32_t ppp;

   /* Apple9 VDM linkage words produced by the bounded pipeline linker. */
   uint32_t pipeline_word;
   uint32_t vertex_launch;
   uint32_t vertex_state_class;

   uint64_t index_buffer;
   uint32_t index_extent;
   uint8_t index_size;
   uint8_t primitive;
   bool primitive_restart;
   bool flatshade_first;
   uint32_t restart_index;

   /* From agx_apple9_upload_viewports, or 0 for that of the draw. */
   uint32_t viewports;

};

/* CPU snapshot used while encoding a draw and for adjacent state reuse.
 * Encoded allocations belong to the batch's growing pools. */
struct agx_apple9_uniform_draw {
   uint64_t code[2];
   uint32_t launch[2], ppp, coefficients;
   uint64_t program_id[2];
   uint16_t tile_bytes, cf_count;
   uint8_t samples;
   /* CPU copy for bounded record reuse; never read back write-combined BOs. */
   uint8_t ppp_record[0x100];
   uint64_t buffers[2][AGX_APPLE9_MAX_GRAPHICS_BUFFERS];
   uint8_t buffer_count[2];
   uint64_t vertex_table;
   uint64_t fragment_table;
   /* Graphics stage indices: vertex = 0, fragment = 1. */
   uint64_t texture_table[2], sampler_table[2];
   uint32_t depth_control, depth_face[2], stencil[2];
   uint32_t raster_control;
   uint8_t object_type;
   float viewport_translate[3], viewport_scale[3];
   uint32_t scissor_index;
   uint16_t depth_bias_index;
   uint16_t occlusion_index;
   uint8_t visibility_mode;
   uint16_t scissor_min[2], scissor_max[2];
   bool reads_tile;
   bool uses_discard;
   bool writes_depth;
   bool disable_tri_merging;
   bool flatshade_first;
};

void agx_apple9_initialize_entries(struct agx_device *dev);

/* A shader that chooses the viewport needs all of them: the index is not
 * checked. Their scissors follow each other from the draw's index on. */
#define AGX_APPLE9_MAX_VIEWPORTS 16
struct agx_apple9_viewport {
   float translate[3], scale[3];
   uint16_t scissor_min[2], scissor_max[2];
};

uint32_t agx_apple9_upload_viewports(
   struct agx_pool *context_pool,
   const struct agx_apple9_viewport viewports[AGX_APPLE9_MAX_VIEWPORTS]);

/* Contents of the private buffer at AGX_APPLE9_GRAPHICS_SYSVAL_BINDING, for
 * graphics and compute. The compiler reads it at the offsets it defines. */
struct agx_apple9_texture_info {
   uint32_t width, height;
   /* 3D depth, or layer count of the view. */
   uint32_t depth;
   uint32_t levels;
   uint32_t samples;
   /* Texel buffers only: width counts texels, and three-component 32-bit
    * formats are read as single components with a swizzle of 3 bits each. */
   uint32_t is_rgb32;
   uint32_t swizzle;
   /* Components that read one instead of zero outside of the texture. */
   uint32_t outside_ones;
};

struct agx_apple9_sysvals {
   float blend_constant[4];
   float sampler_bias[AGX_APPLE9_SAMPLER_BIAS_COUNT];
   struct agx_apple9_texture_info textures[32];
   /* Zero if the vertex shader writes the point size. */
   float point_size;
   uint32_t pad[3];
   uint32_t polygon_stipple[32];
};

static_assert(offsetof(struct agx_apple9_sysvals, sampler_bias) ==
                 AGX_APPLE9_SAMPLER_BIAS_OFFSET, "compiler layout");
static_assert(offsetof(struct agx_apple9_sysvals, textures) ==
                 AGX_APPLE9_TEXTURE_INFO_OFFSET, "compiler layout");
static_assert(sizeof(struct agx_apple9_texture_info) ==
                 AGX_APPLE9_TEXTURE_INFO_STRIDE, "compiler layout");
static_assert(offsetof(struct agx_apple9_sysvals, point_size) ==
                 AGX_APPLE9_POINT_SIZE_OFFSET, "compiler layout");
static_assert(offsetof(struct agx_apple9_sysvals, polygon_stipple) ==
                 AGX_APPLE9_POLYGON_STIPPLE_OFFSET, "compiler layout");
static_assert(sizeof(struct agx_apple9_sysvals) ==
                 AGX_APPLE9_GRAPHICS_SYSVAL_SIZE, "compiler layout");

/* Set the stage's table of buffer addresses (vertex = 0, fragment = 1) from
 * draw->buffers, reusing the previous draw's table if the addresses match. */
void agx_apple9_upload_buffer_table(struct agx_pool *pool,
                                    struct agx_apple9_uniform_draw *draw,
                                    const struct agx_apple9_uniform_draw *previous,
                                    unsigned stage);

bool agx_apple9_prepare_draw(struct agx_device *dev, struct agx_pool *usc_pool,
                             struct agx_pool *context_pool,
                             const struct agx_apple9_render_pipeline *pipeline,
                             struct agx_apple9_uniform_draw *draw,
                             const struct agx_apple9_uniform_draw *previous);

#define AGX_APPLE9_COMPUTE_RESOURCE_STRIDE 0x20u
#define AGX_APPLE9_COMPUTE_SUPERSET_RESOURCE_STRIDE 0x100u
#define AGX_APPLE9_COMPUTE_GEOMETRY_GROUPS_OFFSET 0xc0u
#define AGX_APPLE9_COMPUTE_CDM_RECORD_SIZE 0x2cu
#define AGX_APPLE9_COMPUTE_INDIRECT_CDM_RECORD_SIZE 0x28u
#define AGX_APPLE9_COMPUTE_INDIRECT_LOCAL_CDM_RECORD_SIZE 0x1cu
#define AGX_APPLE9_RENDER_CONTEXT_BASE UINT64_C(0x1000000000)

bool agx_apple9_compute_enabled(const struct agx_device *dev);

size_t agx_apple9_compute_launch_size(
   const struct agx_apple9_compute_profile *profile);

unsigned agx_apple9_compute_resource_count(
   const struct agx_apple9_compute_profile *profile);

/* Exact per-dispatch resource-record footprint selected by the package ABI.
 * The direct-buffer ABI uses one 0x100-byte record containing one hidden
 * pointer, up to eighteen visible pointers, and inline group counts. */
size_t agx_apple9_compute_resource_record_size(
   const struct agx_apple9_compute_profile *profile);

/* Exact total threadgroup-memory requirement carried by this profile.  The
 * value is validated against the selected opaque package ABI. */
uint32_t agx_apple9_compute_required_threadgroup_memory_bytes(
   const struct agx_apple9_compute_profile *profile);

/* Map a package argument record to the caller's Gallium buffer namespace and
 * binding.  Compiler-generated profiles may mix UBO inputs with SSBO inputs
 * and outputs without changing native package argument order. */
enum agx_apple9_compute_resource_kind agx_apple9_compute_resource_kind(
   const struct agx_apple9_compute_profile *profile, unsigned argument);

unsigned agx_apple9_compute_resource_binding(
   const struct agx_apple9_compute_profile *profile, unsigned argument);

uint32_t
agx_apple9_compute_read_mask(const struct agx_apple9_compute_profile *profile);

uint32_t
agx_apple9_compute_write_mask(const struct agx_apple9_compute_profile *profile);


/*
 * Direct CDM geometry is dispatch state.  Fixed-local-size profiles require
 * the compiled tuple, while variable-local-size profiles validate the tuple
 * supplied by the dispatch command.
 */
bool agx_apple9_compute_grid_supported(
   const struct agx_apple9_compute_profile *profile, const uint32_t global[3],
   const uint32_t local[3]);

/* Indirect dispatch is a launch/package ABI property. */
bool agx_apple9_compute_indirect_dispatch_supported(
   const struct agx_apple9_compute_profile *profile);

enum agx_apple9_compute_geometry_mode {
   AGX_APPLE9_COMPUTE_GEOMETRY_DIRECT,
   AGX_APPLE9_COMPUTE_GEOMETRY_INDIRECT,
};

struct agx_apple9_compute_geometry {
   enum agx_apple9_compute_geometry_mode mode;
   union {
      uint32_t threads[3];
      uint64_t group_counts;
   };
   uint32_t local[3];
};

/* Populate the group-count pointer and inline counts in a resource record. */
bool agx_apple9_build_compute_geometry_fields(
   void *record, size_t record_size, uint64_t record_address,
   const struct agx_apple9_compute_geometry *geometry);

/* Build immutable resource and launch records in the batch's USC pool. */
bool agx_apple9_prepare_compute_dispatch(
   struct agx_device *dev, struct agx_pool *usc_pool, struct agx_bo *body,
   const struct agx_apple9_compute_profile *profile, const uint64_t *resources,
   unsigned resource_count, uint64_t textures, uint64_t samplers,
   const struct agx_apple9_compute_geometry *geometry,
   uint64_t preamble_address, uint64_t *launch_address);

/* Append one dispatch record for a launch prepared from the same geometry.
 * indirect is the address of the indirect command; with indirect_local it
 * holds thread counts and local sizes. Returns the size of the record, or
 * zero if the state is invalid. Its last word is the barrier. */
size_t agx_apple9_dispatch_size(const struct agx_apple9_compute_geometry *geometry,
                                bool indirect_local);
size_t agx_apple9_emit_dispatch(
   void *out, uint64_t launch,
   const struct agx_apple9_compute_geometry *geometry, uint64_t indirect,
   bool indirect_local, const struct agx_apple9_compute_profile *profile);

bool agx_apple9_emit_direct_dispatch(
   void *out, uint64_t launch, const uint32_t global[3],
   const uint32_t local[3], const struct agx_apple9_compute_profile *profile);

/* Barrier word at the end of every dispatch record. The full barrier also
 * covers readers outside the stream. Between two dispatches on plain buffers
 * macOS only sets bits 5, 6 and 8, which makes short dispatches much cheaper.
 */
#define AGX_APPLE9_CDM_BARRIER_FULL   0x600fffffu
#define AGX_APPLE9_CDM_BARRIER_BUFFER 0x60000160u
#define AGX_APPLE9_CDM_BARRIER_NONE   0x60000000u
uint32_t agx_apple9_cdm_buffer_barrier(void);

bool agx_apple9_emit_indirect_dispatch(
   void *out, uint64_t launch, uint64_t indirect, const uint32_t local[3],
   bool indirect_local, const struct agx_apple9_compute_profile *profile);

void agx_apple9_pack_r32f_texture(void *out, uint64_t address, uint32_t width,
                                  uint32_t height, uint32_t stride_B);

/*
 * Apple9 command and shader ABIs are intentionally kept outside the older
 * genxml path.  G16 and G17 share the Apple9 core shader ISA with each other;
 * neither is treated as the incompatible Apple8 ISA used by G13/G14.  Their
 * render packet and compiler-container ABIs also need Apple9-specific
 * handling.  This first encoder is deliberately narrow: it describes the
 * direct triangle lists, with optional 16- or 32-bit indices.
 */
bool
agx_apple9_link_render_pipeline(struct agx_apple9_render_pipeline *pipeline,
                                struct agx_apple9_render_stage vertex,
                                struct agx_apple9_render_stage fragment);

bool agx_apple9_link_render_pipeline_with_prolog(
   struct agx_apple9_render_pipeline *pipeline,
   struct agx_apple9_render_stage vertex_prolog,
   struct agx_apple9_render_stage vertex,
   struct agx_apple9_render_stage fragment);

size_t
agx_apple9_direct_draw_size(const struct agx_apple9_render_pipeline *pipeline);

uint8_t *agx_apple9_emit_direct_draw(
   uint8_t *out, const struct agx_apple9_render_pipeline *pipeline,
   unsigned vertex_count, unsigned instance_count, unsigned vertex_start);

uint8_t *agx_apple9_emit_indirect_draw(
   uint8_t *out, const struct agx_apple9_render_pipeline *pipeline,
   uint64_t indirect);

#ifdef __cplusplus
}
#endif

#endif

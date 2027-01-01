/*
 * Copyright 2010 Red Hat Inc.
 * Copyright 2014-2017 Broadcom
 * Copyright 2019-2020 Collabora, Ltd.
 * Copyright 2006 VMware, Inc.
 * SPDX-License-Identifier: MIT
 */
#include "asahi/lib/agx_env.h"
#include <errno.h>
#include <dlfcn.h>
#include <stdio.h>
#include <xf86drm.h>
#include "util/os_time.h"
#include "asahi/compiler/agx_compile.h"
#include "asahi/layout/layout.h"
#include "asahi/lib/decode.h"
#include "asahi/lib/agx_g15_graphics.h"
#include "drm-uapi/asahi_drm.h"
#include "drm-uapi/drm_fourcc.h"
#include "frontend/winsys_handle.h"
#include "gallium/auxiliary/renderonly/renderonly.h"
#include "gallium/auxiliary/util/u_debug_cb.h"
#include "gallium/auxiliary/util/u_framebuffer.h"
#include "gallium/auxiliary/util/u_sample_positions.h"
#include "gallium/auxiliary/util/u_surface.h"
#include "gallium/auxiliary/util/u_transfer.h"
#include "gallium/auxiliary/util/u_transfer_helper.h"
#include "pipe/p_context.h"
#include "pipe/p_defines.h"
#include "pipe/p_screen.h"
#include "pipe/p_state.h"
#include "util/bitscan.h"
#include "util/format/u_format.h"
#include "util/format/u_formats.h"
#include "util/half_float.h"
#include "util/macros.h"
#include "util/os_misc.h"
#include "util/simple_mtx.h"
#include "util/timespec.h"
#include "util/u_drm.h"
#include "util/u_gen_mipmap.h"
#include "util/u_helpers.h"
#include "util/u_inlines.h"
#include "util/u_memory.h"
#include "util/u_process.h"
#include "util/u_resource.h"
#include "util/u_screen.h"
#include "util/u_upload_mgr.h"
#include "util/xmlconfig.h"
#include "agx_bg_eot.h"
#include "asahi/lib/agx_apple9.h"
#include "agx_bo.h"
#include "agx_device.h"
#include "agx_disk_cache.h"
#include "agx_fence.h"
#include "agx_helpers.h"
#include "agx_pack.h"
#include "agx_public.h"
#include "agx_state.h"
#include "agx_tilebuffer.h"
#include "shader_enums.h"

uint64_t agx_best_modifiers[] = {
   DRM_FORMAT_MOD_APPLE_GPU_TILED_COMPRESSED,
   DRM_FORMAT_MOD_APPLE_GPU_TILED,
   DRM_FORMAT_MOD_LINEAR,
};

/* These limits are arbitrarily chosen and subject to change as
 * we discover more workloads with heavy shadowing.
 *
 * Maximum size of a shadowed object in bytes.
 * Hint: 1024x1024xRGBA8 = 4 MiB. Go higher for compression.
 */
#define MAX_SHADOW_BYTES (6 * 1024 * 1024)

/* Maximum cumulative size to shadow an object before we flush.
 * Allows shadowing a 4MiB + meta object 8 times with the logic
 * below (+1 shadow offset implied).
 */
#define MAX_TOTAL_SHADOW_BYTES (32 * 1024 * 1024)

void agx_init_state_functions(struct pipe_context *ctx);

/*
 * resource
 */

const static char *s_tiling[] = {
   [AIL_TILING_LINEAR] = "LINR",
   [AIL_TILING_GPU] = "GPU",
};

#define rsrc_debug(res, ...)                                                   \
   do {                                                                        \
      if (agx_device((res)->base.screen)->debug & AGX_DBG_RESOURCE)            \
         agx_msg(__VA_ARGS__);                                                 \
   } while (0)

static void
agx_resource_debug(struct agx_resource *res, const char *msg)
{
   if (!(agx_device(res->base.screen)->debug & AGX_DBG_RESOURCE))
      return;

   int ino = -1;
   if (res->bo->prime_fd >= 0) {
      struct stat sb;
      if (!fstat(res->bo->prime_fd, &sb))
         ino = sb.st_ino;
   }

   agx_msg(
      "%s%s %dx%dx%d %dL %d/%dM %dS M:%llx %s%s %s%s S:0x%llx LS:0x%llx CS:0x%llx "
      "Base=0x%llx Size=0x%llx Meta=0x%llx/0x%llx (%s) %s%s%s%s%s%sfd:%d(%d) B:%x H:%x/%x @ %p\n",
      msg ?: "", util_format_short_name(res->base.format), res->base.width0,
      res->base.height0, res->base.depth0, res->base.array_size,
      res->base.last_level, res->layout.levels, res->layout.sample_count_sa,
      (long long)res->modifier, s_tiling[res->layout.tiling],
      res->layout.compressed ? " COMP" : "",
      res->layout.mipmapped_z ? "MZ " : "",
      res->layout.page_aligned_layers ? "PL " : "",
      (long long)res->layout.linear_stride_B,
      (long long)res->layout.layer_stride_B,
      (long long)res->layout.compression_layer_stride_B,
      (long long)res->bo->va->addr, (long long)res->layout.size_B,
      res->layout.metadata_offset_B
         ? ((long long)res->bo->va->addr + res->layout.metadata_offset_B)
         : 0,
      (long long)res->layout.metadata_offset_B, res->bo->label,
      res->bo->flags & AGX_BO_SHARED ? "SH " : "",
      res->bo->flags & AGX_BO_LOW_VA ? "LO " : "",
      res->bo->flags & AGX_BO_EXEC ? "EX " : "",
      res->bo->flags & AGX_BO_WRITEBACK ? "WB " : "",
      res->bo->flags & AGX_BO_SHAREABLE ? "SA " : "",
      res->bo->flags & AGX_BO_READONLY ? "RO " : "", res->bo->prime_fd, ino,
      res->base.bind, res->bo->handle, res->bo->uapi_handle, res);
}

static void
agx_resource_setup(struct agx_resource *nresource)
{
   struct pipe_resource *templ = &nresource->base;

   nresource->layout = (struct ail_layout){
      .tiling = ail_drm_modifier_to_tiling(nresource->modifier),
      .compressed = ail_is_drm_modifier_compressed(nresource->modifier),
      .mipmapped_z = templ->target == PIPE_TEXTURE_3D,
      .format = templ->format,
      .width_px = templ->width0,
      .height_px = templ->height0,
      .depth_px = templ->depth0 * templ->array_size,
      .sample_count_sa = MAX2(templ->nr_samples, 1),
      .levels = templ->last_level + 1,
      .writeable_image = templ->bind & PIPE_BIND_SHADER_IMAGE,

      /* Ostensibly this should be based on the bind, but Gallium bind flags are
       * notoriously unreliable. The only cost of setting this excessively is a
       * bit of extra memory use for layered textures, which isn't worth trying
       * to optimize.
       */
      .renderable = true,
   };
}

/* Every Apple9 texture may later become a render attachment, regardless of
 * its initial bind flags. Enforce the descriptor layout at creation/import,
 * before an unsupported layout can reach sampling or native bulk export.
 * BO virtual addresses are page aligned; mip and layer offsets preserve the
 * PBE's 16-byte address granularity. Buffer resources use separate addressing. */
static bool
agx_resource_layout_valid(struct agx_device *dev, const struct agx_resource *rsrc)
{
   if (!agx_apple9_direct_render_enabled(dev) || rsrc->base.target == PIPE_BUFFER)
      return true;

   const struct ail_layout *layout = &rsrc->layout;
   if (layout->layer_stride_B & 15)
      return false;
   for (unsigned level = 0; level < layout->levels; ++level) {
      if (layout->level_offsets_B[level] & 15)
         return false;
   }
   if (layout->tiling == AIL_TILING_LINEAR) {
      unsigned stride = ail_get_linear_stride_B(layout, 0);
      if (!stride || (stride & 15) || stride > AGX_APPLE9_MAX_LINEAR_STRIDE)
         return false;
   }
   return true;
}

static struct pipe_resource *
agx_resource_from_handle(struct pipe_screen *pscreen,
                         const struct pipe_resource *templat,
                         struct winsys_handle *whandle, unsigned usage)
{
   struct agx_device *dev = agx_device(pscreen);
   struct agx_resource *rsc;
   struct pipe_resource *prsc;

   assert(whandle->type == WINSYS_HANDLE_TYPE_FD);

   rsc = CALLOC_STRUCT(agx_resource);
   if (!rsc)
      return NULL;

   rsc->modifier = whandle->modifier == DRM_FORMAT_MOD_INVALID
                      ? DRM_FORMAT_MOD_LINEAR
                      : whandle->modifier;

   /* We need strides to be aligned. ail asserts this, but we want to fail
    * gracefully so the app can handle the error.
    */
   if (rsc->modifier == DRM_FORMAT_MOD_LINEAR && (whandle->stride % 16) != 0) {
      FREE(rsc);
      return NULL;
   }

   /* Apple9 samples the imported allocation directly. Reject layouts which
    * cannot be represented instead of silently copying external storage.
    * T8132 Metal also requires 16-byte offsets; pitches above 1 MiB fail to
    * address subsequent rows correctly on both Metal and our native path.
    */
   if (agx_apple9_direct_render_enabled(dev) &&
       rsc->modifier == DRM_FORMAT_MOD_LINEAR &&
       templat->target != PIPE_BUFFER &&
       ((whandle->offset & 15) || !whandle->stride ||
        whandle->stride > AGX_APPLE9_MAX_LINEAR_STRIDE)) {
      FREE(rsc);
      return NULL;
   }

   prsc = &rsc->base;

   *prsc = *templat;

   pipe_reference_init(&prsc->reference, 1);
   prsc->screen = pscreen;

   /* Set PIPE_BIND_SCANOUT for lazy on-demand creation of renderonly
    * scanout resource if agx_resource_get_handle is called for
    * WINSYS_HANDLE_TYPE_KMS on a kms-ro screen.
    */
   prsc->bind |= PIPE_BIND_SHARED | PIPE_BIND_SCANOUT;

   rsc->bo = agx_bo_import(dev, whandle->handle);
   /* Sometimes an import can fail e.g. on an invalid buffer fd, out of
    * memory space to mmap it etc.
    */
   if (!rsc->bo) {
      FREE(rsc);
      return NULL;
   }

   agx_resource_setup(rsc);

   if (rsc->layout.tiling == AIL_TILING_LINEAR) {
      rsc->layout.linear_stride_B = whandle->stride;
      rsc->layout.level_offsets_B[0] = whandle->offset;
   } else if (whandle->stride != ail_get_wsi_stride_B(&rsc->layout, 0) ||
              whandle->offset != 0) {
      FREE(rsc);
      return NULL;
   }

   ail_make_miptree(&rsc->layout);
   if (!agx_resource_layout_valid(dev, rsc)) {
      agx_bo_unreference(dev, rsc->bo);
      FREE(rsc);
      return NULL;
   }

   /* G15: the padding agx_resource_create gives a narrow GPU-tiled texture
    * (see there). An import recomputes the unpadded layout size; take the
    * padded size back when the buffer provides it, as Mesa's own exports
    * do, so rendering into the import passes the kernel's size check. */
   if (dev->g15_graphics && prsc->target != PIPE_BUFFER &&
       rsc->layout.tiling != AIL_TILING_LINEAR) {
      uint64_t need = rsc->layout.level_offsets_B[0] +
                      agx_g15_graphics_target_stride(prsc->width0) *
                         (uint64_t)prsc->height0;
      need = ALIGN_POT(need, AIL_CACHELINE);
      if (rsc->layout.size_B < need && rsc->bo->size >= need)
         rsc->layout.size_B = need;
   }

   if (prsc->target == PIPE_BUFFER) {
      assert(rsc->layout.tiling == AIL_TILING_LINEAR);
      util_range_init(&rsc->valid_buffer_range);
   }

   agx_resource_debug(rsc, "Import: ");

   return prsc;
}

static bool
agx_resource_get_handle(struct pipe_screen *pscreen, struct pipe_context *ctx,
                        struct pipe_resource *pt, struct winsys_handle *handle,
                        unsigned usage)
{
   struct agx_device *dev = agx_device(pscreen);
   struct pipe_resource *cur = pt;

   /* Even though asahi doesn't support multi-planar formats, we
    * can get here through GBM, which does. Walk the list of planes
    * to find the right one.
    */
   for (int i = 0; i < handle->plane; i++) {
      cur = cur->next;
      if (!cur)
         return false;
   }

   struct agx_resource *rsrc = agx_resource(cur);

   if (handle->type == WINSYS_HANDLE_TYPE_KMS && dev->ro) {
      rsrc_debug(rsrc, "Get handle: %p (KMS RO)\n", rsrc);

      if (!rsrc->scanout && dev->ro && (rsrc->base.bind & PIPE_BIND_SCANOUT)) {
         rsrc->scanout =
            renderonly_scanout_for_resource(&rsrc->base, dev->ro, NULL);
      }

      if (!rsrc->scanout)
         return false;

      return renderonly_get_handle(rsrc->scanout, handle);
   } else if (handle->type == WINSYS_HANDLE_TYPE_KMS) {
      rsrc_debug(rsrc, "Get handle: %p (KMS)\n", rsrc);

      /* BO must be considered shared at this point. */
      agx_bo_make_shared(dev, rsrc->bo);

      handle->handle = rsrc->bo->handle;
   } else if (handle->type == WINSYS_HANDLE_TYPE_FD) {
      int fd = agx_bo_export(dev, rsrc->bo);

      if (fd < 0)
         return false;

      handle->handle = fd;
      if (dev->debug & AGX_DBG_RESOURCE) {
         struct stat sb;
         fstat(rsrc->bo->prime_fd, &sb);
         agx_msg("Get handle: %p (FD %d/%ld)\n", rsrc, fd, (long)sb.st_ino);
      }
   } else {
      /* Other handle types not supported */
      return false;
   }

   handle->stride = ail_get_wsi_stride_B(&rsrc->layout, 0);
   handle->size = rsrc->layout.size_B;
   handle->offset = rsrc->layout.level_offsets_B[0];
   handle->format = rsrc->layout.format;
   handle->modifier = rsrc->modifier;

   return true;
}

static bool
agx_resource_get_param(struct pipe_screen *pscreen, struct pipe_context *pctx,
                       struct pipe_resource *prsc, unsigned plane,
                       unsigned layer, unsigned level,
                       enum pipe_resource_param param, unsigned usage,
                       uint64_t *value)
{
   struct agx_resource *rsrc =
      (struct agx_resource *)util_resource_at_index(prsc, plane);

   switch (param) {
   case PIPE_RESOURCE_PARAM_STRIDE:
      *value = ail_get_wsi_stride_B(&rsrc->layout, level);
      return true;
   case PIPE_RESOURCE_PARAM_OFFSET:
      *value = rsrc->layout.level_offsets_B[level];
      return true;
   case PIPE_RESOURCE_PARAM_MODIFIER:
      *value = rsrc->modifier;
      return true;
   case PIPE_RESOURCE_PARAM_NPLANES:
      /* We don't support multi-planar formats, but we should still handle
       * this case for GBM shared resources.
       */
      *value = util_resource_num(prsc);
      return true;
   default:
      return false;
   }
}

static bool
agx_is_2d(enum pipe_texture_target target)
{
   return (target == PIPE_TEXTURE_2D || target == PIPE_TEXTURE_RECT);
}

static bool
agx_linear_allowed(const struct agx_resource *pres)
{
   /* Mipmapping not allowed with linear */
   if (pres->base.last_level != 0)
      return false;

   /* Depth/stencil buffers must not be linear */
   if (pres->base.bind & PIPE_BIND_DEPTH_STENCIL)
      return false;

   /* Multisampling not allowed with linear */
   if (pres->base.nr_samples > 1)
      return false;

   /* Block compression not allowed with linear */
   if (util_format_is_compressed(pres->base.format))
      return false;

   switch (pres->base.target) {
   /* Buffers are always linear, even with image atomics */
   case PIPE_BUFFER:

   /* Linear textures require specifying their strides explicitly, which only
    * works for 2D textures. Rectangle textures are a special case of 2D.
    *
    * 1D textures only exist in GLES and are lowered to 2D to bypass hardware
    * limitations.
    *
    * However, we don't want to support this case in the image atomic
    * implementation, so linear shader images are specially forbidden.
    */
   case PIPE_TEXTURE_1D:
   case PIPE_TEXTURE_1D_ARRAY:
   case PIPE_TEXTURE_2D:
   case PIPE_TEXTURE_2D_ARRAY:
   case PIPE_TEXTURE_RECT:
      if (pres->base.bind & PIPE_BIND_SHADER_IMAGE)
         return false;

      break;

   /* No other texture type can specify a stride */
   default:
      return false;
   }

   return true;
}

static bool
agx_twiddled_allowed(const struct agx_resource *pres)
{
   /* Certain binds force linear */
   if (pres->base.bind & (PIPE_BIND_DISPLAY_TARGET | PIPE_BIND_LINEAR))
      return false;

   /* Buffers must be linear */
   if (pres->base.target == PIPE_BUFFER)
      return false;

   /* Anything else may be twiddled */
   return true;
}

static bool
agx_compression_allowed(const struct agx_resource *pres)
{
   /* Allow disabling compression for debugging */
   if (agx_device(pres->base.screen)->debug & AGX_DBG_NOCOMPRESS) {
      rsrc_debug(pres, "No compression: disabled\n");
      return false;
   }

   /* Limited to renderable */
   if (pres->base.bind &
       ~(PIPE_BIND_SAMPLER_VIEW | PIPE_BIND_RENDER_TARGET |
         PIPE_BIND_DEPTH_STENCIL | PIPE_BIND_SHARED | PIPE_BIND_SCANOUT)) {
      rsrc_debug(pres, "No compression: not renderable\n");
      return false;
   }

   if (!ail_can_compress(pres->base.format, pres->base.width0,
                         pres->base.height0, MAX2(pres->base.nr_samples, 1))) {
      rsrc_debug(pres, "No compression: incompatible layout\n");
      return false;
   }

   if (pres->base.format == PIPE_FORMAT_R9G9B9E5_FLOAT) {
      rsrc_debug(pres, "No compression: RGB9E5 copies need work\n");
      return false;
   }

   /* G15: compression is not qualified (ZLS depth is uncompressed in the
    * native captures), and a compressed resource's CPU access goes through
    * a staging blit that the bridge's copy path turns back into a mapping
    * of the same resource, recursing without end. */
   if (agx_device(pres->base.screen)->g15_graphics) {
      rsrc_debug(pres, "No compression: G15\n");
      return false;
   }

   return true;
}

static uint64_t
agx_select_modifier_from_list(const struct agx_resource *pres,
                              const uint64_t *modifiers, int count)
{
   if (agx_twiddled_allowed(pres) && agx_compression_allowed(pres) &&
       drm_find_modifier(DRM_FORMAT_MOD_APPLE_GPU_TILED_COMPRESSED, modifiers,
                         count))
      return DRM_FORMAT_MOD_APPLE_GPU_TILED_COMPRESSED;

   if (agx_twiddled_allowed(pres) &&
       drm_find_modifier(DRM_FORMAT_MOD_APPLE_GPU_TILED, modifiers, count))
      return DRM_FORMAT_MOD_APPLE_GPU_TILED;

   if (agx_linear_allowed(pres) &&
       drm_find_modifier(DRM_FORMAT_MOD_LINEAR, modifiers, count))
      return DRM_FORMAT_MOD_LINEAR;

   /* We didn't find anything */
   return DRM_FORMAT_MOD_INVALID;
}

static uint64_t
agx_select_best_modifier(const struct agx_resource *pres)
{
   /* Prefer linear for staging resources, which should be as fast as possible
    * to write from the CPU.
    */
   if (agx_linear_allowed(pres) && pres->base.usage == PIPE_USAGE_STAGING)
      return DRM_FORMAT_MOD_LINEAR;

   /* For SCANOUT or SHARED resources with no explicit modifier selection, force
    * linear since we cannot expect consumers to correctly pass through the
    * modifier (unless linear is not allowed at all).
    */
   if (agx_linear_allowed(pres) &&
       pres->base.bind & (PIPE_BIND_SCANOUT | PIPE_BIND_SHARED)) {
      return DRM_FORMAT_MOD_LINEAR;
   }

   if (agx_twiddled_allowed(pres)) {
      if (agx_compression_allowed(pres))
         return DRM_FORMAT_MOD_APPLE_GPU_TILED_COMPRESSED;
      else
         return DRM_FORMAT_MOD_APPLE_GPU_TILED;
   }

   if (agx_linear_allowed(pres))
      return DRM_FORMAT_MOD_LINEAR;
   else
      return DRM_FORMAT_MOD_INVALID;
}

static struct pipe_resource *
agx_resource_create_with_modifiers(struct pipe_screen *screen,
                                   const struct pipe_resource *templ_in,
                                   const uint64_t *modifiers, int count)
{
   struct agx_device *dev = agx_device(screen);
   struct agx_resource *nresource;

   /* ASAHI_G15_FAKE_MSAA with ASAHI_G15_MSAA=0: multisampled resources are
    * single-sampled; the frontend's resolve then becomes a plain copy (no
    * anti-aliasing). */
   struct pipe_resource fake_ss;
   const struct pipe_resource *templ = templ_in;
   if (dev->g15_graphics && templ_in->nr_samples > 1 && !agx_g15_msaa() &&
       AGX_ENV("ASAHI_G15_FAKE_MSAA")) {
      fake_ss = *templ_in;
      fake_ss.nr_samples = fake_ss.nr_storage_samples = 1;
      templ = &fake_ss;
   }

   nresource = CALLOC_STRUCT(agx_resource);
   if (!nresource)
      return NULL;

   nresource->base = *templ;
   nresource->base.screen = screen;

   /* The bridge's end-of-tile program writes a linear target. Other sizes
    * and formats are created too; the draw and flush gates refuse them. */
   if (dev->g15_graphics && !dev->g15_formats &&
       (templ->bind & PIPE_BIND_RENDER_TARGET)) {
      static const uint64_t linear = DRM_FORMAT_MOD_LINEAR;
      bool allowed = !modifiers;
      for (int i = 0; modifiers && i < count; ++i)
         allowed |= modifiers[i] == DRM_FORMAT_MOD_LINEAR;
      if (allowed) {
         modifiers = &linear;
         count = 1;
      }
   }

   if (modifiers) {
      nresource->modifier =
         agx_select_modifier_from_list(nresource, modifiers, count);
   } else {
      nresource->modifier = agx_select_best_modifier(nresource);
   }

   /* There may not be a matching modifier, bail if so */
   if (nresource->modifier == DRM_FORMAT_MOD_INVALID) {
      free(nresource);
      return NULL;
   }

   /* If there's only 1 layer and there's no compression, there's no harm in
    * inferring the shader image flag. Do so to avoid reallocation in case the
    * resource is later used as an image.
    */
   if (!ail_is_drm_modifier_compressed(nresource->modifier) &&
       templ->depth0 == 1) {

      nresource->base.bind |= PIPE_BIND_SHADER_IMAGE;
   }

   nresource->mipmapped = (templ->last_level > 0);

   assert(templ->format != PIPE_FORMAT_Z24X8_UNORM &&
          templ->format != PIPE_FORMAT_Z24_UNORM_S8_UINT &&
          "u_transfer_helper should have lowered");

   agx_resource_setup(nresource);

   /* G15 colour-format promotion (see agx_g15_promoted_storage). Shared,
    * scanout and linear-only resources keep their real format. */
   if (dev->g15_graphics && templ->target != PIPE_BUFFER &&
       templ->nr_samples <= 1 &&
       !(templ->bind & (PIPE_BIND_SHARED | PIPE_BIND_SCANOUT |
                        PIPE_BIND_DISPLAY_TARGET | PIPE_BIND_LINEAR)) &&
       AGX_ENV("ASAHI_G15_PROMOTE")) {
      enum pipe_format storage = agx_g15_promoted_storage(templ->format);
      if (storage != PIPE_FORMAT_NONE)
         nresource->layout.format = storage;
   }

   pipe_reference_init(&nresource->base.reference, 1);

   ail_make_miptree(&nresource->layout);
   if (!agx_resource_layout_valid(dev, nresource)) {
      FREE(nresource);
      return NULL;
   }

   /* G15: the kernel checks a render target's size as if it were linear,
    * against its 128-byte-aligned row times its height. A narrow GPU-tiled
    * texture uses the small power-of-two layout and is smaller than that
    * (3x766 RGBA8: 16 KiB against 96 KiB), so rendering to it failed with
    * EINVAL. Pad such textures to the size the kernel expects; the layout
    * itself is unchanged. Mip levels are smaller, so level 0 covers them.
    * Shared and scanout textures too: Chrome renders into 2x2 SharedImages
    * (128 bytes tiled); a larger buffer with the same layout is harmless to
    * importers and to the display controller. agx_resource_from_handle
    * restores the padded size on import. */
   if (dev->g15_graphics && templ->target != PIPE_BUFFER &&
       nresource->layout.tiling != AIL_TILING_LINEAR) {
      uint64_t need = nresource->layout.level_offsets_B[0] +
                      agx_g15_graphics_target_stride(templ->width0) *
                         (uint64_t)templ->height0;
      if (nresource->layout.size_B < need)
         nresource->layout.size_B = ALIGN_POT(need, AIL_CACHELINE);
   }

   /* G15 (row 5): the kernel bounds a depth or stencil buffer by the large
    * page layout (Z32F 64x64, Z16 128x64, S8 128x128 pixels per 16 KiB).
    * A buffer under one page per side uses Mesa's smaller power-of-two
    * layout; pad it so it holds either layout. */
   if (dev->g15_graphics && templ->target != PIPE_BUFFER &&
       util_format_is_depth_or_stencil(nresource->layout.format)) {
      enum pipe_format f = nresource->layout.format;
      unsigned pw = f == PIPE_FORMAT_Z32_FLOAT ? 64 : 128;
      unsigned ph = f == PIPE_FORMAT_S8_UINT ? 128 : 64;
      uint64_t need = nresource->layout.level_offsets_B[0] +
                      (uint64_t)DIV_ROUND_UP(templ->width0, pw) *
                         DIV_ROUND_UP(templ->height0, ph) * 0x4000;
      if (nresource->layout.size_B < need)
         nresource->layout.size_B = ALIGN_POT(need, AIL_CACHELINE);
   }

   /* Fail Piglit's obnoxious allocations */
   if (nresource->layout.size_B >= (1ull << 32)) {
      free(nresource);
      return NULL;
   }

   if (templ->target == PIPE_BUFFER) {
      assert(nresource->layout.tiling == AIL_TILING_LINEAR);
      util_range_init(&nresource->valid_buffer_range);
   }

   /* Guess a label based on the bind */
   unsigned bind = templ->bind;

   const char *label = (bind & PIPE_BIND_INDEX_BUFFER)     ? "Index buffer"
                       : (bind & PIPE_BIND_SCANOUT)        ? "Scanout"
                       : (bind & PIPE_BIND_DISPLAY_TARGET) ? "Display target"
                       : (bind & PIPE_BIND_SHARED)         ? "Shared resource"
                       : (bind & PIPE_BIND_RENDER_TARGET)  ? "Render target"
                       : (bind & PIPE_BIND_DEPTH_STENCIL)
                          ? "Depth/stencil buffer"
                       : (bind & PIPE_BIND_SAMPLER_VIEW)    ? "Texture"
                       : (bind & PIPE_BIND_VERTEX_BUFFER)   ? "Vertex buffer"
                       : (bind & PIPE_BIND_CONSTANT_BUFFER) ? "Constant buffer"
                       : (bind & PIPE_BIND_GLOBAL)          ? "Global memory"
                       : (bind & PIPE_BIND_SHADER_BUFFER)   ? "Shader buffer"
                       : (bind & PIPE_BIND_SHADER_IMAGE)    ? "Shader image"
                                                            : "Other resource";

   uint32_t create_flags = 0;
   /* Apple9 index commands address the fixed USC aperture. Buffer bind flags
    * describe the initial use, not every legal future binding: GL can create
    * an array/copy buffer and later use the same storage for element indices.
    * Keep buffer resources addressable by the index fetcher from allocation.
    * OpenCL memory is never an index buffer, and the aperture is too small for
    * it (3.75 GiB on G15): it goes to the main heap.
    */
   if (agx_apple9_direct_render_enabled(dev) && templ->target == PIPE_BUFFER &&
       !(bind & PIPE_BIND_GLOBAL))
      create_flags |= AGX_BO_LOW_VA;

   /* Default to write-combine resources, but use writeback if that is expected
    * to be beneficial.
    */
   if (nresource->base.usage == PIPE_USAGE_STAGING ||
       (nresource->base.flags & PIPE_RESOURCE_FLAG_MAP_COHERENT)) {

      create_flags |= AGX_BO_WRITEBACK;
   }

   /* OpenCL buffers have no usage hint and are often read by the CPU, which is
    * very slow through a write-combine mapping. The GPU snoops the CPU caches.
    */
   if (templ->target == PIPE_BUFFER && (bind & PIPE_BIND_GLOBAL))
      create_flags |= AGX_BO_WRITEBACK;

   /* Allow disabling write-combine to debug performance issues */
   if (dev->debug & AGX_DBG_NOWC) {
      create_flags |= AGX_BO_WRITEBACK;
   }

   /* Create buffers that might be shared with the SHAREABLE flag */
   if (bind & (PIPE_BIND_SCANOUT | PIPE_BIND_DISPLAY_TARGET | PIPE_BIND_SHARED))
      create_flags |= AGX_BO_SHAREABLE;

   nresource->bo =
      agx_bo_create(dev, nresource->layout.size_B, 0, create_flags, label);

   if (!nresource->bo) {
      FREE(nresource);
      return NULL;
   }

   /* Tiled transfers expose staging memory, never the BO pointer. Other maps
    * revoke this optional shim optimization. Imported/shared and already mapped
    * BOs stay on content comparison, including persistent linear mappings. */
   if (nresource->modifier != DRM_FORMAT_MOD_LINEAR &&
       !(create_flags & AGX_BO_SHAREABLE) && !nresource->bo->_map) {
      typedef uint64_t *(*epoch_fn)(int, uint32_t);
      epoch_fn get_epoch = (epoch_fn)dlsym(RTLD_DEFAULT, "asahi_m1n1_cpu_epoch");
      if (get_epoch) {
         nresource->bo->shim_cpu_epoch =
            get_epoch(dev->fd, nresource->bo->uapi_handle);
         if (nresource->bo->shim_cpu_epoch)
            *nresource->bo->shim_cpu_epoch = 1;
      }
   }

   agx_resource_debug(nresource, "New: ");
   return &nresource->base;
}

static struct pipe_resource *
agx_resource_create(struct pipe_screen *screen,
                    const struct pipe_resource *templ)
{
   return agx_resource_create_with_modifiers(screen, templ, NULL, 0);
}

static void
agx_resource_destroy(struct pipe_screen *screen, struct pipe_resource *prsrc)
{
   struct agx_resource *rsrc = (struct agx_resource *)prsrc;
   struct agx_screen *agx_screen = (struct agx_screen *)screen;

   agx_resource_debug(rsrc, "Destroy: ");

   if (prsrc->target == PIPE_BUFFER)
      util_range_destroy(&rsrc->valid_buffer_range);

   if (rsrc->scanout)
      renderonly_scanout_destroy(rsrc->scanout, agx_screen->dev.ro);

   agx_bo_unreference(&agx_screen->dev, rsrc->bo);
   FREE(rsrc);
}

void
agx_batch_track_image(struct agx_batch *batch, struct pipe_image_view *image,
                      mesa_shader_stage stage)
{
   struct agx_resource *rsrc = agx_resource(image->resource);

   if (image->shader_access & PIPE_IMAGE_ACCESS_WRITE) {
      batch->incoherent_writes = true;

      if (rsrc->base.target == PIPE_BUFFER) {
         if (stage == MESA_SHADER_FRAGMENT)
            agx_batch_writes_fragment_range(batch, rsrc, image->u.buf.offset,
                                            image->u.buf.size);
         else
            agx_batch_writes_range(batch, rsrc, image->u.buf.offset,
                                   image->u.buf.size);
      } else if (stage == MESA_SHADER_FRAGMENT) {
         agx_batch_writes_fragment(batch, rsrc, image->u.tex.level);
      } else {
         agx_batch_writes(batch, rsrc, image->u.tex.level);
      }
   } else if (stage == MESA_SHADER_FRAGMENT) {
      agx_batch_reads_fragment(batch, rsrc);
   } else {
      agx_batch_reads(batch, rsrc);
   }
}

/*
 * transfer
 */

/*
 * CPU transfers of G15-promoted textures (agx_g15_promoted_storage): map the
 * RGBA8 storage through the normal path and hand the caller a staging copy in
 * the API format, translated in both directions.
 */
struct agx_g15_promo_transfer {
   struct pipe_transfer base;
   struct pipe_transfer *inner;
   uint8_t *inner_map;
   uint8_t *staging;
};

static void *
agx_g15_texture_map(struct pipe_context *pctx, struct pipe_resource *resource,
                    unsigned level, unsigned usage, const struct pipe_box *box,
                    struct pipe_transfer **out_transfer)
{
   struct agx_resource *rsrc = agx_resource(resource);

   if (!agx_g15_is_promoted(rsrc))
      return u_transfer_helper_transfer_map(pctx, resource, level, usage, box,
                                            out_transfer);

   if (usage & (PIPE_MAP_DIRECTLY | PIPE_MAP_PERSISTENT | PIPE_MAP_COHERENT))
      return NULL;

   /* Bytes in the box the caller doesn't write must survive the write-back,
    * so read the old contents unless the range is discarded. */
   unsigned inner_usage = usage;
   if ((usage & PIPE_MAP_WRITE) &&
       !(usage & (PIPE_MAP_DISCARD_RANGE | PIPE_MAP_DISCARD_WHOLE_RESOURCE)))
      inner_usage |= PIPE_MAP_READ;

   struct agx_g15_promo_transfer *t = CALLOC_STRUCT(agx_g15_promo_transfer);
   if (!t)
      return NULL;

   t->inner_map = u_transfer_helper_transfer_map(pctx, resource, level,
                                                 inner_usage, box, &t->inner);
   if (!t->inner_map) {
      FREE(t);
      return NULL;
   }

   enum pipe_format api = resource->format;
   enum pipe_format storage = rsrc->layout.format;

   t->base.level = level;
   t->base.usage = usage;
   t->base.box = *box;
   pipe_resource_reference(&t->base.resource, resource);
   t->base.stride = util_format_get_stride(api, box->width);
   t->base.layer_stride =
      util_format_get_2d_size(api, t->base.stride, box->height);
   t->staging = calloc(t->base.layer_stride, MAX2(box->depth, 1));
   if (!t->staging) {
      u_transfer_helper_transfer_unmap(pctx, t->inner);
      pipe_resource_reference(&t->base.resource, NULL);
      FREE(t);
      return NULL;
   }

   if (inner_usage & PIPE_MAP_READ) {
      for (int z = 0; z < box->depth; ++z) {
         util_format_translate(api, t->staging + z * t->base.layer_stride,
                               t->base.stride, 0, 0, storage,
                               t->inner_map + z * t->inner->layer_stride,
                               t->inner->stride, 0, 0, box->width,
                               box->height);
      }
   }

   *out_transfer = &t->base;
   return t->staging;
}

static void
agx_g15_texture_unmap(struct pipe_context *pctx,
                      struct pipe_transfer *transfer)
{
   if (!agx_g15_is_promoted(agx_resource(transfer->resource))) {
      u_transfer_helper_transfer_unmap(pctx, transfer);
      return;
   }

   struct agx_g15_promo_transfer *t =
      (struct agx_g15_promo_transfer *)transfer;
   const struct pipe_box *box = &transfer->box;

   if (transfer->usage & PIPE_MAP_WRITE) {
      for (int z = 0; z < box->depth; ++z) {
         util_format_translate(agx_resource(transfer->resource)->layout.format,
                               t->inner_map + z * t->inner->layer_stride,
                               t->inner->stride, 0, 0,
                               transfer->resource->format,
                               t->staging + z * transfer->layer_stride,
                               transfer->stride, 0, 0, box->width,
                               box->height);
      }
   }

   u_transfer_helper_transfer_unmap(pctx, t->inner);
   free(t->staging);
   pipe_resource_reference(&t->base.resource, NULL);
   FREE(t);
}

static void
agx_g15_transfer_flush_region(struct pipe_context *pctx,
                              struct pipe_transfer *transfer,
                              const struct pipe_box *box)
{
   /* Promoted textures are written back in agx_g15_texture_unmap. */
   if (transfer->resource->target != PIPE_BUFFER &&
       agx_g15_is_promoted(agx_resource(transfer->resource)))
      return;
   u_transfer_helper_transfer_flush_region(pctx, transfer, box);
}

static void
agx_transfer_flush_region(struct pipe_context *pipe,
                          struct pipe_transfer *transfer,
                          const struct pipe_box *box)
{
}

/* Reallocate the backing buffer of a resource, returns true if successful */
static bool
agx_shadow(struct agx_context *ctx, struct agx_resource *rsrc, bool needs_copy)
{
   struct agx_device *dev = agx_device(ctx->base.screen);
   struct agx_bo *old = rsrc->bo;
   size_t size = rsrc->layout.size_B;
   unsigned flags = old->flags;

   if (dev->debug & AGX_DBG_NOSHADOW)
      return false;

   /* If a resource is (or could be) shared, shadowing would desync across
    * processes. (It's also not what this path is for.)
    */
   if (flags & (AGX_BO_SHARED | AGX_BO_SHAREABLE))
      return false;

   /* Do not shadow resources that are too large */
   if (size > MAX_SHADOW_BYTES && needs_copy)
      return false;

   /* Do not shadow resources too much */
   if (rsrc->shadowed_bytes >= MAX_TOTAL_SHADOW_BYTES && needs_copy)
      return false;

   rsrc->shadowed_bytes += size;

   /* If we need to copy, we reallocate the resource with cached-coherent
    * memory. This is a heuristic: it assumes that if the app needs a shadows
    * (with a copy) now, it will again need to shadow-and-copy the same resource
    * in the future. This accelerates the later copies, since otherwise the copy
    * involves reading uncached memory.
    */
   if (needs_copy)
      flags |= AGX_BO_WRITEBACK;

   struct agx_bo *new_ = agx_bo_create(dev, size, 0, flags, old->label);

   /* If allocation failed, we can fallback on a flush gracefully*/
   if (new_ == NULL)
      return false;

   if (needs_copy) {
      /* A completed GPU writer may still own the authoritative contents on
       * transports with separate CPU and GPU memory. Fetch them before copying
       * untouched pixels into the replacement allocation.
       */
      if (!agx_bo_sync_cpu_read(old)) {
         agx_bo_unreference(dev, new_);
         return false;
      }

      perf_debug_ctx(ctx, "Shadowing %zu bytes on the CPU (%s)", size,
                     (old->flags & AGX_BO_WRITEBACK) ? "cached" : "uncached");
      agx_resource_debug(rsrc, "Shadowed: ");

      memcpy(agx_bo_map(new_), agx_bo_map(old), size);
   }

   /* Swap the pointers, dropping a reference */
   agx_bo_unreference(dev, rsrc->bo);
   rsrc->bo = new_;

   /* Reemit descriptors using this resource */
   agx_dirty_all(ctx);
   return true;
}

/*
 * Perform the required synchronization before a transfer_map operation can
 * complete. This may require syncing batches.
 */
static void
agx_prepare_for_map(struct agx_context *ctx, struct agx_resource *rsrc,
                    unsigned level,
                    unsigned usage, /* a combination of PIPE_MAP_x */
                    const struct pipe_box *box, bool staging_blit)
{
   /* GPU access does not require explicit syncs, as the batch tracking logic
    * will ensure correct ordering automatically.
    */
   if (staging_blit)
      return;

   /* If the level has not been written, we may freely do CPU access (writes),
    * even if other levels are being written by the GPU. This lets us write some
    * mip levels on the CPU and some on the GPU, without stalling.
    */
   if (!agx_resource_valid(rsrc, level))
      return;

   /* Upgrade DISCARD_RANGE to WHOLE_RESOURCE if the whole resource is
    * being mapped.
    */
   if ((usage & PIPE_MAP_DISCARD_RANGE) &&
       !(rsrc->base.flags & PIPE_RESOURCE_FLAG_MAP_PERSISTENT) &&
       rsrc->base.last_level == 0 &&
       util_texrange_covers_whole_level(&rsrc->base, 0, box->x, box->y, box->z,
                                        box->width, box->height, box->depth)) {

      usage |= PIPE_MAP_DISCARD_WHOLE_RESOURCE;
   }

   /* Shadowing doesn't work separate stencil or shared resources */
   if (rsrc->separate_stencil || (rsrc->bo->flags & AGX_BO_SHARED))
      usage &= ~PIPE_MAP_DISCARD_WHOLE_RESOURCE;

   /* If the access is unsynchronized, there's nothing to do */
   if (usage & PIPE_MAP_UNSYNCHRONIZED)
      return;

   /* If the range being accessed is uninitialized, we do not need to sync. */
   if (rsrc->base.target == PIPE_BUFFER && !(rsrc->bo->flags & AGX_BO_SHARED) &&
       !util_ranges_intersect(&rsrc->valid_buffer_range, box->x,
                              box->x + box->width))
      return;

   /* Everything after this needs the context, which is not safe for
    * unsynchronized transfers when we claim
    * pipe_caps.map_unsynchronized_thread_safe.
    */
   assert(!(usage & PIPE_MAP_UNSYNCHRONIZED));

   /* Reading or writing from the CPU requires syncing writers. */
   agx_sync_writer(ctx, rsrc, "Unsynchronized CPU transfer");

   /* Additionally, writing needs readers synced. */
   if (!(usage & PIPE_MAP_WRITE))
      return;

   /* If there are no readers, we're done. We check at the start to
    * avoid expensive shadowing paths or duplicated checks in this hapyp path.
    */
   if (!agx_any_batch_uses_resource(ctx, rsrc)) {
      rsrc->shadowed_bytes = 0;
      return;
   }

   /* There are readers. Try to invalidate the resource to avoid a sync */
   if ((usage & PIPE_MAP_DISCARD_WHOLE_RESOURCE) &&
       agx_shadow(ctx, rsrc, false))
      return;

   /* Or try to shadow it */
   if (!(rsrc->base.flags & PIPE_RESOURCE_FLAG_MAP_PERSISTENT) &&
       agx_shadow(ctx, rsrc, true))
      return;

   /* Otherwise, we need to sync */
   agx_sync_readers(ctx, rsrc, "Unsynchronized write");

   rsrc->shadowed_bytes = 0;
}

/*
 * Return a colour-renderable format compatible with a depth/stencil format, to
 * be used as an interchange format for depth/stencil blits. For
 * non-depth/stencil formats, returns the format itself, except when that format
 * would not round-trip so we return a compatible roundtrippable format.
 */
static enum pipe_format
agx_staging_format(enum pipe_format format)
{
   switch (format) {
   case PIPE_FORMAT_Z16_UNORM:
      return PIPE_FORMAT_R16_UNORM;
   case PIPE_FORMAT_Z32_FLOAT:
      return PIPE_FORMAT_R32_FLOAT;
   case PIPE_FORMAT_S8_UINT:
      return PIPE_FORMAT_R8_UINT;
   default:
      /* Z24 and combined Z/S are lowered to one of the above formats by
       * u_transfer_helper. The caller needs to pass in the rsrc->layout.format
       * and not the rsrc->base.format to get the lowered physical format
       * (rather than the API logical format).
       */
      assert(!util_format_is_depth_or_stencil(format) &&
             "no other depth/stencil formats allowed for staging");

      /* However, snorm does not round trip, so don't use that for staging */
      return util_format_snorm_to_sint(format);
   }
}

/* Most of the time we can do CPU-side transfers, but sometimes we need to use
 * the 3D pipe for this. Let's wrap u_blitter to blit to/from staging textures.
 * Code adapted from panfrost */

static struct agx_resource *
agx_alloc_staging(struct pipe_screen *screen, struct agx_resource *rsc,
                  unsigned level, const struct pipe_box *box)
{
   struct pipe_resource tmpl = rsc->base;

   tmpl.usage = PIPE_USAGE_STAGING;
   tmpl.width0 = box->width;
   tmpl.height0 = box->height;
   tmpl.depth0 = 1;

   /* We need a linear staging resource. We have linear 2D arrays, but not
    * linear 3D or cube textures. So switch to 2D arrays if needed.
    */
   switch (tmpl.target) {
   case PIPE_TEXTURE_2D_ARRAY:
   case PIPE_TEXTURE_CUBE:
   case PIPE_TEXTURE_CUBE_ARRAY:
   case PIPE_TEXTURE_3D:
      tmpl.target = PIPE_TEXTURE_2D_ARRAY;
      tmpl.array_size = box->depth;
      break;
   default:
      assert(tmpl.array_size == 1);
      assert(box->depth == 1);
      break;
   }

   tmpl.last_level = 0;

   /* Linear is incompatible with depth/stencil, so we convert */
   tmpl.format = agx_staging_format(rsc->layout.format);
   tmpl.bind =
      PIPE_BIND_LINEAR | PIPE_BIND_RENDER_TARGET | PIPE_BIND_SAMPLER_VIEW;

   struct pipe_resource *pstaging = screen->resource_create(screen, &tmpl);
   if (!pstaging)
      return NULL;

   return agx_resource(pstaging);
}

static void
agx_blit_from_staging(struct pipe_context *pctx, struct agx_transfer *trans)
{
   struct pipe_resource *dst = trans->base.resource;
   struct pipe_blit_info blit = {0};

   blit.dst.resource = dst;
   blit.dst.format = agx_staging_format(agx_resource(dst)->layout.format);
   blit.dst.level = trans->base.level;
   blit.dst.box = trans->base.box;
   blit.src.resource = trans->staging.rsrc;
   blit.src.format = blit.dst.format;
   blit.src.level = 0;
   blit.src.box = trans->staging.box;
   blit.mask = util_format_get_mask(blit.src.format);
   blit.filter = PIPE_TEX_FILTER_NEAREST;

   agx_blit(pctx, &blit);
}

static void
agx_blit_to_staging(struct pipe_context *pctx, struct agx_transfer *trans)
{
   struct pipe_resource *src = trans->base.resource;
   struct pipe_blit_info blit = {0};

   blit.src.resource = src;
   blit.src.format = agx_staging_format(agx_resource(src)->layout.format);
   blit.src.level = trans->base.level;
   blit.src.box = trans->base.box;
   blit.dst.resource = trans->staging.rsrc;
   blit.dst.format = blit.src.format;
   blit.dst.level = 0;
   blit.dst.box = trans->staging.box;
   blit.mask = util_format_get_mask(blit.dst.format);
   blit.filter = PIPE_TEX_FILTER_NEAREST;

   agx_blit(pctx, &blit);
}

/* ASAHI_G15_READ_INVAL=1 (diagnostic): clean and invalidate the whole BO
 * from the CPU caches to the point of coherency before a CPU read, to test
 * whether G15 render writes reach the CPU's view of memory. */
static void
agx_g15_read_inval(struct agx_bo *bo, unsigned usage)
{
   static int on = -1;
   if (on < 0) {
      const char *env = AGX_ENV("ASAHI_G15_READ_INVAL");
      on = env && !strcmp(env, "1");
   }
   if (!on || !(usage & PIPE_MAP_READ))
      return;
#if defined(__aarch64__)
   uint8_t *p = agx_bo_map(bo);
   for (size_t off = 0; off < bo->size; off += 64)
      __asm__ volatile("dc civac, %0" ::"r"(p + off) : "memory");
   __asm__ volatile("dsb sy" ::: "memory");
#endif
}

static void *
agx_transfer_map(struct pipe_context *pctx, struct pipe_resource *resource,
                 unsigned level,
                 unsigned usage, /* a combination of PIPE_MAP_x */
                 const struct pipe_box *box,
                 struct pipe_transfer **out_transfer)
{
   struct agx_context *ctx = agx_context(pctx);
   struct agx_resource *rsrc = agx_resource(resource);

   /* Can't map tiled/compressed directly */
   if ((usage & PIPE_MAP_DIRECTLY) && rsrc->modifier != DRM_FORMAT_MOD_LINEAR)
      return NULL;

   /* Can't transfer out of bounds mip levels */
   if (level >= rsrc->layout.levels)
      return NULL;

   /* For compression, we use a staging blit as we do not implement AGX
    * compression in software. In some cases, we could use this path for
    * twiddled too, but we don't have a use case for that yet.
    */
   bool staging_blit = ail_is_level_logically_compressed(&rsrc->layout, level);

   agx_prepare_for_map(ctx, rsrc, level, usage, box, staging_blit);

   /* The remote shim keeps a separate device copy. Synchronizing its fence
    * alone does not make GPU writes visible in the host mmap. Writes also
    * need a current baseline: rewriting old host bytes over unread GPU data
    * must not disappear from the shim's differential upload, including when
    * a BO is recycled for a new resource. */
   if (!staging_blit && (usage & (PIPE_MAP_READ | PIPE_MAP_WRITE)) &&
       !agx_bo_sync_cpu_read(rsrc->bo))
      return NULL;

   /* Track the written buffer range */
   if (resource->target == PIPE_BUFFER) {
      /* Note the ordering: DISCARD|WRITE is valid, so clear before adding. */
      if (usage & PIPE_MAP_DISCARD_WHOLE_RESOURCE)
         util_range_set_empty(&rsrc->valid_buffer_range);
      if (usage & PIPE_MAP_WRITE) {
         util_range_add(resource, &rsrc->valid_buffer_range, box->x,
                        box->x + box->width);
      }
   }

   struct agx_transfer *transfer = CALLOC_STRUCT(agx_transfer);
   transfer->base.level = level;
   transfer->base.usage = usage;
   transfer->base.box = *box;

   pipe_resource_reference(&transfer->base.resource, resource);
   *out_transfer = &transfer->base;

   if (staging_blit) {
      /* Should never happen for buffers, and it's not safe */
      assert(resource->target != PIPE_BUFFER);

      struct agx_resource *staging =
         agx_alloc_staging(pctx->screen, rsrc, level, box);
      assert(staging);

      /* Staging resources have one LOD: level 0. Query the strides
       * on this LOD.
       */
      transfer->base.stride = ail_get_linear_stride_B(&staging->layout, 0);
      transfer->base.layer_stride = staging->layout.layer_stride_B;
      transfer->staging.rsrc = &staging->base;

      transfer->staging.box = *box;
      transfer->staging.box.x = 0;
      transfer->staging.box.y = 0;
      transfer->staging.box.z = 0;

      assert(transfer->staging.rsrc != NULL);

      if ((usage & PIPE_MAP_READ) && agx_resource_valid(rsrc, level)) {
         agx_blit_to_staging(pctx, transfer);
         agx_sync_writer(ctx, staging, "GPU read staging blit");
      }

      return agx_bo_map(staging->bo);
   }

   if (ail_is_level_twiddled_uncompressed(&rsrc->layout, level)) {
      /* Should never happen for buffers, and it's not safe */
      assert(resource->target != PIPE_BUFFER);

      transfer->base.stride =
         util_format_get_stride(rsrc->layout.format, box->width);

      transfer->base.layer_stride = util_format_get_2d_size(
         rsrc->layout.format, transfer->base.stride, box->height);

      transfer->map = calloc(transfer->base.layer_stride, box->depth);

      if ((usage & PIPE_MAP_READ) && agx_resource_valid(rsrc, level)) {
         agx_g15_read_inval(rsrc->bo, usage);
         for (unsigned z = 0; z < box->depth; ++z) {
            uint8_t *map = agx_map_texture_cpu(rsrc, level, box->z + z);
            uint8_t *dst =
               (uint8_t *)transfer->map + transfer->base.layer_stride * z;

            ail_detile(map, dst, &rsrc->layout, level, transfer->base.stride,
                       box->x, box->y, box->width, box->height);
         }
      }

      return transfer->map;
   } else {
      assert(rsrc->modifier == DRM_FORMAT_MOD_LINEAR);

      transfer->base.stride = ail_get_linear_stride_B(&rsrc->layout, level);
      transfer->base.layer_stride = rsrc->layout.layer_stride_B;

      /* Be conservative for direct writes */
      if ((usage & PIPE_MAP_WRITE) &&
          (usage &
           (PIPE_MAP_DIRECTLY | PIPE_MAP_PERSISTENT | PIPE_MAP_COHERENT))) {
         BITSET_SET(rsrc->data_valid, level);
      }

      /* Pixel offsets are relative to the imported plane, not the BO. */
      uint64_t offset = rsrc->layout.level_offsets_B[level] +
         (uint64_t)ail_get_linear_pixel_B(&rsrc->layout, level, box->x,
                                         box->y, box->z);

      uint8_t *ptr = ((uint8_t *)agx_bo_map(rsrc->bo)) + offset;
      agx_g15_read_inval(rsrc->bo, usage);
      return ptr;
   }
}

static void
agx_transfer_unmap(struct pipe_context *pctx, struct pipe_transfer *transfer)
{
   /* Gallium expects writeback here, so we tile */

   struct agx_transfer *trans = agx_transfer(transfer);
   struct pipe_resource *prsrc = transfer->resource;
   struct agx_resource *rsrc = (struct agx_resource *)prsrc;

   if (trans->staging.rsrc && (transfer->usage & PIPE_MAP_WRITE)) {
      assert(prsrc->target != PIPE_BUFFER);
      agx_blit_from_staging(pctx, trans);
      agx_flush_readers(agx_context(pctx), agx_resource(trans->staging.rsrc),
                        "GPU write staging blit");
   } else if (trans->map && (transfer->usage & PIPE_MAP_WRITE)) {
      assert(
         ail_is_level_twiddled_uncompressed(&rsrc->layout, transfer->level));

      for (unsigned z = 0; z < transfer->box.depth; ++z) {
         uint8_t *map =
            agx_map_texture_cpu(rsrc, transfer->level, transfer->box.z + z);
         uint8_t *src = (uint8_t *)trans->map + transfer->layer_stride * z;

         ail_tile(map, src, &rsrc->layout, transfer->level, transfer->stride,
                  transfer->box.x, transfer->box.y, transfer->box.width,
                  transfer->box.height);
      }
   }

   /* The level we wrote is now initialized. We do this at the end so
    * blit_from_staging can avoid reloading existing contents.
    */
   if (transfer->usage & PIPE_MAP_WRITE) {
      BITSET_SET(rsrc->data_valid, transfer->level);
   }

   /* Free the transfer */
   free(trans->map);
   pipe_resource_reference(&trans->staging.rsrc, NULL);
   pipe_resource_reference(&transfer->resource, NULL);
   FREE(transfer);
}

/*
 * clear/copy
 */
static void
agx_clear(struct pipe_context *pctx, unsigned buffers,
          uint32_t color_clear_mask, uint8_t stencil_clear_mask,
          const struct pipe_scissor_state *scissor_state,
          const union pipe_color_union *color, double depth, unsigned stencil)
{
   struct agx_context *ctx = agx_context(pctx);
   struct agx_batch *batch = agx_get_batch(ctx);

   if (agx_device(pctx->screen)->g15_graphics) {
      /* The bridge bundle's background program fills the whole target
       * with opaque blue before any draw. A clear before the first draw of
       * a batch relies on it; another colour is a blitter draw over it. */
      /* Stencil: the first clear of a batch is the ZLS background
       * (isp_bgobjvals), like depth; a later one is a blitter draw. */
      bool has_stencil = batch->key.zsbuf.texture &&
         util_format_has_stencil(util_format_description(batch->key.zsbuf.format));
      if (!has_stencil)
         buffers &= ~PIPE_CLEAR_STENCIL;
      if (!buffers)
         return;
      unsigned depth_buf = buffers & PIPE_CLEAR_DEPTH;
      unsigned stencil_buf = buffers & PIPE_CLEAR_STENCIL;
      unsigned bound = 0;
      for (unsigned rt = 0; rt < batch->key.nr_cbufs; ++rt) {
         if (batch->key.cbufs[rt].texture)
            bound |= PIPE_CLEAR_COLOR0 << rt;
      }
      buffers &= bound | PIPE_CLEAR_DEPTHSTENCIL;
      if (!buffers)
         return;
      if (scissor_state ||
          ((buffers & PIPE_CLEAR_COLOR) && !color) ||
          (depth_buf && !batch->key.zsbuf.texture)) {
         fprintf(stderr, "G15 bridge supports full colour and depth clears only\n");
         return;
      }
      bool first = !batch->apple9_draw_count;
      batch->resolve |= buffers;
      /* Depth before the first draw is the ZLS clear (ISP background
       * depth, as the native D32F captures clear it); after a draw it is a
       * blitter draw like a colour clear. */
      if (depth_buf && first) {
         batch->clear |= PIPE_CLEAR_DEPTH;
         batch->clear_depth = depth;
         buffers &= ~PIPE_CLEAR_DEPTH;
      }
      if (stencil_buf && first) {
         batch->clear |= PIPE_CLEAR_STENCIL;
         batch->clear_stencil = stencil;
         buffers &= ~PIPE_CLEAR_STENCIL;
      }
      /* The tile background either clears every colour target (one clear
       * program) or reloads them all, so a first clear of only some of
       * several targets is a blitter draw over the reload. */
      unsigned color_buf = buffers & PIPE_CLEAR_COLOR;
      bool bg_clear = first && color_buf &&
                      (color_buf == bound || bound == PIPE_CLEAR_COLOR0);
      /* One clear colour for all of them: refuse targets that clamp it
       * differently (integer next to float formats). Compared with the
       * first cleared target, as slot 0 may be unbound. */
      if (bg_clear && color_buf != PIPE_CLEAR_COLOR0) {
         enum pipe_format f0 = batch->key.cbufs[ffs(color_buf >> 2) - 1].format;
         union pipe_color_union c0 = util_clamp_color(f0, color);
         u_foreach_bit(rt, color_buf >> 2) {
            union pipe_color_union c =
               util_clamp_color(batch->key.cbufs[rt].format, color);
            bg_clear &= !memcmp(&c, &c0, sizeof(c)) &&
                        util_format_is_pure_integer(batch->key.cbufs[rt].format) ==
                        util_format_is_pure_integer(f0);
         }
      }
      if (bg_clear)
         batch->clear |= color_buf;
      if (first) {
         agx_batch_init_state(batch);
         /* Mesa's end-of-tile store is prepared with the batch's first
          * clear or draw, so a clear-only batch has it too. */
         struct agx_device *g15 = agx_device(pctx->screen);
         if ((g15->g15_mesa_eot || g15->g15_mesa_partial || g15->g15_mesa_bg) &&
             (!agx_apple9_reload_color(batch) ||
              !batch->apple9_color_store_launch)) {
            fprintf(stderr, "G15 colour store program unavailable\n");
            return;
         }
      }
      if (!buffers)
         return;
      /* R9: the first colour clear of a batch is Mesa's clear program run
       * as the tile background, as on other AGX generations. */
      if (bg_clear && buffers == color_buf &&
          agx_device(pctx->screen)->g15_mesa_bg) {
         union pipe_color_union c =
            util_clamp_color(batch->key.cbufs[0].format, color);
         if (agx_apple9_clear_color(batch, color_buf, &c))
            return;
         fprintf(stderr, "G15 clear background program unavailable\n");
         batch->clear &= ~color_buf;
      }
      if (first && buffers == PIPE_CLEAR_COLOR0 &&
          !agx_device(pctx->screen)->g15_mesa_bg) {
         union pipe_color_union c =
            util_clamp_color(batch->key.cbufs[0].format, color);
         if (c.f[0] == 0.0f && c.f[1] == 0.0f && c.f[2] == 1.0f &&
             c.f[3] == 1.0f)
            return;
      }
      agx_blitter_save(ctx, ctx->blitter, ASAHI_CLEAR);
      util_blitter_clear(ctx->blitter, ctx->framebuffer.width,
                         ctx->framebuffer.height, 1, buffers, color, depth,
                         stencil, false);
      return;
   }

   if (unlikely(!agx_render_condition_check(ctx)))
      return;

   unsigned fastclear = buffers & ~(batch->draw | batch->load);
   unsigned slowclear = buffers & ~fastclear;
   /* The generated background/partial-load entry reloads attachments. Color
    * clears must therefore execute as ordinary Mesa fragment draws. Depth and
    * stencil keep their fixed-function fast-clear path. */
   if (agx_apple9_direct_render_enabled(agx_device(pctx->screen)) &&
       !agx_device(pctx->screen)->g15_graphics) {
      unsigned color_fast = fastclear & PIPE_CLEAR_COLOR;
      slowclear |= color_fast;
      fastclear &= ~color_fast;
      /* A depth/stencil-only clear also needs a complete graphics package
       * when no draw has created one yet. */
      if (!batch->apple9_render_initialized)
         slowclear |= fastclear;
   }

   assert(scissor_state == NULL &&
          "we don't support pipe_caps.clear_scissored");

   /* Fast clears configure the batch */
   for (unsigned rt = 0; rt < PIPE_MAX_COLOR_BUFS; ++rt) {
      if (!(fastclear & (PIPE_CLEAR_COLOR0 << rt)))
         continue;

      static_assert(sizeof(color->f) == 16, "mismatched structure");

      /* Clear colour must be clamped to properly handle signed ints. */
      union pipe_color_union clamped =
         util_clamp_color(batch->key.cbufs[rt].format, color);

      batch->uploaded_clear_color[rt] = agx_pool_upload_aligned(
         &batch->pool, clamped.f, sizeof(clamped.f), 16);
   }

   if (fastclear & PIPE_CLEAR_DEPTH)
      batch->clear_depth = depth;

   if (fastclear & PIPE_CLEAR_STENCIL)
      batch->clear_stencil = stencil;

   /* Slow clears draw a fullscreen rectangle */
   if (slowclear) {
      agx_blitter_save(ctx, ctx->blitter, ASAHI_CLEAR);
      util_blitter_clear(
         ctx->blitter, ctx->framebuffer.width, ctx->framebuffer.height,
         util_framebuffer_get_num_layers(&ctx->framebuffer), slowclear, color,
         depth, stencil,
         util_framebuffer_get_num_samples(&ctx->framebuffer) > 1);
   }

   if (fastclear)
      agx_batch_init_state(batch);

   batch->clear |= fastclear;
   batch->resolve |= buffers;
   assert((batch->draw & slowclear) == slowclear);
}

static void
transition_resource(struct pipe_context *pctx, struct agx_resource *rsrc,
                    struct pipe_resource *templ)
{
   struct agx_resource *new_res =
      agx_resource(pctx->screen->resource_create(pctx->screen, templ));

   assert(new_res);
   assert(!(rsrc->base.bind & PIPE_BIND_SHARED) && "cannot swap BOs if shared");

   int level;
   BITSET_FOREACH_SET(level, rsrc->data_valid, PIPE_MAX_TEXTURE_LEVELS) {
      /* Copy each valid level */
      struct pipe_box box;
      u_box_3d(0, 0, 0, u_minify(rsrc->layout.width_px, level),
               u_minify(rsrc->layout.height_px, level),
               util_num_layers(&rsrc->base, level), &box);

      agx_resource_copy_region(pctx, &new_res->base, level, 0, 0, 0,
                               &rsrc->base, level, &box);
   }

   /* Flush the blits out, to make sure the old resource is no longer used */
   agx_flush_writer(agx_context(pctx), new_res, "flush_resource");

   /* Copy the bind flags and swap the BOs */
   struct agx_bo *old = rsrc->bo;
   rsrc->base.bind = new_res->base.bind;
   rsrc->layout = new_res->layout;
   rsrc->modifier = new_res->modifier;
   rsrc->bo = new_res->bo;
   new_res->bo = old;

   /* Free the new resource, which now owns the old BO */
   pipe_resource_reference((struct pipe_resource **)&new_res, NULL);
}

void
agx_decompress(struct agx_context *ctx, struct agx_resource *rsrc,
               const char *reason)
{
   if (rsrc->layout.compressed) {
      perf_debug_ctx(ctx, "Decompressing resource due to %s", reason);
   } else if (!rsrc->layout.writeable_image) {
      perf_debug_ctx(ctx, "Reallocating image due to %s", reason);
   }

   struct pipe_resource templ = rsrc->base;
   assert(!(templ.bind & PIPE_BIND_SHADER_IMAGE) && "currently compressed");
   templ.bind |= PIPE_BIND_SHADER_IMAGE /* forces off compression */;
   transition_resource(&ctx->base, rsrc, &templ);
}

static void
agx_flush_resource(struct pipe_context *pctx, struct pipe_resource *pres)
{
   struct agx_resource *rsrc = agx_resource(pres);

   /* flush_resource is used to prepare resources for sharing, so if this is not
    * already a shareabe resource, make it so
    */
   struct agx_bo *old = rsrc->bo;
   if (!(old->flags & AGX_BO_SHAREABLE)) {
      assert(rsrc->layout.levels == 1 &&
             "Shared resources must not be mipmapped");
      assert(rsrc->layout.sample_count_sa == 1 &&
             "Shared resources must not be multisampled");
      assert(rsrc->bo);
      assert(!(pres->bind & PIPE_BIND_SHARED));

      struct pipe_resource templ = *pres;
      templ.bind |= PIPE_BIND_SHARED;
      transition_resource(pctx, rsrc, &templ);
   } else {
      /* Otherwise just claim it's already shared */
      pres->bind |= PIPE_BIND_SHARED;
      agx_flush_writer(agx_context(pctx), rsrc, "flush_resource");
   }
}

static unsigned
build_timestamp_offset(struct agx_batch *batch, unsigned offset)
{
   return (agx_batch_idx(batch) * sizeof(struct agx_timestamps)) + offset;
}

#define timestamp_offset(batch, offs)                                          \
   build_timestamp_offset(batch, offsetof(struct agx_timestamps, offs))

static void
agx_cmdbuf(struct agx_device *dev, struct drm_asahi_cmd_render *c,
           struct agx_pool *pool, struct agx_batch *batch,
           struct pipe_framebuffer_state *framebuffer, uint64_t encoder_ptr,
           uint64_t scissor_ptr, uint64_t depth_bias_ptr,
           uint64_t visibility_result_ptr, struct asahi_bg_eot pipeline_clear,
           struct asahi_bg_eot pipeline_load,
           struct asahi_bg_eot pipeline_store, bool clear_pipeline_textures,
           double clear_depth, unsigned clear_stencil,
           struct agx_tilebuffer_layout *tib)
{
   memset(c, 0, sizeof(*c));

   c->vdm_ctrl_stream_base = encoder_ptr;

   /* bit 0 specifies OpenGL clip behaviour. Since ARB_clip_control is
    * advertised, we don't set it and lower in the vertex shader.
    */
   c->ppp_ctrl = 0x202;

   c->width_px = framebuffer->width;
   c->height_px = framebuffer->height;

   c->isp_bgobjvals = 0x300;

   struct agx_resource *zres = NULL, *sres = NULL;
   struct pipe_surface *zsbuf = &framebuffer->zsbuf;

   if (framebuffer->zsbuf.texture) {
      agx_pack(&c->isp_zls_pixels, CR_ISP_ZLS_PIXELS, cfg) {
         cfg.x = c->width_px;
         cfg.y = c->height_px;
      }
   }

   if (zsbuf->texture) {
      struct agx_resource *zsres = agx_resource(zsbuf->texture);
      const struct util_format_description *desc =
         util_format_description(zsres->layout.format);

      assert(desc->format == PIPE_FORMAT_Z32_FLOAT ||
             desc->format == PIPE_FORMAT_Z16_UNORM ||
             desc->format == PIPE_FORMAT_Z32_FLOAT_S8X24_UINT ||
             desc->format == PIPE_FORMAT_S8_UINT);

      if (util_format_has_depth(desc))
         zres = zsres;
      else
         sres = zsres;

      if (zsres->separate_stencil)
         sres = zsres->separate_stencil;

      /* G15: the stencil buffer only when it can be stored and loaded;
       * otherwise stencil lives in tile memory only. */
      if (dev->g15_graphics && !agx_g15_stencil_storable(&batch->key))
         sres = NULL;

      unsigned level = zsbuf->level;
      unsigned first_layer = zsbuf->first_layer;

      if (zres) {
         c->depth.base = agx_map_texture_gpu(zres, first_layer) +
                         ail_get_level_offset_B(&zres->layout, level);

         /* Main stride in pages */
         assert((zres->layout.depth_px == 1 ||
                 util_is_aligned(zres->layout.layer_stride_B, AIL_PAGESIZE)) &&
                "Page aligned Z layers");

         unsigned stride_pages = zres->layout.layer_stride_B / AIL_PAGESIZE;
         c->depth.stride = ((stride_pages - 1) << 14) | 1;

         if (zres->layout.compressed) {
            c->depth.comp_base =
               agx_map_gpu(zres) + zres->layout.metadata_offset_B +
               (first_layer * zres->layout.compression_layer_stride_B) +
               zres->layout.level_offsets_compressed_B[level];

            /* Meta stride in cache lines */
            assert(util_is_aligned(zres->layout.compression_layer_stride_B,
                                   AIL_CACHELINE) &&
                   "Cacheline aligned Z meta layers");
            unsigned stride_lines =
               zres->layout.compression_layer_stride_B / AIL_CACHELINE;
            c->depth.comp_stride = (stride_lines - 1) << 14;
         }

         if (zres->base.format == PIPE_FORMAT_Z16_UNORM) {
            const float scale = 0xffff;
            c->isp_bgobjdepth =
               (uint16_t)(SATURATE(clear_depth) * scale + 0.5f);

            c->flags |= DRM_ASAHI_RENDER_DBIAS_IS_INT;
         } else {
            c->isp_bgobjdepth = fui(clear_depth);
         }
      }

      if (sres) {
         c->stencil.base = agx_map_texture_gpu(sres, first_layer) +
                           ail_get_level_offset_B(&sres->layout, level);

         /* Main stride in pages */
         assert((sres->layout.depth_px == 1 ||
                 util_is_aligned(sres->layout.layer_stride_B, AIL_PAGESIZE)) &&
                "Page aligned S layers");
         unsigned stride_pages = sres->layout.layer_stride_B / AIL_PAGESIZE;
         c->stencil.stride = ((stride_pages - 1) << 14) | 1;

         if (sres->layout.compressed) {
            c->stencil.comp_base =
               agx_map_gpu(sres) + sres->layout.metadata_offset_B +
               (first_layer * sres->layout.compression_layer_stride_B) +
               sres->layout.level_offsets_compressed_B[level];

            /* Meta stride in cache lines */
            assert(util_is_aligned(sres->layout.compression_layer_stride_B,
                                   AIL_CACHELINE) &&
                   "Cacheline aligned S meta layers");
            unsigned stride_lines =
               sres->layout.compression_layer_stride_B / AIL_CACHELINE;
            c->stencil.comp_stride = (stride_lines - 1) << 14;
         }

         c->isp_bgobjvals |= clear_stencil;
      } else if (dev->g15_graphics && util_format_has_stencil(desc)) {
         /* Tile-only stencil still starts from the background value. */
         c->isp_bgobjvals |= clear_stencil;
      }
   }

   unsigned load = batch->load & ~batch->clear;

   struct agx_zls zls = {
      .z_store = batch->resolve & PIPE_CLEAR_DEPTH,
      .s_store = batch->resolve & PIPE_CLEAR_STENCIL,
      .z_load = load & PIPE_CLEAR_DEPTH,
      .s_load = load & PIPE_CLEAR_STENCIL,
   };

   struct agx_zls_control_packed packed_zls;
   agx_pack_zls_control(&packed_zls,
                        zres ? &zres->layout : NULL,
                        sres ? &sres->layout : NULL, &zls);
   memcpy(&c->zls_ctrl, &packed_zls, sizeof(packed_zls));

   if (dev->debug & AGX_DBG_NOCLUSTER)
      c->flags |= DRM_ASAHI_RENDER_NO_VERTEX_CLUSTERING;

   memcpy(&c->bg.rsrc_spec, &pipeline_clear.counts,
          sizeof(struct agx_counts_packed));

   memcpy(&c->eot.rsrc_spec, &pipeline_store.counts,
          sizeof(struct agx_counts_packed));

   memcpy(&c->partial_bg.rsrc_spec, &pipeline_load.counts,
          sizeof(struct agx_counts_packed));

   memcpy(&c->partial_eot.rsrc_spec, &pipeline_store.counts,
          sizeof(struct agx_counts_packed));

   /* XXX is this correct? */
   c->bg.usc = pipeline_clear.usc | (framebuffer->nr_cbufs >= 4 ? 8 : 4);
   c->eot.usc = pipeline_store.usc | 4;
   c->partial_bg.usc = pipeline_load.usc | 4;
   c->partial_eot.usc = pipeline_store.usc | 4;

   agx_tilebuffer_set_drm_cmd(c, tib);

   c->samples = tib->nr_samples;
   c->layers = MAX2(util_framebuffer_get_num_layers(framebuffer), 1);

   c->ppp_multisamplectl = batch->uniforms.ppp_multisamplectl;
   c->sample_size_B = tib->sample_size_B;

   float tan_60 = 1.732051f;
   c->isp_merge_upper_x = fui(tan_60 / framebuffer->width);
   c->isp_merge_upper_y = fui(tan_60 / framebuffer->height);

   c->isp_scissor_base = scissor_ptr;
   c->isp_dbias_base = depth_bias_ptr;
   c->isp_oclqry_base = visibility_result_ptr;

   if (batch->sampler_heap.bo) {
      c->sampler_heap = batch->sampler_heap.bo->va->addr;
      c->sampler_count = batch->sampler_heap.count;
   }

   /* If a tile is empty, we do not want to process it, as the redundant
    * roundtrip of memory-->tilebuffer-->memory wastes a tremendous amount of
    * memory bandwidth. Any draw marks a tile as non-empty, so we only need to
    * process empty tiles if the background+EOT programs have a side effect.
    * This is the case exactly when there is an attachment we are clearing (some
    * attachment A in clear and in resolve <==> non-empty intersection).
    *
    * This case matters a LOT for performance in workloads that split batches.
    */
   if (batch->clear & batch->resolve)
      c->flags |= DRM_ASAHI_RENDER_PROCESS_EMPTY_TILES;

   /* G2: a render that may give a tile list past byte 0x40, which G15's
    * fragment pass cannot consume; the kernel relinks only these. Each draw
    * adds per-tile headers, so eight full-target quads (16 triangles)
    * already cross it: flag every multi-draw render. */
   if (dev->g15_graphics &&
       (batch->g15_prims > dev->g15_long_list_prims || batch->g15_draws > 1 ||
        batch->g15_uncounted))
      c->flags |= DRM_ASAHI_RENDER_G15_LONG_LISTS;

   if (batch->vs_scratch) {
      c->flags |= DRM_ASAHI_RENDER_VERTEX_SCRATCH;
      c->vertex_helper.data = batch->ctx->scratch_vs.buf->va->addr;
      c->vertex_helper.cfg = batch->vs_preamble_scratch << 16;
      c->vertex_helper.binary = agx_helper_program(&batch->ctx->bg_eot);
   }
   if (batch->fs_scratch) {
      c->fragment_helper.data = batch->ctx->scratch_fs.buf->va->addr;
      c->fragment_helper.cfg = batch->fs_preamble_scratch << 16;
      c->fragment_helper.binary = agx_helper_program(&batch->ctx->bg_eot);
   }

   /* G15 has no timestamp buffer (agx_cpu_timestamps) and refuses ts.* */
   if (batch->timestamps.size > 0 && batch->ctx->timestamps) {
      c->ts_vtx.start.handle = batch->ctx->timestamp_handle;
      c->ts_frag.end.handle = batch->ctx->timestamp_handle;
      c->ts_vtx.start.offset = timestamp_offset(batch, vtx_start);
      c->ts_frag.end.offset = timestamp_offset(batch, frag_end);
   }
}

/* Explicit pbuffer presentation for the optional m1n1 shim. No resource is
 * exported, and the caller retains the surface for this synchronous call. */
static void
agx_m1n1_flush_frontbuffer(struct pipe_screen *screen, struct pipe_context *ctx,
                           struct pipe_resource *resource, unsigned level,
                           unsigned layer, void *drawable, unsigned nboxes,
                           struct pipe_box *boxes)
{
   if (!drawable)
      return;
   int *status = drawable;
   *status = -EINVAL;
   struct agx_resource *rsrc = agx_resource(resource);
   if (level || layer ||
       (resource->format != PIPE_FORMAT_B8G8R8A8_UNORM &&
        resource->format != PIPE_FORMAT_B8G8R8X8_UNORM) ||
       rsrc->modifier != DRM_FORMAT_MOD_APPLE_GPU_TILED)
      return;

   typedef int (*present_fn)(int, uint32_t, uint32_t, uint32_t,
                             uint32_t, uint32_t);
   present_fn present = (present_fn)dlsym(RTLD_DEFAULT, "asahi_m1n1_present_surface");
   if (!present) {
      *status = -ENOSYS;
      return;
   }
   *status = present(agx_device(screen)->fd, rsrc->bo->handle,
                     resource->width0, resource->height0,
                     ail_get_wsi_stride_B(&rsrc->layout, level),
                     rsrc->layout.level_offsets_B[level]);
}

/*
 * context
 */
static void
agx_flush(struct pipe_context *pctx, struct pipe_fence_handle **fence,
          unsigned flags)
{
   struct agx_context *ctx = agx_context(pctx);
   struct agx_screen *screen = agx_screen(ctx->base.screen);

   /* The state tracker finishes before retrying a failed allocation. Release
    * completed batches' BO references before that retry, not just their GPU
    * work: waiting on the exported fence alone does not clean up batches.
    */
   if (flags & PIPE_FLUSH_HINT_FINISH)
      agx_sync_all(ctx, "Gallium finish");
   else
      agx_flush_all(ctx, "Gallium flush");

   if (!(flags & (PIPE_FLUSH_DEFERRED | PIPE_FLUSH_ASYNC)) &&
       ctx->flush_last_seqid) {
      /* Ensure other contexts in this screen serialize against the last
       * submission (and all prior submissions).
       */
      simple_mtx_lock(&screen->flush_seqid_lock);

      uint64_t val = p_atomic_read(&screen->flush_wait_seqid);
      if (val < ctx->flush_last_seqid)
         p_atomic_set(&screen->flush_wait_seqid, ctx->flush_last_seqid);

      /* Note: it's possible for the max() logic above to be "wrong" due
       * to a race in agx_batch_submit causing out-of-order timeline point
       * updates, making the larger value not actually a later submission.
       * However, see the comment in agx_batch.c for why this doesn't matter
       * because this corner case is handled conservatively in the kernel.
       */

      simple_mtx_unlock(&screen->flush_seqid_lock);

      /* Optimization: Avoid serializing against our own queue by
       * recording the last seen foreign seqid when flushing, and our own
       * flush seqid. If we then try to sync against our own seqid, we'll
       * instead sync against the last possible foreign one. This is *not*
       * the `val` we got above, because another context might flush with a
       * seqid between `val` and `flush_last_seqid` (which would not update
       * `flush_wait_seqid` per the logic above). This is somewhat
       * conservative: it means that if *any* foreign context flushes, then
       * on next flush of this context we will start waiting for *all*
       * prior submits on *all* contexts (even if unflushed) at that point,
       * including any local submissions prior to the latest one. That's
       * probably fine, it creates a one-time "wait for the second-previous
       * batch" wait on this queue but that still allows for at least
       * the previous batch to pipeline on the GPU and it's one-time
       * until another foreign flush happens. Phew.
       */
      if (val && val != ctx->flush_my_seqid)
         ctx->flush_other_seqid = ctx->flush_last_seqid - 1;

      ctx->flush_my_seqid = ctx->flush_last_seqid;
   }

   /* At this point all pending work has been submitted. Since jobs are
    * started and completed sequentially from a UAPI perspective, and since
    * we submit all jobs with compute+render barriers on the prior job,
    * waiting on the last submitted job is sufficient to guarantee completion
    * of all GPU work thus far, so we can create a fence out of the latest
    * syncobj.
    *
    * See this page for more info on how the GPU/UAPI queueing works:
    * https://github.com/AsahiLinux/docs/wiki/SW:AGX-driver-notes#queues
    */

   if (fence) {
      struct pipe_fence_handle *f = agx_fence_create(ctx);
      pctx->screen->fence_reference(pctx->screen, fence, NULL);
      *fence = f;
   }
}

static void
agx_flush_compute(struct agx_context *ctx, struct agx_batch *batch,
                  struct drm_asahi_cmd_compute *cmdbuf)
{
   struct agx_device *dev = agx_device(ctx->base.screen);
   /* Timestamps are fine: G15 takes them from the CPU (agx_cpu_timestamps). */
   if (agx_g15_runs_compute(dev) && (batch->cs_scratch ||
                            batch->sampler_heap.bo || batch->sampler_heap.count)) {
      fprintf(stderr, "Experimental G15 compute cannot submit spill "
                      "or sampler helpers\n");
      abort();
   }
   /* Finalize the encoder */
   if (batch->apple9_cdm_barrier)
      *batch->apple9_cdm_barrier = AGX_APPLE9_CDM_BARRIER_FULL;
   agx_pack(batch->cdm.current, CDM_STREAM_TERMINATE, _)
      ;

   agx_batch_add_bo(batch, batch->cdm.bo);

   if (batch->cs_scratch)
      agx_batch_add_bo(batch, ctx->scratch_cs.buf);

   *cmdbuf = (struct drm_asahi_cmd_compute){
      .cdm_ctrl_stream_base = batch->cdm.bo->va->addr,
      /* The UAPI bound is one byte past the complete first segment.  current
       * still points at the 32-bit terminator that was packed above. */
      .cdm_ctrl_stream_end =
         batch->cdm.bo->va->addr +
         (batch->cdm.current - (uint8_t *)agx_bo_map(batch->cdm.bo)) +
         sizeof(uint32_t),
      .sampler_heap =
         batch->sampler_heap.bo ? batch->sampler_heap.bo->va->addr : 0,
      .sampler_count = batch->sampler_heap.count,
   };

   if (batch->cs_scratch) {
      // The commented out lines *may* be related to subgroup-level preemption,
      // which we can't support without implementing threadgroup memory in the
      // helper. Disable them for now.

      // cmdbuf->iogpu_unk_40 = 0x1c;
      cmdbuf->helper.data = ctx->scratch_cs.buf->va->addr;
      cmdbuf->helper.cfg = batch->cs_preamble_scratch << 16;
      // cmdbuf->helper.cfg |= 0x40;
      cmdbuf->helper.binary = agx_helper_program(&batch->ctx->bg_eot);
   }

   if (batch->timestamps.size > 0 && ctx->timestamps) {
      cmdbuf->ts.start.handle = ctx->timestamp_handle;
      cmdbuf->ts.end.handle = ctx->timestamp_handle;
      cmdbuf->ts.start.offset = timestamp_offset(batch, comp_start);
      cmdbuf->ts.end.offset = timestamp_offset(batch, comp_start);
   }
}

/* Depth and stencil targets under one 16 KiB page per side (resource
 * creation pads their buffers to whole pages). Needs a kernel without the page
 * minimums in g15_check_depth/g15_check_stencil (patch 0006). Qualified on a
 * J613: D16, D24S8 and D32F from 3x3 to 417x60 with depth and stencil tests
 * across two renders, and plasmashell's 417x60 OSD. On by default;
 * ASAHI_G15_SMALL_ZS=0 turns it off. */
static bool
agx_g15_small_zs(void)
{
   static int v = -1;
   if (v < 0) {
      const char *env = AGX_ENV("ASAHI_G15_SMALL_ZS");
      v = !(env && !strcmp(env, "0"));
   }
   return v;
}

/* G15 with ASAHI_G15_STENCIL=1: the framebuffer's stencil can be stored and
 * loaded by the ZLS unit (uncompressed, GPU-tiled, single-level S8 of the
 * framebuffer's size, sides >= 128 as the kernel checks). Otherwise stencil
 * lives only in tile memory and a render holding it must not be split. */
bool
agx_g15_stencil_storable(const struct pipe_framebuffer_state *fb)
{
   if (!fb || !fb->zsbuf.texture ||
       !agx_device(fb->zsbuf.texture->screen)->g15_stencil ||
       !util_format_has_stencil(util_format_description(fb->zsbuf.format)))
      return false;
   struct agx_resource *z = agx_resource(fb->zsbuf.texture);
   struct agx_resource *s = z->separate_stencil ? z->separate_stencil : z;
   return s->layout.format == PIPE_FORMAT_S8_UINT &&
          s->layout.tiling == AIL_TILING_GPU && !s->layout.compressed &&
          s->layout.levels == 1 && s->base.width0 == fb->width &&
          s->base.height0 == fb->height && fb->zsbuf.level == 0 &&
          fb->zsbuf.first_layer == 0 && fb->zsbuf.last_layer == 0 &&
          ((fb->width >= 128 && fb->height >= 128) || agx_g15_small_zs());
}

/* Colour formats that can be drawn to. agx_is_format_supported offers only
 * these as render targets: an offered format that is refused here means
 * skipped draws (Google Maps' R11G11B10 map was black). */
static bool
agx_g15_color_format_ok(const struct agx_device *dev, enum pipe_format format)
{
   format = util_format_linear(format);
   if (format == PIPE_FORMAT_R8G8B8A8_UNORM)
      return true;
   /* Scanout (GBM/KMS) buffers are the X variants of the same layouts. */
   return dev->g15_formats &&
          (format == PIPE_FORMAT_B8G8R8A8_UNORM ||
           format == PIPE_FORMAT_B8G8R8X8_UNORM ||
           format == PIPE_FORMAT_R8G8B8X8_UNORM ||
           agx_g15_extra_rt_format(format) || agx_g15_more_rt_format(format));
}

static bool agx_g15_color_target_ok(const struct pipe_framebuffer_state *fb,
                                    const struct pipe_surface *surf);

/* Multisampled depth and stencil (unless ASAHI_G15_MSAA=0), at the colour
 * targets' sample count. The ZLS control word is the same for 1, 2 and 4
 * samples natively (run R); the buffer keeps a pixel's samples together, as
 * ail lays it out, and the kernel bounds it by its sample count. */
static bool
agx_g15_zs_samples_ok(const struct pipe_framebuffer_state *fb,
                      const struct agx_resource *zs)
{
   unsigned samples = MAX2(zs->base.nr_samples, 1);
   return samples == 1 ||
          ((samples == 2 || samples == 4) && agx_g15_msaa() &&
           samples == MAX2(util_framebuffer_get_num_samples(fb), 1));
}

bool
agx_g15_render_target_supported(const struct pipe_framebuffer_state *fb)
{
   if (!fb || fb->nr_cbufs < 1 || fb->nr_cbufs > agx_g15_max_cbufs() ||
       !fb->cbufs[0].texture) {
      if (fb && AGX_ENV("AGX_G15_TRACE_TARGET"))
         fprintf(stderr, "G15 colour target refused: cbufs %u first %s\n",
                 fb->nr_cbufs,
                 fb->nr_cbufs && fb->cbufs[0].texture ?
                    util_format_short_name(fb->cbufs[0].format) : "none");
      return false;
   }
   /* Depth: an uncompressed GPU-tiled Z32F buffer of the framebuffer's size,
    * at least 64x64 (one 64x64 page per 16 KiB, as the kernel checks), as in
    * the native D32F captures. Any depth format Mesa stores as Z32F counts
    * (GL's DEPTH24 formats are emulated that way). A separate stencil is
    * never bound: stencil tests are refused and stencil clears dropped. */
   /* Z16 too (ASAHI_G15_Z16, default 1), one 128x64 page per 16 KiB (at least
    * 128x64; the kernel reads the ZLS depth format). */
   /* Stencil-only: a framebuffer whose depth/stencil attachment is a bare
    * S8 buffer (Chrome's canvas clips and Skia's stencil paths). The ZLS
    * control word has separate stencil load and store bits, the kernel bounds
    * the S8 buffer by itself (g15_check_stencil) and checks depth only when
    * one is bound. Qualified on a J613: S8 from 1x1 to 1131x510 across two
    * renders, piglit's stencil tests (19 fixed, none worse) and Chrome's GPU
    * canvas. On by default; ASAHI_G15_STENCIL_ONLY=0 turns it off. */
   static int stencil_only = -1;
   if (stencil_only < 0) {
      const char *env = AGX_ENV("ASAHI_G15_STENCIL_ONLY");
      stencil_only = !(env && !strcmp(env, "0"));
   }
   if (fb->zsbuf.texture &&
       !util_format_has_depth(util_format_description(fb->zsbuf.format)) &&
       stencil_only) {
      const struct agx_resource *s = agx_resource(fb->zsbuf.texture);
      if (s->layout.format != PIPE_FORMAT_S8_UINT ||
          s->layout.tiling != AIL_TILING_GPU || s->layout.compressed ||
          s->layout.levels != 1 || !agx_g15_zs_samples_ok(fb, s) ||
          fb->zsbuf.level != 0 || fb->zsbuf.first_layer != 0 ||
          fb->zsbuf.last_layer != 0 || s->base.width0 != fb->width ||
          s->base.height0 != fb->height) {
         if (AGX_ENV("AGX_G15_TRACE_TARGET"))
            fprintf(stderr, "G15 stencil-only target refused: %s layout %s tiling %d "
                    "comp %d levels %u %ux%u fb %ux%u samples %u fb samples %u cbufs %u\n",
                    util_format_short_name(fb->zsbuf.format),
                    util_format_short_name(s->layout.format), s->layout.tiling,
                    s->layout.compressed, s->layout.levels, s->base.width0,
                    s->base.height0, fb->width, fb->height, s->base.nr_samples,
                    util_framebuffer_get_num_samples(fb), fb->nr_cbufs);
         return false;
      }
   } else if (fb->zsbuf.texture) {
      const struct agx_resource *z = agx_resource(fb->zsbuf.texture);
      bool z16 = z->layout.format == PIPE_FORMAT_Z16_UNORM &&
                 agx_device(fb->zsbuf.texture->screen)->g15_z16;
      if (!util_format_has_depth(util_format_description(fb->zsbuf.format)) ||
          (z->layout.format != PIPE_FORMAT_Z32_FLOAT && !z16) ||
          (z16 && fb->width < 128 && !agx_g15_small_zs()) ||
          z->layout.tiling != AIL_TILING_GPU || z->layout.compressed ||
          z->layout.levels != 1 || !agx_g15_zs_samples_ok(fb, z) ||
          fb->zsbuf.level != 0 || fb->zsbuf.first_layer != 0 ||
          fb->zsbuf.last_layer != 0 || z->base.width0 != fb->width ||
          z->base.height0 != fb->height ||
          ((fb->width < 64 || fb->height < 64) && !agx_g15_small_zs())) {
         if (AGX_ENV("AGX_G15_TRACE_TARGET"))
            fprintf(stderr, "G15 depth target refused: %s/%s layout %s sep %d "
                    "tiling %d comp %d levels %u %ux%u fb %ux%u level %u layers %u-%u samples %u fb samples %u\n",
                    util_format_short_name(fb->zsbuf.format),
                    util_format_short_name(z->base.format),
                    util_format_short_name(z->layout.format),
                    z->separate_stencil != NULL, z->layout.tiling,
                    z->layout.compressed, z->layout.levels, z->base.width0,
                    z->base.height0, fb->width, fb->height, fb->zsbuf.level,
                    fb->zsbuf.first_layer, fb->zsbuf.last_layer,
                    z->base.nr_samples, util_framebuffer_get_num_samples(fb));
         return false;
      }
   }
   /* Each target takes whole 32-bit words per pixel in the tile buffer, as
    * agx_batch_init_state lays them out (an unbound slot one word), for
    * every sample; the kernel admits up to 32 KiB per utile
    * (agx_g15_max_tile_bytes), so 4x MSAA holds 16 bytes per sample. */
   unsigned tile_bytes = 0;
   for (unsigned i = 0; i < fb->nr_cbufs; ++i) {
      tile_bytes += 4 * agx_apple9_color_words(fb->cbufs[i].texture
                                                  ? fb->cbufs[i].format
                                                  : PIPE_FORMAT_NONE);
   }
   tile_bytes = ALIGN_POT(tile_bytes, 8) *
                MAX2(util_framebuffer_get_num_samples(fb), 1);
   if (tile_bytes >
       agx_g15_max_tile_bytes(MAX2(util_framebuffer_get_num_samples(fb), 1))) {
      if (AGX_ENV("AGX_G15_TRACE_TARGET"))
         fprintf(stderr, "G15 colour targets refused: %u cbufs, %u tile bytes\n",
                 fb->nr_cbufs, tile_bytes);
      return false;
   }
   for (unsigned i = 0; i < fb->nr_cbufs; ++i) {
      if (!fb->cbufs[i].texture || !agx_g15_color_target_ok(fb, &fb->cbufs[i]))
         return false;
   }
   return true;
}

static bool
agx_g15_color_target_ok(const struct pipe_framebuffer_state *fb,
                        const struct pipe_surface *surf)
{
   const struct agx_resource *res = agx_resource(surf->texture);
   bool formats = agx_device(surf->texture->screen)->g15_formats;
   bool linear = res->modifier == DRM_FORMAT_MOD_LINEAR;
   bool tiled = res->modifier == DRM_FORMAT_MOD_APPLE_GPU_TILED &&
                res->layout.tiling == AIL_TILING_GPU && !res->layout.compressed;
   /* sRGB targets hold encoded values in the tile (the fragment compiler
    * encodes them), so they are stored like their linear formats. */
   enum pipe_format format = util_format_linear(surf->format);
   bool same = format == util_format_linear(res->layout.format);
   /* GPU-tiled, or linear with RGBA8's 4 bytes per pixel (RGB10A2), since the
    * linear stride check assumes 4. KWin's 10-bit scanout buffers are linear. */
   bool format_ok =
      same && agx_g15_color_format_ok(agx_device(surf->texture->screen), format) &&
      (tiled || (linear && util_format_get_blocksize(format) == 4));
   /* Levels above 0 of a GPU-tiled texture (ASAHI_G15_MIPS, default 1): the end-of-
    * tile store addresses the level through its descriptor's level field and
    * the background loads it with lod = level, both over the whole tree. */
   bool level_ok = surf->level == 0 ||
                   (tiled && agx_device(surf->texture->screen)->g15_mips);
   bool ok = (linear || (formats && tiled)) && level_ok &&
             res->layout.level_offsets_B[0] <= res->layout.size_B &&
             agx_g15_graphics_target_supported(
                fb->width, fb->height, util_framebuffer_get_num_layers(fb),
                util_framebuffer_get_num_samples(fb), surf->level,
                surf->first_layer, surf->last_layer,
                linear ? ail_get_linear_stride_B(&res->layout, 0) : 0,
                res->layout.size_B - res->layout.level_offsets_B[0],
                format_ok, linear);
   if (!ok && AGX_ENV("AGX_G15_TRACE_TARGET"))
      fprintf(stderr, "G15 colour target refused: %s/%s tiling %d comp %d "
              "linear %d fb %ux%u layers %u samples %u level %u\n",
              util_format_short_name(surf->format),
              util_format_short_name(res->base.format), res->layout.tiling,
              res->layout.compressed, linear, fb->width, fb->height,
              util_framebuffer_get_num_layers(fb),
              util_framebuffer_get_num_samples(fb), surf->level);
   return ok;
}

static bool
agx_flush_render(struct agx_context *ctx, struct agx_batch *batch,
                 struct drm_asahi_cmd_render *cmdbuf)
{
   struct agx_device *dev = agx_device(ctx->base.screen);
   if (dev->g15_compute) {
      fprintf(stderr, "Experimental G15 compute cannot submit graphics\n");
      abort();
   }

   if (dev->g15_graphics) {
      if (!agx_g15_render_target_supported(&batch->key) ||
          (((batch->load & ~batch->clear & PIPE_CLEAR_COLOR) ||
            dev->g15_mesa_bg) &&
           !batch->apple9_color_reload_launch) ||
          ((dev->g15_mesa_eot || dev->g15_mesa_partial) &&
           !batch->apple9_color_store_launch) ||
          (dev->g15_mesa_partial && !batch->apple9_color_reload_launch) ||
          batch->vs_scratch ||
          /* timestamps are fine: G15 takes them from the CPU */
          batch->fs_scratch ||
          batch->sampler_heap.bo || batch->sampler_heap.count || batch->cdm.bo) {
         fprintf(stderr, "G15 bridge render outside the bounded triangle profile\n");
         return false;
      }
   }

   if (batch->vs_scratch)
      agx_batch_add_bo(batch, ctx->scratch_vs.buf);
   if (batch->fs_scratch)
      agx_batch_add_bo(batch, ctx->scratch_fs.buf);

   assert(batch->initialized);

   /* Apple9 keeps current at the native terminator emitted by the last draw.
    * Appending either a draw or a buffer link replaces that terminator.
    */
   /* On G15 the tile helpers initialize the package without emitting a
    * draw, so a clear-only batch has no terminator yet. */
   uint32_t terminator = 0;
   if (batch->apple9_render_initialized)
      memcpy(&terminator, batch->vdm.current, sizeof(terminator));
   if (batch->apple9_render_initialized &&
       (terminator == 0xc0000000 || !dev->g15_graphics)) {
      assert(terminator == 0xc0000000);
   } else {
      uint8_t stop[5 + 64] = {0x00, 0x00, 0x00, 0xc0, 0x00};
      memcpy(batch->vdm.current, stop, sizeof(stop));
   }

   if (dev->apple9_trace) {
      uint8_t *start = agx_bo_map(batch->vdm.bo);
      fprintf(stderr, "APPLE9_VDM address=0x%" PRIx64 " bytes=",
              batch->vdm.bo->va->addr);
      for (uint8_t *p = start; p < batch->vdm.current + 4; ++p)
         fprintf(stderr, "%02x", *p);
      fprintf(stderr, "\n");
   }

   struct asahi_bg_eot pipeline_background = {0};
   struct asahi_bg_eot pipeline_background_partial = {0};
   struct asahi_bg_eot pipeline_store = {0};
   if (!dev->g15_graphics) {
      pipeline_background = agx_build_bg_eot(batch, false, false);
      pipeline_background_partial = agx_build_bg_eot(batch, false, true);
      pipeline_store = agx_build_bg_eot(batch, true, false);
   }

   bool clear_pipeline_textures =
      agx_tilebuffer_spills(&batch->tilebuffer_layout);

   for (unsigned i = 0; i < batch->key.nr_cbufs; ++i) {
      const struct pipe_surface *surf = &batch->key.cbufs[i];

      clear_pipeline_textures |=
         surf->texture && !(batch->clear & (PIPE_CLEAR_COLOR0 << i));
   }

   /* Scissor and depth bias arrays are staged to dynamic arrays on the CPU. At
    * submit time, they're done growing and are uploaded to GPU memory attached
    * to the batch.
    */
   uint64_t scissor = agx_pool_upload_aligned(&batch->pool, batch->scissor.data,
                                              batch->scissor.size, 64);
   uint64_t zbias = agx_pool_upload_aligned(
      &batch->pool, batch->depth_bias.data, batch->depth_bias.size, 64);
   if (dev->apple9_trace) {
      /* G2 capture inventory: the scissor and depth-bias arrays the PPP
       * scissor/depth-bias indices select (native: zero page samples). */
      const uint8_t *sc = batch->scissor.data, *db = batch->depth_bias.data;
      fprintf(stderr, "APPLE9_SCISSOR address=0x%" PRIx64 " bytes=", scissor);
      for (unsigned i = 0; i < batch->scissor.size; ++i)
         fprintf(stderr, "%02x", sc[i]);
      fprintf(stderr, "\nAPPLE9_DEPTH_BIAS bytes=");
      for (unsigned i = 0; i < batch->depth_bias.size; ++i)
         fprintf(stderr, "%02x", db[i]);
      fprintf(stderr, "\n");
   }

   /* BO list for a given batch consists of:
    *  - BOs for the batch's pools
    *  - BOs for the encoder
    *  - BO for internal shaders
    *  - BOs added to the batch explicitly
    */
   agx_batch_add_bo(batch, batch->vdm.bo);

   agx_cmdbuf(dev, cmdbuf, &batch->pool, batch, &batch->key,
              batch->vdm.bo->va->addr, scissor,
              zbias, agx_get_occlusion_heap(batch), pipeline_background,
              pipeline_background_partial, pipeline_store,
              clear_pipeline_textures, batch->clear_depth, batch->clear_stencil,
              &batch->tilebuffer_layout);

   /* G15 R7: the background reloads the target when the batch keeps its
    * contents; otherwise the bundle's background clears it. The bundle's
    * end-of-tile program stores it either way. The generic fill above tags
    * absent programs with flag bits (usc 4), so clear all four first. */
   if (dev->g15_graphics) {
      memset(&cmdbuf->bg, 0, sizeof(cmdbuf->bg));
      memset(&cmdbuf->eot, 0, sizeof(cmdbuf->eot));
      memset(&cmdbuf->partial_bg, 0, sizeof(cmdbuf->partial_bg));
      memset(&cmdbuf->partial_eot, 0, sizeof(cmdbuf->partial_eot));
   }
   if (dev->g15_graphics && dev->g15_mesa_bg &&
       (batch->clear & PIPE_CLEAR_COLOR) && batch->apple9_color_clear_launch) {
      cmdbuf->bg.usc = batch->apple9_color_clear_launch;
      cmdbuf->bg.rsrc_spec = 0;
   } else if (dev->g15_graphics &&
       ((batch->load & ~batch->clear & PIPE_CLEAR_COLOR) || dev->g15_mesa_bg)) {
      cmdbuf->bg.usc = batch->apple9_color_reload_launch;
      cmdbuf->bg.rsrc_spec = 0;
      agx_batch_add_bo(batch, dev->apple9_entries);
   }
   if (dev->g15_mesa_eot) {
      cmdbuf->eot.usc = batch->apple9_color_store_launch;
      cmdbuf->eot.rsrc_spec = 0;
      agx_batch_add_bo(batch, dev->apple9_entries);
   }
   /* A partial render stores the tiles so far and reloads them before the
    * rest of the scene: Mesa's store and reload programs, as for EOT/BG. */
   if (dev->g15_mesa_partial) {
      cmdbuf->partial_bg.usc = batch->apple9_color_reload_launch;
      cmdbuf->partial_bg.rsrc_spec = 0;
      cmdbuf->partial_eot.usc = batch->apple9_color_store_launch;
      cmdbuf->partial_eot.rsrc_spec = 0;
      agx_batch_add_bo(batch, dev->apple9_entries);
   }

   /* AGX_G15_TRACE_BATCH=1: one line per G15 render, to find which pass of
    * a workload hangs. */
   if (dev->g15_graphics && AGX_ENV("AGX_G15_TRACE_BATCH")) {
      static unsigned seq;
      const struct pipe_surface *cb = &batch->key.cbufs[0];
      const struct agx_resource *cr = cb->texture ? agx_resource(cb->texture) : NULL;
      const struct agx_resource *zr =
         batch->key.zsbuf.texture ? agx_resource(batch->key.zsbuf.texture) : NULL;
      fprintf(stderr,
              "G15_BATCH %u %ux%u cbufs=%u fmt=%s tiling=%d mod=%#llx z=%s "
              "draws=%u app_draws=%u prims=%u clear=%#x load=%#x "
              "vs_id=%#llx fs_id=%#llx vs_code=%#llx fs_code=%#llx "
              "vs_launch=%#x fs_launch=%#x bg=%#x eot=%#x\n",
              seq++, batch->key.width, batch->key.height, batch->key.nr_cbufs,
              cr ? util_format_short_name(cb->format) : "-",
              cr ? (int)cr->layout.tiling : -1,
              cr ? (unsigned long long)cr->modifier : 0ull,
              zr ? util_format_short_name(batch->key.zsbuf.format) : "-",
              batch->apple9_draw_count, batch->g15_draws, batch->g15_prims,
              batch->clear, batch->load,
              (unsigned long long)batch->g15_app_program_id[0],
              (unsigned long long)batch->g15_app_program_id[1],
              (unsigned long long)batch->g15_app_code[0],
              (unsigned long long)batch->g15_app_code[1],
              batch->g15_app_launch[0], batch->g15_app_launch[1],
              cmdbuf->bg.usc, cmdbuf->eot.usc);
   }

   if (agx_apple9_direct_render_enabled(dev) && !dev->g15_graphics) {
      if (batch->key.nr_cbufs > 8) {
         fprintf(stderr,
                 "Apple9 direct render supports up to eight color targets\n");
         return false;
      }

      bool package_ready = batch->apple9_render_initialized;
      uint32_t load_usc = batch->apple9_color_reload_launch;
      uint32_t store_usc = batch->apple9_color_store_launch;
      if (!package_ready || !load_usc || !store_usc) {
         fprintf(stderr, "failed to prepare Apple9 color target\n");
         return false;
      }

      /* Both tile helpers use batch-owned compiled entries and bindings. */
      cmdbuf->bg.usc = load_usc;
      cmdbuf->bg.rsrc_spec = 0;
      if (dev->apple9_trace)
         fprintf(stderr, "APPLE9_TILE_STATE targets=%u sample_bytes=%u\n",
                 batch->key.nr_cbufs, cmdbuf->sample_size_B);
      cmdbuf->eot.usc = store_usc;
      cmdbuf->eot.rsrc_spec = 0;
      cmdbuf->partial_bg.usc = load_usc;
      cmdbuf->partial_bg.rsrc_spec = 0;
      cmdbuf->partial_eot.usc = store_usc;
      cmdbuf->partial_eot.rsrc_spec = 0;
   }
   return true;
}

void
agx_flush_batch(struct agx_context *ctx, struct agx_batch *batch)
{
   /* ASAHI_G15_TIMING: CLOCK_MONOTONIC at flush start (agx_batch_submit prints). */
   agx_g15_t_flush = os_time_get_nano();

   assert(agx_batch_is_active(batch));
   assert(!agx_batch_is_submitted(batch));

   struct drm_asahi_cmd_render render;
   struct drm_asahi_cmd_compute compute;
   bool has_vdm = false, has_cdm = false;
   if (batch->cdm.bo) {
      agx_flush_compute(ctx, batch, &compute);
      has_cdm = true;
   }

   if (batch->vdm.bo && (batch->clear || batch->initialized)) {
      has_vdm = agx_flush_render(ctx, batch, &render);
   }

   if (!has_cdm && !has_vdm) {
      if (batch->initialized)
         agx_batch_discard(ctx, batch);
      else
         agx_batch_reset(ctx, batch);
      return;
   }

   agx_batch_submit(ctx, batch, has_cdm ? &compute : NULL,
                    has_vdm ? &render : NULL);
}

static void
agx_destroy_context(struct pipe_context *pctx)
{
   struct agx_device *dev = agx_device(pctx->screen);
   struct agx_context *ctx = agx_context(pctx);
   struct agx_screen *screen = agx_screen(pctx->screen);

   /* Batch state needs to be freed on completion, and we don't want to yank
    * buffers out from in-progress GPU jobs to avoid faults, so just wait until
    * everything in progress is actually done on context destroy. This will
    * ensure everything is cleaned up properly.
    */
   agx_sync_all(ctx, "destroy context");

   if (pctx->stream_uploader)
      u_upload_destroy(pctx->stream_uploader);

   if (ctx->blitter)
      util_blitter_destroy(ctx->blitter);

   util_unreference_framebuffer_state(&ctx->framebuffer);
   pipe_resource_reference(&ctx->g15_scratch_rt, NULL);

   agx_bg_eot_cleanup(&ctx->bg_eot);
   agx_cleanup_streamout(pctx);
   agx_destroy_meta_shaders(ctx);
   agx_destroy_color_reload(ctx);

   /* Lock around the syncobj destruction, to avoid racing
    * command submission in another context.
    **/
   u_rwlock_wrlock(&screen->destroy_lock);

   drmSyncobjDestroy(dev->fd, ctx->in_sync_obj);
   drmSyncobjDestroy(dev->fd, ctx->dummy_syncobj);
   if (ctx->in_sync_fd != -1)
      close(ctx->in_sync_fd);

   for (unsigned i = 0; i < AGX_MAX_BATCHES; ++i) {
      if (ctx->batches.slots[i].syncobj)
         drmSyncobjDestroy(dev->fd, ctx->batches.slots[i].syncobj);
   }

   if (ctx->timestamp_handle)
      dev->ops.bo_unbind_object(dev, ctx->timestamp_handle);
   agx_bo_unreference(dev, ctx->timestamps);

   u_rwlock_wrunlock(&screen->destroy_lock);

   pipe_resource_reference(&ctx->heap, NULL);

   agx_scratch_fini(&ctx->scratch_vs);
   agx_scratch_fini(&ctx->scratch_fs);
   agx_scratch_fini(&ctx->scratch_cs);

   agx_destroy_command_queue(dev, ctx->queue_id);

   ralloc_free(ctx);
}

static void
agx_invalidate_resource(struct pipe_context *pctx,
                        struct pipe_resource *resource)
{
   struct agx_context *ctx = agx_context(pctx);
   struct agx_batch *batch = agx_get_batch(ctx);

   /* Handle the glInvalidateFramebuffer case */
   if (batch->key.zsbuf.texture == resource)
      batch->resolve &= ~PIPE_CLEAR_DEPTHSTENCIL;

   for (unsigned i = 0; i < batch->key.nr_cbufs; ++i) {
      const struct pipe_surface *surf = &batch->key.cbufs[i];

      if (surf->texture == resource)
         batch->resolve &= ~(PIPE_CLEAR_COLOR0 << i);
   }
}

static enum pipe_reset_status
asahi_get_device_reset_status(struct pipe_context *pipe)
{
   struct agx_context *ctx = agx_context(pipe);

   return ctx->any_faults ? PIPE_GUILTY_CONTEXT_RESET : PIPE_NO_RESET;
}

static void
asahi_clear_buffer(struct pipe_context *pipe, struct pipe_resource *resource,
                   unsigned offset, unsigned size, const void *clear_value,
                   int clear_value_size)
{
   assert(clear_value_size > 0);
   if (clear_value_size <= 16 && util_is_power_of_two_nonzero(clear_value_size)) {
      union pipe_color_union color;
      bool aligned_16 = util_is_aligned(offset, 16) && util_is_aligned(size, 16);
      bool aligned_4 = util_is_aligned(offset, 4) && util_is_aligned(size, 4);

      /* Splat out to 128-bit */
      uint8_t *bytes = (uint8_t *)color.ui;
      memcpy(bytes, clear_value, clear_value_size);
      for (unsigned i = clear_value_size; i < 16; ++i) {
         bytes[i] = bytes[i % clear_value_size];
      }

      if (aligned_16) {
         struct agx_batch *batch = agx_get_compute_batch(agx_context(pipe));
         agx_batch_init_state(batch);
         agx_batch_writes_range(batch, agx_resource(resource), offset, size);
         libagx_fill_uint4(batch, agx_2d(size / 16, 1), AGX_BARRIER_ALL,
                           agx_map_gpu(agx_resource(resource)) + offset, 16,
                           color.ui[0], color.ui[1], color.ui[2], color.ui[3]);
         return;
      } else if (aligned_4 && clear_value_size <= 4) {
         struct agx_batch *batch = agx_get_compute_batch(agx_context(pipe));
         agx_batch_init_state(batch);
         agx_batch_writes_range(batch, agx_resource(resource), offset, size);
         libagx_fill(batch, agx_1d(size / 4), AGX_BARRIER_ALL,
                     agx_map_gpu(agx_resource(resource)) + offset, color.ui[0]);
         return;
      }
   }

   u_default_clear_buffer(pipe, resource, offset, size, clear_value,
                          clear_value_size);
}

static struct pipe_context *
agx_create_context(struct pipe_screen *screen, void *priv, unsigned flags)
{
   struct agx_context *ctx = rzalloc(NULL, struct agx_context);
   struct pipe_context *pctx = &ctx->base;
   int ret;

   if (!ctx)
      return NULL;

   pctx->screen = screen;
   pctx->priv = priv;
   ctx->compute_only = flags & PIPE_CONTEXT_COMPUTE_ONLY;

   util_dynarray_init(&ctx->writer, ctx);
   util_dynarray_init(&ctx->global_buffers, ctx);

   pctx->stream_uploader = u_upload_create_default(pctx);
   if (!pctx->stream_uploader) {
      FREE(pctx);
      return NULL;
   }
   pctx->const_uploader = pctx->stream_uploader;

   enum drm_asahi_priority priority = DRM_ASAHI_PRIORITY_MEDIUM;

   /* Context flags, not the screen's PIPE_CONTEXT_PRIORITY_* cap bits:
    * PIPE_CONTEXT_PRIORITY_LOW is bit 0 = PIPE_CONTEXT_COMPUTE_ONLY, so every
    * compute-only (OpenCL) context became low priority, which G15 rejects. */
   if (flags & PIPE_CONTEXT_LOW_PRIORITY)
      priority = DRM_ASAHI_PRIORITY_LOW;

   /* TODO: High/realtime need us to handle errors since we might not have
    * permission. Sort this out later.
    */

   ctx->queue_id = agx_create_command_queue(agx_device(screen), priority);
   ctx->virt_ring_idx = priority + 1;

   pctx->destroy = agx_destroy_context;
   pctx->flush = agx_flush;
   pctx->clear = agx_clear;
   pctx->resource_copy_region = agx_resource_copy_region;
   pctx->blit = agx_blit;
   pctx->flush_resource = agx_flush_resource;

   pctx->buffer_map = u_transfer_helper_transfer_map;
   pctx->buffer_unmap = u_transfer_helper_transfer_unmap;
   pctx->texture_map = agx_g15_texture_map;
   pctx->texture_unmap = agx_g15_texture_unmap;
   pctx->transfer_flush_region = agx_g15_transfer_flush_region;

   pctx->buffer_subdata = u_default_buffer_subdata;
   pctx->clear_buffer = asahi_clear_buffer;
   pctx->texture_subdata = u_default_texture_subdata;
   pctx->set_debug_callback = u_default_set_debug_callback;
   pctx->get_sample_position = u_default_get_sample_position;
   pctx->invalidate_resource = agx_invalidate_resource;
   pctx->memory_barrier = agx_memory_barrier;

   pctx->create_fence_fd = agx_create_fence_fd;
   pctx->fence_server_sync = agx_fence_server_sync;

   pctx->get_device_reset_status = asahi_get_device_reset_status;

   agx_init_state_functions(pctx);
   agx_init_query_functions(pctx);
   agx_init_streamout_functions(pctx);

   agx_bg_eot_init(&ctx->bg_eot, agx_device(screen));
   agx_init_meta_shaders(ctx);

   ctx->blitter = util_blitter_create(pctx);
   ctx->compute_blitter.blit_cs = asahi_blit_key_table_create(ctx);

   struct agx_device *dev = agx_device(screen);
   size_t timestamps_size = sizeof(struct agx_timestamps) * AGX_MAX_BATCHES;

   /* The kernel requires that timestamp buffers are SHARED. G15 has no
    * timestamp support yet (ts.* is ENODEV), in either mode. */
   if (!agx_cpu_timestamps(dev)) {
      ctx->timestamps =
      agx_bo_create(dev, timestamps_size, 0, AGX_BO_WRITEBACK | AGX_BO_SHARED,
                    "Timestamp buffer");
      assert(ctx->timestamps);

      ret = agx_bind_timestamps(dev, ctx->timestamps, &ctx->timestamp_handle);
      assert(!ret);
   }

   /* Sync object/FD used for NATIVE_FENCE_FD. */
   ctx->in_sync_fd = -1;
   ret = drmSyncobjCreate(agx_device(screen)->fd, 0, &ctx->in_sync_obj);
   assert(!ret);

   /* Dummy sync object used before any work has been submitted. */
   ret = drmSyncobjCreate(agx_device(screen)->fd, DRM_SYNCOBJ_CREATE_SIGNALED,
                          &ctx->dummy_syncobj);
   assert(!ret);
   ctx->syncobj = ctx->dummy_syncobj;

   /* By default all samples are enabled */
   ctx->sample_mask = ~0;

   ctx->support_lod_bias = !(flags & PIPE_CONTEXT_NO_LOD_BIAS);
   ctx->robust = (flags & PIPE_CONTEXT_ROBUST_BUFFER_ACCESS);

   agx_scratch_init(agx_device(screen), &ctx->scratch_vs);
   agx_scratch_init(agx_device(screen), &ctx->scratch_fs);
   agx_scratch_init(agx_device(screen), &ctx->scratch_cs);

   return pctx;
}

static const char *
agx_get_vendor(struct pipe_screen *pscreen)
{
   return "Mesa";
}

static const char *
agx_get_device_vendor(struct pipe_screen *pscreen)
{
   return "Apple";
}

static const char *
agx_get_name(struct pipe_screen *pscreen)
{
   struct agx_device *dev = agx_device(pscreen);

   return dev->name;
}

static void
agx_query_memory_info(struct pipe_screen *pscreen,
                      struct pipe_memory_info *info)
{
   struct agx_screen *screen = agx_screen(pscreen);
   uint64_t mem_kB =
      os_get_gpu_heap_size(screen->heap_memory_percent, NULL) / 1024;

   *info = (struct pipe_memory_info){
      .total_device_memory = mem_kB,
      .avail_device_memory = mem_kB,
   };
}

/* G2 diagnostic gate for the fragment SSBO progress probe (default off). */
static bool
agx_g15_fs_progress(void)
{
   const char *v = AGX_ENV("ASAHI_G15_FS_PROGRESS");
   return v && !strcmp(v, "1");
}

static void
agx_init_shader_caps(struct pipe_screen *pscreen)
{
   bool is_no16 = agx_device(pscreen)->debug & AGX_DBG_NO16;

   for (unsigned i = 0; i <= MESA_SHADER_COMPUTE; i++) {
      struct pipe_shader_caps *caps =
         (struct pipe_shader_caps *)&pscreen->shader_caps[i];

      caps->max_instructions = caps->max_alu_instructions =
         caps->max_tex_instructions = caps->max_tex_indirections = 16384;

      caps->max_control_flow_depth = 1024;

      caps->max_inputs = i == MESA_SHADER_VERTEX ? 16 : 32;

      /* For vertex, the spec min/max is 16. We need more to handle dmat3
       * correctly, though. The full 32 is undesirable since it would require
       * shenanigans to handle.
       */
      caps->max_outputs = i == MESA_SHADER_FRAGMENT ? 8
                          : i == MESA_SHADER_VERTEX ? 24
                                                    : 32;

      caps->max_temps = 256; /* GL_MAX_PROGRAM_TEMPORARIES_ARB */

      caps->max_const_buffer0_size = 16 * 1024 * sizeof(float);

      caps->max_const_buffers = 16;

      caps->cont_supported = true;

      caps->indirect_temp_addr = true;
      caps->indirect_const_addr = true;
      caps->integers = true;

      /* The Apple9 graphics compiler currently consumes FP32 shader I/O
       * and texture results. Keep lowp/mediump GLSL at FP32 instead of
       * advertising a half-precision lowering path it cannot compile. */
      bool apple9_graphics = agx_apple9_direct_render_enabled(agx_device(pscreen)) &&
                             (i == MESA_SHADER_VERTEX || i == MESA_SHADER_FRAGMENT);
      caps->fp16 = caps->glsl_16bit_consts = caps->fp16_derivatives =
         !is_no16 && !apple9_graphics;
      /* GLSL compiler is broken. Flip this on when Panfrost does. */
      caps->int16 = false;
      /* This cap is broken, see 9a38dab2d18 ("zink: disable
       * pipe_shader_caps.fp16_const_buffers") */
      caps->fp16_const_buffers = false;
      caps->glsl_16bit_load_dst = !apple9_graphics;

      /* TODO: Enable when fully baked */
      if (strcmp(util_get_process_name(), "blender") == 0)
         caps->max_texture_samplers = PIPE_MAX_SAMPLERS;
      else if (strcmp(util_get_process_name(), "run") == 0)
         caps->max_texture_samplers = PIPE_MAX_SAMPLERS;
      else if (strcasestr(util_get_process_name(), "ryujinx") != NULL)
         caps->max_texture_samplers = PIPE_MAX_SAMPLERS;
      else
         caps->max_texture_samplers = 16;

      caps->max_sampler_views = PIPE_MAX_SHADER_SAMPLER_VIEWS;

      caps->supported_irs = (1 << PIPE_SHADER_IR_NIR);

      caps->max_shader_buffers = PIPE_MAX_SHADER_BUFFERS;

      caps->max_shader_images = PIPE_MAX_SHADER_IMAGES;
      if (apple9_graphics) {
         caps->max_outputs = i == MESA_SHADER_FRAGMENT
                                ? 1 : AGX_APPLE9_MAX_VARYING_COMPONENTS / 4;
         caps->max_inputs = i == MESA_SHADER_FRAGMENT
                               ? AGX_APPLE9_MAX_VARYING_COMPONENTS / 4 : 16;
         caps->max_shader_buffers = caps->max_shader_images = 0;
         caps->max_texture_samplers = caps->max_sampler_views = 16;
         /* G2 diagnostic only (ASAHI_G15_FS_PROGRESS=1): one fragment SSBO
          * for the progress probe; the G15 draw gate admits only that shape. */
         if (i == MESA_SHADER_FRAGMENT && agx_g15_fs_progress())
            caps->max_shader_buffers = 1;
      }
   }
}

static void
agx_init_compute_caps(struct pipe_screen *pscreen)
{
   struct pipe_compute_caps *caps =
      (struct pipe_compute_caps *)&pscreen->compute_caps;
   struct agx_screen *screen = agx_screen(pscreen);
   struct agx_device *dev = agx_device(pscreen);

   caps->address_bits = 64;

   caps->grid_dimension = 3;

   caps->max_grid_size[0] = caps->max_grid_size[1] = caps->max_grid_size[2] =
      65535;

   caps->max_block_size[0] = caps->max_block_size[1] = caps->max_block_size[2] =
      1024;

   caps->max_threads_per_block = 1024;

   caps->max_global_size = caps->max_mem_alloc_size =
      os_get_gpu_heap_size(screen->heap_memory_percent, NULL);

   caps->max_local_size = 32768;
   caps->max_clock_frequency = dev->params.max_frequency_khz / 1000;

   caps->max_compute_units = agx_get_num_cores(dev);

   caps->subgroup_sizes = 32;
   caps->max_variable_threads_per_block = 1024;
   caps->max_subgroups = caps->max_variable_threads_per_block / 32;
}

static void
agx_init_screen_caps(struct pipe_screen *pscreen)
{
   struct pipe_caps *caps = (struct pipe_caps *)&pscreen->caps;
   struct agx_screen *screen = agx_screen(pscreen);
   const bool apple9_compute = agx_apple9_compute_enabled(&screen->dev);
   const bool apple9_render = agx_apple9_direct_render_enabled(&screen->dev);

   u_init_pipe_screen_caps(pscreen, 1);

   caps->clip_halfz = true;
   caps->prefer_real_buffer_in_constbuf0 = true;
   caps->npot_textures = true;
   caps->shader_stencil_export = true;
   caps->mixed_color_depth_bits = true;
   caps->fragment_shader_texture_lod = true;
   caps->vertex_color_unclamped = true;
   caps->depth_clip_disable = true;
   caps->mixed_framebuffer_sizes = true;
   caps->fragment_shader_derivatives = true;
   caps->framebuffer_no_attachment = true;
   caps->shader_pack_half_float = true;
   caps->fs_fine_derivative = true;
   caps->glsl_tess_levels_as_inputs = true;
   caps->doubles = true;

   caps->max_render_targets = caps->fbfetch = 8;
   caps->fbfetch_coherent = true;

   caps->max_dual_source_render_targets = 1;

   caps->occlusion_query = true;
   caps->query_timestamp = true;
   caps->query_time_elapsed = true;
   caps->query_so_overflow = true;
   caps->query_memory_info = true;
   caps->primitive_restart = true;
   caps->primitive_restart_fixed_index = true;
   caps->anisotropic_filter = true;
   caps->native_fence_fd = true;
   caps->texture_barrier = true;

   /* Timer resolution is the length of a single tick in nanos */
   caps->timer_resolution = agx_gpu_timestamp_to_ns(agx_device(pscreen), 1);

   caps->shader_subgroup_size = 32;
   caps->shader_subgroup_supported_stages = BITFIELD_MASK(MESA_SHADER_STAGES);
   caps->shader_subgroup_supported_features =
      BITFIELD_MASK(PIPE_SHADER_SUBGROUP_FEATURE_MASK);
   caps->shader_subgroup_quad_all_stages = true;

   caps->sampler_view_target = true;
   caps->texture_swizzle = true;
   caps->blend_equation_separate = true;
   caps->indep_blend_enable = true;
   caps->indep_blend_func = true;
   caps->uma = true;
   caps->texture_float_linear = true;
   caps->texture_half_float_linear = true;
   caps->texture_mirror_clamp_to_edge = true;
   caps->shader_array_components = true;
   caps->packed_uniforms = true;
   caps->quads_follow_provoking_vertex_convention = true;
   caps->vs_instanceid = true;
   caps->vertex_element_instance_divisor = true;
   caps->conditional_render = true;
   caps->conditional_render_inverted = true;
   caps->seamless_cube_map = true;
   caps->load_constbuf = true;
   caps->seamless_cube_map_per_texture = true;
   caps->texture_buffer_objects = true;
   caps->null_textures = true;
   caps->texture_multisample = true;
   caps->image_load_formatted = true;
   caps->image_store_formatted = true;
   caps->compute = !screen->dev.g15_graphics ||
                   agx_g15_runs_compute(&screen->dev);
   caps->int64 = true;
   caps->sample_shading = true;
   caps->start_instance = true;
   caps->draw_parameters = true;
   caps->multi_draw_indirect = true;
   caps->multi_draw_indirect_params = true;
   caps->cull_distance = true;
   caps->gl_spirv = true;
   caps->polygon_offset_clamp = true;

   /* TODO: MSRTT */
   caps->surface_sample_count = false;

   caps->cube_map_array = true;

   caps->copy_between_compressed_and_plain_formats = true;

   caps->max_stream_output_buffers = PIPE_MAX_SO_BUFFERS;

   caps->max_stream_output_separate_components =
      caps->max_stream_output_interleaved_components = PIPE_MAX_SO_OUTPUTS;

   caps->stream_output_pause_resume = true;
   caps->stream_output_interleave_buffers = true;

   caps->max_texture_array_layers = 2048;

   caps->glsl_feature_level = caps->glsl_feature_level_compatibility = 460;
   caps->essl_feature_level = 320;

   /* Settings from iris, may need tuning */
   caps->max_vertex_streams = 4;
   caps->max_geometry_output_vertices = 256;
   caps->max_geometry_total_output_components = 1024;
   caps->max_gs_invocations = 32;
   caps->constant_buffer_offset_alignment = 16;

   caps->max_texel_buffer_elements = AGX_TEXTURE_BUFFER_MAX_SIZE;

   caps->texture_buffer_offset_alignment = 64;

   caps->vertex_input_alignment = PIPE_VERTEX_INPUT_ALIGNMENT_ELEMENT;

   /* Apple9 indirect dispatch does not yet accumulate compute invocation
    * statistics.  Do not expose ARB_pipeline_statistics_query until every
    * supported dispatch form has correct query semantics.
    */
   caps->query_pipeline_statistics_single = !apple9_compute;

   caps->max_texture_2d_size = 16384;
   caps->max_texture_cube_levels = 15; /* Max 16384x16384 */
   caps->max_texture_3d_levels = 12;   /* Max 2048x2048x2048 */

   caps->fs_coord_origin_upper_left = true;
   caps->fs_coord_pixel_center_integer = true;
   caps->tgsi_texcoord = true;
   caps->fs_face_is_integer_sysval = true;
   caps->fs_position_is_sysval = true;

   caps->fs_coord_origin_lower_left = false;
   caps->fs_coord_pixel_center_half_integer = false;
   caps->fs_point_is_sysval = false;

   caps->max_vertex_element_src_offset = 0xffff;

   /* Use the state tracker's GPU blits between mip levels. */
   caps->generate_mipmap = false;
   /* Apple9 has CPU texture transfers, but its compute image blitter is not
    * implemented yet. Use Mesa's existing CPU format-conversion fallback. */
   caps->texture_transfer_modes = agx_apple9_direct_render_enabled(agx_device(pscreen))
                                    ? PIPE_TEXTURE_TRANSFER_DEFAULT
                                    : PIPE_TEXTURE_TRANSFER_BLIT;

   caps->device_type = PIPE_DEVICE_TYPE_INTEGRATED_GPU;
   caps->endianness = PIPE_ENDIAN_LITTLE;

   caps->shader_group_vote = true;
   caps->shader_ballot = true;

   caps->max_texture_gather_components = 4;
   caps->min_texture_gather_offset = -8;
   caps->max_texture_gather_offset = 7;
   caps->draw_indirect = true;
   caps->texture_query_samples = !apple9_render;
   caps->texture_query_lod = true;
   caps->texture_shadow_lod = true;

   caps->max_viewports = AGX_MAX_VIEWPORTS;

   caps->video_memory =
      os_get_gpu_heap_size(screen->heap_memory_percent, NULL) >> 20;

   caps->device_reset_status_query = true;
   /* Bring-up stub: Apple9 does not yet implement the robust buffer access
    * contract.  Keep this advertised temporarily so the state tracker does
    * not unnecessarily cap otherwise useful bring-up contexts at ES 3.1.
    */
   caps->robust_buffer_access_behavior = true;

   caps->shader_buffer_offset_alignment = 4;

   caps->max_shader_patch_varyings = 32;
   /* TODO: Probably should bump to 32? */
   caps->max_varyings = 16;

   caps->flatshade = apple9_render;
   caps->two_sided_color = false;
   caps->alpha_test = false;
   caps->clip_planes = 0;
   caps->nir_images_as_deref = false;

   caps->query_buffer_object = true;

   caps->texture_border_color_quirk =
      apple9_render ? PIPE_QUIRK_TEXTURE_BORDER_COLOR_SWIZZLE_NV50
                    : PIPE_QUIRK_TEXTURE_BORDER_COLOR_SWIZZLE_FREEDRENO;

   caps->supported_prim_modes = caps->supported_prim_modes_with_restart =
      BITFIELD_BIT(MESA_PRIM_POINTS) | BITFIELD_BIT(MESA_PRIM_LINES) |
      BITFIELD_BIT(MESA_PRIM_LINE_STRIP) | BITFIELD_BIT(MESA_PRIM_LINE_LOOP) |
      BITFIELD_BIT(MESA_PRIM_TRIANGLES) |
      BITFIELD_BIT(MESA_PRIM_TRIANGLE_STRIP) |
      BITFIELD_BIT(MESA_PRIM_TRIANGLE_FAN) |
      BITFIELD_BIT(MESA_PRIM_LINES_ADJACENCY) |
      BITFIELD_BIT(MESA_PRIM_LINE_STRIP_ADJACENCY) |
      BITFIELD_BIT(MESA_PRIM_TRIANGLES_ADJACENCY) |
      BITFIELD_BIT(MESA_PRIM_TRIANGLE_STRIP_ADJACENCY) |
      BITFIELD_BIT(MESA_PRIM_PATCHES);

   caps->map_unsynchronized_thread_safe = true;

   caps->vs_layer_viewport = true;
   caps->tes_layer_viewport = true;

   caps->context_priority_mask =
      PIPE_CONTEXT_PRIORITY_LOW | PIPE_CONTEXT_PRIORITY_MEDIUM |
      PIPE_CONTEXT_PRIORITY_HIGH | PIPE_CONTEXT_PRIORITY_REALTIME;

   caps->min_line_width = caps->min_line_width_aa = caps->min_point_size =
      caps->min_point_size_aa = 1;

   caps->point_size_granularity = caps->line_width_granularity = 0.1;

   caps->max_line_width = caps->max_line_width_aa =
      16.0; /* Off-by-one fixed point 4:4 encoding */

   caps->max_point_size = caps->max_point_size_aa = 511.95f;

   /* Native sampler descriptors support logarithmic anisotropy up to 16x. */
   caps->max_texture_anisotropy = 16.0;

   caps->max_texture_lod_bias = 16.0; /* arbitrary */

   /* Up to 16 bytes are accelerated */
   caps->hw_clear_buffer_sizes = apple9_render ? 0 : (1 | 2 | 4 | 8 | 16);

   if (apple9_render) {
      /* Do not inherit capabilities whose Apple8 shader/attachment paths are
       * unavailable to this backend. Version overrides belong in development
       * harnesses, not in capabilities presented to applications. */
      /* Public contexts expose the current graphics frontend contract.
       * Internal NIR compute remains available for resource copies. */
      caps->glsl_feature_level = caps->glsl_feature_level_compatibility = 330;
      /* ES 3.0 shader support is independent of the desktop GLSL level.
       * The G2 progress diagnostic needs ESSL 3.10 for its fragment SSBO;
       * the context version still comes only from a harness override. */
      caps->essl_feature_level =
         (agx_g15_fs_progress() || agx_g15_runs_compute(&screen->dev)) ? 310 : 300;
      /* Point size is carried by the vertex output interface. */
      caps->point_size_fixed = PIPE_POINT_SIZE_LOWER_ALWAYS;
      caps->robust_buffer_access_behavior = false;
      /* EGL robustness context creation requires a contract we cannot provide. */
      caps->device_reset_status_query = false;
      /* Opt-in for applications that refuse non-robust contexts (Chrome):
       * advertise robustness without the bounds-checking guarantee. Out of
       * bounds accesses are as undefined as in a non-robust context. */
      if (AGX_ENV("ASAHI_G15_FAKE_ROBUSTNESS")) {
         caps->device_reset_status_query = true;
         caps->robust_buffer_access_behavior = true;
      }
      /* External samplers: the state tracker splits YUV planes first and
       * the Apple9 compiler samples each remaining one as normalized 2D. */
      caps->texture_external = true;
      /* Cull distances still need primitive rejection lowering. */
      caps->cull_distance = false;
      /* One RGBA8 tile-output slot per active color attachment. */
      caps->max_render_targets = 8;
      /* Advanced equations are lowered with the attachment blend state.
       * The separate shader framebuffer-fetch input ABI is not implemented. */
      caps->fbfetch = 0;
      caps->blend_equation_advanced = true;
      caps->max_dual_source_render_targets = 1;
      caps->shader_stencil_export = false;
      caps->framebuffer_no_attachment = false;
      caps->texture_mirror_clamp_to_edge = false;
      caps->texture_buffer_objects = true;
      /* RGB32 views consume three physical scalar texels per logical texel. */
      caps->max_texel_buffer_elements = AGX_TEXTURE_BUFFER_MAX_SIZE / 4;
      caps->max_texture_array_layers = 2048;
      caps->max_texture_cube_levels = 15;
      caps->max_texture_3d_levels = 12;
      caps->cube_map_array = false;
      caps->seamless_cube_map = true;
      caps->seamless_cube_map_per_texture = false;
      caps->image_load_formatted = false;
      caps->image_store_formatted = false;
      /* The Apple9 matrix multiply-add (8x8 float, one per subgroup). */
      caps->simdgroup_matrix = true;
      caps->max_texture_gather_components = 0;
      caps->max_varyings = AGX_APPLE9_MAX_VARYING_COMPONENTS / 4;
      caps->doubles = false;
   }

   if (screen->dev.g15_graphics) {
      /* Timer queries stay: they use CPU timestamps (agx_cpu_timestamps). */
      caps->query_pipeline_statistics = caps->query_pipeline_statistics_single = false;
      caps->draw_indirect = caps->multi_draw_indirect = false;
      caps->multi_draw_indirect_params = false;
      caps->supported_prim_modes = BITFIELD_BIT(MESA_PRIM_TRIANGLES) |
                                   BITFIELD_BIT(MESA_PRIM_TRIANGLE_STRIP) |
                                   BITFIELD_BIT(MESA_PRIM_TRIANGLE_FAN);
      caps->supported_prim_modes_with_restart = 0;
   }
}

static bool
agx_is_format_supported(struct pipe_screen *pscreen, enum pipe_format format,
                        enum pipe_texture_target target, unsigned sample_count,
                        unsigned storage_sample_count, unsigned usage)
{
   assert(target == PIPE_BUFFER || target == PIPE_TEXTURE_1D ||
          target == PIPE_TEXTURE_1D_ARRAY || target == PIPE_TEXTURE_2D ||
          target == PIPE_TEXTURE_2D_ARRAY || target == PIPE_TEXTURE_RECT ||
          target == PIPE_TEXTURE_3D || target == PIPE_TEXTURE_CUBE ||
          target == PIPE_TEXTURE_CUBE_ARRAY);

   if (sample_count > 1 && sample_count != 4 && sample_count != 2)
      return false;

   /* G15 renders 2x/4x colour, depth and stencil targets (see
    * agx_g15_render_target_supported). With ASAHI_G15_MSAA=0 it reports
    * none, unless ASAHI_G15_FAKE_MSAA reports 2x/4x (ANGLE requires 4
    * samples for ES 3.0) and creates such resources single-sampled. */
   bool g15_msaa = agx_device(pscreen)->g15_graphics && agx_g15_msaa();
   if (sample_count > 1 && agx_device(pscreen)->g15_graphics && !g15_msaa &&
       !AGX_ENV("ASAHI_G15_FAKE_MSAA"))
      return false;

   if (sample_count > 1 && agx_device(pscreen)->debug & AGX_DBG_NOMSAA)
      return false;

   if (MAX2(sample_count, 1) != MAX2(storage_sample_count, 1))
      return false;

   if (sample_count > 1 && agx_device(pscreen)->g15_graphics && !g15_msaa)
      sample_count = storage_sample_count = 1;

   if (usage & PIPE_BIND_VERTEX_BUFFER) {
      bool supported = agx_apple9_direct_render_enabled(agx_device(pscreen))
                          ? agx_apple9_vertex_format_supported(format)
                          : agx_vbo_supports_format(format);
      if (!supported)
         return false;
   }

   /* For framebuffer_no_attachments, fake support for "none" images */
   if (format == PIPE_FORMAT_NONE)
      return true;

   /* The G15 path cannot render to the alpha-first 8-bit orders (see
    * agx_g15_color_target_ok). Refuse them for sampling as well: a format that
    * can only be sampled is still in EGL's dma-buf format list, and KWin draws
    * its own windows (the Alt+Tab switcher) into any 8-bit format with alpha
    * from that list. */
   if (agx_device(pscreen)->g15_graphics &&
       (usage & (PIPE_BIND_RENDER_TARGET | PIPE_BIND_SAMPLER_VIEW)) &&
       (format == PIPE_FORMAT_A8B8G8R8_UNORM ||
        format == PIPE_FORMAT_A8R8G8B8_UNORM))
      return false;

   if (agx_device(pscreen)->g15_graphics && (usage & PIPE_BIND_RENDER_TARGET) &&
       !agx_g15_color_format_ok(agx_device(pscreen), format))
      return false;

   /* Nor sample from RGBX formats (integer, snorm, 16 and 32 bits) that cannot
    * be drawn to: GL then stores RGB textures as RGBA, which can. */
   if (agx_device(pscreen)->g15_graphics && target != PIPE_BUFFER &&
       (usage & PIPE_BIND_SAMPLER_VIEW)) {
      const struct util_format_description *desc = util_format_description(format);
      if (desc->layout == UTIL_FORMAT_LAYOUT_PLAIN && desc->nr_channels == 4 &&
          desc->channel[3].type == UTIL_FORMAT_TYPE_VOID &&
          desc->channel[3].size >= 8 &&
          desc->colorspace == UTIL_FORMAT_COLORSPACE_RGB &&
          !agx_g15_color_format_ok(agx_device(pscreen), format))
         return false;
   }

   if (agx_apple9_direct_render_enabled(agx_device(pscreen))) {
      if (usage & PIPE_BIND_SHADER_IMAGE)
         return false;
      if ((usage & PIPE_BIND_RENDER_TARGET) &&
          ((target != PIPE_TEXTURE_1D && target != PIPE_TEXTURE_1D_ARRAY &&
            target != PIPE_TEXTURE_RECT && target != PIPE_TEXTURE_2D &&
            target != PIPE_TEXTURE_CUBE &&
            target != PIPE_TEXTURE_2D_ARRAY && target != PIPE_TEXTURE_3D) ||
           (!agx_apple9_color_is_wide(format) &&
            !agx_apple9_color_is_packed(format) &&
            !agx_apple9_color_is_normalized(format) &&
            format != PIPE_FORMAT_R8_UNORM &&
            format != PIPE_FORMAT_R8G8_UNORM &&
            format != PIPE_FORMAT_R8G8B8A8_SRGB &&
            format != PIPE_FORMAT_R8G8B8X8_SRGB &&
            format != PIPE_FORMAT_B8G8R8A8_SRGB &&
            format != PIPE_FORMAT_B8G8R8X8_SRGB &&
            format != PIPE_FORMAT_R8G8B8A8_UNORM &&
            format != PIPE_FORMAT_R8G8B8X8_UNORM &&
            format != PIPE_FORMAT_B8G8R8A8_UNORM &&
            format != PIPE_FORMAT_B8G8R8X8_UNORM &&
            format != PIPE_FORMAT_R16_FLOAT &&
            format != PIPE_FORMAT_R16G16_FLOAT &&
            format != PIPE_FORMAT_R16G16B16A16_FLOAT)))
         return false;
      if ((usage & PIPE_BIND_RENDER_TARGET) &&
          agx_apple9_block_export_format(agx_apple9_color_tile_format(format)) > 15)
         return false;
      if ((usage & PIPE_BIND_SAMPLER_VIEW) &&
          ((target != PIPE_BUFFER && target != PIPE_TEXTURE_2D && target != PIPE_TEXTURE_1D &&
            target != PIPE_TEXTURE_1D_ARRAY && target != PIPE_TEXTURE_RECT &&
            target != PIPE_TEXTURE_3D && target != PIPE_TEXTURE_CUBE &&
            target != PIPE_TEXTURE_2D_ARRAY) ||
           !(agx_apple9_texture_format_supported(format) ||
             (target == PIPE_BUFFER && agx_apple9_texture_is_rgb32(format)))))
         return false;
   }

   if (usage & (PIPE_BIND_RENDER_TARGET | PIPE_BIND_SAMPLER_VIEW |
                PIPE_BIND_SHADER_IMAGE)) {
      enum pipe_format tex_format = format;

      /* Mimic the fixup done in create_sampler_view and u_transfer_helper so we
       * advertise GL_OES_texture_stencil8. Alternatively, we could make mesa/st
       * less stupid?
       */
      if (tex_format == PIPE_FORMAT_X24S8_UINT)
         tex_format = PIPE_FORMAT_S8_UINT;

      struct ail_pixel_format_entry ent = ail_pixel_format[tex_format];

      if (!ail_is_valid_pixel_format(tex_format))
         return false;

      /* RGB32, luminance/alpha/intensity emulated for texture buffers only */
      if ((ent.channels == AGX_CHANNELS_R32G32B32_EMULATED ||
           util_format_is_luminance(tex_format) ||
           util_format_is_alpha(tex_format) ||
           util_format_is_luminance_alpha(tex_format) ||
           util_format_is_intensity(tex_format)) &&
          target != PIPE_BUFFER)
         return false;

      /* XXX: sort out rgb9e5 rendering */
      if ((usage & PIPE_BIND_RENDER_TARGET) &&
          (!ent.renderable || (tex_format == PIPE_FORMAT_R9G9B9E5_FLOAT)))
         return false;
   }

   if (usage & PIPE_BIND_DEPTH_STENCIL) {
      switch (format) {
      /* natively supported */
      case PIPE_FORMAT_Z16_UNORM:
      case PIPE_FORMAT_Z32_FLOAT:
      case PIPE_FORMAT_S8_UINT:

      /* lowered by u_transfer_helper to one of the above */
      case PIPE_FORMAT_Z24X8_UNORM:
      case PIPE_FORMAT_Z24_UNORM_S8_UINT:
      case PIPE_FORMAT_Z32_FLOAT_S8X24_UINT:
         break;

      default:
         return false;
      }
   }

   return true;
}

/* G15 renders only into linear targets and, with g15_formats, uncompressed
 * GPU-tiled ones (agx_g15_render_target_supported), and never allocates
 * compressed buffers (agx_compression_allowed). Offer only those layouts, so
 * a compositor does not pick a buffer the G15 path then refuses to draw to. */
static bool
agx_modifier_offered(const struct agx_device *dev, uint64_t modifier)
{
   if (!dev->g15_graphics)
      return true;
   if (modifier == DRM_FORMAT_MOD_APPLE_GPU_TILED_COMPRESSED)
      return false;
   if (modifier == DRM_FORMAT_MOD_APPLE_GPU_TILED)
      return dev->g15_formats;
   return true;
}

static void
agx_query_dmabuf_modifiers(struct pipe_screen *screen, enum pipe_format format,
                           int max, uint64_t *modifiers,
                           unsigned int *external_only, int *out_count)
{
   const struct agx_device *dev = agx_device(screen);
   int n = 0;

   for (unsigned i = 0; i < ARRAY_SIZE(agx_best_modifiers); i++) {
      if (!agx_modifier_offered(dev, agx_best_modifiers[i]))
         continue;
      if (max == 0) {
         n++;
         continue;
      }
      if (n >= max)
         break;
      if (external_only)
         external_only[n] = 0;

      modifiers[n++] = agx_best_modifiers[i];
   }

   /* Return the number of modifiers copied (or available, for max == 0) */
   *out_count = n;
}

static bool
agx_is_dmabuf_modifier_supported(struct pipe_screen *screen, uint64_t modifier,
                                 enum pipe_format format, bool *external_only)
{
   if (external_only)
      *external_only = false;

   for (unsigned i = 0; i < ARRAY_SIZE(agx_best_modifiers); ++i) {
      if (agx_best_modifiers[i] == modifier)
         return agx_modifier_offered(agx_device(screen), modifier);
   }

   return false;
}

static void
agx_destroy_screen(struct pipe_screen *pscreen)
{
   struct agx_screen *screen = agx_screen(pscreen);

   drmSyncobjDestroy(screen->dev.fd, screen->flush_syncobj);

   if (screen->dev.ro)
      screen->dev.ro->destroy(screen->dev.ro);

   agx_bo_unreference(&screen->dev, screen->rodata);
   u_transfer_helper_destroy(pscreen->transfer_helper);
   agx_close_device(&screen->dev);
   disk_cache_destroy(screen->disk_cache);
   ralloc_free(screen);
}

static void
agx_resource_set_stencil(struct pipe_resource *prsrc,
                         struct pipe_resource *stencil)
{
   agx_resource(prsrc)->separate_stencil = agx_resource(stencil);
}

static struct pipe_resource *
agx_resource_get_stencil(struct pipe_resource *prsrc)
{
   return (struct pipe_resource *)agx_resource(prsrc)->separate_stencil;
}

static enum pipe_format
agx_resource_get_internal_format(struct pipe_resource *prsrc)
{
   /* G15-promoted colour textures are translated by agx_g15_texture_map, not
    * by u_transfer_helper (which only knows the depth/stencil lowerings). */
   if (agx_g15_is_promoted(agx_resource(prsrc)))
      return prsrc->format;
   return agx_resource(prsrc)->layout.format;
}

static struct disk_cache *
agx_get_disk_shader_cache(struct pipe_screen *pscreen)
{
   return agx_screen(pscreen)->disk_cache;
}

static const struct u_transfer_vtbl transfer_vtbl = {
   .resource_create = agx_resource_create,
   .resource_destroy = agx_resource_destroy,
   .transfer_map = agx_transfer_map,
   .transfer_unmap = agx_transfer_unmap,
   .transfer_flush_region = agx_transfer_flush_region,
   .get_internal_format = agx_resource_get_internal_format,
   .set_stencil = agx_resource_set_stencil,
   .get_stencil = agx_resource_get_stencil,
};

static int
agx_screen_get_fd(struct pipe_screen *pscreen)
{
   return agx_device(pscreen)->fd;
}

static uint64_t
agx_get_timestamp(struct pipe_screen *pscreen)
{
   return agx_query_now(agx_device(pscreen));
}

static void
agx_screen_get_device_uuid(struct pipe_screen *pscreen, char *uuid)
{
   agx_get_device_uuid(agx_device(pscreen), uuid);
}

static void
agx_screen_get_driver_uuid(struct pipe_screen *pscreen, char *uuid)
{
   agx_get_driver_uuid(uuid);
}

static const char *
agx_get_cl_cts_version(struct pipe_screen *pscreen)
{
   struct agx_device *dev = agx_device(pscreen);

   /* https://www.khronos.org/conformance/adopters/conformant-products/opencl#submission_433
    * https://www.khronos.org/conformance/adopters/conformant-products/opencl#submission_471
    */
   if (dev->params.gpu_generation < 15)
      return "v2026-03-25-00";

   return NULL;
}

struct pipe_screen *
agx_screen_create(int fd, struct renderonly *ro,
                  const struct pipe_screen_config *config)
{
   struct agx_screen *agx_screen;
   struct pipe_screen *screen;

   agx_screen = rzalloc(NULL, struct agx_screen);
   if (!agx_screen)
      return NULL;

   screen = &agx_screen->pscreen;

   /* parse driconf configuration now for device specific overrides */
   driParseConfigFiles(config->options, config->options_info,
                       &(driConfigFileParseParams) { .driverName = "asahi" });

   agx_screen->dev.fd = fd;
   agx_screen->dev.ro = ro;
   u_rwlock_init(&agx_screen->destroy_lock);

   /* Try to open an AGX device */
   if (!agx_open_device(agx_screen, &agx_screen->dev)) {
      ralloc_free(agx_screen);
      return NULL;
   }

   /* Some web security systems reject Apple renderer names on Linux. Keep
    * the actual generation, variant and revision when hiding the vendor.
    */
   if (driQueryOptionb(config->options, "asahi_no_vendor_in_renderer")) {
      const struct drm_asahi_params_global *params = &agx_screen->dev.params;
      snprintf(agx_screen->dev.name, sizeof(agx_screen->dev.name),
               "AGX G%d%c %02X", params->gpu_generation, params->gpu_variant,
               params->gpu_revision + 0xA0);
   }

   /* Forward no16 flag from driconf. This must happen after opening the device,
    * since agx_open_device sets debug.
    */
   if (driQueryOptionb(config->options, "asahi_no_fp16"))
      agx_screen->dev.debug |= AGX_DBG_NO16;

   int ret =
      drmSyncobjCreate(agx_device(screen)->fd, 0, &agx_screen->flush_syncobj);
   assert(!ret);

   simple_mtx_init(&agx_screen->flush_seqid_lock, mtx_plain);

   agx_screen->heap_memory_percent =
      driQueryOptionf(config->options, "heap_memory_percent");
   if (agx_screen->heap_memory_percent == OS_GPU_HEAP_SIZE_HEURISTIC)
      agx_screen->heap_memory_percent = 1.0f;

   screen->destroy = agx_destroy_screen;
   screen->get_screen_fd = agx_screen_get_fd;
   screen->get_name = agx_get_name;
   screen->get_vendor = agx_get_vendor;
   screen->get_device_vendor = agx_get_device_vendor;
   screen->get_device_uuid = agx_screen_get_device_uuid;
   screen->get_driver_uuid = agx_screen_get_driver_uuid;
   screen->is_format_supported = agx_is_format_supported;
   screen->query_dmabuf_modifiers = agx_query_dmabuf_modifiers;
   screen->query_memory_info = agx_query_memory_info;
   screen->is_dmabuf_modifier_supported = agx_is_dmabuf_modifier_supported;
   screen->context_create = agx_create_context;
   screen->resource_from_handle = agx_resource_from_handle;
   screen->resource_get_handle = agx_resource_get_handle;
   screen->resource_get_param = agx_resource_get_param;
   screen->resource_create_with_modifiers = agx_resource_create_with_modifiers;
   screen->get_timestamp = agx_get_timestamp;
   screen->fence_reference = agx_fence_reference;
   screen->fence_finish = agx_fence_finish;
   screen->fence_get_fd = agx_fence_get_fd;
   screen->get_disk_shader_cache = agx_get_disk_shader_cache;
   screen->get_cl_cts_version = agx_get_cl_cts_version;

   agx_screen->apple9_nir_options = agx_nir_options;
   agx_screen->apple9_nir_options.disable_inter_shader_code_motion = true;
   agx_screen->apple9_nir_options.lower_pack_unorm_2x16 = false;
   agx_screen->apple9_nir_options.lower_pack_unorm_4x8 = false;
   agx_screen->apple9_nir_options.lower_unpack_unorm_2x16 = false;
   agx_screen->apple9_nir_options.lower_unpack_unorm_4x8 = false;
   agx_screen->apple9_nir_options.lower_unpack_snorm_2x16 = false;
   agx_screen->apple9_nir_options.lower_unpack_snorm_4x8 = false;
   const nir_shader_compiler_options *nir_options =
      agx_apple9_compute_enabled(&agx_screen->dev)
         ? &agx_screen->apple9_nir_options
         : &agx_nir_options;
   for (unsigned i = 0; i <= MESA_SHADER_COMPUTE; i++)
      screen->nir_options[i] = nir_options;
   {
      /* Compute: rusticl lowers private arrays that survive its optimization
       * loop to scratch, so unroll further to keep tiled kernels'
       * accumulator arrays in registers (llama.cpp's l4_lm matmul kernels:
       * 256 B scratch at 32, none at 64; q4_K prompt 3x faster; GL tiled
       * matmul -1%). ASAHI_G15_COMPUTE_UNROLL overrides (32 = before). */
      const char *u = getenv("ASAHI_G15_COMPUTE_UNROLL");
      const int unroll = u && atoi(u) > 0 ? atoi(u) : 64;
      if (agx_apple9_compute_enabled(&agx_screen->dev) &&
          nir_options->max_unroll_iterations != unroll) {
         agx_screen->apple9_compute_nir_options = *nir_options;
         agx_screen->apple9_compute_nir_options.max_unroll_iterations = unroll;
         screen->nir_options[MESA_SHADER_COMPUTE] =
            &agx_screen->apple9_compute_nir_options;
      }
   }
   if (agx_apple9_direct_render_enabled(&agx_screen->dev)) {
      /* The Apple9 backend supports structured loops. Expanding nested
       * texture loops with Apple8's unroll policy greatly increases shader
       * size. Preserve loops until we have a code-size cost model.
       * Compute keeps its existing policy.
       */
      agx_screen->apple9_graphics_nir_options = *nir_options;
      /* UVS and coefficient accesses have constant indices. Keep shader
       * indexing in temporary arrays when the frontend lowers the interface. */
      agx_screen->apple9_graphics_nir_options.support_indirect_inputs = 0;
      agx_screen->apple9_graphics_nir_options.support_indirect_outputs = 0;
      agx_screen->apple9_graphics_nir_options.max_unroll_iterations = 0;
      screen->nir_options[MESA_SHADER_VERTEX] =
         &agx_screen->apple9_graphics_nir_options;
      screen->nir_options[MESA_SHADER_FRAGMENT] =
         &agx_screen->apple9_graphics_nir_options;
   }

   const char *shim_present = AGX_ENV("G16G_RENDER_PRESENT_ON_SWAP");
   if (agx_apple9_direct_render_enabled(&agx_screen->dev) && shim_present &&
       strcmp(shim_present, "1") == 0)
      screen->flush_frontbuffer = agx_m1n1_flush_frontbuffer;

   screen->resource_create = u_transfer_helper_resource_create;
   screen->resource_destroy = u_transfer_helper_resource_destroy;
   screen->transfer_helper = u_transfer_helper_create(
      &transfer_vtbl,
      U_TRANSFER_HELPER_SEPARATE_Z32S8 | U_TRANSFER_HELPER_SEPARATE_STENCIL |
         U_TRANSFER_HELPER_MSAA_MAP | U_TRANSFER_HELPER_Z24_IN_Z32F);

   agx_init_shader_caps(screen);
   agx_init_compute_caps(screen);
   agx_init_screen_caps(screen);

   agx_disk_cache_init(agx_screen);

   /* TODO: Refactor readonly data? */
   {
      struct agx_bo *bo =
         agx_bo_create(&agx_screen->dev, 16384, 0, 0, "Rodata");

      agx_pack_txf_sampler((struct agx_sampler_packed *)agx_bo_map(bo));

      agx_pack(&agx_screen->dev.txf_sampler, USC_SAMPLER, cfg) {
         cfg.start = 0;
         cfg.count = 1;
         cfg.buffer = bo->va->addr;
      }

      agx_screen->rodata = bo;
   }

   if (agx_apple9_compute_enabled(&agx_screen->dev) ||
       agx_apple9_direct_render_enabled(&agx_screen->dev))
      agx_apple9_initialize_entries(&agx_screen->dev);

   return screen;
}

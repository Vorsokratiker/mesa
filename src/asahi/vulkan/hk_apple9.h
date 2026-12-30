/*
 * Copyright 2026 The Asahi Linux Contributors
 * SPDX-License-Identifier: MIT
 */

/* Honeykrisp on Apple9 (G15). The encoders are shared with the GL driver
 * (src/asahi/lib/agx_apple9.h); these files connect them to Vulkan objects. */
#pragma once

#include "asahi/compiler/agx_compile_apple9.h"
#include "asahi/lib/agx_apple9.h"
#include "agx_device.h"
#include "libagx_dgc.h"
#include "hk_private.h"

#include "nir.h"

struct agx_apple9_render_stage;
struct agx_precompiled_shader;
struct hk_buffer_view;
struct hk_image_view;
struct hk_buffer;
struct hk_cmd_buffer;
struct hk_cs;
struct hk_device;
struct hk_rendering_state;
struct hk_shader;
struct vk_device_extension_table;
struct vk_features;
struct vk_properties;

/* Uniform buffer bindings of the shaders. Vertex buffers are 32 to 63 and
 * AGX_APPLE9_GRAPHICS_SYSVAL_BINDING belongs to the compiler. */
#define HK_APPLE9_ROOT_BINDING        0
#define HK_APPLE9_DRAW_PARAMS_BINDING 240
#define HK_APPLE9_DRAW_ID_BINDING     241

/* Apple9 texture instructions name entries of a texture and a sampler table.
 *
 * Most shaders have tables per draw and stage. They are filled while the draw
 * is recorded, from the pointers in the descriptors.
 *
 * Shaders with more than 16 textures or samplers, with indices that are not
 * constant, or with descriptors that may change after recording use the tables
 * of the device, which have all image views and samplers. Their indices, and
 * what else depends on the texture or sampler, come from the descriptor. */
struct hk_apple9_image_descriptor {
   /* For the driver. 8 bytes each also in 32-bit programs, so that the shader
    * finds the rest at the same place. */
   alignas(8) const struct hk_image_view *view;
   alignas(8) const struct hk_sampler *sampler;
   /* Instead of an image */
   alignas(8) const struct hk_buffer_view *buffer;

   /* Read by the shader. Zero is a null texture. */
   alignas(8) uint32_t texture; /* HK_APPLE9_TEXTURE_* */
   uint32_t sampler_word; /* HK_APPLE9_SAMPLER_* */
   float lod_bias;
   uint32_t pad[3];
   struct agx_apple9_texture_info info;
   uint32_t border[4];
};
static_assert(sizeof(struct hk_apple9_image_descriptor) == 96, "no holes");

#define HK_APPLE9_TEXTURE_HEAP_BITS 18
/* The reference of a comparison is clamped to [0, 1]. */
#define HK_APPLE9_TEXTURE_CLAMP_REFERENCE (1u << 31)

#define HK_APPLE9_SAMPLER_HEAP_BITS 13
/* The same sampler with a white border */
#define HK_APPLE9_SAMPLER_WHITE_SHIFT 13
#define HK_APPLE9_SAMPLER_CUSTOM_BORDER (1u << 29)
#define HK_APPLE9_SAMPLER_MIP_NEAREST   (1u << 30)
#define HK_APPLE9_SAMPLER_UNNORMALIZED  (1u << 31)

/* Entries of the tables, zero if there is none. */
VkResult hk_apple9_add_texture(struct hk_device *dev, const void *record,
                               uint32_t *index);
void hk_apple9_remove_texture(struct hk_device *dev, uint32_t index);
VkResult hk_apple9_add_sampler(struct hk_device *dev, const void *record,
                               uint32_t *index);
void hk_apple9_remove_sampler(struct hk_device *dev, uint32_t index);

/* Storage image descriptor, read by the shader. */
struct hk_apple9_storage_image {
   uint64_t address, layer_stride_B;
   /* Rows of `pitch` tiles, or bytes in a linear image. */
   uint32_t pitch, tile_w_log2, tile_h_log2;
   uint32_t size[3];
   /* For shaders that do not name the format: see hk_apple9_format_word. */
   uint32_t format;
};
#define HK_APPLE9_LINEAR 0xffffffffu

/* agx_apple9_texture_info::outside_ones */
uint32_t hk_apple9_outside_ones(enum pipe_format format,
                                const VkComponentMapping *swizzle);

static inline bool
hk_is_apple9(const struct agx_device *dev)
{
   return agx_apple9_direct_render_enabled(dev);
}

/* Older kernels take no timestamps on G15. */
static inline bool
hk_has_timestamps(const struct agx_device *dev)
{
   return !hk_is_apple9(dev) || dev->params.end_timestamps;
}

/* Whether to offer this G15: only on request (HK_G15=1) for now. */
bool hk_apple9_device_allowed(const struct agx_device *dev);

/* Reduce what the older generations support to what is proven on Apple9. */
void hk_apple9_limit_extensions(const struct agx_device *dev,
                                struct vk_device_extension_table *ext);
void hk_apple9_limit_features(const struct agx_device *dev,
                              struct vk_features *features);
void hk_apple9_limit_properties(struct vk_properties *properties);

/* Replaces agx_preprocess_nir, whose output is specific to the older ISA. */
void hk_apple9_preprocess_nir(nir_shader *nir);

/* Fills shader from nir, which stays owned by the caller. */
VkResult hk_apple9_compile_compute(struct hk_device *dev, nir_shader *nir,
                                   struct hk_shader *shader);
/* Vertex and fragment shaders are kept as NIR (hk_shader::code_ptr) and
 * compiled when a draw needs them. */
const nir_shader_compiler_options *hk_apple9_graphics_nir_options(void);
void hk_apple9_lower_draw_params(nir_shader *nir);
struct vk_descriptor_set_layout;
struct hk_apple9_bindings;
void hk_apple9_lower_textures(nir_shader *nir,
                              struct hk_apple9_bindings *bindings,
                              struct vk_descriptor_set_layout *const *layouts,
                              bool robust, bool custom_border);
void hk_apple9_lower_storage_images(
   nir_shader *nir, struct hk_apple9_bindings *bindings,
   struct vk_descriptor_set_layout *const *layouts);
bool hk_apple9_is_storage_format(enum pipe_format format);
uint32_t hk_apple9_format_word(enum pipe_format format);
void hk_apple9_fill_storage_image(struct hk_apple9_storage_image *out,
                                  const struct hk_image_view *view);

/* Compute shaders with textures are kept as NIR, too. samplers == NULL: check
 * that the shader compiles, when it is created. */
VkResult
hk_apple9_get_compute(struct hk_device *dev, struct hk_shader *shader,
                      const struct agx_apple9_sampler_key samplers[32],
                      const struct agx_apple9_render_stage **stage,
                      const struct agx_apple9_compute_profile **profile);

struct hk_apple9_compute_textures {
   const struct agx_apple9_render_stage *stage;
   const struct agx_apple9_compute_profile *profile;
   uint64_t textures, samplers, sysvals;
};
/* False: the command buffer has failed. */
bool hk_apple9_bind_compute_textures(struct hk_cmd_buffer *cmd,
                                     struct hk_shader *shader,
                                     struct hk_apple9_compute_textures *out);
VkResult hk_apple9_store_graphics(struct hk_device *dev, nir_shader *nir,
                                  struct hk_shader *shader);

/* Stages before the rasterizer that run as compute shaders, in groups of
 * local_size threads: a vertex shader before others, tessellation and geometry
 * shaders. The vertex fetch is added at draw time, the others are complete. */
VkResult hk_apple9_store_prerast(struct hk_device *dev, nir_shader *nir,
                                 struct hk_shader *shader,
                                 unsigned local_size);
void hk_apple9_lower_prerast(nir_shader *nir, unsigned local_size);
void hk_apple9_lower_poly_sysvals(nir_shader *nir);
#define HK_APPLE9_VS_GROUP_SIZE 64
void hk_apple9_finish_shader(struct hk_device *dev, struct hk_shader *shader);
void hk_apple9_replay_shaders(struct hk_device *dev, const char *names);
VkResult hk_apple9_upload_shader(struct hk_device *dev,
                                 struct hk_shader *shader);

/* The control stream *ptr with room for one more dispatch. */
struct hk_cs *hk_apple9_get_cdm(struct hk_cmd_buffer *cmd, struct hk_cs **ptr);

void hk_apple9_dispatch(struct hk_cmd_buffer *cmd, struct hk_cs **ptr,
                        struct hk_shader *s, struct agx_grid grid,
                        struct agx_workgroup local);
struct hk_apple9_compute_launch {
   struct agx_bo *bo;
   const struct agx_apple9_compute_profile *profile;
   uint64_t addresses[AGX_APPLE9_COMPUTE_MAX_RESOURCES];
   uint64_t textures, samplers;
};
void hk_apple9_launch(struct hk_cmd_buffer *cmd, struct hk_cs **ptr,
                      const struct hk_apple9_compute_launch *launch,
                      struct agx_grid grid, struct agx_workgroup local);

/* The stages before the rasterizer, in the order of hk_cmd_draw.c */
void hk_apple9_dispatch_prerast(struct hk_cmd_buffer *cmd, struct hk_shader *s,
                                struct agx_grid grid,
                                struct agx_workgroup local);
void hk_apple9_count_input(struct hk_cmd_buffer *cmd, struct agx_draw draw);
bool hk_apple9_fan_needs_gs(struct hk_cmd_buffer *cmd);
bool hk_apple9_needs_prerast(struct hk_cmd_buffer *cmd, struct agx_draw draw);
struct agx_draw hk_apple9_launch_prerast(struct hk_cmd_buffer *cmd,
                                         struct agx_draw draw);
enum mesa_prim hk_rast_prim(struct hk_cmd_buffer *cmd);

void hk_apple9_dispatch_precomp(struct hk_cmd_buffer *cmd, struct hk_cs **ptr,
                                const struct agx_precompiled_shader *prog,
                                struct agx_grid grid, uint64_t data);

VkResult hk_apple9_init_device(struct hk_device *dev);
void hk_apple9_finish_device(struct hk_device *dev);

/* Addresses for the geometry heap. False: out of memory. */
bool hk_apple9_map_heap(struct hk_device *dev);

/* Launch records and render state of a command buffer. */
void hk_apple9_init_pools(struct hk_cmd_buffer *cmd);
struct agx_ptr hk_apple9_alloc_vdm(struct hk_cmd_buffer *cmd, size_t size);
void hk_apple9_init_vdm(struct hk_cmd_buffer *cmd, struct hk_cs *cs);

/* Replaces the address in the index buffer state, whose range is set. */
void hk_apple9_bind_index_buffer(struct hk_cmd_buffer *cmd,
                                 struct hk_buffer *buffer, uint64_t offset);

/* Sets the background and end-of-tile programs. False: the command buffer has
 * failed. incomplete: the render area is not the whole target. */
bool hk_apple9_is_target_format(enum pipe_format format, bool linear);
bool hk_apple9_begin_rendering(struct hk_cmd_buffer *cmd,
                               const VkRenderingInfo *info, bool incomplete);
void hk_apple9_set_attachments(struct hk_cs *cs,
                               const struct hk_rendering_state *render);
void hk_apple9_draw(struct hk_cmd_buffer *cmd, unsigned draw_id,
                    struct agx_draw draw);
void hk_apple9_fill_render(struct hk_device *dev, const struct hk_cs *cs,
                           struct drm_asahi_cmd_render *c,
                           struct drm_asahi_attachment att[HK_MAX_RTS + 3],
                           unsigned *att_count);

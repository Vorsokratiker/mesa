/*
 * Copyright 2026 The Asahi Linux Contributors
 * SPDX-License-Identifier: MIT
 */

/* Honeykrisp on Apple9 (G15). The encoders are shared with the GL driver
 * (src/asahi/lib/agx_apple9.h); these files connect them to Vulkan objects. */
#pragma once

#include "agx_device.h"
#include "libagx_dgc.h"
#include "hk_private.h"

#include "nir.h"

struct agx_precompiled_shader;
struct hk_cmd_buffer;
struct hk_cs;
struct hk_device;
struct hk_shader;
struct vk_device_extension_table;
struct vk_features;
struct vk_properties;

static inline bool
hk_is_apple9(const struct agx_device *dev)
{
   return agx_apple9_direct_render_enabled(dev);
}

/* Whether to offer this G15: only on request (HK_G15=1) for now. */
bool hk_apple9_device_allowed(const struct agx_device *dev);

/* Reduce what the older generations support to what is proven on Apple9. */
void hk_apple9_limit_extensions(struct vk_device_extension_table *ext);
void hk_apple9_limit_features(struct vk_features *features);
void hk_apple9_limit_properties(struct vk_properties *properties);

/* Replaces agx_preprocess_nir, whose output is specific to the older ISA. */
void hk_apple9_preprocess_nir(nir_shader *nir);

/* Fills shader from nir, which stays owned by the caller. */
VkResult hk_apple9_compile_compute(struct hk_device *dev, nir_shader *nir,
                                   struct hk_shader *shader);
VkResult hk_apple9_upload_shader(struct hk_device *dev,
                                 struct hk_shader *shader);

/* The control stream *ptr with room for one more dispatch. */
struct hk_cs *hk_apple9_get_cdm(struct hk_cmd_buffer *cmd, struct hk_cs **ptr);

void hk_apple9_dispatch(struct hk_cmd_buffer *cmd, struct hk_cs **ptr,
                        struct hk_shader *s, struct agx_grid grid,
                        struct agx_workgroup local);
void hk_apple9_dispatch_precomp(struct hk_cmd_buffer *cmd, struct hk_cs **ptr,
                                const struct agx_precompiled_shader *prog,
                                struct agx_grid grid, uint64_t data);

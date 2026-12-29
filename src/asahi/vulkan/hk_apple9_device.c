/*
 * Copyright 2026 The Asahi Linux Contributors
 * SPDX-License-Identifier: MIT
 */

#include "hk_apple9.h"
#include "hk_shader.h"

#include "agx_nir_texture.h"
#include "util/u_debug.h"
#include "vk_device.h"
#include "vk_extensions.h"
#include "vk_physical_device.h"

bool
hk_apple9_device_allowed(const struct agx_device *dev)
{
   return dev->g15_graphics && agx_g15_runs_compute(dev) &&
          debug_get_bool_option("HK_G15", false);
}

/* Each entry below is either plain runtime code or backed by a test. */

void
hk_apple9_limit_extensions(const struct agx_device *dev,
                           struct vk_device_extension_table *ext)
{
   const struct vk_device_extension_table all = *ext;
   *ext = (struct vk_device_extension_table){0};

#define KEEP(name) ext->name = all.name
   KEEP(KHR_bind_memory2);
   KEEP(KHR_copy_commands2);
   KEEP(KHR_create_renderpass2);
   KEEP(KHR_dedicated_allocation);
   KEEP(KHR_depth_stencil_resolve);
   KEEP(KHR_descriptor_update_template);
   KEEP(KHR_driver_properties);
   KEEP(KHR_dynamic_rendering);
   KEEP(KHR_format_feature_flags2);
   KEEP(KHR_get_memory_requirements2);
   KEEP(KHR_image_format_list);
   KEEP(KHR_imageless_framebuffer);
   KEEP(KHR_maintenance1);
   KEEP(KHR_maintenance2);
   KEEP(KHR_maintenance3);
   KEEP(KHR_push_descriptor);
   KEEP(KHR_relaxed_block_layout);
   KEEP(KHR_sampler_mirror_clamp_to_edge);
   KEEP(KHR_separate_depth_stencil_layouts);
   KEEP(KHR_storage_buffer_storage_class);
   KEEP(KHR_swapchain);
   KEEP(KHR_synchronization2);
   KEEP(KHR_timeline_semaphore);
   KEEP(KHR_uniform_buffer_standard_layout);
   KEEP(KHR_vertex_attribute_divisor);
   KEEP(EXT_extended_dynamic_state);
   KEEP(EXT_extended_dynamic_state2);
   KEEP(EXT_physical_device_drm);
   KEEP(EXT_scalar_block_layout);
   KEEP(EXT_vertex_attribute_divisor);
   /* A view is a layer. Older kernels take renders with one layer. */
   if (dev->params.render_max_layers > 1)
      KEEP(KHR_multiview);
#undef KEEP
}

void
hk_apple9_limit_features(const struct agx_device *dev,
                         struct vk_features *features)
{
   const struct vk_features all = *features;
   *features = (struct vk_features){0};

#define KEEP(name) features->name = all.name
   /* The only feature Vulkan 1.0 requires. */
   KEEP(robustBufferAccess);
   KEEP(shaderUniformBufferArrayDynamicIndexing);
   KEEP(shaderStorageBufferArrayDynamicIndexing);
   KEEP(shaderSampledImageArrayDynamicIndexing);
   KEEP(logicOp);
   KEEP(dualSrcBlend);
   KEEP(sampleRateShading);
   KEEP(multiDrawIndirect);
   KEEP(drawIndirectFirstInstance);
   KEEP(shaderStorageImageExtendedFormats);
   KEEP(shaderStorageImageArrayDynamicIndexing);
   KEEP(shaderStorageImageReadWithoutFormat);
   KEEP(shaderStorageImageWriteWithoutFormat);
   KEEP(textureCompressionBC);
   KEEP(fragmentStoresAndAtomics);
   /* Vertex shaders run once, unlike on the older chips. */
   features->vertexPipelineStoresAndAtomics = true;
   KEEP(depthBiasClamp);
   KEEP(depthClamp);
   KEEP(imageCubeArray);
   KEEP(fullDrawIndexUint32);
   KEEP(independentBlend);
   KEEP(shaderImageGatherExtended);
   KEEP(samplerAnisotropy);
   KEEP(dynamicRendering);
   KEEP(extendedDynamicState);
   KEEP(extendedDynamicState2);
   KEEP(imagelessFramebuffer);
   KEEP(samplerMirrorClampToEdge);
   KEEP(scalarBlockLayout);
   KEEP(separateDepthStencilLayouts);
   KEEP(synchronization2);
   KEEP(timelineSemaphore);
   KEEP(uniformBufferStandardLayout);
   KEEP(vertexAttributeInstanceRateDivisor);
   KEEP(vertexAttributeInstanceRateZeroDivisor);
   if (dev->params.render_max_layers > 1)
      KEEP(multiview);
#undef KEEP
}

void
hk_apple9_limit_properties(struct vk_properties *p)
{
   /* For the conformance suite only: many of its tests want a newer version
    * for their shaders, not for what they test. */
   const unsigned minor = debug_get_num_option("HK_G15_TEST_API_MINOR", 0);
   p->apiVersion = VK_MAKE_VERSION(1, MIN2(minor, 3), VK_HEADER_VERSION);
   p->conformanceVersion = (VkConformanceVersion){0};
   /* Not proven: how shaders treat denormals and signed zeros, and the
    * operations between invocations. */
   p->subgroupSupportedStages = VK_SHADER_STAGE_COMPUTE_BIT;
   p->subgroupSupportedOperations = VK_SUBGROUP_FEATURE_BASIC_BIT;
   p->subgroupQuadOperationsInAllStages = false;
   p->denormBehaviorIndependence = VK_SHADER_FLOAT_CONTROLS_INDEPENDENCE_NONE;
   p->roundingModeIndependence = VK_SHADER_FLOAT_CONTROLS_INDEPENDENCE_NONE;
   p->shaderSignedZeroInfNanPreserveFloat16 = false;
   p->shaderSignedZeroInfNanPreserveFloat32 = false;
   p->shaderDenormPreserveFloat16 = false;
   p->shaderDenormFlushToZeroFloat32 = false;
   p->shaderRoundingModeRTEFloat16 = false;
   p->shaderRoundingModeRTEFloat32 = false;
   p->maxPerStageDescriptorSamplers = HK_APPLE9_MAX_TEXTURES;
   p->maxPerStageDescriptorSampledImages = HK_APPLE9_MAX_TEXTURES;
   p->maxPerStageDescriptorInputAttachments = 8;
   p->maxDescriptorSetSamplers = 6 * HK_APPLE9_MAX_TEXTURES;
   p->maxDescriptorSetSampledImages = 6 * HK_APPLE9_MAX_TEXTURES;
   p->maxDescriptorSetInputAttachments = 8;
   /* The kernel takes no timestamps on G15. */
   p->timestampComputeAndGraphics = false;
   /* agx_apple9_compute_grid_supported */
   p->maxComputeWorkGroupCount[0] = 65535;
   /* Texel buffers are linear textures. */
   p->minTexelBufferOffsetAlignment = 16;
   p->uniformTexelBufferOffsetAlignmentBytes = 16;
   p->storageTexelBufferOffsetAlignmentBytes = 16;
   p->uniformTexelBufferOffsetSingleTexelAlignment = false;
   p->storageTexelBufferOffsetSingleTexelAlignment = false;
   p->maxTexelBufferElements = AGX_TEXTURE_BUFFER_MAX_SIZE / 4;
}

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
   KEEP(KHR_maintenance4);
   KEEP(KHR_shader_draw_parameters);
   KEEP(EXT_private_data);
   KEEP(EXT_pipeline_creation_cache_control);
   KEEP(EXT_pipeline_creation_feedback);
   KEEP(KHR_zero_initialize_workgroup_memory);
   KEEP(KHR_shader_terminate_invocation);
   KEEP(EXT_shader_demote_to_helper_invocation);
   KEEP(KHR_shader_integer_dot_product);
   KEEP(EXT_tooling_info);
   KEEP(EXT_inline_uniform_block);
   KEEP(KHR_buffer_device_address);
   KEEP(KHR_variable_pointers);
   KEEP(KHR_vulkan_memory_model);
   KEEP(KHR_spirv_1_4);
   KEEP(KHR_shader_float_controls);
   KEEP(KHR_draw_indirect_count);
   KEEP(EXT_vertex_input_dynamic_state);
   KEEP(EXT_depth_clip_enable);
   KEEP(EXT_primitive_topology_list_restart);
   KEEP(EXT_index_type_uint8);
   KEEP(KHR_index_type_uint8);
   KEEP(EXT_4444_formats);
   KEEP(KHR_shader_non_semantic_info);
   KEEP(EXT_texel_buffer_alignment);
   KEEP(EXT_load_store_op_none);
   KEEP(KHR_load_store_op_none);
   KEEP(KHR_map_memory2);
   KEEP(KHR_external_memory);
   KEEP(KHR_external_memory_fd);
   KEEP(EXT_external_memory_dma_buf);
   KEEP(EXT_image_drm_format_modifier);
   KEEP(KHR_external_semaphore);
   KEEP(KHR_external_semaphore_fd);
   KEEP(KHR_external_fence);
   KEEP(KHR_external_fence_fd);
   KEEP(EXT_queue_family_foreign);
   KEEP(KHR_device_group);
   KEEP(KHR_incremental_present);
   KEEP(EXT_ycbcr_image_arrays);
   KEEP(KHR_shader_relaxed_extended_instruction);
   KEEP(EXT_shader_replicated_composites);
   KEEP(KHR_synchronization2);
   KEEP(KHR_timeline_semaphore);
   KEEP(KHR_uniform_buffer_standard_layout);
   KEEP(KHR_vertex_attribute_divisor);
   KEEP(EXT_extended_dynamic_state);
   KEEP(EXT_extended_dynamic_state2);
   KEEP(EXT_physical_device_drm);
   KEEP(EXT_extended_dynamic_state3);
   KEEP(EXT_color_write_enable);
   KEEP(KHR_8bit_storage);
   KEEP(KHR_16bit_storage);
   KEEP(KHR_shader_float16_int8);
   KEEP(EXT_separate_stencil_usage);
   KEEP(GOOGLE_decorate_string);
   KEEP(GOOGLE_hlsl_functionality1);
   KEEP(GOOGLE_user_type);
   KEEP(KHR_shader_expect_assume);
   KEEP(KHR_shader_maximal_reconvergence);
   KEEP(KHR_shader_subgroup_extended_types);
   KEEP(KHR_shader_subgroup_rotate);
   KEEP(KHR_shader_subgroup_uniform_control_flow);
   KEEP(EXT_shader_subgroup_ballot);
   KEEP(EXT_shader_subgroup_vote);
   KEEP(EXT_subgroup_size_control);
   KEEP(KHR_workgroup_memory_explicit_layout);
   KEEP(KHR_swapchain_mutable_format);
   KEEP(EXT_image_robustness);
   KEEP(KHR_maintenance5);
   KEEP(KHR_maintenance6);
   KEEP(KHR_maintenance7);
   KEEP(KHR_maintenance8);
   KEEP(EXT_multi_draw);
   KEEP(KHR_swapchain_maintenance1);
   KEEP(EXT_swapchain_maintenance1);
   KEEP(KHR_present_id);
   KEEP(KHR_present_id2);
   KEEP(KHR_present_wait);
   KEEP(KHR_present_wait2);
   KEEP(EXT_hdr_metadata);
   KEEP(EXT_map_memory_placed);
   KEEP(EXT_shader_module_identifier);
   KEEP(EXT_dynamic_rendering_unused_attachments);
   KEEP(EXT_attachment_feedback_loop_layout);
   KEEP(EXT_host_image_copy);
   KEEP(EXT_robustness2);
   KEEP(EXT_shader_object);
   KEEP(EXT_pipeline_robustness);
   KEEP(EXT_non_seamless_cube_map);
   KEEP(EXT_image_2d_view_of_3d);
   KEEP(KHR_pipeline_binary);
   KEEP(KHR_shader_quad_control);
   KEEP(EXT_descriptor_indexing);
   KEEP(EXT_mutable_descriptor_type);
   KEEP(VALVE_mutable_descriptor_type);
   KEEP(KHR_robustness2);
   KEEP(EXT_custom_border_color);
   KEEP(EXT_border_color_swizzle);
   KEEP(EXT_depth_bias_control);
   KEEP(KHR_maintenance9);
   KEEP(EXT_host_query_reset);
   KEEP(EXT_provoking_vertex);
   KEEP(KHR_line_rasterization);
   KEEP(EXT_line_rasterization);
   KEEP(KHR_pipeline_library);
   KEEP(EXT_graphics_pipeline_library);
   /* The vertex shader converts. */
   ext->EXT_depth_clip_control = true;
   KEEP(EXT_transform_feedback);
   KEEP(EXT_shader_viewport_index_layer);
   KEEP(EXT_scalar_block_layout);
   KEEP(EXT_vertex_attribute_divisor);
   /* A view is a layer. Older kernels take renders with one layer. */
   if (dev->params.render_max_layers > 1)
      KEEP(KHR_multiview);
   if (hk_has_timestamps(dev)) {
      KEEP(KHR_calibrated_timestamps);
      KEEP(EXT_calibrated_timestamps);
   }
#undef KEEP
   /* Only here, see hk_condition(). */
   ext->EXT_conditional_rendering = true;
   ext->EXT_primitives_generated_query = true;
   /* Secondaries are replayed, at any depth. */
   ext->EXT_nested_command_buffer = true;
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
   KEEP(occlusionQueryPrecise);
   KEEP(pipelineStatisticsQuery);
   KEEP(hostQueryReset);
   KEEP(drawIndirectFirstInstance);
   KEEP(shaderStorageImageExtendedFormats);
   KEEP(shaderStorageImageArrayDynamicIndexing);
   KEEP(shaderStorageImageReadWithoutFormat);
   KEEP(shaderStorageImageWriteWithoutFormat);
   KEEP(textureCompressionBC);
   KEEP(fragmentStoresAndAtomics);
   /* Vertex shaders run once, unlike on the older chips. */
   features->vertexPipelineStoresAndAtomics = true;
   features->depthClipControl = true;
   KEEP(depthBiasClamp);
   KEEP(graphicsPipelineLibrary);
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
   KEEP(variablePointers);
   KEEP(variablePointersStorageBuffer);
   KEEP(shaderDrawParameters);
   KEEP(maintenance4);
   KEEP(privateData);
   KEEP(pipelineCreationCacheControl);
   KEEP(shaderZeroInitializeWorkgroupMemory);
   KEEP(shaderTerminateInvocation);
   KEEP(shaderDemoteToHelperInvocation);
   KEEP(shaderIntegerDotProduct);
   KEEP(inlineUniformBlock);
   KEEP(bufferDeviceAddress);
   KEEP(vulkanMemoryModel);
   KEEP(vulkanMemoryModelDeviceScope);
   KEEP(drawIndirectCount);
   KEEP(vertexInputDynamicState);
   KEEP(depthClipEnable);
   KEEP(primitiveTopologyListRestart);
   KEEP(indexTypeUint8);
   KEEP(formatA4R4G4B4);
   KEEP(formatA4B4G4R4);
   KEEP(texelBufferAlignment);
   KEEP(shaderInt64);
   KEEP(shaderInt16);
   KEEP(shaderClipDistance);
   KEEP(shaderCullDistance);
   KEEP(largePoints);
   KEEP(geometryShader);
   KEEP(transformFeedback);
   KEEP(transformFeedbackPreservesProvokingVertex);
   KEEP(geometryStreams);
   KEEP(tessellationShader);
   KEEP(shaderTessellationAndGeometryPointSize);
   KEEP(shaderRelaxedExtendedInstruction);
   KEEP(shaderReplicatedComposites);
   KEEP(maintenance5);
   KEEP(maintenance6);
   KEEP(maintenance7);
   KEEP(maintenance8);
   KEEP(maintenance9);
   KEEP(inheritedQueries);
   KEEP(borderColorSwizzle);
   KEEP(depthBiasControl);
   KEEP(leastRepresentableValueForceUnormRepresentation);
   KEEP(depthBiasExact);
   KEEP(multiDraw);
   KEEP(swapchainMaintenance1);
   KEEP(presentId);
   KEEP(presentId2);
   KEEP(presentWait);
   KEEP(presentWait2);
   KEEP(memoryMapPlaced);
   KEEP(memoryUnmapReserve);
   KEEP(shaderModuleIdentifier);
   KEEP(dynamicRenderingUnusedAttachments);
   KEEP(attachmentFeedbackLoopLayout);
   KEEP(hostImageCopy);
   KEEP(customBorderColors);
   KEEP(customBorderColorWithoutFormat);
   KEEP(nonSeamlessCubeMap);
   KEEP(provokingVertexLast);
   KEEP(bresenhamLines);
   KEEP(extendedDynamicState3ProvokingVertexMode);
   KEEP(multiViewport);
   KEEP(shaderOutputViewportIndex);
   KEEP(shaderOutputLayer);
   KEEP(fillModeNonSolid);
   KEEP(wideLines);
   KEEP(alphaToOne);
   KEEP(storageBuffer16BitAccess);
   KEEP(uniformAndStorageBuffer16BitAccess);
   KEEP(storagePushConstant16);
   KEEP(storageBuffer8BitAccess);
   KEEP(uniformAndStorageBuffer8BitAccess);
   KEEP(storagePushConstant8);
   KEEP(shaderFloat16);
   KEEP(shaderInt8);
   KEEP(shaderExpectAssume);
   KEEP(shaderMaximalReconvergence);
   KEEP(shaderSubgroupExtendedTypes);
   KEEP(subgroupBroadcastDynamicId);
   KEEP(subgroupSizeControl);
   KEEP(computeFullSubgroups);
   KEEP(shaderSubgroupRotate);
   KEEP(shaderSubgroupRotateClustered);
   KEEP(shaderSubgroupUniformControlFlow);
   KEEP(workgroupMemoryExplicitLayout);
   KEEP(workgroupMemoryExplicitLayoutScalarBlockLayout);
   KEEP(workgroupMemoryExplicitLayout8BitAccess);
   KEEP(workgroupMemoryExplicitLayout16BitAccess);
   KEEP(robustImageAccess);
   KEEP(descriptorIndexing);
   KEEP(shaderInputAttachmentArrayDynamicIndexing);
   KEEP(shaderUniformTexelBufferArrayDynamicIndexing);
   KEEP(shaderStorageTexelBufferArrayDynamicIndexing);
   KEEP(shaderUniformBufferArrayNonUniformIndexing);
   KEEP(shaderSampledImageArrayNonUniformIndexing);
   KEEP(shaderStorageBufferArrayNonUniformIndexing);
   KEEP(shaderStorageImageArrayNonUniformIndexing);
   KEEP(shaderInputAttachmentArrayNonUniformIndexing);
   KEEP(shaderUniformTexelBufferArrayNonUniformIndexing);
   KEEP(shaderStorageTexelBufferArrayNonUniformIndexing);
   KEEP(descriptorBindingUniformBufferUpdateAfterBind);
   KEEP(descriptorBindingSampledImageUpdateAfterBind);
   KEEP(descriptorBindingStorageImageUpdateAfterBind);
   KEEP(descriptorBindingStorageBufferUpdateAfterBind);
   KEEP(descriptorBindingUniformTexelBufferUpdateAfterBind);
   KEEP(descriptorBindingStorageTexelBufferUpdateAfterBind);
   KEEP(descriptorBindingInlineUniformBlockUpdateAfterBind);
   KEEP(descriptorBindingUpdateUnusedWhilePending);
   KEEP(descriptorBindingPartiallyBound);
   KEEP(descriptorBindingVariableDescriptorCount);
   KEEP(runtimeDescriptorArray);
   KEEP(mutableDescriptorType);
   KEEP(robustBufferAccess2);
   KEEP(shaderObject);
   KEEP(pipelineRobustness);
   KEEP(image2DViewOf3D);
   KEEP(sampler2DViewOf3D);
   KEEP(pipelineBinaries);
   KEEP(shaderQuadControl);
   KEEP(extendedDynamicState2PatchControlPoints);
   KEEP(extendedDynamicState3TessellationDomainOrigin);
   KEEP(extendedDynamicState3RasterizationStream);
   KEEP(robustImageAccess2);
   KEEP(nullDescriptor);
   KEEP(colorWriteEnable);
   KEEP(extendedDynamicState2LogicOp);
   KEEP(extendedDynamicState3DepthClampEnable);
   KEEP(extendedDynamicState3PolygonMode);
   KEEP(extendedDynamicState3RasterizationSamples);
   KEEP(extendedDynamicState3SampleMask);
   KEEP(extendedDynamicState3AlphaToCoverageEnable);
   KEEP(extendedDynamicState3AlphaToOneEnable);
   KEEP(extendedDynamicState3LogicOpEnable);
   KEEP(extendedDynamicState3ColorBlendEnable);
   KEEP(extendedDynamicState3ColorBlendEquation);
   KEEP(extendedDynamicState3ColorWriteMask);
   KEEP(extendedDynamicState3DepthClipEnable);
   KEEP(extendedDynamicState3LineRasterizationMode);
   if (dev->params.render_max_layers > 1)
      KEEP(multiview);
#undef KEEP
   features->conditionalRendering = true;
   features->primitivesGeneratedQuery = true;
   features->primitivesGeneratedQueryWithRasterizerDiscard = true;
   features->primitivesGeneratedQueryWithNonZeroStreams = true;
   features->inheritedConditionalRendering = true;
   features->nestedCommandBuffer = true;
   features->nestedCommandBufferRendering = true;
   features->nestedCommandBufferSimultaneousUse = true;
}

void
hk_apple9_limit_properties(struct vk_properties *p)
{
   /* Everything that 1.3 requires is there; an older version for tests. */
   const unsigned minor = debug_get_num_option("HK_G15_TEST_API_MINOR", 3);
   p->apiVersion = VK_MAKE_VERSION(1, MIN2(minor, 3), VK_HEADER_VERSION);
   p->conformanceVersion = (VkConformanceVersion){0};
   /* Not proven: how shaders treat denormals and signed zeros. Operations
    * between invocations exist in compute and fragment shaders. */
   p->subgroupSupportedStages =
      VK_SHADER_STAGE_COMPUTE_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;
   p->requiredSubgroupSizeStages = VK_SHADER_STAGE_COMPUTE_BIT;
   p->subgroupQuadOperationsInAllStages = true;
   p->denormBehaviorIndependence = VK_SHADER_FLOAT_CONTROLS_INDEPENDENCE_NONE;
   p->roundingModeIndependence = VK_SHADER_FLOAT_CONTROLS_INDEPENDENCE_NONE;
   p->shaderSignedZeroInfNanPreserveFloat16 = false;
   p->shaderSignedZeroInfNanPreserveFloat32 = false;
   p->shaderDenormPreserveFloat16 = false;
   p->shaderDenormFlushToZeroFloat32 = false;
   p->shaderRoundingModeRTEFloat16 = false;
   p->shaderRoundingModeRTEFloat32 = false;
   /* The largest render the kernel takes. */
   p->maxFramebufferWidth = p->maxFramebufferHeight = 8192;
   p->maxViewportDimensions[0] = p->maxViewportDimensions[1] = 8192;
   p->viewportBoundsRange[0] = -16384;
   p->viewportBoundsRange[1] = 16383;
   p->maxPerStageDescriptorInputAttachments = 8;
   p->maxDescriptorSetInputAttachments = 8;
   p->maxCommandBufferNestingLevel = UINT32_MAX;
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

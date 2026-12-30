/*
 * Copyright 2024 Valve Corporation
 * Copyright 2024 Alyssa Rosenzweig
 * Copyright 2022-2023 Collabora Ltd. and Red Hat Inc.
 * SPDX-License-Identifier: MIT
 */

#pragma once

#include "hk_device.h"
#include "hk_physical_device.h"
#include "hk_private.h"

#include "vk_sampler.h"
#include "vk_ycbcr_conversion.h"

#include "vk_format.h"

#include "asahi/compiler/agx_compile_apple9.h"
#include "asahi/lib/agx_apple9_descriptor.h"

struct hk_sampler {
   struct vk_sampler vk;
   VkClearColorValue custom_border;
   bool has_border;

   uint8_t plane_count;
   uint16_t lod_bias_fp16;

   /* Apple9 */
   struct agx_apple9_sampler_key apple9_key;
   uint8_t apple9_record[AGX_APPLE9_SAMPLER_TABLE_STRIDE];
   /* With a white border, to tell the border from the texture. */
   uint8_t apple9_white[AGX_APPLE9_SAMPLER_TABLE_STRIDE];
   /* Of both records in the table of the device. The second is zero if the
    * border has no colour of its own. */
   uint32_t apple9_index, apple9_white_index;

   struct {
      struct hk_rc_sampler *hw;
   } planes[2];
};

VK_DEFINE_NONDISP_HANDLE_CASTS(hk_sampler, vk.base, VkSampler,
                               VK_OBJECT_TYPE_SAMPLER)

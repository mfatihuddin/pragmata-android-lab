// SPDX-License-Identifier: MIT
#pragma once
int vka_astra_native(void);
void vka_astra_capture(VkCommandBuffer cb, VkImageView mv, VkImageView z, uint32_t w, uint32_t h,
                       float sx, float sy, uint64_t frame);

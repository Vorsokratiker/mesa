/* SPDX-License-Identifier: MIT */
#ifndef AGX_APPLE9_LAYOUT_H
#define AGX_APPLE9_LAYOUT_H

/* The launch target carries 2 * entry_offset + 0x2a in 24 bits. Entries
 * reside in this compact USC range and branch to independently allocated
 * shader bodies anywhere in the 4-GiB USC heap. An entry belongs to its
 * shader BO and cannot be recycled while any batch references that BO. */
#define AGX_APPLE9_ENTRY_ARENA_SIZE  0x00800000u
#define AGX_APPLE9_ENTRY_HEADER_SIZE 0x00000340u
#define AGX_APPLE9_ENTRY_BLOCK_SIZE  0x000000c0u
#define AGX_APPLE9_ENTRY_CODE_OFFSET 0x00000080u
#define AGX_APPLE9_ENTRY_ALIGNMENT   0x00000040u
#define AGX_APPLE9_ENTRY_MAX_OFFSET  ((0xffffffu - 0x2au) / 2u)

/* Pixels of the utile for this much colour per sample: the largest that keeps
 * within 32 KiB, or 0 if none does. The kernel rounds the sample size up to a
 * power of two (macOS trace run Q); 4 samples never use 32x32 utiles. */
static inline unsigned
agx_apple9_utile_px(unsigned samples, unsigned sample_bytes)
{
   unsigned bytes = 8;
   while (bytes < sample_bytes && bytes <= 128)
      bytes *= 2;
   bytes *= samples;
   return bytes <= 32 && samples < 4 ? 32 * 32
          : bytes <= 64              ? 32 * 16
          : bytes <= 128             ? 16 * 16
                                     : 0;
}

#endif

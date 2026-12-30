/*
 * Copyright 2026 The Asahi Linux Contributors
 * SPDX-License-Identifier: MIT
 */

/* A G15 that runs nothing, but checks what it is given: each submission gets
 * the checks of the G15 kernel driver (g15_submit_gate and
 * g15_check_ordinary_stream), and the dispatch records of a compute stream are
 * followed to their launch and resource records. A render gets the checks of
 * render_input.rs, and its draws are followed to their state, launch records
 * and indices. A bad submission prints the
 * reason and fails like the kernel's.
 *
 *   LD_PRELOAD=libasahi_g15_noop_drm_shim.so ASAHI_G15_GRAPHICS=1 program
 *
 * ASAHI_SHIM_VERBOSE=1 prints every submission, ASAHI_SHIM_VERBOSE=2 also the
 * memory of each render, to compare two drivers.
 */

#include <errno.h>
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>

#include "asahi/lib/agx_apple9.h"
#include "asahi/lib/agx_apple9_launch.h"
#include "drm-shim/drm_shim.h"
#include "drm-uapi/asahi_drm.h"
#include "util/u_dynarray.h"

#define PAGE          0x4000ull
#define MAX_CDM_BYTES 0x10000ull
#define MAX_SYNCS     256 /* G15_MESA_MAX_SYNCS */
#define MAX_DIM       8192
#define MAX_TARGET    0x10000000ull
#define VDM_SPAN      0x4000ull /* DRM_ASAHI_G15_RENDER_HYBRID_VDM_SPAN */

/* 32-bit addresses in render state and in launches are relative to these. */
#define CONTEXT_BASE 0x1000000000ull
#define USC_BASE     0x10000000000ull

/* What a 16 GB J613 reports. */
static const struct drm_asahi_params_global params = {
   .features = DRM_ASAHI_FEATURE_SOFT_FAULTS,
   .gpu_generation = 15,
   .gpu_variant = 'G',
   .gpu_revision = 0x20,
   .chip_id = 0x8122,
   .num_dies = 1,
   .num_clusters_total = 1,
   .num_cores_per_cluster = 10,
   .max_frequency_khz = 1338000,
   .core_masks = {0x3ff},
   .vm_start = 0x4000,
   .vm_end = 0x7fffff8000ull,
   .vm_kernel_min_size = 0x20000000,
   .max_commands_per_submission = 1,
   .command_timestamp_frequency_hz = 1000000000,
   .usc_window_start = 0x10010000000ull,
   .usc_window_end = 0x10100000000ull,
   .render_context_start = 0x1004000000ull,
   .render_context_end = 0x1100000000ull,
   .render_max_layers = 2048,
   .render_max_pixel_bytes = 128,
   .end_timestamps = 1,
};

struct binding {
   uint64_t addr, range;
   uint64_t mem; /* offset in shim_device.mem_fd */
   uint32_t flags;
   uint32_t vm;
   bool single_page;
};

/* Of all address spaces. Later entries win. */
static struct util_dynarray bindings = UTIL_DYNARRAY_INIT;
/* The address space of queue i + 1 */
static struct util_dynarray queue_vm = UTIL_DYNARRAY_INIT;
/* That of the submission being checked, under the lock */
static uint32_t current_vm;
static mtx_t lock;
static bool verbose, dump;

static const struct binding *
find_binding(uint64_t va)
{
   util_dynarray_foreach_reverse(&bindings, struct binding, b) {
      if (b->vm == current_vm && va >= b->addr && va < b->addr + b->range)
         return b;
   }
   return NULL;
}

static bool
mapped(uint64_t addr, uint64_t size, uint32_t flags)
{
   if (!size || addr + size < addr)
      return false;
   for (uint64_t va = addr & ~(PAGE - 1); va < addr + size; va += PAGE) {
      const struct binding *b = find_binding(va);
      if (!b || (b->flags & flags) != flags)
         return false;
   }
   return true;
}

static bool
gpu_read(uint64_t addr, void *out, size_t size)
{
   for (size_t done = 0; done < size;) {
      uint64_t va = addr + done;
      const struct binding *found = find_binding(va);
      if (!found || !(found->flags & DRM_ASAHI_BIND_READ))
         return false;

      uint64_t offset =
         found->single_page ? va % PAGE : va - found->addr;
      size_t chunk = MIN2(size - done, PAGE - va % PAGE);
      if (pread(shim_device.mem_fd, (uint8_t *)out + done, chunk,
                found->mem + offset) != (ssize_t)chunk)
         return false;
      done += chunk;
   }
   return true;
}

static int
ioctl_noop(int fd, unsigned long request, void *arg)
{
   return 0;
}

static int
ioctl_queue_create(int fd, unsigned long request, void *arg)
{
   struct drm_asahi_queue_create *create = arg;
   mtx_lock(&lock);
   util_dynarray_append(&queue_vm, create->vm_id);
   create->queue_id = util_dynarray_num_elements(&queue_vm, uint32_t);
   mtx_unlock(&lock);
   return 0;
}

static int
ioctl_vm_create(int fd, unsigned long request, void *arg)
{
   struct drm_asahi_vm_create *create = arg;
   static uint32_t next;
   create->vm_id = p_atomic_inc_return(&next);
   return 0;
}

static int
ioctl_vm_destroy(int fd, unsigned long request, void *arg)
{
   const struct drm_asahi_vm_destroy *destroy = arg;
   mtx_lock(&lock);
   struct binding *keep = util_dynarray_begin(&bindings);
   util_dynarray_foreach(&bindings, struct binding, b) {
      if (b->vm != destroy->vm_id)
         *keep++ = *b;
   }
   bindings.size = (uint8_t *)keep - (uint8_t *)bindings.data;
   mtx_unlock(&lock);
   return 0;
}

/* Called with the lock */
static bool
select_queue(uint32_t queue_id)
{
   if (!queue_id ||
       queue_id > util_dynarray_num_elements(&queue_vm, uint32_t))
      return false;
   current_vm = *util_dynarray_element(&queue_vm, uint32_t, queue_id - 1);
   return true;
}

static int
ioctl_gem_create(int fd, unsigned long request, void *arg)
{
   struct shim_fd *shim_fd = drm_shim_fd_lookup(fd);
   struct drm_asahi_gem_create *create = arg;
   struct shim_bo *bo = calloc(1, sizeof(*bo));

   int ret = drm_shim_bo_init(bo, create->size);
   if (ret) {
      free(bo);
      return ret;
   }
   create->handle = drm_shim_bo_get_handle(shim_fd, bo);
   drm_shim_bo_put(bo);
   return 0;
}

static int
ioctl_gem_mmap_offset(int fd, unsigned long request, void *arg)
{
   struct shim_fd *shim_fd = drm_shim_fd_lookup(fd);
   struct drm_asahi_gem_mmap_offset *map = arg;
   struct shim_bo *bo = drm_shim_bo_lookup(shim_fd, map->handle);
   if (!bo)
      return -ENOENT;
   map->offset = drm_shim_bo_get_mmap_offset(shim_fd, bo);
   drm_shim_bo_put(bo);
   return 0;
}

static uint64_t
next_time(void)
{
   static uint64_t now;
   return p_atomic_add_return(&now, 1000);
}

static int
ioctl_get_params(int fd, unsigned long request, void *arg)
{
   struct drm_asahi_get_params *gp = arg;
   if (gp->param_group)
      return -EINVAL;
   gp->size = MIN2(gp->size, sizeof(params));
   memcpy((void *)(uintptr_t)gp->pointer, &params, gp->size);
   return 0;
}

static int
ioctl_get_time(int fd, unsigned long request, void *arg)
{
   struct drm_asahi_get_time *t = arg;
   t->gpu_timestamp = next_time();
   return 0;
}

static struct {
   uint64_t mem, size;
} stamps[4096];
static unsigned nr_stamps;

static int
ioctl_gem_bind_object(int fd, unsigned long request, void *arg)
{
   struct drm_asahi_gem_bind_object *b = arg;
   if (b->op != DRM_ASAHI_BIND_OBJECT_OP_BIND)
      return 0;
   struct shim_bo *bo = drm_shim_bo_lookup(drm_shim_fd_lookup(fd), b->handle);
   if (!bo)
      return -ENOENT;
   int ret = 0;
   mtx_lock(&lock);
   if (b->flags != DRM_ASAHI_BIND_OBJECT_USAGE_TIMESTAMPS || !b->range ||
       b->offset + b->range > bo->size || nr_stamps == ARRAY_SIZE(stamps)) {
      ret = -EINVAL;
   } else {
      stamps[nr_stamps].mem = bo->mem_addr + b->offset;
      stamps[nr_stamps].size = b->range;
      b->object_handle = ++nr_stamps;
   }
   mtx_unlock(&lock);
   drm_shim_bo_put(bo);
   return ret;
}

static int
ioctl_vm_bind(int fd, unsigned long request, void *arg)
{
   struct shim_fd *shim_fd = drm_shim_fd_lookup(fd);
   const struct drm_asahi_vm_bind *vb = arg;

   for (unsigned i = 0; i < vb->num_binds; ++i) {
      const struct drm_asahi_gem_bind_op *op =
         (void *)(uintptr_t)(vb->userptr + (uint64_t)i * vb->stride);
      if ((op->addr | op->range | op->offset) % PAGE || !op->range) {
         fprintf(stderr, "asahi shim: misaligned bind\n");
         return -EINVAL;
      }

      struct binding b = {
         .addr = op->addr, .range = op->range, .vm = vb->vm_id};
      if (!(op->flags & DRM_ASAHI_BIND_UNBIND)) {
         struct shim_bo *bo = drm_shim_bo_lookup(shim_fd, op->handle);
         if (!bo)
            return -ENOENT;
         b.mem = bo->mem_addr + op->offset;
         b.flags = op->flags;
         b.single_page = op->flags & DRM_ASAHI_BIND_SINGLE_PAGE;
         drm_shim_bo_put(bo);
      }
      mtx_lock(&lock);
      util_dynarray_append(&bindings, b);
      mtx_unlock(&lock);
   }
   return 0;
}

static void
dump_words(const char *name, const void *data, size_t size)
{
   const uint32_t *w = data;
   for (unsigned i = 0; i < size / 4; ++i)
      fprintf(stderr, "%s%s[%02x] %08x", i % 8 ? " " : i ? "\n" : "", name,
              i * 4, w[i]);
   fprintf(stderr, "\n");
}

static void
dump_memory(const char *name, uint64_t addr, size_t size)
{
   uint32_t w[128];
   assert(size <= sizeof(w));
   if (dump && gpu_read(addr, w, size))
      dump_words(name, w, size);
}

/* With the resource roots in front of it. */
static void
dump_launch(const char *name, uint64_t launch)
{
   dump_memory(name, launch - 0x100, 0x100 + AGX_APPLE9_GRAPHICS_LAUNCH_SIZE);

   uint64_t roots[3];
   if (dump && gpu_read(launch - 0x100, roots, sizeof(roots))) {
      dump_memory("texture", roots[0], AGX_APPLE9_TEXTURE_TABLE_STRIDE);
      dump_memory("sampler", roots[1], AGX_APPLE9_SAMPLER_TABLE_STRIDE);
      dump_memory("buffers", roots[2], 16);
   }
}

#define REJECT(...)                                                            \
   do {                                                                        \
      fprintf(stderr, "asahi shim: submission refused: " __VA_ARGS__);         \
      fprintf(stderr, "\n");                                                   \
      return -EINVAL;                                                          \
   } while (0)

static int
write_stamp(const struct drm_asahi_timestamps *ts)
{
   const uint64_t ns = next_time();
   if (ts->start.handle || ts->start.offset)
      REJECT("start timestamp");
   if (!ts->end.handle) {
      if (ts->end.offset)
         REJECT("timestamp offset without a buffer");
      return 0;
   }
   if (ts->end.handle > nr_stamps || ts->end.offset % 8 ||
       ts->end.offset + 8ull > stamps[ts->end.handle - 1].size)
      REJECT("timestamp %u in buffer %u", ts->end.offset, ts->end.handle);
   if (pwrite(shim_device.mem_fd, &ns, sizeof(ns),
              stamps[ts->end.handle - 1].mem + ts->end.offset) != sizeof(ns))
      REJECT("timestamp write");
   return 0;
}

static int
check_dispatch(const uint32_t *w, unsigned index)
{
   uint64_t threads = 1;
   for (unsigned d = 0; d < 3; ++d) {
      uint32_t global = w[4 + d], local = w[7 + d];
      /* The last group of an axis may be partial. */
      if (!global || !local || global > (uint64_t)local * 65535)
         REJECT("dispatch %u: size %u with local size %u", index, global,
                local);
      threads *= local;
   }
   if (threads > 1024)
      REJECT("dispatch %u: %" PRIu64 " threads per group", index, threads);

   uint64_t shader = w[2] | (uint64_t)w[3] << 32;
   uint64_t launch =
      ((shader & 0xffffffff) << 6) | (((shader >> 32) & 0xffff) << 40);
   if (launch < params.usc_window_start || launch >= params.usc_window_end)
      REJECT("dispatch %u: launch record %#" PRIx64 " outside the USC window",
             index, launch);

   uint8_t record[256];
   if (!gpu_read(launch, record, sizeof(record)))
      REJECT("dispatch %u: launch record %#" PRIx64 " is not mapped", index,
             launch);

   if (verbose)
      fprintf(stderr,
              "asahi shim:   dispatch %u: %ux%ux%u threads, local %ux%ux%u, "
              "launch %#" PRIx64 ", barrier %08x\n",
              index, w[4], w[5], w[6], w[7], w[8], w[9], launch, w[10]);
   return 0;
}

static int
check_compute(const struct drm_asahi_cmd_compute *c)
{
   uint64_t base = c->cdm_ctrl_stream_base, end = c->cdm_ctrl_stream_end;
   if (c->flags || c->sampler_count || c->sampler_heap || c->helper.binary ||
       c->helper.cfg || c->helper.data)
      REJECT("compute command with flags, samplers or helper");
   if (!base || end <= base || (base | end) & 3 || end - base > MAX_CDM_BYTES)
      REJECT("compute stream %#" PRIx64 "..%#" PRIx64, base, end);

   uint32_t last;
   if (!gpu_read(end, &last, 4))
      REJECT("compute stream end %#" PRIx64 " is not mapped", end);

   const uint32_t terminate = 0x40000000;
   unsigned count = 0;
   uint64_t at = base;
   for (;; ++count) {
      uint32_t w[AGX_APPLE9_COMPUTE_CDM_RECORD_SIZE / 4];
      if (at >= end)
         REJECT("compute stream has no terminator before its end");
      if (!gpu_read(at, w, 4))
         REJECT("compute stream is not mapped");
      if ((w[0] & 0xe0000000) == terminate)
         break;
      if (w[0] >> 29)
         REJECT("dispatch %u: unknown record %08x", count, w[0]);
      const uint32_t mode = (w[0] >> 27) & 3;
      if (mode > 2)
         REJECT("dispatch %u: unknown mode", count);
      const size_t size =
         mode == 2 ? AGX_APPLE9_COMPUTE_INDIRECT_LOCAL_CDM_RECORD_SIZE
         : mode    ? AGX_APPLE9_COMPUTE_INDIRECT_CDM_RECORD_SIZE
                   : sizeof(w);
      if (at + size >= end || !gpu_read(at, w, size))
         REJECT("dispatch %u: record runs past the end", count);
      if (mode == 2) {
         /* Thread counts and the local size. An earlier dispatch may write
          * both, then they are still zero here. */
         uint64_t counts = (uint64_t)w[4] << 32 | w[5];
         uint32_t local[3];
         if (counts & 3 || !mapped(counts, 24, DRM_ASAHI_BIND_READ) ||
             !gpu_read(counts + 12, local, 12))
            REJECT("dispatch %u: thread counts at %#" PRIx64 " are not mapped",
                   count, counts);
         if (!local[0] && !local[1] && !local[2])
            local[0] = local[1] = local[2] = 1;
         if (!local[0] || !local[1] || !local[2] || local[0] > 1024 ||
             local[1] > 1024 || local[2] > 1024)
            REJECT("dispatch %u: local size %ux%ux%u in memory", count,
                   local[0], local[1], local[2]);
         w[10] = w[6];
         memcpy(&w[4], local, 12);
         memcpy(&w[7], local, 12);
      } else if (mode) {
         /* Checked like the direct record. The counts may be written by an
          * earlier dispatch, so they are not known here. */
         uint64_t groups = (uint64_t)w[4] << 32 | w[5];
         if (groups & 3 || !mapped(groups, 12, DRM_ASAHI_BIND_READ))
            REJECT("dispatch %u: group counts at %#" PRIx64 " are not mapped",
                   count, groups);
         w[10] = w[9];
         memmove(&w[7], &w[6], 12);
         memcpy(&w[4], &w[7], 12);
      }
      if ((w[10] & 0x60000000) != 0x60000000)
         REJECT("dispatch %u: no barrier word (%08x)", count, w[10]);
      int ret = check_dispatch(w, count);
      if (ret)
         return ret;
      at += size;
   }
   if (at + 4 != end)
      REJECT("compute stream ends %" PRId64 " bytes after its terminator",
             (int64_t)(end - at - 4));
   if (!count)
      REJECT("compute stream without a dispatch");
   if (verbose)
      fprintf(stderr, "asahi shim: compute, %u dispatches\n", count);
   return 0;
}

static int
check_program(const char *name, const struct drm_asahi_bg_eot *p)
{
   /* The kernel would use its own program without an address; the drivers
    * always bring theirs. */
   if (!(p->usc & ~0x3fu) || p->usc & 0x3f || p->rsrc_spec)
      REJECT("%s program %#x, %#x", name, p->usc, p->rsrc_spec);
   uint64_t launch = USC_BASE + p->usc;
   if (launch < params.usc_window_start ||
       !mapped(launch, AGX_APPLE9_GRAPHICS_LAUNCH_SIZE, DRM_ASAHI_BIND_READ))
      REJECT("%s launch record %#" PRIx64 " is not mapped", name, launch);
   dump_launch(name, launch);
   return 0;
}

static int
check_draw(const uint32_t *w, unsigned index, unsigned *words)
{
   const uint32_t *d = w + 25;
   bool indexed = d[0] == 0x40000001;
   if (w[0] != 0x4000002e || w[7] != 0x500)
      REJECT("draw %u: unknown record %08x", index, w[0]);

   uint64_t ppp = CONTEXT_BASE + w[24] - 0xf0;
   if (ppp & 0x3f || ppp < params.render_context_start ||
       !mapped(ppp, 0x100, DRM_ASAHI_BIND_READ))
      REJECT("draw %u: state record %#" PRIx64 " is not mapped", index, ppp);

   uint64_t launch = USC_BASE + ((uint64_t)w[3] << 6);
   if (launch < params.usc_window_start || launch >= params.usc_window_end ||
       !mapped(launch, AGX_APPLE9_GRAPHICS_LAUNCH_SIZE, DRM_ASAHI_BIND_READ))
      REJECT("draw %u: launch record %#" PRIx64 " is not mapped", index,
             launch);

   /* Indirect draws have an address in place of counts and offsets. */
   const uint32_t type = indexed ? d[2] : d[0];
   const bool indirect = (type & 0xff000000) == 0x64000000;
   uint32_t extent = indexed ? d[indirect ? 6 : 7] : 0;
   if (indirect) {
      if ((type & (indexed ? 0xfff000ff : 0xffff00ff)) !=
             (indexed ? 0x64300000 : 0x64040000) ||
          (indexed && d[7] != 1))
         REJECT("draw %u: unknown indirect draw %08x", index, type);
      const uint32_t *ptr = d + (indexed ? 4 : 1);
      uint64_t args = (uint64_t)ptr[0] << 32 | ptr[1];
      if (args & 3 || !mapped(args, indexed ? 20 : 16, DRM_ASAHI_BIND_READ))
         REJECT("draw %u: draw command at %#" PRIx64 " is not mapped", index,
                args);
   } else if (!indexed) {
      if ((d[0] & 0xffff00ff) != 0x61c40000 || !d[1] || !d[2])
         REJECT("draw %u: %08x, %u vertices, %u instances", index, d[0], d[1],
                d[2]);
   } else {
      if ((d[2] & 0xfff000ff) != 0x61f00000 || !d[4] || !d[5] || d[8] != 1)
         REJECT("draw %u: %08x, %u indices, %u instances", index, d[2], d[4],
                d[5]);
   }
   if (indexed) {
      uint64_t start = USC_BASE + d[3];
      if (start < params.usc_window_start ||
          !mapped(start & ~3ull, (extent + 1ull) * 4, DRM_ASAHI_BIND_READ))
         REJECT("draw %u: indices at %#" PRIx64 " are not mapped", index,
                start);
   }

   if (verbose && indirect)
      fprintf(stderr, "asahi shim:   draw %u: indirect%s\n", index,
              indexed ? ", indexed" : "");
   else if (verbose)
      fprintf(stderr,
              "asahi shim:   draw %u: %u %s, %u instances, state %#" PRIx64
              ", launch %#" PRIx64 "\n",
              index, indexed ? d[4] : d[1], indexed ? "indices" : "vertices",
              indexed ? d[5] : d[2], ppp, launch);
   *words = 25 + (indirect ? (indexed ? 8 : 3) : indexed ? 9 : 4);
   if (dump)
      dump_words("vdm", w, *words * 4);
   dump_memory("state", ppp, 0x100);

   /* The coefficient table: a wrong address is a firmware crash. */
   uint32_t fs[8], output;
   if (!gpu_read(ppp + 0x40, fs, sizeof(fs)) ||
       !gpu_read(ppp + 0x60, &output, 4))
      REJECT("draw %u: state %#" PRIx64 " is not mapped", index, ppp);
   const unsigned coefficients = (fs[1] >> 16) & 0x7f;
   const uint64_t table = ((uint64_t)(fs[1] & 0xffff) << 32) | fs[2];
   if (coefficients) {
      if (!mapped(table, 4 + coefficients * 4, DRM_ASAHI_BIND_READ))
         REJECT("draw %u: %u coefficients at %#" PRIx64 " are not mapped",
                index, coefficients, table);
      if (!(output & (1u << 16)))
         REJECT("draw %u: coefficients are not enabled", index);
   } else if (table || (output & (1u << 21))) {
      REJECT("draw %u: no coefficients, but table %#" PRIx64 ", output %08x",
             index, table, output);
   }
   /* The rasterizer must expect what the draw sends: triangles with the state
    * of points hang the vertex pipeline and crash the firmware. */
   const unsigned primitive = (type >> 8) & 0xf;
   uint32_t faces[2];
   if (!gpu_read(ppp + 0x94, faces, sizeof(faces)))
      REJECT("draw %u: state %#" PRIx64 " is not mapped", index, ppp);
   for (unsigned i = 0; i < 2; ++i) {
      const unsigned object = faces[i] >> 28;
      const bool ok = primitive == 0  ? object == 2 || object == 4
                      : primitive < 6 ? object == 1
                                      : object == 0 || object == 5 || object == 6;
      if (!ok)
         REJECT("draw %u: primitive %u with the raster state of object type %u",
                index, primitive, object);
   }
   /* The sample counter writes late, even after the end of the process, which
    * can crash the firmware, too. OpenGL uses it; to try that, set this. */
   uint32_t output_select;
   if (!gpu_read(ppp + 0x90, &output_select, 4))
      REJECT("draw %u: state %#" PRIx64 " is not mapped", index, ppp);
   if ((output_select >> 14) & 3 && !getenv("ASAHI_SHIM_VISIBILITY"))
      REJECT("draw %u: counts samples in hardware", index);
   dump_launch("vertex", launch);
   uint32_t fragment;
   if (gpu_read(ppp + 0x54, &fragment, 4))
      dump_launch("fragment", USC_BASE + ((uint64_t)fragment << 6));
   return 0;
}

static int
check_vdm(uint64_t at, unsigned *draws)
{
   /* Caches keep the resources of the render before without this. */
   uint32_t first = 0;
   if (!gpu_read(at, &first, 4) || first != 0x20000013)
      REJECT("vertex stream starts with %08x, not with a barrier", first);
   at += 4;

   for (*draws = 0;;) {
      uint32_t w[34];
      if (at & 3 || at < params.render_context_start ||
          at >= params.render_context_end || !gpu_read(at, w, 4))
         REJECT("vertex stream leaves its memory at %#" PRIx64, at);
      if (w[0] == 0xc0000000)
         return 0;
      if (w[0] >> 29 == 4) {
         if (!gpu_read(at, w, 8))
            REJECT("vertex stream link is not mapped");
         if (w[0] != 0x80000000)
            REJECT("vertex stream link %08x is not relative", w[0]);
         at = CONTEXT_BASE + w[1];
         continue;
      }
      if (!gpu_read(at, w, sizeof(w)) && !gpu_read(at, w, 28 * 4))
         REJECT("draw %u is not mapped", *draws);
      unsigned words;
      int ret = check_draw(w, *draws, &words);
      if (ret)
         return ret;
      at += words * 4;
      ++*draws;
   }
}

static bool
zs_in_attachment(const struct drm_asahi_attachment *att, unsigned count,
                 uint64_t base, unsigned width, unsigned height,
                 unsigned samples, unsigned cpp, unsigned layers,
                 uint32_t stride)
{
   /* g15_zs_page_px */
   unsigned bytes = cpp * samples;
   unsigned pw = bytes <= 2 ? 128 : bytes <= 8 ? 64 : 32;
   unsigned ph = bytes == 1 ? 128 : bytes <= 4 ? 64 : 32;
   uint64_t size =
      (uint64_t)DIV_ROUND_UP(width, pw) * DIV_ROUND_UP(height, ph) * PAGE;
   if (width < pw && height < ph)
      size = MIN2(size, (uint64_t)util_next_power_of_two(width) *
                           util_next_power_of_two(height) * bytes);
   if (layers > 1) {
      const uint64_t layer = ((uint64_t)(stride >> 14) + 1) << 14;
      if ((stride & 0x3fff) != 1 || size > layer)
         return false;
      size += layer * (layers - 1);
   }
   for (unsigned i = 0; i < count; ++i) {
      if (base >= att[i].pointer &&
          base + size <= att[i].pointer + att[i].size)
         return true;
   }
   return false;
}

static int
check_render(const struct drm_asahi_cmd_render *c,
             const struct drm_asahi_attachment *att, unsigned att_count)
{
   const uint32_t flags = DRM_ASAHI_RENDER_PROCESS_EMPTY_TILES |
                          DRM_ASAHI_RENDER_NO_VERTEX_CLUSTERING |
                          DRM_ASAHI_RENDER_DBIAS_IS_INT |
                          DRM_ASAHI_RENDER_G15_LONG_LISTS;
   static const struct drm_asahi_helper_program no_helper;
   static const struct drm_asahi_timestamps no_ts;

   if (!att_count || att_count > 16)
      REJECT("render with %u attachments", att_count);
   for (unsigned i = 0; i < att_count; ++i) {
      if (!att[i].size || att[i].pad || att[i].flags ||
          !mapped(att[i].pointer, att[i].size,
                  DRM_ASAHI_BIND_READ | DRM_ASAHI_BIND_WRITE))
         REJECT("attachment %u: %#llx, %#llx bytes", i,
                (long long)att[i].pointer, (long long)att[i].size);
   }

   if (c->flags & ~flags)
      REJECT("render flags %#x", c->flags);
   if (memcmp(&c->vertex_helper, &no_helper, sizeof(no_helper)) ||
       memcmp(&c->fragment_helper, &no_helper, sizeof(no_helper)) ||
       memcmp(&c->ts_vtx, &no_ts, sizeof(no_ts)) ||
       c->sampler_heap ||
       c->sampler_count || c->depth.comp_base || c->stencil.comp_base ||
       c->stencil.comp_stride)
      REJECT("render with helpers, samplers, timestamps or compressed depth");

   if (!c->width_px || c->width_px > MAX_DIM || !c->height_px ||
       c->height_px > MAX_DIM || !c->layers ||
       c->layers > params.render_max_layers)
      REJECT("render size %ux%ux%u", c->width_px, c->height_px, c->layers);

   const bool tile_ok =
      (c->utile_width_px == 32 && c->utile_height_px == 32 &&
       c->samples <= 2) ||
      ((c->utile_width_px == 32 || c->utile_width_px == 16) &&
       c->utile_height_px == 16 && c->samples <= 4 && c->samples != 3);
   if (!tile_ok || c->sample_size_B < 8 || c->sample_size_B > 128 ||
       c->sample_size_B % 8 ||
       /* The kernel rounds the sample size up. */
       util_next_power_of_two(c->sample_size_B) * c->utile_width_px * c->utile_height_px *
             MAX2(c->samples, 1) > 16 * 2048)
      REJECT("tiles of %ux%u with %u samples of %u bytes", c->utile_width_px,
             c->utile_height_px, c->samples, c->sample_size_B);

   const bool zs = c->depth.base || c->stencil.base;
   if (c->isp_oclqry_base & 0xf || c->isp_oclqry_base >> 48)
      REJECT("occlusion query base %#llx", (long long)c->isp_oclqry_base);
   if ((c->depth.base | c->stencil.base) & 0x7f ||
       (zs ? !c->isp_zls_pixels && (c->width_px != 1 || c->height_px != 1)
           : c->isp_zls_pixels != 0))
      REJECT("depth %#llx, stencil %#llx, size word %#x",
             (long long)c->depth.base, (long long)c->stencil.base,
             c->isp_zls_pixels);
   if (c->zls_ctrl & 0x110 || (!c->stencil.base && c->zls_ctrl & 0x44000))
      REJECT("depth/stencil control %#llx", (long long)c->zls_ctrl);
   /* The kernel leaves these to us: no compressed or missing depth buffer. */
   if (c->zls_ctrl & 0x44 || (!c->depth.base && c->zls_ctrl & 0x88000))
      REJECT("depth control %#llx", (long long)c->zls_ctrl);

   /* The first attachment is the colour target. */
   uint64_t stride = align(c->width_px * 4, 128);
   if (att[0].pointer & 0xf || att[0].size > MAX_TARGET ||
       att[0].size < stride * c->height_px)
      REJECT("target of %#llx bytes for %ux%u", (long long)att[0].size,
             c->width_px, c->height_px);
   if (c->depth.base) {
      unsigned format = (c->zls_ctrl >> 25) & 3;
      if (format != 0 && format != 2)
         REJECT("depth format %u", format);
      if (!zs_in_attachment(att, att_count, c->depth.base, c->width_px,
                            c->height_px, MAX2(c->samples, 1), format ? 2 : 4,
                            c->layers, c->depth.stride))
         REJECT("depth buffer is not in an attachment");
   }
   if (c->stencil.base &&
       !zs_in_attachment(att, att_count, c->stencil.base, c->width_px,
                         c->height_px, MAX2(c->samples, 1), 1, c->layers,
                         c->stencil.stride))
      REJECT("stencil buffer is not in an attachment");

   int ret;
   if ((ret = check_program("background", &c->bg)) ||
       (ret = check_program("end-of-tile", &c->eot)) ||
       (ret = check_program("partial background", &c->partial_bg)) ||
       (ret = check_program("partial end-of-tile", &c->partial_eot)))
      return ret;

   uint64_t vdm = c->vdm_ctrl_stream_base;
   if (vdm & 3 || vdm < params.render_context_start ||
       vdm + VDM_SPAN > params.render_context_end ||
       !mapped(vdm, VDM_SPAN, DRM_ASAHI_BIND_READ))
      REJECT("vertex stream %#" PRIx64, vdm);

   if (dump)
      dump_words("command", c, sizeof(*c));
   dump_memory("scissor", c->isp_scissor_base, 32);

   unsigned draws;
   ret = check_vdm(vdm, &draws);
   if (ret)
      return ret;
   /* Without both arrays the kernel uses its own, which fit no draw. */
   if (draws && (!c->isp_scissor_base || !c->isp_dbias_base ||
                 !mapped(c->isp_scissor_base, 16, DRM_ASAHI_BIND_READ)))
      REJECT("scissor array %#llx, depth bias array %#llx",
             (long long)c->isp_scissor_base, (long long)c->isp_dbias_base);
   if (draws > 1 && !(c->flags & DRM_ASAHI_RENDER_G15_LONG_LISTS))
      REJECT("%u draws without the long list flag", draws);
   if (verbose)
      fprintf(stderr,
              "asahi shim: render %ux%u, %u attachments, %u draws, flags %#x, "
              "depth control %#llx\n",
              c->width_px, c->height_px, att_count, draws, c->flags,
              (long long)c->zls_ctrl);
   return 0;
}

static int
submit_render(uint32_t queue_id, const uint8_t *cmds, unsigned size,
              const struct drm_asahi_cmd_header *attachments)
{
   struct drm_asahi_attachment att[16];
   struct drm_asahi_cmd_header h;
   unsigned offset = sizeof(h);

   if (attachments->vdm_barrier != DRM_ASAHI_BARRIER_NONE ||
       attachments->cdm_barrier != DRM_ASAHI_BARRIER_NONE)
      REJECT("attachments with a barrier");
   if (!attachments->size || attachments->size > sizeof(att) ||
       attachments->size % sizeof(att[0]) ||
       offset + attachments->size + sizeof(h) > size)
      REJECT("%u bytes of attachments", attachments->size);
   memcpy(att, cmds + offset, attachments->size);
   offset += attachments->size;

   memcpy(&h, cmds + offset, sizeof(h));
   offset += sizeof(h);
   if (h.cmd_type != DRM_ASAHI_CMD_RENDER ||
       h.size != sizeof(struct drm_asahi_cmd_render) || offset + h.size != size)
      REJECT("attachments without exactly one render");
   if ((h.vdm_barrier && h.vdm_barrier != DRM_ASAHI_BARRIER_NONE) ||
       (h.cdm_barrier && h.cdm_barrier != DRM_ASAHI_BARRIER_NONE))
      REJECT("barriers %u and %u", h.vdm_barrier, h.cdm_barrier);

   struct drm_asahi_cmd_render c;
   memcpy(&c, cmds + offset, sizeof(c));
   mtx_lock(&lock);
   int ret = select_queue(queue_id)
                ? check_render(&c, att, attachments->size / sizeof(att[0]))
                : -ENOENT;
   if (!ret)
      ret = write_stamp(&c.ts_frag);
   mtx_unlock(&lock);
   return ret;
}

static int
ioctl_submit(int fd, unsigned long request, void *arg)
{
   const struct drm_asahi_submit *s = arg;
   const uint8_t *cmds = (void *)(uintptr_t)s->cmdbuf;
   struct drm_asahi_cmd_header h;

   if (s->flags || s->pad || s->cmdbuf_size < sizeof(h))
      REJECT("submit flags or size");
   if (s->in_sync_count > MAX_SYNCS || s->out_sync_count > MAX_SYNCS)
      REJECT("%u input and %u output syncs", s->in_sync_count,
             s->out_sync_count);
   memcpy(&h, cmds, sizeof(h));
   if (h.cmd_type == DRM_ASAHI_SET_FRAGMENT_ATTACHMENTS)
      return submit_render(s->queue_id, cmds, s->cmdbuf_size, &h);
   if ((h.vdm_barrier && h.vdm_barrier != DRM_ASAHI_BARRIER_NONE) ||
       (h.cdm_barrier && h.cdm_barrier != DRM_ASAHI_BARRIER_NONE))
      REJECT("barriers %u and %u", h.vdm_barrier, h.cdm_barrier);
   if (h.cmd_type != DRM_ASAHI_CMD_COMPUTE)
      REJECT("command type %u without attachments", h.cmd_type);
   if (h.size != sizeof(struct drm_asahi_cmd_compute) ||
       s->cmdbuf_size != sizeof(h) + h.size)
      REJECT("more than one command");

   struct drm_asahi_cmd_compute c = {0};
   memcpy(&c, cmds + sizeof(h), MIN2(h.size, sizeof(c)));
   mtx_lock(&lock);
   int ret = select_queue(s->queue_id) ? check_compute(&c) : -ENOENT;
   if (!ret)
      ret = write_stamp(&c.ts);
   mtx_unlock(&lock);
   return ret;
}

static ioctl_fn_t driver_ioctls[] = {
   [DRM_ASAHI_GET_PARAMS] = ioctl_get_params,
   [DRM_ASAHI_GET_TIME] = ioctl_get_time,
   [DRM_ASAHI_VM_CREATE] = ioctl_vm_create,
   [DRM_ASAHI_VM_DESTROY] = ioctl_vm_destroy,
   [DRM_ASAHI_VM_BIND] = ioctl_vm_bind,
   [DRM_ASAHI_GEM_CREATE] = ioctl_gem_create,
   [DRM_ASAHI_GEM_MMAP_OFFSET] = ioctl_gem_mmap_offset,
   [DRM_ASAHI_GEM_BIND_OBJECT] = ioctl_gem_bind_object,
   [DRM_ASAHI_QUEUE_CREATE] = ioctl_queue_create,
   [DRM_ASAHI_QUEUE_DESTROY] = ioctl_noop,
   [DRM_ASAHI_SUBMIT] = ioctl_submit,
   [13 /* private G15 opt-in */] = ioctl_noop,
};

void
drm_shim_driver_init(void)
{
   mtx_init(&lock, mtx_plain);
   const char *level = getenv("ASAHI_SHIM_VERBOSE");
   verbose = level != NULL;
   dump = level && atoi(level) >= 2;
   shim_device.driver_ioctls = driver_ioctls;
   shim_device.driver_ioctl_count = ARRAY_SIZE(driver_ioctls);
   shim_device.version_major = 1;

   drm_shim_platform_device_setup("asahi", "/soc/agx", "apple,gpu-g15g");
}

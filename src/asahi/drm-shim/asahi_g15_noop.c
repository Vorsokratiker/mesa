/*
 * Copyright 2026 The Asahi Linux Contributors
 * SPDX-License-Identifier: MIT
 */

/* A G15 that runs nothing, but checks what it is given: each submission gets
 * the checks of the G15 kernel driver (g15_submit_gate and
 * g15_check_ordinary_stream), and the dispatch records of a compute stream are
 * followed to their launch and resource records. A bad submission prints the
 * reason and fails like the kernel's.
 *
 *   LD_PRELOAD=libasahi_g15_noop_drm_shim.so ASAHI_G15_GRAPHICS=1 program
 *
 * ASAHI_SHIM_VERBOSE=1 prints every submission.
 */

#include <errno.h>
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>

#include "asahi/lib/agx_apple9.h"
#include "drm-shim/drm_shim.h"
#include "drm-uapi/asahi_drm.h"
#include "util/u_dynarray.h"

#define PAGE          0x4000ull
#define MAX_CDM_BYTES 0x10000ull
#define MAX_SYNCS     256 /* G15_MESA_MAX_SYNCS */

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
};

struct binding {
   uint64_t addr, range;
   uint64_t mem; /* offset in shim_device.mem_fd */
   uint32_t flags;
   bool single_page;
};

/* One address space is enough for a test program. Later entries win. */
static struct util_dynarray bindings = UTIL_DYNARRAY_INIT;
static mtx_t lock;
static bool verbose;

static bool
gpu_read(uint64_t addr, void *out, size_t size)
{
   for (size_t done = 0; done < size;) {
      uint64_t va = addr + done;
      const struct binding *found = NULL;
      util_dynarray_foreach_reverse(&bindings, struct binding, b) {
         if (va >= b->addr && va < b->addr + b->range) {
            found = b;
            break;
         }
      }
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
   static uint32_t next;
   create->queue_id = p_atomic_inc_return(&next);
   return 0;
}

static int
ioctl_vm_create(int fd, unsigned long request, void *arg)
{
   struct drm_asahi_vm_create *create = arg;
   create->vm_id = 1;
   return 0;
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
   static uint64_t now;
   t->gpu_timestamp = p_atomic_add_return(&now, 1000);
   return 0;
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

      struct binding b = {.addr = op->addr, .range = op->range};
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

#define REJECT(...)                                                            \
   do {                                                                        \
      fprintf(stderr, "asahi shim: submission refused: " __VA_ARGS__);         \
      fprintf(stderr, "\n");                                                   \
      return -EINVAL;                                                          \
   } while (0)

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
       c->helper.cfg || c->helper.data || c->ts.start.handle ||
       c->ts.start.offset || c->ts.end.handle || c->ts.end.offset)
      REJECT("compute command with flags, samplers, helper or timestamps");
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
      if (at + sizeof(w) >= end || !gpu_read(at, w, sizeof(w)))
         REJECT("dispatch %u: record runs past the end", count);
      if (w[0] & 0x18000000)
         REJECT("dispatch %u: indirect", count);
      if ((w[10] & 0x60000000) != 0x60000000)
         REJECT("dispatch %u: no barrier word (%08x)", count, w[10]);
      int ret = check_dispatch(w, count);
      if (ret)
         return ret;
      at += sizeof(w);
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
   if ((h.vdm_barrier && h.vdm_barrier != DRM_ASAHI_BARRIER_NONE) ||
       (h.cdm_barrier && h.cdm_barrier != DRM_ASAHI_BARRIER_NONE))
      REJECT("barriers %u and %u", h.vdm_barrier, h.cdm_barrier);
   if (h.cmd_type != DRM_ASAHI_CMD_COMPUTE)
      REJECT("command type %u is not checked yet", h.cmd_type);
   if (h.size != sizeof(struct drm_asahi_cmd_compute) ||
       s->cmdbuf_size != sizeof(h) + h.size)
      REJECT("more than one command");

   struct drm_asahi_cmd_compute c = {0};
   memcpy(&c, cmds + sizeof(h), MIN2(h.size, sizeof(c)));
   mtx_lock(&lock);
   int ret = check_compute(&c);
   mtx_unlock(&lock);
   return ret;
}

static ioctl_fn_t driver_ioctls[] = {
   [DRM_ASAHI_GET_PARAMS] = ioctl_get_params,
   [DRM_ASAHI_GET_TIME] = ioctl_get_time,
   [DRM_ASAHI_VM_CREATE] = ioctl_vm_create,
   [DRM_ASAHI_VM_DESTROY] = ioctl_noop,
   [DRM_ASAHI_VM_BIND] = ioctl_vm_bind,
   [DRM_ASAHI_GEM_CREATE] = ioctl_gem_create,
   [DRM_ASAHI_GEM_MMAP_OFFSET] = ioctl_gem_mmap_offset,
   [DRM_ASAHI_GEM_BIND_OBJECT] = ioctl_noop,
   [DRM_ASAHI_QUEUE_CREATE] = ioctl_queue_create,
   [DRM_ASAHI_QUEUE_DESTROY] = ioctl_noop,
   [DRM_ASAHI_SUBMIT] = ioctl_submit,
   [13 /* private G15 opt-in */] = ioctl_noop,
};

void
drm_shim_driver_init(void)
{
   mtx_init(&lock, mtx_plain);
   verbose = getenv("ASAHI_SHIM_VERBOSE") != NULL;
   shim_device.driver_ioctls = driver_ioctls;
   shim_device.driver_ioctl_count = ARRAY_SIZE(driver_ioctls);
   shim_device.version_major = 1;

   drm_shim_platform_device_setup("asahi", "/soc/agx", "apple,gpu-g15g");
}

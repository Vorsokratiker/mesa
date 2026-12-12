/*
 * SPDX-License-Identifier: MIT
 */
#pragma once

#include <stdbool.h>
#include <stdlib.h>

/*
 * getenv(NAME) read once per call site: the G15 switches sit on draw and
 * flush paths, where a getenv per call cost ~3% of glmark2's CPU time
 * (row 19). NAME must be a string literal; the environment is not expected
 * to change while the driver runs. Racing first reads store the same value;
 * the release/acquire pair publishes the value before the flag.
 */
#define AGX_ENV(name)                                                         \
   ({                                                                         \
      static const char *agx_env_value_;                                      \
      static bool agx_env_read_;                                              \
      if (!__atomic_load_n(&agx_env_read_, __ATOMIC_ACQUIRE)) {               \
         agx_env_value_ = getenv("" name);                                    \
         __atomic_store_n(&agx_env_read_, true, __ATOMIC_RELEASE);            \
      }                                                                       \
      agx_env_value_;                                                         \
   })

#pragma once

// Compile-time CUDA ABI selector for libcudart.so.12 vs libcudart.so.13.
// Defaults to CUDA 12 ABI so existing builds remain unchanged.
#ifndef FAKEGPU_CUDA_ABI_VERSION
#define FAKEGPU_CUDA_ABI_VERSION 12
#endif

#if FAKEGPU_CUDA_ABI_VERSION >= 13
#define FAKEGPU_CUDA_RUNTIME_VERSION 13000
#define FAKEGPU_CUDA_RUNTIME_VERSION_STR "13.0"
#else
#define FAKEGPU_CUDA_RUNTIME_VERSION 12000
#define FAKEGPU_CUDA_RUNTIME_VERSION_STR "12.0"
#endif

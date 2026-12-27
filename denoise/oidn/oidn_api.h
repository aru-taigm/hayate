// SPDX-FileCopyrightText: 2026 Hayate authors
// SPDX-License-Identifier: Apache-2.0
// Minimal declaration of the OIDN 2.x C API, loaded at run time from Blender's OpenImageDenoise.dll.
#pragma once
#include <cstddef>
#include <cstdint>
#define NOMINMAX
#include <windows.h>
namespace oidn_c {
typedef struct DeviceImpl* Device; typedef struct FilterImpl* Filter; typedef struct BufferImpl* Buffer; typedef struct SemaphoreImpl* Semaphore;
enum DeviceType { DEVICE_DEFAULT = 0, DEVICE_CPU = 1, DEVICE_SYCL = 2, DEVICE_CUDA = 3, DEVICE_HIP = 4 };
enum Format { FORMAT_FLOAT = 1, FORMAT_FLOAT3 = 3, FORMAT_HALF = 257, FORMAT_HALF3 = 259 };
enum Quality { QUALITY_DEFAULT = 0, QUALITY_FAST = 4, QUALITY_BALANCED = 5, QUALITY_HIGH = 6 };
enum Storage { STORAGE_UNDEFINED = 0, STORAGE_HOST = 1, STORAGE_DEVICE = 2, STORAGE_MANAGED = 3 };
enum External { EXT_OPAQUE_WIN32 = 1 << 2, EXT_D3D12_HEAP = 1 << 8, EXT_D3D12_RESOURCE = 1 << 9 };
#define OIDN_FN(X) \
  X(int, GetNumPhysicalDevices, (void)) X(const char*, GetPhysicalDeviceString, (int, const char*)) X(int, GetPhysicalDeviceInt, (int, const char*)) \
  X(Device, NewDevice, (int)) X(Device, NewDeviceByLUID, (const void*)) X(void, SetDeviceInt, (Device, const char*, int)) X(int, GetDeviceInt, (Device, const char*)) \
  X(int, GetDeviceError, (Device, const char**)) X(void, CommitDevice, (Device)) X(void, SyncDevice, (Device)) X(void, ReleaseDevice, (Device)) \
  X(Buffer, NewBuffer, (Device, size_t)) X(Buffer, NewSharedBufferFromWin32Handle, (Device, int, void*, const wchar_t*, size_t)) X(void*, GetBufferData, (Buffer)) \
  X(void, ReadBuffer, (Buffer, size_t, size_t, void*)) X(void, WriteBuffer, (Buffer, size_t, size_t, const void*)) X(void, ReleaseBuffer, (Buffer)) \
  X(Filter, NewFilter, (Device, const char*)) X(void, SetFilterImage, (Filter, const char*, Buffer, int, size_t, size_t, size_t, size_t, size_t)) X(void, UnsetFilterImage, (Filter, const char*)) \
  X(void, SetFilterBool, (Filter, const char*, bool)) X(void, SetFilterInt, (Filter, const char*, int)) X(void, SetFilterFloat, (Filter, const char*, float)) \
  X(void, CommitFilter, (Filter)) X(void, ExecuteFilter, (Filter)) X(void, ExecuteFilterAsync, (Filter)) X(void, ReleaseFilter, (Filter))
struct Api {
#define X(r, n, a) r(*n) a = nullptr;
  OIDN_FN(X)
#undef X
  HMODULE dll = nullptr;
};
}

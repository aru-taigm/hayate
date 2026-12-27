// SPDX-FileCopyrightText: 2026 Hayate authors
// SPDX-License-Identifier: Apache-2.0
// Thin D3D12 layer: device, one compute queue, bindless heap, uploads, pipeline cache, timestamps.
#pragma once
#include "util.h"
#include "../shaders/shared.h"
using hy::MeshRec; using hy::InstRec; using hy::DispVertex; using hy::PathRec; using hy::HitRec; using hy::ShadowRec; using hy::AovRec; using hy::FrameCB; using hy::LampRec; using hy::SkyRec; using hy::SssRec; using hy::VolRec; using hy::VGrid; using hy::GridRec;
#include <d3d12.h>
#include <d3d12sdklayers.h>
#include <dxgi1_6.h>
#include <wrl/client.h>
template <class T> using Com = Microsoft::WRL::ComPtr<T>;
#define HR(x) do { HRESULT hr_ = (x); if (FAILED(hr_)) gpu_fail(hr_, #x); } while (0)
void gpu_fail(HRESULT hr, const char *what);

struct Buffer { Com<ID3D12Resource> r; u64 size = 0; u8 *map = nullptr; D3D12_GPU_VIRTUAL_ADDRESS va() const { return r->GetGPUVirtualAddress(); } explicit operator bool() const { return !!r; } };

struct Gpu {
  Com<IDXGIFactory6> factory; Com<IDXGIAdapter3> adapter; Com<ID3D12Device5> dev; Com<ID3D12CommandQueue> queue; Com<ID3D12Fence> fence; u64 fence_value = 0; HANDLE ev = 0;
  Com<ID3D12DescriptorHeap> heap; UINT inc = 0; Com<ID3D12RootSignature> root; Com<ID3D12CommandSignature> sig_dispatch, sig_material; std::wstring name; bool debug = false, zeroed = false; Com<ID3D12InfoQueue> info; u64 freq = 1; std::atomic<u64> allocated{0};
  std::string shader_dir, common_dir, cache_dir;
  void init(bool dbg, bool warp = false); bool is_warp = false;
  void check_messages();
  // resources
  Buffer buffer(u64 size, const wchar_t *name, bool uav = true, D3D12_RESOURCE_STATES state = D3D12_RESOURCE_STATE_COMMON, D3D12_HEAP_TYPE type = D3D12_HEAP_TYPE_DEFAULT);
  Buffer upload(u64 size, const wchar_t *name) { return buffer(size, name, false, D3D12_RESOURCE_STATE_GENERIC_READ, D3D12_HEAP_TYPE_UPLOAD); }
  Buffer readback(u64 size, const wchar_t *name) { return buffer(size, name, false, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_HEAP_TYPE_READBACK); }
  D3D12_CPU_DESCRIPTOR_HANDLE cpu(u32 slot) { auto h = heap->GetCPUDescriptorHandleForHeapStart(); h.ptr += u64(slot) * inc; return h; }
  void srv_struct(u32 slot, const Buffer &b, u32 stride, u64 offset = 0); void srv_raw(u32 slot, const Buffer &b); void uav_struct(u32 slot, const Buffer &b, u32 stride); void uav_raw(u32 slot, const Buffer &b); void srv_tlas(u32 slot, D3D12_GPU_VIRTUAL_ADDRESS va);
  // commands
  struct List { Com<ID3D12CommandAllocator> a; Com<ID3D12GraphicsCommandList4> c; u64 done = 0; };
  std::vector<std::unique_ptr<List>> lists;
  List &begin(); u64 submit(List &l); void wait(u64 v); void flush() { wait(fence_value); }
  void uav_barrier(ID3D12GraphicsCommandList4 *c) { D3D12_RESOURCE_BARRIER b{}; b.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV; c->ResourceBarrier(1, &b); }
  void transition(ID3D12GraphicsCommandList4 *c, const Buffer &r, D3D12_RESOURCE_STATES a, D3D12_RESOURCE_STATES b) { if (a == b) return; D3D12_RESOURCE_BARRIER x{}; x.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION; x.Transition = {r.r.Get(), D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, a, b}; c->ResourceBarrier(1, &x); }
  // staging: copies any amount of data through a fixed upload ring
  Buffer stage; u64 stage_at = 0; List *stage_list = nullptr;
  void put(const Buffer &dst, u64 off, const void *src, u64 n); void put_texture3d(ID3D12Resource *t, u32 w, u32 h, u32 d, u32 bpp, const u8 *p, u32 sw, u32 sh, u32 sd); void put_texture(ID3D12Resource *t, const void *rgba, u32 w, u32 h, u32 bpp, const std::function<void(u32 y, u8 *dst)> &row); void put_flush();
  // pipelines
  struct Job { std::string file; std::vector<std::string> defs; std::string extra_key; Com<ID3D12PipelineState> *out; std::string label; };
  std::vector<std::string> include_dirs; void compile(std::vector<Job> &jobs);
  void vram(u64 &used, u64 &budget) { DXGI_QUERY_VIDEO_MEMORY_INFO i{}; adapter->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &i); used = i.CurrentUsage; budget = i.Budget; }
};
extern Gpu G;

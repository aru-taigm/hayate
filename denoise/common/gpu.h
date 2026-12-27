// SPDX-FileCopyrightText: 2026 Hayate authors
// SPDX-License-Identifier: Apache-2.0
// Small D3D12 compute helper shared by the denoiser modules. The engine can attach its own device and queue.
#pragma once
#define NOMINMAX
#include <windows.h>
#include <d3d12.h>
#include <dxgi1_6.h>
#include <wrl/client.h>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>
namespace hydn {
using Microsoft::WRL::ComPtr;
[[noreturn]] inline void fail(const std::string& s) { throw std::runtime_error(s); }
inline void hr(HRESULT r, const char* what) { if (FAILED(r)) { char b[256]; snprintf(b, sizeof b, "%s failed: 0x%08lX", what, (unsigned long)r); fail(b); } }

struct Buf { ComPtr<ID3D12Resource> r; uint64_t size = 0; HANDLE shared = nullptr; D3D12_GPU_VIRTUAL_ADDRESS va() const { return r->GetGPUVirtualAddress(); } };

struct Gpu {
  ComPtr<ID3D12Device5> dev; ComPtr<ID3D12CommandQueue> q; ComPtr<ID3D12CommandAllocator> al; ComPtr<ID3D12GraphicsCommandList> cl; ComPtr<ID3D12Fence> fence; HANDLE ev = nullptr; uint64_t fv = 0; LUID luid{};
  ComPtr<ID3D12RootSignature> rs; Buf cb; uint8_t* cbp = nullptr; uint32_t cbo = 0; bool open = false; ComPtr<ID3D12QueryHeap> qh; Buf qr; uint32_t qn = 0; std::vector<std::string> qnames; bool timing = false; double tick = 0;
  static constexpr uint32_t CB_STEP = 512, CB_N = 1024, NUAV = 14, NQ = 512;

  void create(int adapter = -1) {                                // standalone use: the NVIDIA adapter, or an explicit index
    ComPtr<IDXGIFactory6> f; hr(CreateDXGIFactory2(0, IID_PPV_ARGS(&f)), "CreateDXGIFactory2"); ComPtr<IDXGIAdapter1> a;
    for (UINT i = 0; f->EnumAdapterByGpuPreference(i, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE, IID_PPV_ARGS(&a)) == S_OK; ++i) { DXGI_ADAPTER_DESC1 d; a->GetDesc1(&d); if (adapter < 0 ? d.VendorId == 0x10DE : (int)i == adapter) break; a.Reset(); }
    if (!a) fail("no NVIDIA adapter found (OIDN needs CUDA here)");
    ComPtr<ID3D12Device5> d; hr(D3D12CreateDevice(a.Get(), D3D_FEATURE_LEVEL_12_1, IID_PPV_ARGS(&d)), "D3D12CreateDevice");
    ComPtr<ID3D12CommandQueue> k; D3D12_COMMAND_QUEUE_DESC qd{D3D12_COMMAND_LIST_TYPE_DIRECT}; hr(d->CreateCommandQueue(&qd, IID_PPV_ARGS(&k)), "CreateCommandQueue"); attach(d.Get(), k.Get());
  }
  void attach(ID3D12Device5* d, ID3D12CommandQueue* k) {
    dev = d; q = k; luid = dev->GetAdapterLuid(); auto t = q->GetDesc().Type;
    hr(dev->CreateCommandAllocator(t, IID_PPV_ARGS(&al)), "CreateCommandAllocator"); hr(dev->CreateCommandList(0, t, al.Get(), nullptr, IID_PPV_ARGS(&cl)), "CreateCommandList"); cl->Close();
    hr(dev->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence)), "CreateFence"); ev = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    D3D12_ROOT_PARAMETER p[1 + NUAV]{}; p[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV; for (uint32_t i = 0; i < NUAV; ++i) { p[1 + i].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV; p[1 + i].Descriptor.ShaderRegister = i; }
    D3D12_ROOT_SIGNATURE_DESC sd{1 + NUAV, p}; ComPtr<ID3DBlob> b, e; hr(D3D12SerializeRootSignature(&sd, D3D_ROOT_SIGNATURE_VERSION_1, &b, &e), "SerializeRootSignature"); hr(dev->CreateRootSignature(0, b->GetBufferPointer(), b->GetBufferSize(), IID_PPV_ARGS(&rs)), "CreateRootSignature");
    cb = buffer(CB_STEP * CB_N, D3D12_HEAP_TYPE_UPLOAD); hr(cb.r->Map(0, nullptr, (void**)&cbp), "Map");
    D3D12_QUERY_HEAP_DESC h{D3D12_QUERY_HEAP_TYPE_TIMESTAMP, NQ}; hr(dev->CreateQueryHeap(&h, IID_PPV_ARGS(&qh)), "CreateQueryHeap"); qr = buffer(NQ * 8, D3D12_HEAP_TYPE_READBACK); UINT64 fr; hr(q->GetTimestampFrequency(&fr), "GetTimestampFrequency"); tick = 1e3 / double(fr);
  }
  ~Gpu() { if (open) { cl->Close(); } if (ev) CloseHandle(ev); }
  Buf buffer(uint64_t size, D3D12_HEAP_TYPE h = D3D12_HEAP_TYPE_DEFAULT, bool share = false) {
    Buf b; b.size = size; D3D12_HEAP_PROPERTIES hp{h}; D3D12_RESOURCE_DESC d{D3D12_RESOURCE_DIMENSION_BUFFER, 0, size, 1, 1, 1, DXGI_FORMAT_UNKNOWN, {1, 0}, D3D12_TEXTURE_LAYOUT_ROW_MAJOR, h == D3D12_HEAP_TYPE_DEFAULT ? D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS : D3D12_RESOURCE_FLAG_NONE};
    auto st = h == D3D12_HEAP_TYPE_UPLOAD ? D3D12_RESOURCE_STATE_GENERIC_READ : h == D3D12_HEAP_TYPE_READBACK ? D3D12_RESOURCE_STATE_COPY_DEST : D3D12_RESOURCE_STATE_COMMON;
    hr(dev->CreateCommittedResource(&hp, share ? D3D12_HEAP_FLAG_SHARED : D3D12_HEAP_FLAG_NONE, &d, st, nullptr, IID_PPV_ARGS(&b.r)), "CreateCommittedResource");
    if (share) { hr(dev->CreateSharedHandle(b.r.Get(), nullptr, GENERIC_ALL, nullptr, &b.shared), "CreateSharedHandle"); b.size = dev->GetResourceAllocationInfo(0, 1, &d).SizeInBytes; }
    return b;
  }
  ID3D12GraphicsCommandList* begin() { if (!open) { hr(al->Reset(), "Reset allocator"); hr(cl->Reset(al.Get(), nullptr), "Reset list"); cl->SetComputeRootSignature(rs.Get()); open = true; } return cl.Get(); }
  void flush() {                                                 // submit and wait
    if (!open) return; if (qn) cl->ResolveQueryData(qh.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0, qn, qr.r.Get(), 0);
    hr(cl->Close(), "Close list"); open = false; ID3D12CommandList* l[] = {cl.Get()}; q->ExecuteCommandLists(1, l); hr(q->Signal(fence.Get(), ++fv), "Signal"); if (fence->GetCompletedValue() < fv) { fence->SetEventOnCompletion(fv, ev); WaitForSingleObject(ev, INFINITE); }
    hr(dev->GetDeviceRemovedReason(), "device"); cbo = 0; collect();
  }
  std::vector<std::pair<std::string, double>> times;
  void collect() { if (!qn) return; uint64_t* t; D3D12_RANGE r{0, qn * 8}; hr(qr.r->Map(0, &r, (void**)&t), "Map"); for (uint32_t i = 0; i + 1 < qn; i += 2) times.push_back({qnames[i / 2], double(t[i + 1] - t[i]) * tick}); qr.r->Unmap(0, nullptr); qn = 0; qnames.clear(); }
  void barrier() { D3D12_RESOURCE_BARRIER b{D3D12_RESOURCE_BARRIER_TYPE_UAV}; begin()->ResourceBarrier(1, &b); }
  ComPtr<ID3D12PipelineState> pso(const void* code, size_t n) { D3D12_COMPUTE_PIPELINE_STATE_DESC d{}; d.pRootSignature = rs.Get(); d.CS = {code, n}; ComPtr<ID3D12PipelineState> p; hr(dev->CreateComputePipelineState(&d, IID_PPV_ARGS(&p)), "CreateComputePipelineState"); return p; }
  void dispatch(ID3D12PipelineState* p, const void* c, size_t cn, std::initializer_list<D3D12_GPU_VIRTUAL_ADDRESS> u, uint32_t gx, uint32_t gy, const char* name = "") {
    if (cn > CB_STEP) fail("constant buffer too large"); if (cbo == CB_N) flush(); begin(); memcpy(cbp + cbo * CB_STEP, c, cn); cl->SetPipelineState(p); cl->SetComputeRootConstantBufferView(0, cb.va() + cbo++ * CB_STEP); uint32_t i = 0; for (auto a : u) cl->SetComputeRootUnorderedAccessView(1 + i++, a);
    bool t = timing && qn + 2 <= NQ; if (t) cl->EndQuery(qh.Get(), D3D12_QUERY_TYPE_TIMESTAMP, qn++); cl->Dispatch(gx, gy, 1); barrier(); if (t) { cl->EndQuery(qh.Get(), D3D12_QUERY_TYPE_TIMESTAMP, qn++); qnames.push_back(name); }
  }
  void trans(ID3D12Resource* r, D3D12_RESOURCE_STATES a, D3D12_RESOURCE_STATES b) { D3D12_RESOURCE_BARRIER t{D3D12_RESOURCE_BARRIER_TYPE_TRANSITION}; t.Transition = {r, 0, a, b}; begin()->ResourceBarrier(1, &t); }
  Buf up, down;
  void upload(const Buf& dst, uint64_t off, const void* p, uint64_t n) { if (up.size < n) { flush(); up = buffer(n, D3D12_HEAP_TYPE_UPLOAD); } flush(); void* m; hr(up.r->Map(0, nullptr, &m), "Map"); memcpy(m, p, n); up.r->Unmap(0, nullptr); begin()->CopyBufferRegion(dst.r.Get(), off, up.r.Get(), 0, n); flush(); }
  void read(const Buf& src, uint64_t off, void* p, uint64_t n) { if (down.size < n) { flush(); down = buffer(n, D3D12_HEAP_TYPE_READBACK); } flush(); begin(); cl->CopyBufferRegion(down.r.Get(), 0, src.r.Get(), off, n); flush(); void* m; hr(down.r->Map(0, nullptr, &m), "Map"); memcpy(p, m, n); down.r->Unmap(0, nullptr); }
};
inline std::vector<char> slurp(const std::string& p) { std::ifstream f(p, std::ios::binary | std::ios::ate); if (!f) fail("cannot open " + p); std::vector<char> b((size_t)f.tellg()); f.seekg(0); f.read(b.data(), b.size()); return b; }
inline std::string exe_dir() { char b[MAX_PATH]; GetModuleFileNameA(nullptr, b, MAX_PATH); std::string s(b); return s.substr(0, s.find_last_of("\\/") + 1); }
}

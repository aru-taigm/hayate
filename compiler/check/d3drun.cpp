// SPDX-FileCopyrightText: 2026 Hayate authors
// SPDX-License-Identifier: Apache-2.0
// Tiny D3D12 compute runner for the compiler tests.
//   d3drun --pso a.dxil b.dxil ...                         time CreateComputePipelineState
//   d3drun a.dxil out.bin out_bytes X Y Z in0.bin in1.bin  root SRVs t0.., root UAV u0 (signature embedded in the shader)
#include <windows.h>
#include <d3d12.h>
#include <dxgi1_6.h>
#include <wrl/client.h>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>
#pragma comment(lib, "d3d12.lib")
#pragma comment(lib, "dxgi.lib")
using Microsoft::WRL::ComPtr;
#define CK(x) do { HRESULT h_ = (x); if (FAILED(h_)) { fprintf(stderr, "%s:%d %s -> 0x%08x\n", __FILE__, __LINE__, #x, (unsigned)h_); if (dev) fprintf(stderr, "removed 0x%08x\n", (unsigned)dev->GetDeviceRemovedReason()); exit(2); } } while (0)
static ComPtr<ID3D12Device> dev;
static std::vector<char> rd(const char* p) {
  FILE* f = fopen(p, "rb"); if (!f) { fprintf(stderr, "cannot read %s\n", p); exit(2); }
  _fseeki64(f, 0, SEEK_END); long long n = _ftelli64(f); _fseeki64(f, 0, SEEK_SET); std::vector<char> v((size_t)n); fread(v.data(), 1, (size_t)n, f); fclose(f); return v;
}
static double now() { LARGE_INTEGER a, b; QueryPerformanceCounter(&a); QueryPerformanceFrequency(&b); return double(a.QuadPart) / double(b.QuadPart); }
static ComPtr<ID3D12Resource> buf(UINT64 n, D3D12_HEAP_TYPE t, D3D12_RESOURCE_FLAGS fl, D3D12_RESOURCE_STATES st) {
  D3D12_HEAP_PROPERTIES hp = {t}; D3D12_RESOURCE_DESC d = {}; d.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER; d.Width = (n + 255) & ~255ull; if (!d.Width) d.Width = 256;
  d.Height = d.DepthOrArraySize = d.MipLevels = 1; d.SampleDesc.Count = 1; d.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR; d.Flags = fl;
  ComPtr<ID3D12Resource> r; CK(dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &d, st, nullptr, IID_PPV_ARGS(&r))); return r;
}
int main(int c, char** v) {
  if (c < 3) return 1;
  ComPtr<IDXGIFactory6> fac; CK(CreateDXGIFactory2(0, IID_PPV_ARGS(&fac))); ComPtr<IDXGIAdapter1> ad;
  if (getenv("D3D_WARP")) CK(fac->EnumWarpAdapter(IID_PPV_ARGS(&ad)));   // software device: no GPU needed
  else CK(fac->EnumAdapterByGpuPreference(0, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE, IID_PPV_ARGS(&ad)));
  CK(D3D12CreateDevice(ad.Get(), D3D_FEATURE_LEVEL_12_1, IID_PPV_ARGS(&dev)));
  auto pso = [&](const std::vector<char>& s, ComPtr<ID3D12RootSignature>& rs) {
    CK(dev->CreateRootSignature(0, s.data(), s.size(), IID_PPV_ARGS(&rs))); D3D12_COMPUTE_PIPELINE_STATE_DESC d = {}; d.pRootSignature = rs.Get(); d.CS = {s.data(), s.size()};
    ComPtr<ID3D12PipelineState> p; CK(dev->CreateComputePipelineState(&d, IID_PPV_ARGS(&p))); return p; };
  if (!strcmp(v[1], "--pso")) {
    for (int i = 2; i < c; i++) { auto s = rd(v[i]); ComPtr<ID3D12RootSignature> rs; double t = now(); auto p = pso(s, rs); printf("%8.2f s  %8zu bytes  %s\n", now() - t, s.size(), v[i]); fflush(stdout); }
    return 0;
  }
  if (c < 7) return 1;
  auto s = rd(v[1]); UINT64 no = _strtoui64(v[3], nullptr, 10); UINT X = atoi(v[4]), Y = atoi(v[5]), Z = atoi(v[6]);
  ComPtr<ID3D12RootSignature> rs; double t0 = now(); auto p = pso(s, rs); double t1 = now();
  D3D12_COMMAND_QUEUE_DESC qd = {D3D12_COMMAND_LIST_TYPE_COMPUTE}; ComPtr<ID3D12CommandQueue> q; CK(dev->CreateCommandQueue(&qd, IID_PPV_ARGS(&q)));
  ComPtr<ID3D12CommandAllocator> al; CK(dev->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COMPUTE, IID_PPV_ARGS(&al)));
  ComPtr<ID3D12GraphicsCommandList> cl; CK(dev->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COMPUTE, al.Get(), nullptr, IID_PPV_ARGS(&cl)));
  cl->SetComputeRootSignature(rs.Get()); cl->SetPipelineState(p.Get()); std::vector<ComPtr<ID3D12Resource>> in;
  for (int i = 7; i < c; i++) {
    auto d = rd(v[i]); auto r = buf(d.size(), D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ); void* m; CK(r->Map(0, nullptr, &m)); memcpy(m, d.data(), d.size()); r->Unmap(0, nullptr);
    cl->SetComputeRootShaderResourceView(i - 7, r->GetGPUVirtualAddress()); in.push_back(r);
  }
  auto o = buf(no, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON), rb = buf(no, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
  cl->SetComputeRootUnorderedAccessView(UINT(c - 7), o->GetGPUVirtualAddress()); cl->Dispatch(X, Y, Z);
  D3D12_RESOURCE_BARRIER b = {}; b.Transition = {o.Get(), 0, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE}; cl->ResourceBarrier(1, &b); cl->CopyBufferRegion(rb.Get(), 0, o.Get(), 0, no); CK(cl->Close());
  ID3D12CommandList* L[] = {cl.Get()}; double t2 = now(); q->ExecuteCommandLists(1, L); ComPtr<ID3D12Fence> f; CK(dev->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&f))); CK(q->Signal(f.Get(), 1)); CK(f->SetEventOnCompletion(1, nullptr)); CK(dev->GetDeviceRemovedReason());
  double t3 = now(); void* m; CK(rb->Map(0, nullptr, &m)); FILE* g = fopen(v[2], "wb"); if (!g) return 2; fwrite(m, 1, (size_t)no, g); fclose(g); fprintf(stderr, "pso %.2f s, dispatch %.3f s\n", t1 - t0, t3 - t2); return 0;
}

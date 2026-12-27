// SPDX-FileCopyrightText: 2026 Hayate authors
// SPDX-License-Identifier: Apache-2.0
#include "gpu.h"
#include <dxcapi.h>
Gpu G;
void gpu_fail(HRESULT hr, const char *what) {
  G.check_messages(); HRESULT rr = G.dev ? G.dev->GetDeviceRemovedReason() : S_OK; std::string s = fmt("D3D12 error 0x%08lx in %s", (unsigned long)hr, what);
  if (rr != S_OK) s += fmt(" (device removed, reason 0x%08lx)", (unsigned long)rr); throw Error(s);
}
void Gpu::check_messages() {
  if (!info) return; u64 n = info->GetNumStoredMessages(); static int shown = 0;
  for (u64 i = 0; i < n; i++) { SIZE_T sz = 0; info->GetMessage(i, 0, &sz); std::vector<u8> b(sz); auto *m = (D3D12_MESSAGE *)b.data(); if (FAILED(info->GetMessage(i, m, &sz))) continue;
    if (m->Severity <= D3D12_MESSAGE_SEVERITY_WARNING && shown++ < 60) fprintf(stderr, "[d3d12 %s #%d] %s\n", m->Severity == D3D12_MESSAGE_SEVERITY_WARNING ? "warning" : "ERROR", m->ID, m->pDescription); }
  info->ClearStoredMessages();
}
void Gpu::init(bool dbg, bool warp) { is_warp = warp;
  debug = dbg; UINT ff = 0;
  if (dbg) { Com<ID3D12Debug1> d; if (SUCCEEDED(D3D12GetDebugInterface(IID_PPV_ARGS(&d)))) { d->EnableDebugLayer(); ff = DXGI_CREATE_FACTORY_DEBUG; } else fail("--debug: the D3D12 debug layer is not installed"); }
  if (FAILED(CreateDXGIFactory2(ff, IID_PPV_ARGS(&factory)))) HR(CreateDXGIFactory2(0, IID_PPV_ARGS(&factory)));
  Com<IDXGIAdapter1> a; if (warp) HR(factory->EnumWarpAdapter(IID_PPV_ARGS(&a))); else HR(factory->EnumAdapterByGpuPreference(0, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE, IID_PPV_ARGS(&a))); HR(a.As(&adapter)); DXGI_ADAPTER_DESC1 ad; a->GetDesc1(&ad); name = ad.Description;
  HR(D3D12CreateDevice(a.Get(), D3D_FEATURE_LEVEL_12_1, IID_PPV_ARGS(&dev)));
  if (dbg) { dev.As(&info); if (info) { info->SetMessageCountLimit(100000); } }
  D3D12_FEATURE_DATA_D3D12_OPTIONS5 o5{}; dev->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS5, &o5, sizeof o5); if (o5.RaytracingTier < D3D12_RAYTRACING_TIER_1_1) fail("GPU %s: DXR 1.1 is required", narrow(name).c_str());
  D3D12_FEATURE_DATA_SHADER_MODEL sm{D3D_SHADER_MODEL_6_8}; dev->CheckFeatureSupport(D3D12_FEATURE_SHADER_MODEL, &sm, sizeof sm); if (sm.HighestShaderModel < D3D_SHADER_MODEL_6_8) fail("shader model 6.8 is required");
  D3D12_COMMAND_QUEUE_DESC qd{}; qd.Type = D3D12_COMMAND_LIST_TYPE_COMPUTE; HR(dev->CreateCommandQueue(&qd, IID_PPV_ARGS(&queue))); HR(dev->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence))); ev = CreateEventW(0, 0, 0, 0); queue->GetTimestampFrequency(&freq);
  D3D12_DESCRIPTOR_HEAP_DESC hd{D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, H_COUNT, D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, 0}; HR(dev->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&heap))); inc = dev->GetDescriptorHandleIncrementSize(hd.Type);
  // root signature: 4 constants, frame constants, pass constants, static samplers
  D3D12_ROOT_PARAMETER1 rp[3]{}; rp[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS; rp[0].Constants = {0, 0, 4}; rp[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV; rp[1].Descriptor.ShaderRegister = 1; rp[2].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS; rp[2].Constants = {2, 0, 12};
  D3D12_STATIC_SAMPLER_DESC ss[9]{}; D3D12_TEXTURE_ADDRESS_MODE am[4] = {D3D12_TEXTURE_ADDRESS_MODE_WRAP, D3D12_TEXTURE_ADDRESS_MODE_CLAMP, D3D12_TEXTURE_ADDRESS_MODE_BORDER, D3D12_TEXTURE_ADDRESS_MODE_MIRROR};
  for (int i = 0; i < 9; i++) { ss[i].Filter = i < 4 || i == 8 ? D3D12_FILTER_MIN_MAG_MIP_LINEAR : D3D12_FILTER_MIN_MAG_MIP_POINT; ss[i].AddressU = ss[i].AddressV = ss[i].AddressW = am[i & 3]; if (i == 8) ss[i].AddressV = D3D12_TEXTURE_ADDRESS_MODE_CLAMP; ss[i].BorderColor = D3D12_STATIC_BORDER_COLOR_TRANSPARENT_BLACK; ss[i].MaxLOD = D3D12_FLOAT32_MAX; ss[i].ShaderRegister = i; ss[i].ComparisonFunc = D3D12_COMPARISON_FUNC_NEVER; }
  D3D12_VERSIONED_ROOT_SIGNATURE_DESC rd{}; rd.Version = D3D_ROOT_SIGNATURE_VERSION_1_1; rd.Desc_1_1 = {3, rp, 9, ss, D3D12_ROOT_SIGNATURE_FLAG_CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED};
  Com<ID3DBlob> b, e; HRESULT hr = D3D12SerializeVersionedRootSignature(&rd, &b, &e); if (FAILED(hr)) fail("root signature: %s", e ? (char *)e->GetBufferPointer() : "?"); HR(dev->CreateRootSignature(0, b->GetBufferPointer(), b->GetBufferSize(), IID_PPV_ARGS(&root)));
  D3D12_INDIRECT_ARGUMENT_DESC ia[2]{}; ia[0].Type = D3D12_INDIRECT_ARGUMENT_TYPE_CONSTANT; ia[0].Constant = {0, 0, 2}; ia[1].Type = D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH;
  D3D12_COMMAND_SIGNATURE_DESC cs{}; cs.ByteStride = 12; cs.NumArgumentDescs = 1; cs.pArgumentDescs = ia + 1; HR(dev->CreateCommandSignature(&cs, 0, IID_PPV_ARGS(&sig_dispatch))); cs.ByteStride = 20; cs.NumArgumentDescs = 2; cs.pArgumentDescs = ia; HR(dev->CreateCommandSignature(&cs, root.Get(), IID_PPV_ARGS(&sig_material)));
  stage = upload(96ull << 20, L"staging");
}
Buffer Gpu::buffer(u64 size, const wchar_t *nm, bool uav, D3D12_RESOURCE_STATES state, D3D12_HEAP_TYPE type) {
  Buffer b; b.size = std::max<u64>((size + 15) & ~15ull, 16); D3D12_HEAP_PROPERTIES hp{type}; D3D12_RESOURCE_DESC d{}; d.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER; d.Width = b.size; d.Height = d.DepthOrArraySize = d.MipLevels = 1; d.SampleDesc.Count = 1; d.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
  if (uav) d.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
  HRESULT hr = dev->CreateCommittedResource(&hp, zeroed ? D3D12_HEAP_FLAG_NONE : D3D12_HEAP_FLAG_CREATE_NOT_ZEROED, &d, state, 0, IID_PPV_ARGS(&b.r)); if (FAILED(hr)) { u64 u, g; vram(u, g); fail("cannot allocate %s: %.1f MB (video memory %.0f of %.0f MB in use), error 0x%08lx", narrow(nm).c_str(), size / 1e6, u / 1e6, g / 1e6, (unsigned long)hr); }
  b.r->SetName(nm); if (type == D3D12_HEAP_TYPE_DEFAULT) allocated += b.size; else { D3D12_RANGE none{0, 0}; HR(b.r->Map(0, type == D3D12_HEAP_TYPE_UPLOAD ? &none : nullptr, (void **)&b.map)); } return b;
}
void Gpu::srv_struct(u32 s, const Buffer &b, u32 stride, u64 off) { D3D12_SHADER_RESOURCE_VIEW_DESC d{}; d.ViewDimension = D3D12_SRV_DIMENSION_BUFFER; d.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING; d.Buffer.FirstElement = off / stride; d.Buffer.NumElements = UINT((b.size - off) / stride); d.Buffer.StructureByteStride = stride; dev->CreateShaderResourceView(b.r.Get(), &d, cpu(s)); }
void Gpu::srv_raw(u32 s, const Buffer &b) { D3D12_SHADER_RESOURCE_VIEW_DESC d{}; d.ViewDimension = D3D12_SRV_DIMENSION_BUFFER; d.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING; d.Format = DXGI_FORMAT_R32_TYPELESS; d.Buffer.NumElements = UINT(b.size / 4); d.Buffer.Flags = D3D12_BUFFER_SRV_FLAG_RAW; dev->CreateShaderResourceView(b.r.Get(), &d, cpu(s)); }
void Gpu::uav_struct(u32 s, const Buffer &b, u32 stride) { D3D12_UNORDERED_ACCESS_VIEW_DESC d{}; d.ViewDimension = D3D12_UAV_DIMENSION_BUFFER; d.Buffer.NumElements = UINT(b.size / stride); d.Buffer.StructureByteStride = stride; dev->CreateUnorderedAccessView(b.r.Get(), 0, &d, cpu(s)); }
void Gpu::uav_raw(u32 s, const Buffer &b) { D3D12_UNORDERED_ACCESS_VIEW_DESC d{}; d.ViewDimension = D3D12_UAV_DIMENSION_BUFFER; d.Format = DXGI_FORMAT_R32_TYPELESS; d.Buffer.NumElements = UINT(b.size / 4); d.Buffer.Flags = D3D12_BUFFER_UAV_FLAG_RAW; dev->CreateUnorderedAccessView(b.r.Get(), 0, &d, cpu(s)); }
void Gpu::srv_tlas(u32 s, D3D12_GPU_VIRTUAL_ADDRESS va) { D3D12_SHADER_RESOURCE_VIEW_DESC d{}; d.ViewDimension = D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE; d.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING; d.RaytracingAccelerationStructure.Location = va; dev->CreateShaderResourceView(0, &d, cpu(s)); }
Gpu::List &Gpu::begin() {
  List *l = nullptr; for (auto &x : lists) if (x->done != ~0ull && x->done <= fence->GetCompletedValue()) { l = x.get(); break; }
  if (!l) { lists.push_back(std::make_unique<List>()); l = lists.back().get(); HR(dev->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COMPUTE, IID_PPV_ARGS(&l->a))); HR(dev->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COMPUTE, l->a.Get(), 0, IID_PPV_ARGS(&l->c))); HR(l->c->Close()); }
  l->done = ~0ull; HR(l->a->Reset()); HR(l->c->Reset(l->a.Get(), 0)); ID3D12DescriptorHeap *h[] = {heap.Get()}; l->c->SetDescriptorHeaps(1, h); l->c->SetComputeRootSignature(root.Get()); return *l;
}
u64 Gpu::submit(List &l) { HR(l.c->Close()); ID3D12CommandList *c[] = {l.c.Get()}; queue->ExecuteCommandLists(1, c); HR(queue->Signal(fence.Get(), ++fence_value)); l.done = fence_value; if (debug) check_messages(); return fence_value; }
void Gpu::wait(u64 v) { if (fence->GetCompletedValue() < v) { HR(fence->SetEventOnCompletion(v, ev)); if (WaitForSingleObject(ev, is_warp ? 600000 : 30000) != WAIT_OBJECT_0) fail("GPU did not finish within 30 s"); } if (fence->GetCompletedValue() == ~0ull) HR(dev->GetDeviceRemovedReason()); if (debug) check_messages(); }
void Gpu::put_flush() { if (stage_list) { u64 v = submit(*stage_list); stage_list = nullptr; wait(v); } stage_at = 0; }
void Gpu::put(const Buffer &dst, u64 off, const void *src, u64 n) {
  const u8 *p = (const u8 *)src; if (off + n > dst.size) fail("internal: upload past the end of a buffer");
  while (n) {
    u64 room = stage.size - stage_at; if (room < 65536) { put_flush(); room = stage.size; } u64 k = std::min(n, room); if (!stage_list) stage_list = &begin(); u8 *d = stage.map + stage_at;
    parallel((i64)k, 4 << 20, [&](i64 a, i64 b) { memcpy(d + a, p + a, b - a); }); stage_list->c->CopyBufferRegion(dst.r.Get(), off, stage.r.Get(), stage_at, k); stage_at = (stage_at + k + 511) & ~511ull; stage_at = std::min(stage_at, stage.size); p += k; off += k; n -= k;
  }
}
void Gpu::put_texture(ID3D12Resource *t, const void *, u32 w, u32 h, u32 bpp, const std::function<void(u32, u8 *)> &row) {
  u32 pitch = (w * bpp + 255) & ~255u; D3D12_RESOURCE_DESC d = t->GetDesc(); u32 y = 0;
  while (y < h) {
    u64 room = stage.size - stage_at; u32 k = (u32)std::min<u64>(h - y, room / pitch); if (!k) { put_flush(); continue; } if (!stage_list) stage_list = &begin(); u8 *q = stage.map + stage_at;
    parallel(k, 64, [&](i64 a, i64 b) { for (i64 i = a; i < b; i++) row(y + (u32)i, q + i * pitch); });
    D3D12_TEXTURE_COPY_LOCATION s{}, o{}; s.pResource = stage.r.Get(); s.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT; s.PlacedFootprint = {stage_at, {d.Format, w, k, 1, pitch}}; o.pResource = t; o.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX; stage_list->c->CopyTextureRegion(&o, 0, y, 0, &s, 0);
    stage_at = std::min((stage_at + u64(k) * pitch + 511) & ~511ull, stage.size); y += k;
  }
}
// Fills w x h x d texels: p (sw x sh x sd texels) and zeros around it
void Gpu::put_texture3d(ID3D12Resource *t, u32 w, u32 h, u32 d, u32 bpp, const u8 *p, u32 sw, u32 sh, u32 sd) {
  u32 pitch = (w * bpp + 255) & ~255u; D3D12_RESOURCE_DESC q = t->GetDesc(); u32 y = 0; const u32 rows = h * d;      // rows of all slices; whole slices or a part of one at a time
  while (y < rows) {
    u64 room = stage.size - stage_at; u32 k = (u32)std::min<u64>(rows - y, room / pitch), at = y % h; if (!k) { put_flush(); continue; } if (at || k < h) k = std::min(k, h - at); else k -= k % h; if (!stage_list) stage_list = &begin(); u8 *o = stage.map + stage_at;
    parallel(k, 64, [&](i64 a, i64 b) { for (i64 i = a; i < b; i++) { u32 r = (y + (u32)i) % h, s = (y + (u32)i) / h; u8 *e = o + i * pitch; if (r < sh && s < sd) { memcpy(e, p + (u64(s) * sh + r) * sw * bpp, u64(sw) * bpp); if (w > sw) memset(e + u64(sw) * bpp, 0, u64(w - sw) * bpp); } else memset(e, 0, u64(w) * bpp); } });
    D3D12_TEXTURE_COPY_LOCATION s{}, v{}; const bool part = k < h || at; s.pResource = stage.r.Get(); s.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT; s.PlacedFootprint = {stage_at, {q.Format, w, part ? k : h, part ? 1 : k / h, pitch}}; v.pResource = t; v.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX; stage_list->c->CopyTextureRegion(&v, 0, at, y / h, &s, 0);
    stage_at = std::min((stage_at + u64(k) * pitch + 511) & ~511ull, stage.size); y += k;
  }
}
static DxcCreateInstanceProc dxc_create() { static DxcCreateInstanceProc f = [] {   // next to hayate.exe, put there by build.bat; dxil.dll signs the result
  LoadLibraryW(L"dxil.dll"); HMODULE m = LoadLibraryW(L"dxcompiler.dll"); if (!m) fail("dxcompiler.dll not found: it belongs next to hayate.exe (engine\\build.bat copies it from the Windows SDK)");
  return (DxcCreateInstanceProc)GetProcAddress(m, "DxcCreateInstance"); }(); return f; }
void Gpu::compile(std::vector<Job> &jobs) {
  // The key covers every shared source file, so any edit recompiles. Cached: DXIL and the driver blob.
  u64 base = 7; auto add_dir = [&](const std::string &d) { WIN32_FIND_DATAW f; HANDLE h = FindFirstFileW(widen(d + "/*").c_str(), &f); if (h == INVALID_HANDLE_VALUE) return; std::vector<std::string> n; do { std::string s = narrow(f.cFileName); if (s.ends_with(".hlsli") || s.ends_with(".h")) n.push_back(s); } while (FindNextFileW(h, &f)); FindClose(h); std::sort(n.begin(), n.end()); for (auto &s : n) { std::string t = read_text(d + "/" + s); base = hash64(t.data(), t.size(), base); } };
  add_dir(shader_dir); add_dir(common_dir); make_dirs(cache_dir); std::atomic<int> hit{0}, built{0}; double t0 = now(); std::mutex mx; std::string errors;
  parallel((i64)jobs.size(), 1, [&](i64 a, i64 b) { for (i64 i = a; i < b; i++) {
    Job &j = jobs[i]; std::string src = read_text(shader_dir + "/" + j.file); u64 k = hash64(src.data(), src.size(), base); for (auto &d : j.defs) k = hash64(d.data(), d.size(), k); k = hash64(j.extra_key.data(), j.extra_key.size(), k);
    std::string f = cache_dir + fmt("/%016llx", (unsigned long long)k); std::string dxil, pso; if (exists(f + ".dxil")) dxil = read_text(f + ".dxil"); if (exists(f + ".pso")) pso = read_text(f + ".pso");
    if (dxil.empty()) {
      Com<IDxcUtils> ut; Com<IDxcCompiler3> cc; HR(dxc_create()(CLSID_DxcUtils, IID_PPV_ARGS(&ut))); HR(dxc_create()(CLSID_DxcCompiler, IID_PPV_ARGS(&cc))); Com<IDxcIncludeHandler> inc_; HR(ut->CreateDefaultIncludeHandler(&inc_));
      std::vector<std::wstring> s = {widen(j.file), L"-T", L"cs_6_8", L"-E", L"main", L"-O3", L"-HV", L"2021", L"-enable-16bit-types", L"-Wno-conversion", L"-I", widen(shader_dir), L"-I", widen(common_dir)}; for (auto &d : include_dirs) { s.push_back(L"-I"); s.push_back(widen(d)); } for (auto &d : j.defs) { s.push_back(L"-D"); s.push_back(widen(d)); } if (debug) { s.push_back(L"-Qembed_debug"); s.push_back(L"-Zi"); }
      std::vector<LPCWSTR> ar; for (auto &x : s) ar.push_back(x.c_str()); DxcBuffer sb{src.data(), src.size(), DXC_CP_UTF8}; Com<IDxcResult> r; HR(cc->Compile(&sb, ar.data(), (UINT)ar.size(), inc_.Get(), IID_PPV_ARGS(&r))); HRESULT st; r->GetStatus(&st);
      if (FAILED(st)) { Com<IDxcBlobUtf8> e; r->GetOutput(DXC_OUT_ERRORS, IID_PPV_ARGS(&e), 0); std::lock_guard<std::mutex> l(mx); errors += "--- " + j.label + "\n" + std::string(e ? e->GetStringPointer() : "?", e ? std::min<size_t>(e->GetStringLength(), 3000) : 1) + "\n"; continue; }
      Com<IDxcBlob> o; HR(r->GetOutput(DXC_OUT_OBJECT, IID_PPV_ARGS(&o), 0)); dxil.assign((char *)o->GetBufferPointer(), o->GetBufferSize()); write_file(f + ".dxil", dxil.data(), dxil.size()); pso.clear();
    }
    D3D12_COMPUTE_PIPELINE_STATE_DESC d{}; d.pRootSignature = root.Get(); d.CS = {dxil.data(), dxil.size()}; if (!debug && !pso.empty()) d.CachedPSO = {pso.data(), pso.size()};
    HRESULT hr = dev->CreateComputePipelineState(&d, IID_PPV_ARGS(j.out->ReleaseAndGetAddressOf())); if (SUCCEEDED(hr) && d.CachedPSO.pCachedBlob) hit++;
    if (FAILED(hr) && d.CachedPSO.pCachedBlob) { d.CachedPSO = {}; pso.clear(); hr = dev->CreateComputePipelineState(&d, IID_PPV_ARGS(j.out->ReleaseAndGetAddressOf())); }
    if (FAILED(hr)) { std::lock_guard<std::mutex> l(mx); errors += "--- " + j.label + fmt(": pipeline creation failed 0x%08lx\n", (unsigned long)hr); continue; }
    if (pso.empty()) { built++; if (!debug) { Com<ID3DBlob> cb; if (SUCCEEDED((*j.out)->GetCachedBlob(&cb))) write_file(f + ".pso", cb->GetBufferPointer(), cb->GetBufferSize()); } } } });
  if (debug) check_messages(); if (!errors.empty()) fail("shader compilation failed:\n%.3500s", errors.c_str()); LOG("[pso] %zu pipelines, %d from the cache, %d built, %.2f s", jobs.size(), hit.load(), built.load(), now() - t0);
}

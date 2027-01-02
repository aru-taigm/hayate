// SPDX-FileCopyrightText: 2026 Hayate authors
// SPDX-License-Identifier: Apache-2.0
// Wavefront path tracer: frame uploads, the bounce loop, output.
#pragma once
#include "scene.h"
#include <condition_variable>
#include <deque>
#include <functional>
#include <future>
#include <mutex>
namespace hydn { class Denoiser; }
void write_exr(const std::string &path, int w, int h, const u16 *half, int stride, bool zip, bool alpha, const u16 *shadow = nullptr);
struct Renderer {
  enum { T_ACCEL, T_PREPARE, T_TRACE, T_SORT, T_SHADE, T_SHADOW, T_SEMI, T_FILL, T_WALK, T_VOLUME, T_N, NQ = 16384, NOUT = 3 };
  Options &o; Scene &S; int full_w = 0, full_h = 0, w = 0, h = 0, x0 = 0, y0 = 0; u32 per_pixel = 1, nslots = 0, cap_inst = 0; int batch = 2;
  struct Layer { std::string name, format; u64 off; u32 bpp; int channels; }; std::vector<Layer> layers; u64 out_size = 0;
  Buffer instattr, alphab, catchb, tdesc3, tlas3, selfb, sss, walkq, vstack, vrec, volq, lamps, ray, path, hit, key, queue, sorted, count, hist, args, shadow, squeue, squeue2, shit, film, aov, out[2], rb_out[NOUT], rb_count, rb_time, inst, xprev, xnext, tdesc, tdesc2, tlas, tlas2, tscratch, cam, vals, cache, missq, missn, rb_missn, instkey, matkey, groupbuf, params; std::vector<double> fill_time; std::vector<u32> cstat; u64 tscratch_step = 0; Com<ID3D12QueryHeap> qh; u32 nq = 0; int qtag[NQ]; double pass_time[T_N] = {}; std::vector<double> mat_time;
  Com<ID3D12PipelineState> p_clear, p_prepare, p_args, p_trace, p_scatter, p_scatter2, p_miss, p_shadow, p_resolve, p_adapt, p_walk, p_volume, p_volume2, p_shadow2; Buffer adapt, ahist, rb_ahist; std::vector<Com<ID3D12PipelineState>> p_group, p_semi, p_fill;
  struct GridJob { u32 rec, cells; std::vector<std::pair<u32, u32>> voxels; };   // a coarse grid to compute; the grids that its material reads and how many voxels they have
  struct Slot { Buffer up; u64 at = 0, done = 0, cb_at = 0; struct Copy { ID3D12Resource *dst; u64 off, src, n; }; std::vector<Copy> copies; std::vector<GridJob> grids; u32 ninst = 0; u64 cb_again = 0; int cur = 0; FrameCB cb; } slots[2]; int islot = 0, iout = 0, last_frame = -1000000, last_id = -1, next_loaded = -1, frames = 0; double total = 0, adapt_k = 0; float adapt_ratio = .05f; std::thread writer[NOUT]; std::exception_ptr werr;
  Renderer(Options &op, Scene &s);
  u64 motion_size(const FrameData &d); void motion_data(const FrameData &d, u8 *o, std::vector<float> &box); void motion_boxes(const FrameData::Dyn &y, float *o); Buffer mbuf;
  void grids(const FrameData &d, std::vector<VGrid> &g, std::vector<u32> &at, std::vector<GridJob> &todo); void grid_textures(const FrameData &d); std::vector<GridRec> grid_rec; std::vector<Com<ID3D12Resource>> grid_tex; std::vector<std::array<u32, 3>> grid_size; Buffer grid_buf; u64 grid_rev = 0; Buffer vgrid, vginst, vgcell, vgtmp; Com<ID3D12PipelineState> p_grid; u64 grid_key = 0;   // volumes that vary in space
  void init(); void upload(FrameData &d, FrameData *next, Slot &s); void light_tree_root(FrameCB &c, FrameData &d); void accel(ID3D12GraphicsCommandList4 *c, FrameData &d, Slot &s); void iteration(ID3D12GraphicsCommandList4 *c); void ask_samples(int frame, const std::function<void(ID3D12GraphicsCommandList4 *)> &bind); void render(FrameData &d, FrameData *next, const std::function<void()> &started = {}); bool prepare_ahead(FrameData &d, FrameData *next); FrameData *ready = nullptr; u32 uploads = 0; void stamp(ID3D12GraphicsCommandList4 *c, int what); void collect(); void wait_writer(int k); u64 layer_at(const char *n) const; void write(int k, FrameData &d, const FrameCB &c); void finish();
  void world_to_pixel(const FrameCB &c, double M[4][4]) const; void pixel_to_place(const FrameCB &c, float p[4]) const; std::string lens_json(const FrameCB &c) const;
  // denoising runs in its own thread and queue while the next frame is traced; at most two frames wait in out[]
  struct DnJob { int k; FrameCB cb; }; std::unique_ptr<hydn::Denoiser> dn, dn_shadow /* the shadow on the catchers, on its own */; std::map<int, std::vector<u16>> shadows; Com<ID3D12CommandQueue> dn_queue; std::thread dn_thread; std::mutex dn_m; std::condition_variable dn_cv; std::deque<DnJob> dn_jobs; bool dn_busy[2] = {}, dn_end = false; double dn_time = 0, dn_wait = 0; std::deque<std::future<void>> dn_files;
  std::map<int, std::vector<u16>> alphas; std::condition_variable alpha_cv;      // the denoiser only knows colours: the alpha channel of a frame waits here for its picture
  void dn_init(); void dn_loop(); int out_buffer(); ~Renderer();
};

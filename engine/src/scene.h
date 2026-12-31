// SPDX-FileCopyrightText: 2026 Hayate authors
// SPDX-License-Identifier: Apache-2.0
// Package on the GPU: geometry, images, environment, materials, acceleration structures.
#pragma once
#include "gpu.h"
#include "mesh.h"
#include <array>
#include <cfloat>
struct Options {
  std::string pkg, mat, out, aov; int f0 = 1, f1 = 1, spp = 64, w = 0, h = 0, seed = 0, spf_offset = -1, omm_level = 5, batch_ms = 120, slots = 0, max_iter = 1 << 20; float widen = -1; int cache_mb = 512; bool share = true; float serial = -1; float cache_q1 = .7f, cache_q2 = .04f, cache_p1 = .5f, cache_p2 = .02f; bool cache_moving = true; bool crop = false, stats = false, stats_mat = false, debug = false, warp = false, omm = true, consume = false, clay = false, no_cutout = false, zip = true, aov_on = false, rtpso = false;
  float cl = 0, cr = 1, cb = 0, ct = 1; bool dn_overlap = false; int amin = 0, amax = 0; std::string denoise = "none", oidn_dir; std::vector<std::string> dn_set; int window = -1; double wait = 600;
};
struct Material { std::string name, file; std::vector<std::string> attrs, uvs, tangents; u32 flags = 0; float glow = 0; int glow_sides = 0; bool emissive = false, thin = false, uses_ao = false, uses_bevel = false, sss = false, sss_exit = false, volume = false, volume_by_ray = false, vary = false, vary_own = false, vary_exact = false, vary_generated = false, used = false, cut_static = true; int cache_words = 0; float cost = 0; u32 vary_flags = 0; std::vector<int> grids; std::vector<int> values; std::vector<std::string> cut_streams; std::vector<int> cut_images, images; int nclosures = 0; };
struct Moved { std::vector<float> pos; std::vector<int16_t> nrm; std::map<std::string, std::vector<u8>> streams; std::vector<std::vector<float>> steps; std::vector<std::vector<int16_t>> step_nrm; };   // a mesh after its vertices were displaced, and streams that Blender does not have
struct Stream { u64 src = 0; u32 off = ST_NONE, kind = 0, bytes = 0; };
struct Grids { bool object_space = false; std::vector<std::vector<u8>> own; float tex[6]; struct Block { int name; u32 dims[3], bytes; bool color, alpha; float m[12]; DXGI_FORMAT format; const u8 *data; }; std::vector<Block> blocks; };   // of a mesh that stands for a volume; name -1: where it is filled
struct Mesh {
  u32 kind = 0, split = 0, quads = 0;      // curves and points: HY_KIND_*, log2(boxes per segment), quads per segment of a ribbon
  u32 stride() const { return kind ? 16 : 12; } u64 nbox() const { return u64(nt) << split; }
  std::unique_ptr<Grids> grids; int grid_slot = -1;
  std::string name; u32 nv = 0, nt = 0; bool dynamic = false, cut = false, semi = false, opaque = true, local = false, volume = false, surface = false, through = false; std::vector<int> mats; std::vector<u32> first_stream; std::map<std::string, Stream> streams; u32 geo = 0; u32 pos[3] = {ST_NONE, ST_NONE, ST_NONE};
  std::unique_ptr<MeshMove> move; std::vector<std::string> derived;   // streams made by the engine: position and normal before displacement, tangents after it
  D3D12_GPU_VIRTUAL_ADDRESS blas = 0; Buffer blas_dyn; u64 scratch = 0, update_scratch = 0; Buffer omm, omm_index, boxes, box_blas; struct Glow { u32 v[3]; float strength; int sides; }; std::vector<Glow> glow; std::vector<float> glow_pos; double glow_all[12]; float glow_at[12]; bool glow_known = false;   // triangles that Cycles counts among the lights, see light_tree_root()
  float bounds[6] = {}, tex[6] = {}; bool has_tex = false, vary = false; void set_bounds(const float *p); int age = 0; u64 blas_size = 0;
};
struct Camera { std::vector<float> steps; float vp[4], clip[2], focus, aperture, rotation, ratio; int blades; float center[12]; u32 type = 0; float lens[8] = {}, zoom[2] = {1, 1}; };      // type and lens: see lens.hlsli
struct FrameData {
  int frame = 0; Json j; std::unique_ptr<MappedFile> bin; std::string base; Camera cam; u32 ninst = 0; struct Dyn { u32 mesh; std::unique_ptr<Grids> grids; const u8 *pos, *nrm, *dnrm = nullptr; std::vector<std::pair<std::string, const u8 *>> tan /* and attributes that change with the shape */; std::unique_ptr<Moved> moved; std::vector<std::pair<const u8 *, const u8 *>> steps; };   // steps: positions and normals over the shutter, empty if the mesh keeps its shape
  const u8 *instattr = nullptr;   // float4 [instances][Scene::ninstattr]
  struct Mover { u32 inst, steps; const float *tfm; }; std::vector<Mover> movers;   // instances whose transform changes while the shutter is open
  std::vector<Dyn> dyn; std::vector<float> values; std::vector<LampRec> lamps; double t_load = 0;
  bool swaps() const { return j.has("images") || j.has("world"); }   // brings pictures or a sky of its own
};
void motion_inputs(D3D12_RAYTRACING_GEOMETRY_DESC &g, D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS &in, u32 n, D3D12_GPU_VIRTUAL_ADDRESS at);
double inst_record(const u8 *q, InstRec &r); void frame_camera(FrameCB &c, const Camera &cam);
struct Image { Com<ID3D12Resource> tex; UINT map = 0; u32 flags = 0; int used = 0; };
struct Scene {
  Options &o; Json j; std::vector<Material> mats; struct Group { std::string file; std::vector<int> mats; bool shared = false, cached = false, emissive = false, bevel = false, rt = false; int table = 0; }; std::vector<Group> groups; std::vector<Mesh> meshes; std::map<std::string, std::vector<float>> fixed_rgb; struct Value { std::string key; float def; }; std::vector<Value> values;
  std::vector<Buffer> geo, blas_heaps; std::vector<Com<ID3D12Resource>> textures; Buffer img_info, env_cdf, bind, stream, matflag, mesh_buf, sobol, filter; Com<ID3D12Resource> env_tex, env_hor; std::vector<Com<ID3D12Resource>> sky_tex; Buffer skies; std::vector<MeshRec> mesh_rec;
  std::vector<std::string> grid_names; u32 ngridmesh = 0; std::unique_ptr<Grids> read_grids(const Json &x, const std::string &who, const std::function<const u8 *(u64, u64)> &at);
  u32 ninstattr = 0;   // Attribute nodes of the types object, instancer and view layer: values per instance
  FrameCB cb{}; bool has_lamps = false, has_glow = false, has_semi = false, has_cut = false, need_noomm = false, rayvis = false, alpha = false, clear = false, catcher = false /* shadow catchers */, catch_apart = false, env_differ = false; float clear_glass = -1, rolling = -1; bool shutter = false; std::string mat_dir; u64 mem_geo = 0, mem_tex = 0, mem_blas = 0, mem_omm = 0; u64 tris = 0, hairs = 0;
  Buffer dyn_scratch, tlas_scratch, tlas, tlas_noomm, local_tlas, local_desc; u64 tlas_size = 0; u32 max_inst = 0; std::vector<u32> local_list; u64 local_rs = 0, local_ss = 0;
  std::vector<std::string> common_defs(bool frame = true); bool motion = false, has_sss = false, has_volume = false, has_vary = false; Buffer box_blas; std::vector<D3D12_RAYTRACING_INSTANCE_DESC> local_de; void build_motion(); const u32 *index_of(u32 mesh); bool has_hair = false; void hair_boxes(u32 mesh, const std::vector<const float *> &keys, float *o, float *bounds); void build_hair();
  explicit Scene(Options &op) : o(op) {}
  void load(); void load_materials(); void scan_cutout(Material &m, size_t i); void load_meshes(); void upload_geometry(); void load_images(); Image make_image(const Json &x, const u8 *p); void load_world(const Json &w); bool views_differ(const Json &w); void env_rule(); void frame_images(const FrameData &d); void frame_world(const FrameData &d);
  std::vector<u8> img_need; std::vector<u32> img_flags; std::map<std::string, Image> frame_tex; int swapped = 0; bool world_base = true;   // image sequences: the pictures of the last frames
  void tables(); void build_blas(bool cut_pass); void bake_omm(std::vector<u32> &ms); void build_local();
  std::unique_ptr<FrameData> load_frame(int f); void displace_static(); void displace_frame(FrameData &d); std::unique_ptr<Moved> move_mesh(u32 mi, const float *pos, const int16_t *nrm, const float *dnrm, const std::function<const u8 *(const std::string &)> &stream, const FrameData &d); std::vector<Com<ID3D12PipelineState>> p_disp; bool moves = false;
  std::map<std::string, std::unique_ptr<MappedFile>> files; const u8 *file(const std::string &n, u64 off, u64 size);
  D3D12_RAYTRACING_GEOMETRY_DESC geometry(Mesh &m, D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC &t, D3D12_RAYTRACING_GEOMETRY_OMM_LINKAGE_DESC &l);
};

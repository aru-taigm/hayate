// SPDX-FileCopyrightText: 2026 Hayate authors
// SPDX-License-Identifier: Apache-2.0
// Shared between C++ and HLSL: descriptor slots, records, limits.
#ifndef HY_SHARED_H
#define HY_SHARED_H
#ifdef __cplusplus
#include <cstdint>
namespace hy {
typedef uint32_t uint;
struct float2 { float x, y; }; struct float3 { float x, y, z; }; struct float4 { float x, y, z, w; }; struct uint4 { uint x, y, z, w; };
#endif

// fixed slots in the CBV/SRV/UAV heap
#define H_NULL        0
#define H_MESH        1   // StructuredBuffer<MeshRec>
#define H_INST        2   // StructuredBuffer<InstRec>
#define H_BIND        3   // StructuredBuffer<uint2>  (mesh.bind + slot) -> material, first stream
#define H_STREAM      4   // StructuredBuffer<uint2>  offset, kind
#define H_SOBOL       5   // Buffer of uint: 4 dims * 4 bytes * 256
#define H_FILTER      6   // pixel filter inverse CDF (float)
#define H_ENV         7   // equirect texture
#define H_ENVCDF      8   // float: marginal, conditional
#define H_VALUES      9   // per frame material values (float4)
#define H_CAM         10  // decomposed camera steps (float4[4] each)
#define H_TLAS        11
#define H_TLAS_NOOMM  12  // same instances, opacity micromaps ignored (AO sees whole cards, like Cycles)
#define H_XPREV       13  // StructuredBuffer<float3x4 as 3 float4> object->world, previous frame
#define H_XNEXT       14
#define H_MATFLAG     15  // StructuredBuffer<uint> MF_*
#define H_GEO         16  // up to 8 geometry chunks (ByteAddressBuffer)
#define H_GEO_MAX     8
#define H_TLAS_CATCH  24  // only the shadow catchers, see HY_CATCHER in film.hlsli
// UAVs
#define U_RAY         32  // float4[2]: origin,tmin | dir,tmax
#define U_PATH        33  // PathRec
#define U_HIT         34  // HitRec
#define U_KEY         35  // uint: material of the hit
#define U_QUEUE       36  // slots to trace
#define U_SORTED      37  // slots grouped by material
#define U_COUNT       38  // counters, see CNT_*
#define U_HIST        39  // per material counts and offsets
#define U_ARGS        40  // indirect args
#define U_SHADOW      41  // ShadowRec per slot
#define U_SQUEUE      42  // shadow queue
#define U_FILM        43  // float4 per slot and half
#define U_AOV         44  // AovRec per slot
#define U_OUT         45  // resolve output (raw)
#define U_OMM         46  // OMM bake output
#define U_SQUEUE2     47  // semi transparent shadow hits, sorted
#define U_SHIT        48  // shadow semi transparent hit
#define U_STAT        49
#define H_OMMTRI      50  // SRV: triangle list of an OMM bake
#define H_ENVHOR      51  // finer environment strip around the horizon
#define U_CACHE       52  // material cache: buckets of 4 lines of uint4 (tag | age, 3 payload words)
#define U_MISSQ       53  // slots whose material must be evaluated, grouped like U_SORTED
#define U_MISSN       54  // per material: how many; then per material: start of its range; then statistics
#define H_INSTKEY     55  // SRV uint per instance: hash of everything but the position that materials can see; 0 = do not cache (moves)
#define H_MATKEY      56  // SRV uint per material: hash of its animated values
#define H_GROUPS      57  // SRV uint: number of shading groups, first member of each (n + 1), members (materials with the same shader)
#define H_PARAMS      58  // SRV uint: numbers of the shared shaders, offset per material first (params.bin)
#define U_ADAPT       59  // adaptive sampling: 4 planes of one float per pixel
#define U_AHIST       60  // histogram of the wanted number of samples (log scale), then two sums, see adapt.hlsl
#define H_LAMPS       61  // StructuredBuffer<LampRec>, only with lamps
#define H_DPOS        62  // displacement: vertex positions before it (raw float3)
#define H_DLIST       63  // displacement: DispVertex
#define U_DOUT        (H_LOCAL + 40000)   // displacement: float3 per entry of H_DLIST
#define H_DINST       (U_DOUT + 1)        // displacement: the instance the mesh is evaluated on
#define H_DVALUES     (U_DOUT + 2)
#define H_MOTION      (U_DOUT + 3)        // steps of what moves while the shutter is open, see motion.hlsli
#define H_INSTATTR    (U_DOUT + 4)        // float4 per instance and Attribute node name (object, instancer, view layer)
#define H_WORLDS      (U_DOUT + 5)        // SkyRec: what the kinds of rays see of the world where that differs, see sky_kind()
#define H_WORLDTEX    (U_DOUT + 6)        // two textures for each entry
#define U_SSS         (U_DOUT + 40)       // SssRec per slot, only with subsurface scattering
#define U_WALKQ       (U_DOUT + 41)       // slots whose path is inside an object
#define U_VSTACK      (U_DOUT + 42)       // uint4[2] per ray (3 ranges of nslots): the volumes around its start, see vol.hlsli
#define U_VREC        (U_DOUT + 43)       // VolRec per slot
#define H_VGRID       (U_DOUT + 44)       // VGrid per instance and material slot, only with volumes that vary in space
#define H_VGINST      (U_DOUT + 45)       // uint per instance: its first VGrid, one for each material slot of the mesh; 0xffffffff: nothing in it varies
#define H_VGCELL      (U_DOUT + 46)       // float4 per cell: mean of the extinction, how far it can be from it (0: nothing there)
#define U_VGCELL      (U_DOUT + 47)
#define U_VGTMP       (U_DOUT + 48)
#define U_VOLQ        (U_DOUT + 50)       // rays that pass through a volume: slots of paths, later entries of U_SHADOW
#define SEES_SELF     0x80000000u         // sign of tmin of a shadow ray that is meant to hit the triangle it starts on
#define U_SELF        (U_DOUT + 51)       // uint2 per slot: instance and triangle (or curve) the ray starts on
#define U_ALPHA       (U_DOUT + 52)       // float per slot: how much of the background its samples have seen, only with HY_ALPHA
#define U_CATCH       (U_DOUT + 53)       // CATCH_N float4 per slot, only with HY_CATCHER, see film.hlsli
#define U_BACK        (U_DOUT + 54)       // 4 buffers that the denoiser keeps of the frame before, see hydn::Kept; only with adaptive sampling
#define H_GRID        (U_DOUT + 49)       // GridRec of the meshes that stand for volumes with grids
#define H_IMAGES      64
#define H_IMAGES_MAX  4096
#define H_LOCAL       (H_IMAGES + H_IMAGES_MAX)   // one TLAS per mesh (object space), for bevel / local AO
#define H_COUNT       65536
#define H_GRIDTEX     (H_COUNT - 1024)    // their 3D textures

// counters (uint index in U_COUNT)
#define CNT_ACTIVE    0   // size of U_QUEUE
#define CNT_SHADOW    1   // size of U_SQUEUE
#define CNT_LEFT      2   // slots that still have work after this iteration
#define CNT_SEMI      3   // shadow rays that stopped at a semi transparent surface
#define CNT_RAYS      4   // totals for the statistics
#define CNT_SRAYS     5
#define CNT_ITER      6
#define CNT_BAD       7   // non finite contributions dropped
#define CNT_TRACED    8   // size of the queue the trace pass worked on
#define CNT_LOOK      9   // material cache: hits on cacheable materials
#define CNT_FILL      10  // of those evaluated in full
#define CNT_WALK      11  // size of U_WALKQ
#define CNT_VOLQ      12  // size of U_VOLQ
#define CNT_VSFULL    13  // 1 if a ray went into more overlapping volumes than VS_N (8): the others are left out (Cycles: a stack of 32)
// U_KEY per slot: material of the hit between trace and shade, otherwise one of these
#define KEY_DEAD  0xffffffffu   // path ended, start the next sample
#define KEY_LIVE  0xfffffffeu   // has a ray to trace
#define KEY_LIVE_STOP 0xfffffffdu   // the same, but Russian roulette already ended the path: only the sky or an emitter still counts
#define QUEUE_STOP 0x80000000u   // the same as a bit in U_QUEUE
#define KEY_DONE  0xfffffff0u   // pixel finished
#define KEY_DIRECT 0x10000000u  // bit of the key of a hit: cacheable material on an instance that is not cached, goes straight to the miss queue
#define KEY_NOWAIT 0x40000000u  // bit cleared: a shadow ray goes on in the next iteration, the slot has to wait
#define KEY_NOWAIT2 0x20000000u // the same for the shadow ray of a volume
#define CNT_N         16

// indirect args layout (bytes in U_ARGS)
#define ARG_PREPARE   0
#define ARG_TRACE     16
#define ARG_SHADOW    32
#define ARG_SCATTER   48
#define ARG_SEMI      64
#define ARG_WALK      80
#define ARG_VOLQ      96
#define ARG_MAT       256  // per key: offset, count, x, y, z  (20 bytes)

// MeshRec.flags
#define MESH_DYNAMIC  1
// MeshRec.kind, ShadeCtx.kind
#define HY_KIND_RIBBON 1
#define HY_KIND_THICK  2
#define HY_KIND_LINEAR 3
#define HY_KIND_POINT  4
#define HIT_BOXES      1   // contribution to the hit group index of an instance: its boxes are pieces of curves (else: the way of something that moves)
// H_MATFLAG
#define MF_CUTOUT      1   // binary alpha, resolved in traversal (hy_cutout)
#define MF_SEMI        2   // non binary transparency: shadow rays evaluate the material
#define MF_EMISSIVE    4
#define MF_CACHE       16  // surface values may come from the material cache
#define MF_NOTSHADOW   8   // transparent shadows disabled: opaque for shadow rays
#define MF_VOLUME      32  // has a volume
#define MF_NOSURF      64  // only a volume: rays go through
#define MF_VARY        128 // the volume varies in space: see VGrid
#define VOLUME_MASK    128 // bit of the instance mask: some material has a volume. The others are HY_VIS_*

#define INST_HOLDOUT   256 // bit of InstRec.hidden: cuts a hole into the picture
#define INST_CATCHER   512 // the same: shadow catcher

// stream kinds: components | (fmt << 4) | (domain << 8)
#define ST_F32     0
#define ST_SN16    1
#define ST_U8N     2
#define ST_POINT   0
#define ST_CORNER  1
#define ST_TRI     2
#define ST_NONE    0xffffffffu

struct MeshRec {
  uint geo;        // geometry chunk
  uint pos, idx, mat, nrm, island;   // byte offsets, 0xffffffff = absent
  uint bind;       // first entry in H_BIND
  uint flags;
  uint pos_prev, pos_next;
  uint nslots;
  uint kind;       // 0: triangles, else HY_KIND_* | log2(boxes per segment) << 4 | quads per segment of a ribbon << 8
};
struct DispVertex { float3 n; uint corner; };   // normal to evaluate with, triangle * 3 + corner
struct InstRec {
  float4 o2w[3];
  float4 w2o[3];
  float4 color;
  uint mesh, hidden;   /* hidden: HY_VIS_* of the rays that do not see it | INST_HOLDOUT */
  float random;
  uint pad;     /* particle index of a particle instance, else 0 */
};
struct PathRec {
  float3 thr; float mis_pdf;
  float min_pdf; float dP; float dD; uint b0;   // b0: bounce | diffuse<<8 | glossy<<16 | transmission<<24
  uint b1;                                      // transparent | vis<<8 | flags<<16
  uint sample;                                  // samples started on this slot; the running one is sample-1
  uint fthr;                                    // feature throughput, r11g11b10 float
  uint goal;                                    // number of samples this slot takes | env_pick() of the last bounce << 24
};
struct SssRec { float3 N; float aniso; float3 radius; uint flags; float3 albedo; uint pad; };   // a path below a surface: normal there, mean free path and colour. The way in is in U_RAY
#define SSS_DISK 1u      // Burley's profile, else a random walk
#define SSS_LEGACY 2u    // fitted coefficients of the older random walks
#define SSS_BACK 4u      // entered through the back of a face
struct VolRec { float prob; uint state; };   // Russian roulette of the segment (-1: stopped); volume bounces | parts of the ray that are done << 8
struct VGrid { float3 lo; uint first; float3 inv; uint dims; float3 gs; uint entry; float3 gl; uint flags; uint grids, mat, pad[2]; };   // coarse grid over the box of a mesh in object space: cell = (P - lo) * inv, 8 bits per dimension; Generated = P * gs - gl; instance << 8 | slot
#define VG_SCATTERS 1u
#define VG_EMITS    2u
#define VG_BY_RAY   4u
#define VG_VARIES   16u      // not set: this material of the mesh is the same everywhere or has no volume
#define VG_EXACT    8u       // the extinction is the value of one grid times a number
struct GridRec { float4 m[3]; float3 dims; uint tex; };    // object space -> texture coordinates; voxels, number of the texture | GRID_*, 0: there is no such grid. See grids.hlsli
#define GRID_ON           0x80000000u
#define GRID_COLOR        0x40000000u
#define GRID_ALPHA        0x20000000u     // a colour that was multiplied with its alpha
#define GRID_OBJECT_SPACE 0x10000000u     // the density does not depend on the scale of the object
struct SkyRec { float3 sun_bottom; uint tex; float3 sun_top; uint hor; };   // textures: 0 none, else descriptor
struct HitRec { float t, u, v; uint inst, prim; };
struct ShadowRec { float3 P; float tmin; float3 D; uint tbounce; float3 L; uint pad; };
// LampRec.flags
#define LF_TYPE      7u
#define LAMP_POINT   0u
#define LAMP_SPOT    1u
#define LAMP_AREA    2u
#define LAMP_SUN     3u
#define LF_SPHERE    8u
#define LF_ELLIPSE   16u
#define LF_MIS       32u
#define LF_SHADOW    64u
#define LF_CAMERA    128u     // visibility to the kinds of rays
#define LF_DIFFUSE   256u
#define LF_GLOSSY    512u
#define LF_TRANSMIT  1024u
#define LF_VOLUME    2048u
#define LF_CATCHER   4096u    // shines on shadow catchers in the picture without other objects
#define HY_MAX_LAMPS 256
struct LampRec {
  float3 co; uint flags;
  float3 ax; float len_u;       // area: unit axes and size. spot: rows of the world -> lamp matrix
  float3 ay; float len_v;
  float3 az; float radius;      // sun: half the angle
  float3 dir; uint max_bounces; // unit, where the lamp shines
  float3 strength; float weight;// radiance with the lamp's normalisation; weight for choosing a lamp
  float p0, p1, p2, p3;         // spot: cos half angle, blend, half angle of the bounding cone, 1 - cos of it. area: tan half spread, normalisation, 1 / area. sun: 1 - cos
};
struct AovRec {
  float3 albedo; uint obj;
  float3 normal; uint votes;       // votes: majority counter
  float3 pos; float n;             // sum over the samples on obj
  uint inst, prim; float u, v;     // representative hit
};
struct FrameCB {
  uint w, h, full_w, full_h;
  float crop_x, crop_y; uint spp, sample_base;     // crop offset in pixels from the top left
  uint nslots, slots_per_pixel, nmat, seed;
  float4 viewplane;                                 // l r b t
  float cam_near, cam_far, focus, aperture;
  float blade_rot, blade_ratio; uint blades, cam_steps;
  uint max_bounce, max_diffuse, max_glossy, max_transmission;
  uint max_transparent; float clamp_direct, clamp_indirect; uint light_flags;   // 1 env, 2 sun, 4 horizon strip, 8 lamps, 16 MIS weights of the map as in Cycles, 32 the world depends on the kind of ray, 64 Cycles picks lamps without its light tree, 128 meshes are among its lights, 256 MIS weight of the sun as in Cycles, 512 more lamps than tree_prob() knows well, see Renderer
  float3 sun_dir; float sun_radius;
  float3 sun_bottom; float sun_limb;
  float3 sun_top; float sun_horizon;
  float sun_one_minus_cos, sun_pdf; uint env_w, env_h;    // CDF size
  uint env_tex_w, env_tex_h, frame, flags;
  float light_threshold_inv, widen_scale; uint has_semi, filter_n;
  float hor_min, hor_max; uint nlamp; float env_share;  // elevation range of the horizon strip; how often Cycles samples the map when it samples the world
  float4 w2c[3];                                    // world -> camera, +Z forward, shutter centre
  float4 cam_pos;
  uint cache_buckets; float cache_p1, cache_p2, cache_q1;   // refresh probability (camera hits, later hits), cell size in pixels
  float cache_q2; uint cache_age; float env_mis, env_energy;   // env_mis: factor of the map's pdf in the MIS weights, see Scene::init; cell size after a bounce / width of the lobe; running frame number
  // all lamps but suns as one node of Cycles' light tree: box, cone of the directions they shine in (axis, half angle, how far beyond it), power; see env_pick()
  float3 lt_min; float lt_energy; float3 lt_max; float lt_o; float3 lt_axis; float lt_e; uint lt_count, ninstattr, world_volume, max_volume;   // material that fills the world or ST_NONE
  float clear_alpha2; uint cam_type; float zoom_open, zoom_close;   // glass up to this roughness (alpha squared) counts as a hole in the picture, < 0: none does. cam_type and lens: see lens.hlsli
  float4 lens_a, lens_b;                            // zoom: size of the view plane when the shutter opens and closes, 1 in the middle
  float rolling; uint _q0, _q1, _q2;                // rolling shutter: how long one line of the picture sees, of the time of the whole picture
};
#define FF_AOV        1
#define FF_NO_CUTOUT  2
#define FF_PIXEL_ORDER_LINEAR 4
#define FF_RAYVIS     8   // some objects are hidden from some kinds of rays (instance mask = HY_VIS_* bits that see it)
#define FF_SHUTTER    32  // the shutter opens and closes gradually: its table lies behind the pixel filter
#define FF_ROLLING    64
#define SHUTTER_N     256
#define FF_CLEAR      16  // the background is left out of the picture
#define FF_CATCH_PASS 128 // second pass over the samples that reached a shadow catcher: only the catchers are there
#define FF_CATCH_OVER 256 // what the catchers hide is put behind their shadow
#define FF_CATCH_APART 512 // the shadow stays out of the picture, it gets a layer of its own
struct PassCB { uint a, b, c, d; };
#ifdef __cplusplus
}
#endif
#endif

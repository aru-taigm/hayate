# How Hayate works

Goal: the same picture as Cycles, measured, in a fraction of the time, for animations. Two rules follow from that:
- Every node, closure and sampling rule follows the Cycles 5.2 kernel, and tests compare it with Cycles.
- What is not supported stops the render with a message that names the object or node. It is never approximated silently.

## Where the speed comes from
1. **One compute shader per material.** Cycles interprets the node graph at run time. Hayate translates each graph to HLSL, removes what cannot influence the picture, shares common subexpressions and compiles the rest. Materials that differ
   only in numbers share a shader. Expensive shaders do not overlap on the GPU, because they would evict each other from the instruction cache.
2. **Hardware ray tracing with opacity micromaps.** Leaf cutouts are baked into micromaps, so most alpha tests never reach a shader.
3. **A wavefront path tracer sorted by material** (D3D12, inline RayQuery, ExecuteIndirect), with next event estimation and MIS as in Cycles.
4. **A material cache.** The part of a material that does not depend on the ray (colours, roughness, bumped normal, AO and bevel results) is kept in a hash table over world space, with cells of about .7 pixel. Half of the camera hits are evaluated anew
   every time, so fine detail stays. The tag of an entry holds the material number, and the entry carries a checksum: two shaders may write the same line at the same time, and a mixture of both must not be used.
   `--no-cache` switches it off. Measured against renders without cache, the mean colour is the same within .05 %.
5. **A denoiser that looks at past and future frames.** Frame n is built from the raw samples of frames n-4 .. n+4, moved along with the camera and the surfaces, then OpenImageDenoise runs, then a short temporal average. It needs fewer samples for the
   same error, and flickers less. The samples of neighbouring frames are never the same ones.
6. **Overlap.** Blender exports the next frames, the engine uploads the next frame and writes the last one while the GPU renders.

**Samples where they help** (`--adaptive`, off by default). Noise before the denoiser says little about noise after it: a smooth wall may be noisy and still come out clean. So the engine takes two halves of the frame before, each denoised alone; where they differ,
noise was left. That difference, moved along with the camera and the objects, gives every pixel its share after the first 1/4 of the samples, up to 4 times the mean. Pixels that the frame before did not show use their raw noise times the usual ratio of both.
A pixel's own samples never decide its number, otherwise the picture gets darker. The temporal denoiser weighs neighbour frames by their number of samples. Error and flicker on a screen, `--spp 64 --adaptive` against 128 everywhere, RTX 4060 Laptop:

| clip | time per frame | error | flicker |
|---|---|---|---|
| 60 small lamps | 1.69 times faster | .79 | .77 |
| leaves with cut-outs | 1.33 | .90 | .89 |
| glowing panels | 1.47 | .95 | .90 |
| moving hair | 1.16 | .98 | .98 |
| moving objects | 1.34 | 1.04 | 1.04 |
| alley with stairs, 1080 x 1920, two places | 1.33 and 1.55 | 1.04 | 1.04 |
| fog | 1.56 | 1.08 | 1.09 |

These are means over the picture. Noise is moved, not only removed: quiet places get up to about 2 to 3 times (one tile of 32 x 32 pixels in the lamps clip: 5 times) the small error they had. In fog there is no gain over about 80 samples everywhere (interpolated). Not measured with `--denoise oidn` or `none`.

The denoiser needs neighbours. A single still therefore costs as much as nine or more frames with `--denoise temporal`; use `--denoise oidn` there. The first and last two frames of a sequence have neighbours on one side only and are a little noisier.

## Architecture
Blender (export/, python) --package--> compiler/ (python: node graphs -> HLSL) --> engine/hayate.exe (C++20, D3D12+DXR 1.2 compute wavefront) --> denoise --> EXR
Wavefront: raygen -> trace (compute RayQuery, OMM, alpha test for UNKNOWN microtriangles) -> GPU count-sort by material -> ExecuteIndirect, one specialised compute PSO
per material (no interpreter) -> shadow/NEE queue -> next bounce. PSOs compile in parallel and are cached on disk by hash.

## Contract 1: package (directory), little endian raw .bin + scene.json
scene.json = {version:1, render:{w,h,fps, filter:"BLACKMAN_HARRIS",filter_width, bounces:{total,diffuse,glossy,transmission,transparent}, clamp_direct, clamp_indirect, blur_glossy,
 caustics:[refl,refr], exposure, ray_visibility:bool (some object is hidden from some rays)}, images:[{name,file,w,h,channels,format:"u8"|"u16"|"f32",colorspace:"sRGB"|"Non-Color"|...,alpha_mode}],
 materials:[{name, tree, transparent_shadow}],   # tree = {nodes:[...], links:[...]} (written by class Tree in export/hayate_export.py), node["ramp"]={interpolation,color_mode,hue_interpolation,elements:[[pos,[r,g,b,a]]]},
                                                 # node["curves"] if ever used, and node["img"]["index"] -> images[]
 meshes:[{name, nverts, ntris, dynamic:bool, bounds, materials:[material index per slot], streams:{name:{file,offset,format,domain}}}],
 world:{tree, env:{file,w,h (equirect f32x3 lat-long in the Cycles direction mapping, WITHOUT sun disc, strength applied)}, sun:{dir,angular_radius,radiance_rgb_center,limb params or small f32 LUT}}}
Streams: pos f32x3 POINT; idx u32x3 TRI; mat u16 TRI (slot); nrm: snorm16x2 octahedral CORNER (shading normals incl. custom/sharp; a triangle that is not shaded smooth has 0x8000 0x8000 in its second corner as a mark); uv:<name> f32x2 CORNER; tan:<uvname> snorm16x4 CORNER (oct xy, sign, 0)
 only when a NormalMap needs it; attr:<name> f32xN POINT or CORNER as-is; island f32 TRI (= Cycles Random Per Island value); smooth: flat faces simply carry the face normal per corner.
 Only export streams that some material on that mesh really reads. Generated coords: attr:generated f32x3 POINT when used.
 Cycles details to reproduce and VERIFY against real Cycles renders: Random Per Island = hash_uint_to_float(root) of a union-find by rank joined over mesh edges in edge order; Object Info Random = hash of object name (random_id).
frames/NNNN.json + NNNN.bin (per frame): {cam:{matrix samples over shutter: >=3 4x4 world matrices + times, lens->fov/sensor data, clip, focus, fstop, blades, rotation, ratio, shutter}, 
 instances:{file:NNNN.bin offset,count, record: mesh u32, object_index u32, random f32, color f32x4, transform f32x12 (row major 3x4), prev_transform f32x12(previous frame)},
 dynamic:[{mesh, pos offset, nrm offset}] (absolute new pos/nrm; `attr`: {stream: offset} for vertex attributes that follow the shape), values:{ "<material>/<node>": float or [..] } for Value-type nodes whose default changes per frame}
 A frame is complete only when NNNN.json exists (write .bin first, then rename json into place) so export can run concurrently with rendering (ring: exporter keeps at most K frames ahead, engine deletes consumed ones with --consume).
 The engine reads exactly these keys:
  frame json "cam": {"samples":[{"t":0..1 (0=shutter open,1=close; uniform steps, odd count),"m":[16 floats row major, Blender camera world matrix (looks along -Z, NOT flipped)]}],
   "viewplane":[left,right,bottom,top] on the plane at distance 1 (full frame, sensor fit + pixel aspect + shift already applied, x right, y up), "clip":[near,far], "focus":m, "aperture_radius":m (= lens*1e-3/(2*fstop), 0 = no DOF),
   "blades":int (0 = disk), "rotation":rad, "ratio":float, "shutter":frames (0 = no motion blur), optional "zoom":[open,close], the size of the view plane at both ends of the shutter compared with the frame; optional "lens_kind" and "lens_values", see Cameras}
  frame json: {"frame":int, "cam":{..}, "instances":{"offset":bytes,"count":n,"stride":136}, "dynamic":[{"mesh":i,"pos":offset,"nrm":offset}], "motion": see Motion blur of objects, "values":{"<material>/<node>":x}}; NNNN.bin sits next to it. All offsets are in bytes and multiples of 16.
  scene.json world.sun: null or {"dir":[3] (towards the sun), "angular_radius":rad, "radiance_bottom":[3], "radiance_top":[3] (rgb at the lower/upper edge of the disc, sun_intensity + strength applied, no limb), "limb":0.6, "horizon":earth_intersection_angle rad}
   evaluated as in svm/sky.h: mix(bottom,top,(elev-sun_elev)/(2 r)+.5)*(1-limb*(1-sqrt(1-(a/r)^2))), added on top of env. world.env as above: texel centres, v=0 is the bottom (theta = pi*(1-v)), direction_to_equirectangular().
  streams entry: {"file":name relative to the package,"offset":bytes,"format":"f32x3|u32x3|u16|f32|f32x2|f32x4|snorm16x2|snorm16x4","domain":"POINT|CORNER|TRI"}. images entry "file" = raw texels, row 0 = BOTTOM row (Blender order), no mips.

### Contract 1 details, fixed by export/ (exact names and conventions; see export/README.md)
 - Tangent space Normal Map in Cycles 5.2 (kernel/geom/triangle.h): triangle_smooth_normal_unnormalized_object_space() DOES normalise the interpolated object space normal, in spite of its name; the interpolated tangent is not normalised.
   So hy_normal_map_tangent uses normalize(hy_normal_os(c)). Without it the mapped normal is off by up to .02-.05 on coarse meshes (measured in export/tests/verify_package.py against Cycles).
 - Images and the env map: row 0 is the BOTTOM row (v=0). Channels as in the file (1 = grey, 2 = grey+alpha, 3 = rgb, 4 = rgba), sample values as stored (colorspace NOT applied, alpha NOT premultiplied; alpha_mode = Blender's STRAIGHT|PREMUL|CHANNEL_PACKED|NONE). The engine stores STRAIGHT ones premultiplied, like Cycles.
 - Env mapping (Cycles direction_to_equirectangular): u = 0.5 - atan2(d.y,d.x)/(2pi), v = 1 - acos(d.z)/pi; texel centres at (i+.5)/size. Sun (or null): the engine's keys above plus radiance_rgb_center, irradiance_normal:
   L(d) = lerp(bottom, top, (elev(d)-elev(sun))/(2*angular_radius)+0.5) * (1 - limb*(1-sqrt(1-(angle/angular_radius)^2))) added on top of env inside angular_radius. Optional env_horizon = {file,w,h,elev_min,elev_max}: finer strip near the horizon.
   Optional maps + rays, when the world differs per kind of ray: rays = 8 numbers in the order of KINDS (hayate_world.py) = sky_kind() (miss.hlsl); 0 = the map above, n = maps[n-1] = {env, env_horizon, sun}, null = black. Same sizes and sun position everywhere.
   Optional instance_attrs = names of values per instance (attribute nodes of type Object, Instancer or View Layer; `instance_slot` in the node's props). frames/NNNN.json then has instance_attrs = byte offset of float4[instances][names] in the frame's binary.
 - Mesh streams live in geometry.bin (file+offset per stream). oct16: p = n.xy/(|x|+|y|+|z|), z<0 folded: p = (1-|p.yx|)*sign(p.xy); snorm = round(p*32767). Winding/normals are object space; world normal = normalize(transpose(inverse(M)) * n).
   uv:/tan:/attr: with an EMPTY name ("uv:", "tan:", "attr:") = the active render UV map / active render colour attribute, present when a node with an empty name reads it. attr:generated for Generated coords. A stream that is missing on a mesh means Cycles finds no attribute there (reads 0; NormalMap returns the unperturbed normal).
   tan sign is component 2 (+-32767). B = sign*cross(N,T).
 - Trees are normalised: groups flattened (names "Group/Node"), reroutes and muted nodes resolved, frames and nodes that do not reach the active output removed. node["outs"] = output default values of VALUE and RGB nodes. node["in_types"], node["out_types"] = socket types by identifier.
 - render also has cycles:{all scene.cycles properties}, shadow_terminator_geometry_offset, shadow_terminator_shading_offset, use_texture_cache.
 - frames/NNNN.json: exactly the engine's keys above, plus extra informative cam keys (type, lens, sensor_*, fov_x, fov_y, focus_distance, fstop). dynamic entries may carry "tan":{"<uvname>":offset} (snorm16x4 CORNER) when the mesh has tan streams.
   instance record, stride 136: u32 mesh, u32 object_index (Object Info "Object Index" = pass index), f32 random, f32x4 color, f32x12 transform, f32x12 prev_transform, u32 particle index, u32 HY_VIS_* bits of the rays that do NOT see the object, u32 zero (fields are tight, no alignment gaps). The array position is the stable instance id while count and order do not change.
 - Every dynamic mesh is in every frame's "dynamic" list.

## Contract 2: generated material HLSL (compiler -> engine), one file per material, compiled to one cs_6_8 PSO via engine/shaders/shade_template.hlsl
 (authoritative details: comments in shaders/hayate_common.hlsli)
 The generated file <out>/mat_NNN.hlsl is self contained on the material side: it defines HY_MAX_CLOSURES, HY_CL_TYPES (static type per closure slot, so eval/sample unroll without a switch),
 HY_CAUSTICS_REFLECTIVE, HY_FILTER_GLOSSY, then includes hayate_common.hlsli, nodes.hlsli, closures.hlsli, then defines
   void   material_eval(inout ShadeCtx c, out Surface s);          // surface hit: emission, transparency, closures (already blurred for blur_glossy), features if c.path_flags & HY_PATH_WANT_FEATURES
   float3 material_transparency(inout ShadeCtx c);                 // shadow rays through non-binary transparency (closures not evaluated)
   float3 material_emission(inout ShadeCtx c);                     // NEE on mesh lights / MIS
 shade_template.hlsl does #include HY_MATERIAL_FILE (pass -D HY_MATERIAL_FILE="\"mat_012.hlsl\"") and then the engine's main.
 closures.hlsli: void bsdf_eval(Surface s, ShadeCtx c, float3 wi, out float3 f_cos, out float pdf, out float avg_rough_sq);
   bool bsdf_sample(Surface s, ShadeCtx c, float3 u, out float3 wi, out float3 f_cos, out float pdf, out uint label, out float avg_rough_sq);   // false = path ends; label HY_LABEL_TRANSPARENT = go straight on
   (f_cos = sum of all lobes * cos, pdf = one-sample MIS pdf like Cycles; throughput *= f_cos/pdf. avg_rough_sq feeds bsdf_widen_dD for the next ray's dD.)
 ShadeCtx: see hayate_common.hlsli. The engine calls hy_ctx_differentials(c, P1-P0, P2-P0) after filling P,Ng,dP,backfacing. min_ray_pdf and the vis/path_flags bits follow Cycles.
 Engine provides (prototypes in hayate_common.hlsli): hy_attr_f/hy_attr3/hy_attr4/hy_uv(c, slot, bary) (explicit bary: bump evaluates at shifted barycentrics), hy_tangent(c,slot), hy_normal_os(c),
   hy_tex(image, uv, extension, interpolation) (extension + 4 = the Alpha output of the node is used too: only then Cycles divides the colour by the alpha again, else the colour of a picture with an alpha of its own fades to black where it is transparent; test scene `picture_alpha`), hy_value(index), hy_world_to_camera(), hy_ao(c, N, dist, samples, only_local, inside), hy_bevel(c, radius, samples) (both port the Cycles svm ao.h/bevel.h, RayQuery inline).
   Slots are per material: index into materials_meta.json attrs[] / uvs[] / tangents[]. Engine binds them through a per (mesh, material) table.
 Compiler also emits materials_meta.json: {version, materials:[{index, name, file, hash, attrs:[stream name], uvs:[..], tangents:[..], normal_os:bool, reads:[all stream names], images:[index], values:[{material,node,socket}],
   cutout:{kind:"none"|"always_opaque"|"binary"|"non_binary", ...}, emissive, transparent, uses_ao, uses_bevel, uses_island, uses_object_random, uses_object_color, max_closures, closure_types}]}
   and cutout.hlsli with `bool hy_cutout(uint mat, ShadeCtx c)` -> true = hit counts (opaque), false = pass through; only P/bary/inst/prim/attribute access may be needed. Non-binary transparency goes through shading (<= transparent bounces).
 Attribute semantics (svm/attribute.h) (the engine applies them, because only it knows the stream format): hy_attr_f = Cycles "Fac": f32 -> x, f32x2 -> x, f32x3 / f32x4 / colour -> (x+y+z)/3;
   hy_attr3: f32 -> splat (x,x,x), f32x2 -> (x,y,0); hy_attr4: .w = 1 unless the stream has 4 components; a missing stream reads 0 (tangent .w = 0 -> normal map returns N).
 Slots with an empty stream name ("uv:", "attr:") are the active render UV / colour attribute; "attr:generated" = Generated. materials_meta.json also has a top level values:[{material,node,socket,default}]; hy_value(i) indexes
   that list (= key "<material>/<node>" of the frame json "values"), material.values[].index points into it. material.constant_rgb = RGB nodes compiled as constants: the engine must fail if a frame changes them.
 hy_cutout: c needs P, bary, inst, prim, o2w/w2o, obj_*, island and the streams of that material (g_streams); nothing view dependent.
 material_transparency / material_emission: AO nodes read 1 and Bevel reads N there, as in Cycles (no ray tracing nodes in the shadow / light kernels).
 Dead code: evaluate nothing that cannot influence the output; share common subexpressions; bump evaluates its height subtree at 3 positions like Cycles (dPdx, dPdy, du, dv scaled by the filter width).

## Contract 3: engine -> denoise (per frame, GPU buffers or f32/f16 raw dump with --dump-aov DIR)
 color (rgb), color split into 2 independent halves A/B (even/odd samples), diffuse_illum (demodulated), albedo, normal, position (first hit, world, mean over samples of the majority surface), depth, object/instance id, motion (prev/next frame pixel), variance, sample count.
 Dump format: DIR/NNNN.bin (tightly packed layers, rows top to bottom, no row padding) written first, then DIR/NNNN.json =
  {version:1, frame, w, h, spp_a, spp_b, cam:{w2p:[16 floats, row major; column vectors: (X,Y,Z,W)=w2p*(x,y,z,1); pixel x = X/W, y = Y/W with (0,0)= top left CORNER of the image/crop; W = view depth >0], pos:[3],
   coc:[aperture_radius_m, focus_distance_m, pixels_per_unit_tan], and for lenses other than perspective kind, lens:[8], place:[4] (place in the picture -> pixel)}, layers:{name:{offset, format:"f32"|"f16"|"u32", channels}}}      (camera at the shutter CENTRE)
  layers: color_a, color_b f16x3 or x4 (scene-linear mean of the even / odd samples, filter-weighted, same film as the final image); albedo x3, normal x3 (world; denoise features, Cycles definition, mean of ALL samples);
   position f32x3 (world, of the majority surface: mean over the samples that hit the majority object), object u32 (majority object index, 0xffffffff = sky); coverage f16x1 (share of samples on the majority object, optional);
   dprev, dnext f16x3 = WORLD displacement of that surface point to frame-1 / frame+1 (instance transform + deforming mesh; exactly 0 for static things). This replaces "motion in pixels": the denoiser projects with
   the neighbour's camera, so static geometry reprojects exactly over any window. At the first/last frame write 0.
 hayate.exe render --pkg DIR --frames 1-1360 --out DIR --spp N [--size WxH] [--crop l r b t (fractions, same as Cycles border)] [--dump-aov DIR] [--denoise none|oidn|temporal] [--window K] [--stats]
 Sample sequence: Sobol/Owen with the frame index offsetting the sample index, so neighbouring frames are complementary, never repeated.

## Lamps
Compiled only with `HY_LAMPS=1` (package has lamps), so other scenes keep their shaders. The host turns each lamp of a frame into a `LampRec` (`load_frame`), the shader code is `engine/shaders/lamps.hlsli`, ported from Cycles `kernel/light`.
- Next event estimation: one lamp is picked by reservoir with weights that depend only on the lamp and the shading position, then competes with environment and sun disc for the single shadow ray. `ShadowRec` keeps its 48 bytes: the free word holds tmax, the bounce shares a word with the transparent bounce.
- Lamps do not block. `trace.hlsl` adds every lamp on a traced segment (`miss.hlsl`: sun lamps), MIS weighted with the same choice probability evaluated at the ray origin.
- Constants (Cycles 5.2, measured): radiance = colour * energy * 2^exposure / (pi * emitter area); the area is that of the sphere for point and spot lamps (times 4 pi r^2; 4 pi without a size), the shape for area lamps, pi sin^2(angle/2) for a sun. Without "normalize" the area is left out.

## Findings about Cycles 5.2 (measured, useful for anyone who wants to match it)
- When a mesh has one user and no motion, Cycles bakes the object transform into it: corner normals are transformed and normalised one by one, then interpolated. With non-uniform scale this differs from interpolating in object space.
- Ray differentials are widened after a bounce: dD = max(dD, min(blur_glossy, 1) * sqrt(mean squared roughness)).
- Attribute nodes return average(float3(v, v, v)) of a scalar, which is 1 ulp off v now and then. White Noise hashes the bits, so this changes colours. The rounding order of the interpolation matters for the same reason.
- All limits for bounces are one higher inside the kernel than in the settings, but not the one for transparent surfaces. Every surface with transparency that a path meets counts for it, also where alpha is 0 (see Known differences). Test scene: `tree_limit`.
- The bump shadowing term is applied to translucent lobes when they are evaluated, not when they are sampled. Only the MIS mix gives the value Cycles converges to.
- Colour ramps and curves are tables of 257 entries. Color Attribute nodes, the Tangent node and Geometry > Tangent have no bump derivative, Attribute nodes do.
- Bump from the Displacement output (method Bump Only) is applied before the material, in world space, with filter width 0.1; the height is dot(displacement, unperturbed normal). `material_bump()` sets c.N; the material cache stores that normal relative to the unbumped one.
- A shader with more than about 32 KB of static table data reads wrong values on the test GPU (NVIDIA; WARP is right). Ramps and curves beyond `TABLE_LIMIT` are refused.
- Vector Displacement in tangent space on a mesh without UVs does not reproduce Cycles' fallback tangent.

- The light tree takes the world for `average radiance * pi * estimate`, where the estimate is colour times strength of the Background node (1 for what is linked, mixed shaders are mixed, or added if the factor is linked). The strength is already in the radiance, so it counts twice: a sky with strength .03 is picked 33 times too rarely. This only changes noise, except where MIS weights are visible (see Glass). `estimate()` in `hayate_world.py` repeats it.
- A mesh is a light for Cycles if the strength that it reads off the material (`output_estimate_emission()`: colour times strength, 1 for what is linked, shaders mixed by a linked factor are added) exceeds .5 in some channel. A sea of some km whose material only fades into a glowing haze far away is one, and takes light samples from the sky everywhere. `glow()` in `hayate_world.py` repeats the rule, `light_tree_root()` in render.cpp what the tree knows of these triangles: box, cone, energy (`light_flags & 128`). They are not sampled in Hayate, only counted. Test scenes: `glow_sea`, `glow_panels`.
- Tangents of a mesh without any UV map (Normal Map node) come from sphere coordinates of the evaluated vertices around the origin of the object: `u = atan2(y, x) / 2 pi`, `v = 1 - acos(z / |p|) / pi`, faces unwrapped across the seam relative to their first corner. A UV map name that does not exist switches the normal map off. Test scene: `no_uv`.
- In one real scene Cycles lost light where a glossy floor reflected an area lamp inside a huge box of thin fog onto a wall outside it: the wall was 40 % darker than without the box, also with density 0, and as bright as without it when MIS of that lamp was off. Hayate gives the same with and without the box.

## Closures
- The layers of the Principled BSDF (sheen, then coat) also attenuate emission, so emission of a coated or sheened material depends on the view direction.
- Features are compiled in only where a material uses them (`HY_SHEEN`, `HY_ANISOTROPIC`); Beckmann is a bit of the closure type.
- The unlinked Coat Normal is the shading normal, not the bumped Normal of the base.

## Glass
Compiled only into materials that need it (`HY_GLASS`). Three closure types: `HY_CL_GGX_GLASS` (reflection and refraction in one lobe, the choice reuses the lobe's random number), `HY_CL_GGX_REFRACT` and `HY_CL_GGX_THIN` (Principled with Thin Wall).
- As in Cycles glass blocks shadow rays; light behind it is found by scattered rays only. Smooth thin glass is transparent for every ray but camera rays.
- The energy compensation of rough glass uses Cycles' tables by IOR (`ggx_glass_*` in `compiler/ggx_tables.npz`). The compiler puts the slices for the IOR of the material into its shader, so Multiscatter GGX needs a constant IOR; the other distributions do not.
- Cycles' eval also returns values for pairs of directions that no facet can refract into each other. Only light sampling finds them, so `hy_lone` weights them with `env_share`, as with bumped flat faces.
- Objects hidden from some rays are masked with the instance mask (`FF_RAYVIS`; scenes without such objects trace as before).
- Where a shadow ray and a scattered ray see different things (such objects; clear thin glass without caustics), the two estimates disagree and the picture depends on their weights. `env_mis` then gives the environment map the share it has in Cycles.
- With lamps this also holds for them (`light_flags & 16`): a scattered ray carries the normal it left from in place of its endless length (`lamp_tag()`), so that a lamp it hits can be weighted with `tree_pick()`, how often Cycles' light tree picks this lamp there. Next event estimation uses the same number for the weight, not for its own choice. The share of the environment (`goal`, upper 8 bits) belongs to the last scattering: passing through a transparent surface must not change it. Test scene: `covers`.

## Photographed skies
- The baked map is at least as wide as the widest picture in the world (4096 to 8192; wider pictures are averaged down). A map that is coarser looks up only some of the texels, and a sun of a few texels then counts too often or not at all.
- It is stored as half floats, or as 32 bit floats if anything is brighter than 65504: the sun of an unclipped panorama often is. Test scenes: `sky_bright`, `sky_large`.
- Where the picture depends on how the world is sampled (a world that looks different to some rays, objects hidden from some rays, ...), the density of the map decides how bright a small sun appears. `world.mis` gives the size of Cycles' own map (512 x 256 for a sky with a sun disc, otherwise 4096 x 2048, larger if a picture is, or the setting of the world), and the engine builds the same one: the same points, no floor (so rows that are all black have the probability 0: what a ray finds there counts in full). Elsewhere it uses 512 x 256 with a floor, which has less noise next to a sharp sun. Test scenes: `sky_rays`, `black_sky`, `black_rays`, `black_spot`.

- With a limit on light (Clamping) the size of a sample decides how much is cut off, and for light from the map that size is its probability. So then the engine builds Cycles' map as well, the same points and no floor, also where the world looks the same to all rays. Under a photographed sky with an unclipped sun of a few texels the reflection of the sun in a mirror was 10 % too dark with Hayate's own map. Test scene: `sky_things`.

## Known differences
- Pictures are always read at full size. Cycles 5.2 reads smaller copies of a picture for surfaces far away if there are .tx files for it (Performance > Texture Cache, on by default; the files lie in `blender_tx` next to the picture and are only made on request or with Auto Generate). The mean of colour times alpha, or of a rough surface with a normal map, is not the product of the means: in a test, leaves smaller than a pixel came out 3 % brighter in Cycles with these files than without, a road with a strong normal map 11 %. Without the files Hayate agrees.
- Inside a glass object that is hidden from shadow rays, brightness depends on how lights are chosen, in Cycles too: in the test file switching the light tree off changed it by -5 %, switching off MIS of the lamps by +11 %. Hayate came out at +4.5 %.
- Clamping: a light sample is cut off as Cycles cuts it off. The limit works on one sample, light / q, with q how likely Cycles picks that light and strategy. Hayate picks by brightness, with another probability p, so its samples are smaller and the same limit would cut off less. So the shadow ray carries w = q / p, and w * clamp(L / w) has the mean of Cycles (`film_clamp_light()`). With a limit all MIS weights are those of Cycles as well (`light_flags` 16 and 256), since they too decide how large a sample gets. Test scenes: `water`, `glass`, `film_clear`, `clear_glass_clamped`, `hair_clamped`, `lamps_many_clamped`. What is left: for q all lamps at a place count as one node of the light tree. With two to four a tile can differ by 1 to 2 %; with more (`light_flags` 512) that is far off, and lamps are cut off by Hayate's own samples, which are close to those of a deep tree: +.7 % with 60 lamps and a limit of 1, where the light of one node would be 8 % too dark. Light in volumes is also cut off by Hayate's own samples: Cycles 5.2 samples volumes another way (null scattering with majorants, `shade_volume.h`), so its samples there have other sizes. In `fog_clamped` (limits 1.5 and .5) the mean is +.3 %, but a tile of fog next to a small lamp that the camera sees is 7 % brighter than in Cycles; the test allows that for this scene (`KNOWN` in `check_scenes.py`).
- Lamps: chosen differently from Cycles' light tree, so the noise differs (same mean). A lamp hit does not count as a transparent bounce. From inside a sphere lamp all directions are sampled, not the hemisphere around the normal. Lamps do not appear in the denoiser features. Lamps that move inside the shutter are drawn where they are at its centre, as in Cycles.
- A bias of +.1 to +.4 % in mean colour remains in dark foliage. Its cause is unknown. It is below the noise of a normal render.
- Transparent film with transparent glass: behind such glass Cycles leaves out what a path sees of the background, but not what light sampling finds there. Test scene `clear_glass`.
- Cutouts that are only on or off (alpha through Greater Than and the like) let rays pass in the hardware, so the holes do not count for the limit of transparent surfaces. In Cycles they do: where paths reach the limit, Cycles is darker. Measured on a ball of leaves: +8 % (blue +13 %) with a limit of 8, nothing with 32; with 6000 cards that are mostly holes +4 to +5 % with 32. Alpha straight from a picture counts as in Cycles.
- Where the shading normal differs from the face (smooth faces, bump), some light directions are in front of the normal but behind the face. No BSDF sample finds them, so Cycles counts them only with the MIS weight of its own light sampling, and the picture depends on those probabilities. `env_share` repeats them for the world (sky with sun: one sample in five goes to the map; one colour: never). With lamps, `tree_pick()` (lamps.hlsli) computes how often Cycles' light tree ends at the world or at a lamp: the root (all lamps but suns as one node) and the leaf with suns and world as in Cycles, the lamps below the root as one leaf. Meshes that Cycles samples as lights belong to that one node too (see below). In a real scene the wall next to small lamps inside glowing covers that are hidden from shadow rays came out up to 30 % brighter than in Cycles; there Cycles itself changes by a similar amount when its light tree is switched off.
- Two surfaces in exactly the same place: which one a ray hits is up to rounding, in Cycles too. In one real scene a wall had a second, invisible copy for shadows; Cycles darkened it in patches. Hayate now does so too, but not to the same amount: on roads with such copies it was 1.5 % darker than Cycles, before it was 9 % brighter.
- Seeds: the noise pattern follows the frame number (`--seed` of the engine shifts it). The scene's own seed is not used. With `--no-cache` two renders of a frame are equal bit by bit (`check_scenes.py --repeat`); the material cache fills in the order of the GPU, so with it the noise of some pixels differs.

## Transparent film and holdouts
Compiled only with `HY_ALPHA=1` (`render.alpha` in scene.json: transparent film, a holdout object, collection or shader). The EXR then has an alpha channel.
- `render.clear`: the background is left out of the picture. `clear_glass`: also behind glass up to this roughness (alpha of GGX), -1 for none. Bit 256 of `hidden` of an instance: holdout.
- As in Cycles the alpha belongs to the path that the camera sees straight through: `film_clear()` adds what gets to the background or to a holdout.
- Russian roulette starts after the first bounce in Cycles, and with it the alpha of a path would be lost. `rr_prob()` follows the same rule.
- Test scenes: `film_clear`, `holdouts`, `clear_glass`.

## Shadow catchers
Compiled only with `HY_CATCHER=1` (`render.catcher` in scene.json: an object is a shadow catcher, or will be one). Bit 512 of `hidden` of an instance: catcher; `catcher` false of a lamp: it does not count for them. The result is Cycles' approximate one, the only one that Blender offers.
- Where the camera sees a catcher, the light on it is counted twice: in the whole scene, and in a world of catchers, lamps and sky alone. The first divided by the second is the shadow, or, above 1, light that the other objects throw there. The mean of its three colours goes into the alpha; light above 1 and the colour of a shadow are lost there, in Cycles too. With the pass *Shadow Catcher* (`apart`) the shadow stays out of the picture and has its colours.
- Cycles splits the path in two at the catcher. Hayate traces the same samples a second time (`FF_CATCH_PASS`), with the same random numbers and an acceleration structure that holds only the catchers (`H_TLAS_CATCH`). So where nothing throws a shadow both are equal, sample by sample, and the picture is free of noise there. The material cache is not asked for catchers and for what the camera sees, or this would not hold.
- Entries of a slot in `U_CATCH`: see film.hlsli. `resolve.hlsl` puts the picture together, in the order of Cycles' film_calculate_shadow_catcher_matte_with_shadow(). With a denoiser the picture and the shadow are denoised apart, the shadow with an even albedo, and put together on the CPU, as Cycles does it. Where no sample saw a catcher the shadow is set to exactly none: a denoiser leaves a faint pattern there, which would darken the picture behind (Cycles keeps it).
- Without a transparent film the sky is put behind the picture where a catcher was. A sun lamp that the camera sees behind a catcher (*Ray Visibility > Camera* on) also adds to the light on it in Cycles; not here.
- What is seen through a half transparent catcher counts for both of Cycles' paths, in the transparency and in the background. So there the sky behind it is too bright, or with a transparent film the shadow too weak. That is how Cycles' pictures look, and Hayate does the same (`catch_edges`, `catch_edges_sky`). A hole that a texture cuts into a catcher is half transparent in this sense too: such materials are compiled without the cutout (`materials` of `render.catcher`).
- Refused: a catcher with a volume. Fog in front of a catcher is part of the picture; behind the first hit on a catcher there is no fog in the second world.
- Test scenes: `catch_clear`, `catch_film`, `catch_apart`, `catch_many`, `catch_edges`, `catch_edges_sky`, `catch_haze`, `catch_none` (the pass is on, but there is no catcher), `catch_moves`.

## Cameras
`lens_kind` of a frame: 0 perspective (left out), 1 orthographic, 2 to 8 panoramas; the list, both ways between picture and direction, and what the eight `lens_values` are stand in `engine/shaders/lens.hlsli`, which the denoiser uses too.
- The view plane of an orthographic camera is in metres, that of a panorama goes from 0 to 1 (with shift and border).
- Samples outside of a round picture count: they are black, and opaque. A slot goes on to its next sample at once.
- At the edge of a round picture the next pixel has no direction. Cycles normalises a vector of length 0 there, and a material with bump gets no light. Hayate takes the other neighbour, so its edge is not darker.
- Simplify's camera culling does nothing for panoramas, as in Cycles. Stereo and OSL cameras are refused.
- Test scenes: `ortho`, `panoramas`.

## Shutter
- With *Start on Frame* and *End on Frame* Cycles takes geometry, instances, lamps, the place of the camera and its focal length from the middle of the shutter, but materials, the world, focus, aperture and shift from the frame itself. The exporter does the same.
- `render.shutter`: 256 times, the inverse of the shutter curve, when it is not flat; Cycles reads the curve in its own way, `shutter_table()` repeats that. `render.rolling`: rolling shutter.
- Test scenes: `shutter_start`, `shutter_end`.

## View layer
The material and the world override are put in before anything is read. Surfaces, hair, volumes, the sky or motion blur that the view layer leaves out are left out by the exporter. Test scenes: `override`, `filters`.

## UDIM
An image with `tiles: [[number, index], ...]` in scene.json has no pixels of its own; every tile is an image like any other. The entry of the image in the table of flags leads to that list (`hy_tex_tiles()`).
- As in Cycles, a place without a tile is magenta, and places between -1 and 0 belong to the first tile.
- Cycles only loads tiles that a corner of a mesh lies in. One large face across several tiles is magenta in the others; Hayate shows them. For box projection Cycles loads tile 1001 alone, and so does Hayate.
- Test scene: `udim`.

## Displacement that moves vertices
- The offset is evaluated by a compute shader (`displace.hlsl`) once per vertex, at the first triangle corner that uses it. After it, normals follow the rules of Cycles (`engine/src/mesh.cpp`): vertex normals are the sum of the unit normals of the moved triangles; corner normals (sharp edges, custom normals) get the change of the vertex normal added.
- "Displacement and Bump": the vertices move, shading keeps the normal from before, and the bump is computed in object space from the undisplaced position while its lookups step along the moved surface.
- Deforming meshes are displaced again on every frame. Test scene: `displace`.

## Motion blur of objects
Compiled only with `HY_MOTION=1` (`"motion": true` in scene.json), so other scenes keep their shaders. Code: `engine/src/motion.cpp`, `engine/shaders/motion.hlsli`.
- DXR has no motion acceleration structures. An instance that moves or deforms while the shutter is open is one box around its whole way in the top level structure. A ray that meets the box is taken to object space at the time of its sample and goes on in the mesh's own structure with an inline query of its own: triangles, or, for a deforming mesh, boxes around the way of every triangle and a triangle test on the interpolated vertices (the one Cycles and Embree use).
- The time is not stored: it is the first lens random number of the sample and can be computed again anywhere.
- Transforms are decomposed (rotation, translation, scale matrix) and interpolated as in Cycles; positions linearly, corner normals linearly and normalised. A flat face takes its normal from the interpolated triangle.
- Frame json: `"motion":[{"steps":n,"count":k,"rows":offset of k u32 instance numbers,"tfm":offset of k*n 3x4 matrices}]`; a `dynamic` entry of a mesh that deforms inside the shutter has `"steps":[[pos offset, nrm offset], ...]`. Steps are spaced evenly over the shutter, their number is 2^motion_steps + 1, the middle one is the frame itself.
- A `velocity` attribute gives three steps, half a shutter to both sides, and Cycles makes the vertex normals again from the moved triangles.
- The denoiser follows the centre of the shutter. Moving instances do not use the material cache.
- Test scene: `motion`.
- The viewport list of instances also holds the original of vertex and face instances, a render does not; the exporter leaves it out.
- Deforming meshes keep the triangulation of the first exported frame (see export/README.md).
- A ray that leaves a surface must not hit the triangle it starts on. As in Cycles it starts right on the surface and does not see that triangle (`is_self()`). Cut-outs and moving objects report every triangle, there it is simply left out. An opaque triangle ends the search of a ray query before anyone can object: if the hit is the own triangle, the ray goes on from behind it (`trace.hlsl`, `shadow.hlsl`), and a shadow ray that finds nothing there looks at last at what lies before it, with every triangle reported. Rounding makes that necessary for about half of the rays, but the first search is short then. All of it matters where two faces lie in the same place, as roads and their markings often do: Cycles darkens them, and a ray that starts a small step off the surface does not. Next to the edge of a triangle, where a ray could miss its own triangle by rounding, it starts a few hundred float steps off along the normal, as in `integrate_surface_ray_offset()`. A step is no substitute for leaving out the own triangle, however well its length is chosen: rounding asks for .5 mm at 500 m from the origin, and light then passes between leaves that lie closer together than that. In a real scene with trees 1 to 1.5 km from the origin every fiftieth leaf had a neighbour within 1 mm. Only rays inside a material node (AO, bevel) still take that step (`ray_offset()`, `ray_error()`). Test scenes: `bigfloor`, `tree_far`, `leaf_pairs`.

## Pointiness

Geometry > Pointiness is a stream of the mesh, `attr:pointiness`, one number per vertex. `hy_pointiness()` in `export/hyexp.cpp` makes it as Cycles does: the angle between the vertex normal and the mean direction of the edges, divided by pi, then the mean with the direct neighbours. Vertices in the same place count as one.
- It comes from the vertices before displacement, in object space. Meshes that deform get it again with every frame (`attr` in `dynamic`), from the shape in the middle of the shutter. Cut-outs that read it are not baked into micromaps on such meshes.
- An Attribute node with the name `pointiness` reads the same numbers in Cycles, whatever attribute of that name the mesh has. Hair, point clouds and volumes have none: 0.
- Bump made of it has a derivative, as with Attribute nodes.
- With adaptive subdivision Cycles 5.2 compares positions that it has not written yet (`attr_create_pointiness()` reads `mesh->attributes`, the positions are in `subd_attributes`). The same render gave .59 and .68 in a row. There is nothing to agree with, so the exporter refuses it.
- Test scenes: `pointiness`, `pointiness_moves`.

## Subsurface scattering

A closure slot can hold a BSSRDF. It has no value for a pair of directions; when `bsdf_sample()` picks one, the path goes on below the surface. The material then leaves the way in, the mean free path and the colour in `U_SSS` and puts the slot into `U_WALKQ`; `walk.hlsl` follows it (random walk or Burley's disk, both after Cycles) through the acceleration structure of that one mesh and writes the point where it comes out as a finished hit. In the next iteration the trace pass hands that hit to its material, which replaces its closures by a white diffuse one (`PF_SSS`). All of this is compiled in with `HY_SSS`, only when the scene has such a material, and only into the materials of the meshes that use one.

- The normal of the way out is the smooth normal. The normal in the closure, which is corrected to fit the view, counts only when the material has bump.
- With a radius of zero a channel is plain diffuse; Burley turns into plain diffuse after a diffuse bounce.
- Burley: Cycles keeps four random hits of the probe ray, here all of them take part.

## Volumes

Compiled only into scenes that have volumes (`HY_VOLUME`); all others trace exactly as before. The density can vary in space inside objects, by textures and coordinates; the volume of the world has to be the same everywhere. The exporter and the compiler refuse everything else.

- Every path carries a stack of the volumes it is in (`U_VSTACK`, eight entries, instance and material). `prepare.hlsl` finds the volumes around the camera, crossing a boundary adds or removes an entry, and the world's volume is an entry that never leaves.
- `volume.hlsl` runs between the trace and the shade pass. It collects the boundaries in front of the hit, so a ray crosses several volumes in one step, and has closed forms for transmittance and emission. A path either scatters in one of the pieces or goes on to the surface.
- Light at a scatter point: one candidate each for the map, the sun and a lamp. Points for lamps are chosen half by the angle seen from the lamp (equiangular), half by the density, combined with MIS.
- Shadow rays pass through volumes and are weakened by them. The generated file `volume_mat.hlsli` holds the volume code of all materials, so that any pass can evaluate any volume.
- Russian roulette is decided once per ray, not once per piece of it. Otherwise the pieces would count light twice.
- Lengths are kept finite (`vol_span()`): an endless ray through empty space would give 0 times infinity.
- If the density depends on the kind of ray, shadow rays and scattered rays disagree and the picture depends on the MIS weights. `env_pick_segment()` then repeats how often Cycles' light tree picks the world for a segment.

Volumes that vary in space (`HY_VARY`, only in scenes that have one):
- The compiler makes a function of the point in object space, in Generated coordinates and in world space (`hy_volume_vary()`), apart from the one for even volumes (`hy_volume_even()`). Attributes of a mesh are 0 inside it, as in Cycles.
- `vgrid.hlsl` samples each one into a coarse grid over the box of the mesh, at most 2^13 cells: the mean extinction of a cell and a bound of the difference to it. The grids are made again only if something they depend on has changed. Copies of an object share one if its shader does not read the object or the world.
- Along a ray (`vol_open()`, `vol_cell()`, `vol_track()`) the mean is integrated exactly and points at random correct the difference (residual ratio tracking). The picture therefore does not depend on how good the grid is, only its noise does, as long as the bound holds. The bound comes from 128 points per cell plus a part of the neighbours and of the largest value; with 16 points and a smaller floor a scene was 0.05 % too bright.
- Limit: something so small that all points of a cell and its neighbours miss it is not seen.
- In the walk of a path every such point is also a candidate to scatter at, chosen by a reservoir. There are at least `VOL_EVENTS` of them along the volume; eight gave the least noise for the time.
- Light from lamps: half of the points by the angle seen from the lamp, half the candidate of the walk. Its density is not known exactly, so the MIS weights come from the density that the grid alone would give. Weights only have to add up to 1.
- What costs time here is not arithmetic but waiting for memory. Three things made the pass 1.5 to 2 times faster with the same result: rays that pass through a volume are collected first and get a pass of their own (`ENTRY` 0 and 1, for paths and for shadow rays), otherwise most lanes of a wave are idle; the phase functions, an array with dynamic indices, are only made for the point where something scatters (`HyCoef` instead of `HyVolume`); and `vol_open()` keeps the material and the records of a volume, so that a point needs two loads in a row instead of eight.
- More cells are not better: walking through them costs more than the points they save (2^18 cells took twice the time of 2^12 at the same noise).

Volumes from grids (VDB files, geometry nodes, gas simulations):
- `export/volume_grids.py` reads the grids. The exporter replaces the object by a box with eight corners, whose size may change from frame to frame, and stores each grid as a dense 3D block, half floats where they fit. A block of bytes, one per 8x8x8 leaf, says where the bounding mesh of Cycles is filled: everywhere, or leaf by leaf if the scene asks for biased volumes.
- The engine makes 3D textures of the blocks and a table of records per object (`GridRec`); `grids.hlsli` has the lookups. The compiler writes them into the volume functions and includes the file only if some material reads a grid.
- Principled Volume reads one voxel at random in Cycles. Where the closure is proportional to the value, the interpolated value has the same mean and less noise; the temperature is picked at random as in Cycles. Cycles does the same for Attribute nodes whose value is only scaled and split on its way to a closure (`linear()` in the compiler), otherwise it interpolates first.
- The bound of the coarse grid comes from every voxel of the grids that the shader reads, in addition to the points in the cells. If the density is one grid times a number it is exact.
- Motion blur by velocity: the shader looks at the place where the smoke at the time of the ray was in the middle of the frame, in two steps as Cycles. The points for the coarse grid are taken at random times.

Findings about Cycles:
- With the default (unbiased) method the bounding mesh of a grid is a box around its active voxels, from the first to the last padded one; with biased volumes it follows the leaves.
- With motion blur the box grows by the velocity: the mean plus 2.326 standard deviations per axis, in voxels, rounded up, at most half the size of the grid. The velocity of a VDB file with the unit "frame" ignores the shutter.
- The default method is off where smoke moves by its velocity or is very dense: up to 14 % per tile in a fast flame. Hayate agrees with the biased method at small steps there (0.00 %, worst tile 0.1 %).
- A volume that is hidden from shadow rays does not weaken light, but it still scatters it.
- With a volume in the world, lamps with an extent and MIS lose about 1 % of their light. Its pictures with and without MIS of the lamp differ by that much, ours do not. The test scene switches MIS off for its round lamp.
- The same happens with a volume in an object, and it can be much more: in a scene with a haze box and a rectangle lamp of 6 km that passes through it, Cycles is 10 % darker with MIS of the lamp than without, and in a real scene with many lamps a wall lost a third of its light. Hayate gives the same with and without MIS, and that agrees with Cycles without MIS.
- Lamps with MIS switched off are visible to the camera only if some other lamp with an extent has MIS.
- The light tree counts the sun of a sky texture as part of the world: .8 of the mean of the map + .2 of a rough value for the sun, the mean of X, Y and Z in the middle of the disc times the square of its diameter (`Scene::load_world()`).

## Things that change from frame to frame
- Node inputs: an unlinked input with key frames or a driver becomes a node of type `ANIM` in the tree; its value is read from `values` of the frame, like Value and RGB nodes (`hy_value`, `hy_value3`). All other inputs stay constants in the shader. An animated setting that is not an input (a menu) is refused, except the stops of a colour ramp: the 257 colours of its table are values of the frame, `<material>/<node>#0` to `#256` (`hy_moving_ramp()`).
- Pictures: an image whose texels change has `"moves": true` in scene.json. A frame that needs another picture lists it in `images`: `{index,file,key,w,h,channels,format}`. `key` names the source (file and frame), the engine keeps the picture until the key changes, and the material cache includes it.
- Sky: a frame whose world differs from the exported one has `world` (as in scene.json, without tree and volume); the pictures are baked again. A frame without it uses the one of scene.json.
- `files` of a frame lists the files that belong to it alone; the engine deletes them with `--consume`.
- Movies are decoded by Blender's sequencer in a scene of its own (Raw view, Non-Color, 8 bit), because the Python interface does not give the frames of a movie. The sequencer uses the frame number of the active scene, not of the rendered one, so the strip is moved instead.

Findings about Cycles:
- Simplify's texture limit halves a picture until it fits, as the mean of the stored (not linearised) pixels. It applies to the sky texture too, which shows at the horizon.
- Simplify's subdivision limit is ignored for objects with adaptive subdivision.
- Camera culling tests the corners of the object's bounding box, distance culling its nearest point. With both switched on, an object must fail both. Culled objects are missing from shadows and reflections too.
- The settings of an object that only exists in an instanced collection are those for rendering, as for any other object.

## Hair and point clouds

Compiled only into scenes that have some (`HY_HAIR`); all others keep their shaders. `export/curves.py` makes keys (x, y, z, radius) and segments of particle hair, Curves objects and point clouds, and `engine/shaders/curves.hlsli` intersects them.

- A mesh has a `kind`: triangles, ribbons, thick curves, thick straight segments or points. The others are boxes in the acceleration structure (procedural geometry) and are tested in the shader. A segment gets up to four boxes along its length, so that rays meet fewer empty ones.
- Ribbons are strips of flat quads that face the ray, as in Cycles. Thick curves are found by halving the curve until a cone is close enough, without a stack.
- A strand does not hit itself again at the start of a ray: the segment that the ray left is kept per path (`U_SELF`).
- Shadows through transparent hair are colourless and interpolated from the keys, as Cycles bakes them; paths that go through are not. The two disagree, so such scenes use the MIS weights of Cycles.
- With motion blur the keys of every step are kept, and a box holds a segment over the whole time between two steps.
- Subsurface scattering, tangent space normal maps and Bevel do nothing on hair, as in Cycles.
- `shaders/hair.hlsli` has the closures. The lobes of Huang's model are integrated with random numbers, as in Cycles.

Findings about Cycles:
- An object without a material gets a Principled BSDF with its default values, not a diffuse surface.
- The open end of a thick curve shows its inside on the CPU, but not on the GPU. Hayate does as the GPU; the references of the two scenes with such ends are made there.
- Clamping of indirect light darkens glossy hair a lot (up to 12 % in a tile of our scene), and how much depends on how lamps are picked: the light tree alone moved it by 8 %. Hayate follows that, see Known differences.
- One poly curve in a Curves object makes the whole object straight segments. The points of Bezier and NURBS curves are taken for keys of a Catmull-Rom spline.
- A point cloud with an uneven scale is drawn with spheres if a single object uses it and with ellipsoids if several do. The exporter refuses the first case.

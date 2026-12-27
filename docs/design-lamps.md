# Lamps: design

Goal: point, spot, area and sun lamps give the same picture as Cycles 5.2. Scenes without lamps keep their exact shaders, speed and picture (everything below is compiled only with `HY_LAMPS=1`, set when the package has lamps).

Reference: `<Blender>/5.2/scripts/addons_core/cycles/source/kernel/light/*.h` (Apache-2.0; note the origin in the file header) and `kernel/integrator/shade_light.h`, `shade_background.h`, `intersect_closest.h`. The sync code that turns Blender's watts into strength is not shipped: find the constants by rendering, they are simple (pi, 4, area).

## Export
- `package.json` world side: `"lamps"`: one entry per lamp of the evaluated depsgraph, instances included, not hidden for render: `type`, `co`, `axis_u`, `axis_v`, `dir` (unit, scale handled as Cycles does), `size_u`, `size_v`, `ellipse`, `radius`, `spread`, `spot_angle`, `spot_smooth`, `soft_falloff`, `angle` (sun), `strength` RGB (colour * temperature * energy * 2^exposure * emission node, normalised as Cycles does), `cast_shadow`, `mis`, `max_bounces`, visibility bits (camera, diffuse, glossy, transmission).
- Lamps may move, change strength and colour per frame (same place as the per-frame data of instances). Their number may change per frame too. Motion inside the shutter is ignored for lamps when the objects rule allows it, otherwise refused like moving objects.
- Node trees: accept Emission (colour, strength constant after folding, Blackbody folded; animated values included). Everything else (textures, IES, Light Falloff, Geometry...) raises `Unsupported` naming the lamp and the node. Portals and light linking / shadow linking: `Unsupported`.
- Update `hayate_render.py` JA messages and remove the "lamps not supported" one.

## Engine
- `LampRec` structured buffer, uploaded per frame; `F.nlamp`. Light flag 8 = lamps present.
- Choice of a lamp (NEE), at most one candidate per shading point: weight w_i = luminance(strength_i) * geometry bound that depends ONLY on the shading position P (distance, spot cone, area lamp front side; no surface normal), so that the same number can be computed again when a ray hits the lamp. Loop over all lamps, reservoir pick, p_i = w_i / sum. A floor keeps w_i > 0 wherever the lamp can contribute. More than 256 lamps: `Unsupported` for now (log it plainly).
- Sampling on the lamp, pdf and MIS exactly as in Cycles (sphere point lamps, spot cone falloff, rectangle by solid angle, ellipse, spread, sun disc). Zero size or `mis` off = delta lamp, no MIS.
- The lamp is a third candidate beside environment and sky sun in `shade_template.hlsl`: one of the three gets the single shadow ray, chosen by its luminance as now. `diffuse/glossy/transmission/camera` visibility as Cycles does it (kernel light flags), `max_bounces` too.
- `ShadowRec` needs a TMax. Keep its 48 bytes: pack the two bounce counters into one uint, use the free word for tmax (HY_FLT_MAX for sky). End just before the lamp like Cycles. `cast_shadow` off: add the light without a ray.
- Rays that pass a lamp: lamps do not block. For every traced segment [tmin, hit t] add each lamp with `mis` whose surface lies on it (visibility flags of the ray, front side, cone), weighted by power_heuristic(p.mis_pdf, pdf_lamp * p_i(ray origin)), full weight if PF_MIS_SKIP. The ray origin stays at the last real bounce through transparent surfaces, so p_i can be evaluated there. Do it in `trace.hlsl` behind `HY_LAMPS` or in a small pass of its own; sun lamps in `miss.hlsl`. Camera rays see lamps only when visible to camera. Clamping as for emission (`film_clamp` with the right bounce).
- Denoiser features and AOVs are not touched by lamps.

## Tests (all numbers against Cycles, no denoising, clamping off unless the test is about it)
`tests/scenes/make_scenes.py` gets: `lamps_point` (sizes 0, small, large; soft falloff on and off), `lamps_spot` (blend 0, .15, 1; zoomed scale), `lamps_area` (square, rectangle, disk, ellipse, spread 180 and 40 degrees, seen in a glossy floor), `lamps_sun` (angle 0 and 5 degrees, plus a dim sky), `lamps_many` (60 mixed lamps in a closed room, diffuse and glossy). Small resolution (about 320x240), each reference and test within about a minute. `tests/check_scenes.py` must pass with its existing limits, and the four old scenes must still pass.

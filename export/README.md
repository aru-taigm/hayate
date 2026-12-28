# export/ : Blender scene -> Hayate package

    blender -b file.blend -P export/hayate_export.py -- --out PKG --frames 1-10,20,30-40:2

`hayate_render.py` in the repository root does this for you.

The format is Contract 1 in docs/DESIGN.md. The .blend is never saved. `build.bat` builds `hyexp.dll`.

| option | meaning |
|---|---|
| `--out DIR` | package directory: scene.json, geometry.bin, images/, env.bin, env_horizon.bin, frames/, export_status.json |
| `--frames LIST` | `1-10,20,30-40:2`; default is the current frame. The static data comes from the first frame of the list |
| `--hook FILE.py` | scene hook with `load()` (once) and `set_frame(f)` (every frame). Without it `scene.frame_set(f)` is used. |
| `--ahead K` | ring mode: never more than K complete frames that nobody has deleted yet (`--ring-timeout` seconds, then an error) |
| `--dynamic a,b` | mesh names known to deform. Not needed normally |
| `--probe N` | frames looked at before the export starts to find deforming meshes (default 4, 0 = off) |
| `--static-only` | no frames |
| `--env-width N` | least width of the baked sky (default 4096, height N/2); wider pictures in the world raise it, up to 8192 |
| `--static-tangents` | do not write new tangents for deforming meshes (24 bytes per triangle and frame less) |
| `--no-prev` | do not evaluate frame f-1 for the first frame of a run (prev_transform = transform there) |
| `--allow-object-motion` | leave out the motion blur of objects; only the camera is blurred then |

`export_status.json` = {state: running|done|error, ...}. A frame exists when frames/NNNN.json exists.

## How it works
- The viewport depsgraph is made equal to the render depsgraph (hide flags, modifier flags and levels), in memory only.
- Mesh arrays are read in place through their C pointers (ctypes) and converted by hyexp.dll on all cores. Nothing is copied through Python lists.
- Every frame every source array of every mesh (positions, topology, normals data, UVs, attributes) is hashed. Changed positions = the mesh is dynamic. Anything else that changes,
  a new mesh, a change of topology, or an animated node setting that is not an input, stops the export with an error. If a mesh starts to deform late, a batch export starts its frames again with
  that mesh marked dynamic; in ring mode it is an error, because the engine has already read scene.json.
- Animated node inputs, image sequences, movies and worlds: only what differs from the static export is written with a frame. See "Things that change from frame to frame" in docs/DESIGN.md.
- Simplify is applied by the exporter: levels and child particles through Blender, the texture limit and culling by its own code.
- Hair, curves and point clouds (curves.py): `kind` of the mesh is `ribbon`, `thick`, `linear` or `points`; the engine builds the strands from keys and radii.
- Camera shutter samples come from a second scene that only holds the camera.
- Motion blur of objects: the scene is evaluated at the times between frames that the objects' motion steps ask for. If Blender reports that nothing drawn was evaluated again, the rest is skipped. Not with a hook: it is not asked for times between frames, so moving objects are refused there.
- The sky is rendered by Cycles itself (panorama camera, 1 sample at the texel centre). The sun disc is measured (tele camera, disc on minus disc off) and fitted to the kernel formula; the fit must be within 0.5 % of the peak.
- Worlds that use the `Is ... Ray` outputs of Light Path are rendered once for every kind of ray that differs (`KINDS` in hayate_world.py), with these outputs replaced by constants. Light sampling uses the picture where all of them are 0, as Cycles does.
- Adaptive subdivision (hayate_dice.py): the mesh is cut into triangles until every edge is about one dicing step long, seen from all cameras of the exported frames together, so the cuts stay the same during an animation. Whether an edge is cut depends on that edge alone, so there are no gaps. Catmull-Clark meshes are first subdivided by Blender to a fixed fine level. Cycles cuts in another pattern: silhouettes and flat shaded facets differ by about a pixel. At most 12 million triangles per scene; beyond that the steps get larger, with a note in the log. Objects that move are measured where they are on the first frame.
- Lamps (only when the scene has any): `lamps` true in `scene.json`, and a `lamps` list in every frame's json (matrix, size, shape, strength, switches). Refused with an error, not approximated: lamp nodes other than a constant Emission / Blackbody, portals, holdout, shadow catchers, light linking, film transparent, non-perspective cameras, object motion inside the shutter with a hook,
  Pointiness with adaptive subdivision, attributes on edges, UDIM images, packed movies, world shaders that depend on the length or the depth of a ray.
- Volumes from grids (VDB files, geometry nodes, gas simulations): the mesh is a box of eight corners, and `grids` of the mesh, or of the frame if they change, lists 3D blocks: name (empty: where the volume is filled, one byte per 8x8x8 leaf), size, 3x4 matrix from object space to texture coordinates, format (`u8`, `f16`, `f32`), channels, offset. `*velocity` is the way in object space while the shutter is open.

## Known differences and limits
- Deforming meshes keep the triangulation of the first exported frame. Blender may split a non-planar quad along the other diagonal on another frame; those quads, and the tangents of the corners around them, then differ from Cycles.
  Everything else is bit-identical to a fresh export of that frame (tests/verify_dynamic.py).
- Generated coordinates of meshes whose modifiers add vertices are taken from a copy without the deforming modifiers. Only for the common modifiers (`MAKING` in hayate_export.py); with others, and on curves/texts, they are refused.
- Cycles converts a value at a group socket or muted node only if Blender can fold it to a constant. Blender does this itself before Cycles runs. The node types it folds were found by experiment (`FOLD` in hayate_export.py).
- Cycles 5.2 normalises the interpolated normal in the tangent space Normal Map node, but not the tangent.
- The sky's horizon is a hard edge for the 4096 px map. env_horizon.bin (+-1.5 degrees) carries it at 8 times the vertical resolution.
- If a hook leaves some objects as an earlier frame put them, the picture depends on the order of the frames. A hook should set everything that moves on every frame; then an interrupted render continues with the same picture.

## Tests
All of them run in Blender on the CPU: `blender -b --factory-startup -P export/tests/SCRIPT -- ARGS`

| script | what it compares |
|---|---|
| `verify_package.py OUT` | 16 quantities (normals, UVs, tangents, Normal Map, Random Per Island, Pointiness, Object Random and Color, attributes, Generated, ...) on awkward meshes: package + ray cast in numpy against a Cycles render |
| `verify_tangents.py x` | hyexp mikktspace against Blender's |
| `verify_tree.py OUT` | 144 random node trees with nested groups, reroutes and muted nodes against Cycles (`SEED=n`) |
| `verify_images.py OUT` | image files, packed and external, against Blender's pixels |
| `verify_world.py OUT` | sky, sun disc and irradiance on planes against Cycles |
| `verify_dynamic.py OUT` | per-frame data against a fresh static export, detection of late deformers, the steps of motion blur against the scene at that time, ring mode, and what must be refused |

`tests/scenes/make_scenes.py` (repo root) builds the test scenes and their references.
`make_anim.py OUT.blend` makes a small animated scene, and `verify_addon.py ANIM.blend OUTDIR` renders it through the add-on (needs the GPU).

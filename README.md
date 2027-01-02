# Hayate

**A GPU path tracer for Blender animations that aims for the same picture as Cycles in a fraction of the time.**

[日本語](README.ja.md)

Hayate exports a `.blend` file, translates every material to its own compute shader, traces it with DirectX Raytracing 1.2 and denoises each frame with the help of the frames before and after it. The node and shading code follows the Cycles 5.2 kernel, and tests compare it with Cycles.

> **State: early.** It was written for one animated outdoor scene and works well there. Many Blender features are missing (see below). What is missing stops the render with a message; it is not skipped silently. The messages of the driver and the add-on are in Japanese.

## How fast

An outdoor stairway with trees: 22.8 million unique triangles, 262 million with instances, 122 materials, 1080x1920. RTX 4060 Laptop, same GPU clock for both (about 1620 MHz). Seconds per frame:

| frame | Cycles | Hayate | |
|---|---|---|---|
| 40 | 162 | 13.3 | 12x |
| 345 | 143 | 12.2 | 12x |
| 740 | 95 | 10.6 | 9x |
| 900 | 81 | 7.6 | 11x |
| 1000 | 83 | 6.8 | 12x |
| 1350 | 66 | 6.1 | 11x |

Cycles: 384 samples, adaptive threshold .012, OpenImageDenoise; its times include loading the scene. Hayate: 128 samples, `--denoise temporal`, average over a 9 frame window.

Error against Cycles with 2048 samples, average of these six frames (crops, after colour grading):

| | PSNR ↑ | SSIM ↑ | ꟻLIP ↓ | flicker ↓ |
|---|---|---|---|---|
| Cycles | 37.72 | .9635 | .0386 | 1.41 |
| Hayate | 38.17 | .9694 | .0351 | 0.75 |

Hayate is not better everywhere: on frames 345, 740 and 1000 its relative squared error in linear light is slightly higher than that of Cycles. This is one scene on one machine. The scene is private, so these numbers cannot be reproduced from this repository; the small test scenes can.

**A single still does not get faster** with the temporal denoiser, because its neighbour frames have to be rendered too. Use `--denoise oidn` there.

## What you need

- Windows 10 or 11, 64 bit, a CPU with AVX2
- An NVIDIA RTX card with a current driver. Tested only on an RTX 4060 Laptop (8 GB). Denoising needs CUDA
- **Blender 5.2** (tested with 5.2.1). The exporter reads Blender's memory directly, so other versions may not work
- Python 3.10 or later for the driver. It uses the standard library only
- To build: Visual Studio 2022 with "Desktop development with C++", and Windows SDK 10.0.26100 or later

## Build

```bat
git clone https://github.com/aru-taigm/hayate.git
cd hayate
build.bat
```

This makes `engine\hayate.exe`, `denoise\bin` and `export\hyexp.dll`. It takes less than a minute.

## Use

```bat
python hayate_render.py scene.blend --frames 1-250 --out C:\renders\shot1
```

The result is one EXR per frame (`0001.exr`, scene-linear RGB, with alpha if the film is transparent or something is a holdout or shadow catcher, half float). Stop it at any time with Ctrl+C; the same command continues where it stopped. The first start of a scene takes a minute or two longer, because shaders are compiled.

| option | meaning |
|---|---|
| `--spp 128` | samples per pixel |
| `--adaptive` | more samples where noise stays, fewer where the denoiser copes; `--spp` is then the mean. For animations, try `--spp 64 --adaptive` (at least 24) |
| `--denoise temporal\|oidn\|none` | with neighbour frames / each frame alone / off |
| `--size 540x960`, `--crop l r b t` | small or partial test renders (the size must keep the aspect ratio of the scene) |
| `--hook file.py` | Python with `load()` and `set_frame(f)` that moves the scene, for scenes driven by scripts |
| `--pause-while game.exe` | free the GPU while this program runs |
| `--blender path` | which `blender.exe` to use |

Bounces, clamping and the pixel filter come from the Cycles settings of the scene. To use Hayate from Blender's render menu, see [hayate_addon](hayate_addon/README.md).

## What works

- Perspective, orthographic and panoramic cameras (equirectangular, cube map face, mirror ball, fisheyes, central cylindrical) with depth of field and motion blur; shutter position and curve, rolling shutter
- Transparent film, also with transparent glass; holdouts (object, collection, shader)
- Shadow catchers: the shadow in the alpha channel, or as the pass *Shadow Catcher* with its colours (View Layer > Passes > Light > Shadow Catcher), also denoised
- View layer: material and world override, surfaces, hair, volumes or sky left out
- Meshes, instances, deforming meshes with constant topology, motion blur of objects (moving, turning, scaling, deforming, instanced, `velocity` attribute, per-object steps and switches), sky and image environments with a sun disc
- Point, spot, area (square, rectangle, disk, ellipse, spread) and sun lamps, up to 256 per frame: size, soft falloff, colour, temperature, exposure, animation, instances, ray visibility, max bounces, cast shadow and multiple importance switches. Lamp nodes: an Emission shader with constant colour and strength, Blackbody included
- Principled BSDF (base, metallic, specular, coat, sheen, anisotropy, subsurface, emission, alpha, transmission, thin wall), Glass, Refraction, Diffuse, Glossy (GGX, Beckmann, anisotropic), Metallic (F82 and physical conductor), Sheen (microfiber), Translucent, Transparent, Emission, Mix and Add Shader, Subsurface Scattering (Random Walk, Skin, Legacy and Christensen-Burley)
- Volumes in objects and in the world (fog, haze, murky glass and water), also overlapping, nested and with the camera inside: Volume Scatter with all phase functions, Volume Absorption, Principled Volume, Volume Coefficients, emission and blackbody. Inside objects the density can vary (noise and other textures)
- Smoke and fire simulations, OpenVDB files and sequences, volumes made by geometry nodes; also with motion blur, by the velocity that they bring
- Hair and point clouds: particle hair with children, Curves objects, curves and points made by geometry nodes; as ribbons, 3D curves or straight 3D segments; with motion blur. Principled Hair BSDF (Chiang and Huang), Hair BSDF, Curves Info, Point Info; all other shaders work on hair too
- Ray visibility of objects (camera, diffuse, glossy, transmission, shadow) and of the world for the camera; worlds that differ per kind of ray (the `Is ... Ray` outputs of Light Path)
- Textures: Image, Noise, Voronoi, White Noise, Wave, Gradient, Checker, Brick, Magic. Bump, Normal Map, Bevel, Ambient Occlusion, and the usual maths, colour, ramp, attribute and geometry nodes
- RGB, Vector and Float Curves, Blackbody, Wavelength, Vector Rotate, Vector Transform, Normal, Tangent, Wireframe, Radial Tiling, Particle Info (Index and Random)
- Attributes of geometry, objects, instancers (Geometry Nodes instances included) and the view layer
- Adaptive subdivision (steps by pixels or in object space, dicing camera, off-screen scale)
- UDIM textures. Image sequences and movies as textures (also as environment, cutout and displacement), animated node inputs, colour ramps and worlds
- Simplify: subdivision, child particles, texture size limit, camera and distance culling
- Displacement and Vector Displacement with all three displacement methods of the material (Bump Only, Displacement Only, Displacement and Bump), also on deforming meshes

## What does not work yet

- Lamps with textures, IES, Light Falloff or other nodes, portals, light or shadow linking, area spread below 1 degree, more than 256 lamps in a frame.
- Emissive materials light the scene, but are only found by chance, so small bright ones are noisy
- A volume of the world that varies in space, VDB level sets, shadow caustics, thin film, the Ashikhmin variants of Glossy and Sheen
- Shadow catchers with a volume, light linking, stereo cameras, OSL cameras
- On hair and point clouds: volumes, displacement other than bump, Principled Hair on points, attributes of the emitter other than UV maps and colours; point clouds with uneven scale
- Gabor Texture, IES Texture, the other outputs of Particle Info
- Motion blur of objects in scenes that are moved by a `--hook` script (only the camera there), meshes whose number of vertices changes, packed movies, Pointiness together with adaptive subdivision (Cycles 5.2 itself gives other values in every render there), animated node settings other than inputs and colour ramps (such as menus)
- Viewport rendering

## Tests

```bat
blender -b --factory-startup -P tests/scenes/make_scenes.py
"C:\Program Files\Blender Foundation\Blender 5.2\5.2\python\bin\python.exe" tests/check_scenes.py
```

This builds 91 small scenes, renders them with Cycles and Hayate and compares them. More tests: `compiler/check` (568 node setups against Cycles) and [export](export/README.md).

## How it works

See [docs/DESIGN.md](docs/DESIGN.md): the architecture, the file formats between the parts, and some findings about Cycles.

## Licence

[Apache-2.0](LICENSE). Large parts are ported from Cycles (© Blender Foundation, Apache-2.0); see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). Hayate is an independent project and is not connected with the Blender Foundation. The code was written with the help of Claude (Anthropic).

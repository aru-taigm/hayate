# Third-party notices

Hayate is licensed under the [Apache License 2.0](LICENSE). Parts of it are ported from, or follow, the work of others. Each file names its origin in its header. The licence texts are in [LICENSES](LICENSES).

| Origin | Used in | Licence |
|---|---|---|
| Cycles, © 2011-2026 Blender Foundation | `shaders/`, `compiler/`, `engine/shaders/`, parts of `engine/src/scene.cpp` and `export/` | Apache-2.0 |
| Open Shading Language, © 2009-2010 Sony Pictures Imageworks Inc., et al. All Rights Reserved. (through Cycles) | noise in `shaders/nodes.hlsli`, closures in `shaders/closures.hlsli` | BSD-3-Clause |
| Voronoi, © 2013 Inigo Quilez (through Cycles) | `shaders/nodes.hlsli` | MIT |
| MikkTSpace, © 2011 Morten S. Mikkelsen | tangents in `export/hyexp.cpp`. This is an altered version: it works on triangles only and keeps its groups between frames | Zlib |

Published methods used without their code: PCG hash (Jarzynski and Olano, JCGT 2020), offsetting ray origins (Wächter and Binder, Ray Tracing Gems, chapter 6).

Not part of this repository, but loaded at run time from your own installation:
- Blender (GPL-3.0-or-later) runs the exporter and the add-on.
- Open Image Denoise (Apache-2.0) comes with Blender.
- The DirectX Shader Compiler (`dxcompiler.dll`, `dxil.dll`) comes with the Windows SDK. `engine/build.bat` copies it next to the program on your machine.

Hayate is an independent project. It is not made, endorsed or supported by the Blender Foundation. "Blender" is a trademark of the Blender Foundation.

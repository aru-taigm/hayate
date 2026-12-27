// SPDX-FileCopyrightText: 2026 Hayate authors
// SPDX-License-Identifier: Apache-2.0
// --clay: every material is a white diffuse surface (debugging, traversal timing).
#define HY_MAX_CLOSURES 1
#define HY_CL_TYPES {HY_CL_DIFFUSE}
#define HY_CAUSTICS_REFLECTIVE 0
#define HY_FILTER_GLOSSY 0
#include "hayate_common.hlsli"
#include "nodes.hlsli"
#include "closures.hlsli"
void material_eval(inout ShadeCtx c, out Surface s) { hy_surface_init(s); hy_setup_diffuse(s.cl[0], 0.8f, c.N); hy_surface_finish(s, c); }
float3 material_transparency(inout ShadeCtx c) { return 0; }
float3 material_emission(inout ShadeCtx c) { return 0; }

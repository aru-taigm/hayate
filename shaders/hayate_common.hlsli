/* SPDX-FileCopyrightText: 2011-2026 Blender Foundation
 * SPDX-FileCopyrightText: 2026 Hayate authors
 *
 * SPDX-License-Identifier: Apache-2.0
 *
 * Types and engine <-> material interface (Contract 2 of docs/DESIGN.md).
 * Constants keep the values of the Cycles 5.2 kernel (kernel/types.h, kernel/svm/types.h). */
#ifndef HAYATE_COMMON_HLSLI
#define HAYATE_COMMON_HLSLI

/* ---- Constants --------------------------------------------------------- */

#define HY_PI        3.1415926535897932f
#define HY_PI_2      1.5707963267948966f
#define HY_PI_4      0.7853981633974830f
#define HY_1_PI      0.3183098861837067f
#define HY_2PI       6.2831853071795864f
#define HY_1_2PI     0.1591549430918953f
#define HY_FLT_MAX   3.402823466e+38f

/* ShadeCtx.vis: PathRayVisibilityFlag, type of the ray that hit this surface. */
#define HY_VIS_CAMERA             1u
#define HY_VIS_TRANSMIT           2u
#define HY_VIS_DIFFUSE            4u
#define HY_VIS_GLOSSY             8u
#define HY_VIS_VOLUME_SCATTER    16u
#define HY_VIS_SHADOW_OPAQUE     32u
#define HY_VIS_SHADOW_TRANSPARENT 64u
#define HY_VIS_SHADOW            96u

/* ShadeCtx.path_flags: the low bits of PathRayFlag that shading looks at. */
#define HY_PATH_REFLECT      1u
#define HY_PATH_SINGULAR     2u
#define HY_PATH_TRANSPARENT  4u
/* Hayate only: fill Surface.albedo / Surface.normal / Surface.feature_weight for this hit. */
#define HY_PATH_WANT_FEATURES 0x10000u

/* ClosureLabel */
#define HY_LABEL_NONE         0u
#define HY_LABEL_TRANSMIT     1u
#define HY_LABEL_REFLECT      2u
#define HY_LABEL_DIFFUSE      4u
#define HY_LABEL_GLOSSY       8u
#define HY_LABEL_SINGULAR    16u
#define HY_LABEL_TRANSPARENT 32u
#define HY_LABEL_SUBSURFACE  64u   /* into the object: bsdf_sample() leaves the closure in hy_sss */

/* Closure types. A slot's type is a compile-time constant of the material (HY_CL_TYPES). */
#define HY_CL_NONE         0u
#define HY_CL_DIFFUSE      1u
#define HY_CL_OREN_NAYAR   2u
#define HY_CL_SHEEN        3u  /* microfiber sheen (linearly transformed cosines) */
#define HY_CL_TRANSLUCENT  4u
#define HY_CL_GGX          5u  /* GGX reflection, generalized Schlick with exponent < 0 (Principled specular) */
#define HY_CL_GGX_F82      6u  /* GGX reflection, F82 tint (Principled metallic, Metallic BSDF) */
#define HY_CL_GGX_PLAIN    7u  /* GGX reflection, no Fresnel (Glossy BSDF) */
#define HY_CL_GGX_CONDUCTOR 8u /* GGX reflection, complex IOR (Metallic BSDF, physical conductor) */
#define HY_CL_GGX_GLASS    9u  /* GGX reflection and refraction (Glass BSDF, Principled transmission) */
#define HY_CL_GGX_REFRACT 10u  /* GGX refraction, no Fresnel (Refraction BSDF) */
#define HY_CL_GGX_THIN    11u  /* light going through a thin sheet (Principled transmission with Thin Wall) */
/* The microfacet types above with the Beckmann distribution instead of GGX. */
#define HY_CL_BECKMANN     16u
#define HY_CL_GGX_F82_BECKMANN       (HY_CL_GGX_F82 | HY_CL_BECKMANN)
#define HY_CL_GGX_PLAIN_BECKMANN     (HY_CL_GGX_PLAIN | HY_CL_BECKMANN)
#define HY_CL_GGX_CONDUCTOR_BECKMANN (HY_CL_GGX_CONDUCTOR | HY_CL_BECKMANN)
#define HY_CL_GGX_GLASS_BECKMANN     (HY_CL_GGX_GLASS | HY_CL_BECKMANN)
#define HY_CL_GGX_REFRACT_BECKMANN   (HY_CL_GGX_REFRACT | HY_CL_BECKMANN)
/* Subsurface scattering. These have no value for a pair of directions: a path that picks one goes on inside the object. */
#define HY_CL_BSSRDF_BURLEY   32u
#define HY_CL_BSSRDF_WALK     33u
#define HY_CL_BSSRDF_SKIN     34u
#define HY_CL_BSSRDF_LEGACY   35u
#define HY_CL_ROUGH_TRANSLUCENT 36u  /* Oren-Nayar on the far side of a thin sheet, N points there */
/* closure/bsdf_hair.h, bsdf_principled_hair_*.h. Their low bits mean nothing to hy_cl_base(): test them first. */
#define HY_CL_HAIR_REFLECT   37u
#define HY_CL_HAIR_TRANSMIT  38u
#define HY_CL_HAIR_CHIANG    39u
#define HY_CL_HAIR_HUANG     40u
/* Macros where a material has no hair closure, so that its shader is the same as without them. */
#ifdef HY_HAIR_BSDF
bool hy_cl_is_hair(uint type) { return type >= HY_CL_HAIR_REFLECT && type <= HY_CL_HAIR_HUANG; }
/* SD_BSDF_HAS_TRANSMISSION: light reaches the point from behind through these (light picking). */
bool hy_cl_hair_transmits(uint type) { return type >= HY_CL_HAIR_TRANSMIT && type <= HY_CL_HAIR_HUANG; }
#else
#  define hy_cl_is_hair(type) false
#  define hy_cl_hair_transmits(type) false
#endif

/* ---- Per material settings -------------------------------------------- */
/* The generated material file defines these before including closures.hlsli:
 *   HY_MAX_CLOSURES          number of closure slots (0 allowed)
 *   HY_CL_TYPES              initializer list with the type of every slot
 *   HY_CAUSTICS_REFLECTIVE   0/1, integrator setting
 *   HY_CAUSTICS_REFRACTIVE   0/1, integrator setting
 *   HY_GLASS                 defined when a slot transmits light through a microfacet surface
 *   HY_FILTER_GLOSSY         1 / blur_glossy, or 0 when off
 * The engine sets HY_SSS for materials on objects with subsurface scattering: one more slot, for the diffuse closure
 * of a point where a path comes out of the object. */
#ifndef HY_MAX_CLOSURES
#  error "Define HY_MAX_CLOSURES (generated by compiler/compile_materials.py) before hayate_common.hlsli"
#endif

#ifndef HY_SSS
#  define HY_SSS 0
#endif
/* HY_HAIR: scenes with curves or points, and materials with hair closures, Curves Info or Point Info. */
#ifndef HY_HAIR
#  define HY_HAIR 0
#endif
#if HY_SSS
#  define HY_SLOTS (HY_MAX_CLOSURES + 1)
#else
#  define HY_SLOTS HY_MAX_CLOSURES
#endif

/* ---- Types -------------------------------------------------------------- */

/* Shading point. The engine fills it like Cycles' shader_setup_from_ray(). */
struct ShadeCtx {
  float3 P;       /* world position */
  float3 N;       /* smooth shading normal, flipped to the viewer side (sd->N) */
  float3 Ng;      /* geometric normal, flipped to the viewer side (sd->Ng) */
  float3 I;       /* direction towards the viewer (sd->wi) */
  bool backfacing;
  float dP;       /* compact differential radius of P: ray.dP + t * ray.dD */
  float dI;       /* compact differential of I: ray.dD */
  /* Derived with hy_ctx_differentials(). */
  float3 dPdx, dPdy; /* differential_from_compact(Ng, dP) */
  float2 du, dv;     /* (d/dx, d/dy) of the barycentrics */
  float ray_length;
  uint vis;        /* HY_VIS_* */
  uint path_flags; /* HY_PATH_* */
  uint bounce, diffuse_bounce, glossy_bounce, transmission_bounce, transparent_bounce;
  float min_ray_pdf; /* smallest bsdf pdf along the path, HY_FLT_MAX for camera rays */
  uint mesh, inst, prim;
  float2 bary;     /* weights of vertex 1 and 2 (same as DXR and Cycles) */
  float3x4 o2w, w2o;
  float obj_random;
  uint particle;
  float4 obj_color;
  float island;    /* Geometry > Random Per Island */
  uint rng;        /* random state for hy_ao / hy_bevel, owned by the engine */
#if HY_HAIR
  uint kind;       /* 0 triangle, 1 curve as a ribbon, 2 thick curve, 3 thick linear curve, 4 point */
  float3 dPdu;     /* world space sd->dPdu, already flipped on back faces */
  float3 dPdv;     /* sd->dPdv, the same way */
  float curve_v;   /* sd->v of a curve */
  float curve_radius;    /* object space radius of the curve at the hit */
  float3 curve_normal;   /* attribute "normal" of elliptical Huang hair, object space */
  float curve_thickness; /* curve_thickness() */
  float3 point_position; /* Point Info, world space */
  float point_radius;
#endif
};

/* One BSDF lobe. Which fields are used depends on the (static) slot type. */
struct Closure {
  float3 weight;        /* 0 = slot unused */
  float sample_weight;  /* 0 = slot unused */
  float3 N;
  float alpha;          /* GGX alpha (roughness^2); Oren-Nayar: roughness */
  float ior;            /* GGX: eta used by the dielectric Fresnel */
  float energy_scale;   /* multi-scatter GGX compensation */
  float3 f0;            /* GGX: F0; Oren-Nayar: multiscatter term */
  float3 fb;            /* F82: B term; Oren-Nayar: (a, b, -) */
#ifdef HY_ANISOTROPIC
  float3 T;             /* GGX: tangent, any length */
  float alpha_y;        /* GGX: across the tangent; 0 = isotropic */
#endif
#ifdef HY_GLASS
  float3 tint;          /* glass: tint of the reflection (fb: of the refraction) */
  float ior_front;      /* glass: IOR as entered, ior is the inverse on back faces */
#endif
#ifdef HY_HAIR_BSDF
  float4 hair;          /* Huang hair: R, TT, TRT factors, offset of its tables (hair.hlsli lists the other fields) */
#endif
};

struct Surface {
  float3 emission;
  float3 transparency;          /* weight of the straight-through closure, 0 when opaque */
  float transparency_sample_weight;
#ifdef HY_HOLDOUT
  float3 holdout;               /* weight of the Holdout closures */
#endif
#if HY_SLOTS > 0
  Closure cl[HY_SLOTS];
#endif
  /* Denoising features (film/denoising_passes.h). Already include albedo of all lobes at this hit.
   * Only written with HY_PATH_WANT_FEATURES. */
  float3 albedo;            /* diffuse albedo with roughness weighting */
  float3 specular_albedo;
  float3 normal;            /* world space, albedo weighted, NOT normalized (as Cycles accumulates it) */
  float feature_roughness;
  float feature_weight;     /* how much of the features belongs to this hit when following reflections */
  float opaque_albedo_sum;  /* average(albedo) of non transparent lobes, for blending */
};

/* ---- Functions the engine must define (declared here, bodies in the PSO template) ---- */

/* Mesh attribute, interpolated at explicit barycentrics (bump evaluates it at shifted ones).
 * The slot is the index in materials_meta.json "attrs" of the material. */
float hy_attr_f(ShadeCtx c, uint slot, float2 bary);
float3 hy_attr3(ShadeCtx c, uint slot, float2 bary);
float4 hy_attr4(ShadeCtx c, uint slot, float2 bary);
float4 hy_inst_attr(ShadeCtx c, uint slot);              /* Attribute node of the types Object, Instancer and View Layer */
float2 hy_uv(ShadeCtx c, uint slot, float2 bary);
#if HY_HAIR
bool hy_has_attr(ShadeCtx c, uint slot);                 /* does the geometry have it? */
#endif
/* Tangent of a UV map: xyz object space, interpolated without normalizing; w = sign. */
float4 hy_tangent(ShadeCtx c, uint slot);
/* Object space shading normal, interpolated, NOT normalized and NOT flipped on back faces. */
float3 hy_normal_os(ShadeCtx c);
/* Object space vertices of the triangle (c.prim). */
void hy_tri_vertices(ShadeCtx c, out float3 a, out float3 b, out float3 d);
/* Image lookup at the shading point: bilinear, given extension (0 repeat, 1 extend, 2 clip,
 * 3 mirror) and interpolation (0 closest, 1 linear, 2 cubic), result scene linear (Cycles order: filter,
 * then sRGB decode), straight alpha. The index is scene.json images[]. V grows upwards. */
float4 hy_tex(uint image, float2 uv, uint extension, uint interpolation);
float4 hy_tex_tiles(uint image, float2 uv, uint extension, uint interpolation);      /* UDIM */
/* Per frame value of a Value node, index in materials_meta.json "values". */
float hy_value(uint index);
float3 hy_value3(uint index);
float4 hy_moving_ramp(uint first, bool interpolate, float f);
/* World -> camera (Cycles convention: +Z is the viewing direction), shutter centre. */
float3x4 hy_world_to_camera();
/* svm/ao.h svm_ao(): returns the unoccluded fraction in [0, 1]. N = world shading normal. */
float hy_ao(inout ShadeCtx c, float3 N, float max_dist, uint samples, bool only_local, bool inside);
/* svm/bevel.h svm_bevel(): averaged world normal. */
float3 hy_bevel(inout ShadeCtx c, float radius, uint samples);

/* ---- Small helpers shared by engine and materials ---- */

#if HY_HAIR
/* Where Cycles treats curves and points differently from triangles. */
bool hy_on_curve(ShadeCtx c) { return c.kind >= 1u && c.kind <= 3u; }             /* PRIMITIVE_CURVE */
float3 hy_sample_Ng(ShadeCtx c, float3 N) { return hy_on_curve(c) ? N : c.Ng; }   /* bsdf_sample(): the closure normal */
float3 hy_geom_uv(ShadeCtx c, float3 uv)                                          /* Geometry > Parametric: v of ribbons */
{
  if (c.kind != 0u) {
    uv.x -= c.curve_v;
  }
  return uv;
}
float3 hy_bevel_any(inout ShadeCtx c, float radius, uint samples)                 /* svm_bevel() only finds triangles */
{
  if (c.kind != 0u) {
    return c.N;
  }
  return hy_bevel(c, radius, samples);
}
#  define HY_SAMPLE_NG(c, N) hy_sample_Ng(c, N)
#  define HY_GEOM_UV(c, uv) hy_geom_uv(c, uv)
#  define HY_BEVEL hy_bevel_any
/* Curves and points have no Generated coordinates of their own: Cycles takes the place in the object, svm_node_tangent() the one in the world. */
float3 hy_generated(ShadeCtx c, uint slot, float2 bary, float3 P)
{
  if (c.kind != 0u && !hy_has_attr(c, slot)) {
    return mul(c.w2o, float4(P, 1.0f));
  }
  return hy_attr3(c, slot, bary);
}
#  define HY_GENERATED(c, slot, bary, P) hy_generated(c, slot, bary, P)
#  define HY_TANGENT_GENERATED(c, slot, bary) (hy_has_attr(c, slot) ? hy_attr3(c, slot, bary) : c.kind != 0u ? c.P : (float3)0.0f)
#else
#  define HY_SAMPLE_NG(c, N) c.Ng
#  define HY_GEOM_UV(c, uv) uv
#  define HY_BEVEL hy_bevel
#  define HY_GENERATED(c, slot, bary, P) hy_attr3(c, slot, bary)
#  define HY_TANGENT_GENERATED(c, slot, bary) hy_attr3(c, slot, bary)
#endif

float3 hy_transform_point(float3x4 m, float3 p) { return mul(m, float4(p, 1.0f)); }
float3 hy_transform_dir(float3x4 m, float3 v) { return mul((float3x3)m, v); }
/* Normal transform: multiply by the transpose of the inverse. */
float3 hy_transform_dir_transposed(float3x4 m, float3 v) { return mul(v, (float3x3)m); }

/* util/math_float3.h make_orthonormals() */
void hy_make_orthonormals(const float3 N, out float3 a, out float3 b)
{
  if (N.x != N.y || N.x != N.z) {
    a = float3(N.z - N.y, N.x - N.z, N.y - N.x); /* (1,1,1) x N */
  }
  else {
    a = float3(N.z - N.y, N.x + N.z, -N.y - N.x); /* (-1,1,1) x N */
  }
  a = normalize(a);
  b = cross(N, a);
}

/* util/differential.h differential_dudv_compact(): fills c.dPdx, c.dPdy, c.du, c.dv from c.Ng and c.dP.
 * dPdu = P1 - P0, dPdv = P2 - P0 in world space, NOT flipped on back faces (flipped here). */
void hy_ctx_differentials(inout ShadeCtx c, float3 dPdu, float3 dPdv)
{
  float3 a, b;
  hy_make_orthonormals(c.Ng, a, b);
  c.dPdx = c.dP * a;
  c.dPdy = c.dP * b;
  if (c.backfacing) {
    dPdu = -dPdu;
    dPdv = -dPdv;
  }
  /* Most stable axes to project to 2D. */
  const float3 n = abs(c.Ng);
  float2 Pu = dPdu.xy, Pv = dPdv.xy, dx = c.dPdx.xy, dy = c.dPdy.xy;
  if (n.z < n.x || n.z < n.y) {
    if (n.y < n.x || n.y < n.z) {
      Pu.x = dPdu.y; Pv.x = dPdv.y; dx.x = c.dPdx.y; dy.x = c.dPdy.y;
    }
    Pu.y = dPdu.z; Pv.y = dPdv.z; dx.y = c.dPdx.z; dy.y = c.dPdy.z;
  }
  float det = Pu.x * Pv.y - Pv.x * Pu.y;
  if (det != 0.0f) {
    det = 1.0f / det;
  }
  c.du = float2(dx.x * Pv.y - dx.y * Pv.x, dy.x * Pv.y - dy.y * Pv.x) * det;
  c.dv = float2(dx.y * Pu.x - dx.x * Pu.y, dy.y * Pu.x - dy.x * Pu.y) * det;
}

#endif /* HAYATE_COMMON_HLSLI */

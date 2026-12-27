// SPDX-FileCopyrightText: 2026 Hayate authors
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstdint>
#include <map>
#include <string>
#include <vector>
struct MeshMove {   // a mesh whose materials move vertices
  uint32_t nv = 0, nt = 0; bool corner = false; std::vector<uint32_t> idx, vtx; std::vector<uint8_t> renew; std::map<std::string, std::vector<float>> uv; struct Part { int mat; uint32_t first, count; }; std::vector<Part> parts; std::vector<uint32_t> order;
};
void mesh_move(const MeshMove &m, const float *pos, const int16_t *nrm, const float *offset, std::vector<float> &out_pos, std::vector<int16_t> &out_nrm);
void mesh_original_normals(const int16_t *nrm, uint32_t nt, std::vector<int16_t> &out);      // as snorm16x4 per corner, w = 0 on flat triangles
void mesh_tangents(const MeshMove &m, const float *pos, const int16_t *nrm, const float *uv, std::vector<int16_t> &out);

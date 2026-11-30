// Tests of the level stages: every level has to be as manifold as the input, with the same open edges and no cracks.
#include <core/Types.hpp>
#include <flattening/Mosaic.hpp>
#include <hierarchy/LevelCracks.hpp>
#include <hierarchy/MeshletBuilder.hpp>
#include <hierarchy/RegionResampling.hpp>
#include <mesh/Mesh.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <map>
#include <random>
#include <set>
#include <utility>
#include <vector>

using namespace mopt;

namespace
{
int failures = 0;
#define CHECK(condition)                                                          \
    do {                                                                          \
        if (!(condition)) {                                                       \
            std::printf("%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, #condition); \
            failures++;                                                           \
        }                                                                         \
    } while (false)

using Edge = std::pair<uint32_t, uint32_t>;
using Position = std::array<float, 3>;

size_t EdgesWithExtraFaces(const Mesh& mesh)
{
    std::map<Edge, int> faces;
    for (const Vector3u& t : mesh.triIndexes) {
        for (int k = 0; k < 3; k++) faces[std::minmax(t[k], t[(k + 1) % 3])]++;
    }
    return std::count_if(faces.begin(), faces.end(), [](const auto& e) { return e.second > 2; });
}

// Open edges by position and direction. Edges used equally in both directions cancel out.
std::map<std::pair<Position, Position>, int> OpenEdges(const Mesh& mesh)
{
    std::map<std::pair<Position, Position>, int> net;
    const auto at = [&](uint32_t v) {
        const Vector3f p = mesh.vertexLocations[v];
        return Position{p.x(), p.y(), p.z()};
    };
    for (const Vector3u& t : mesh.triIndexes) {
        for (int k = 0; k < 3; k++) {
            const Position a = at(t[k]), b = at(t[(k + 1) % 3]);
            a < b ? net[{a, b}]++ : net[{b, a}]--;
        }
    }
    std::erase_if(net, [](const auto& e) { return e.second == 0; });
    return net;
}

double Area(const Mesh& mesh)
{
    double area = 0.0;
    for (const Vector3u& t : mesh.triIndexes) {
        const Vector3f a = mesh.vertexLocations[t.x()];
        area += 0.5 * (mesh.vertexLocations[t.y()] - a).cross(mesh.vertexLocations[t.z()] - a).norm();
    }
    return area;
}

// A region made of the given faces of the mesh, laid out at the given UVs.
Mosaic MakeMosaic(int id, const Mesh& mesh, const std::vector<size_t>& faces, const std::vector<Vector2d>& uv)
{
    static uint32_t nextMapId = 0;
    Mosaic mosaic(id);
    std::map<uint32_t, uint32_t> mapId;
    for (size_t f : faces) {
        const Vector3u t = mesh.triIndexes[f];
        Vector3u local;
        for (int k = 0; k < 3; k++) {
            const auto [it, inserted] = mapId.emplace(t[k], nextMapId);
            if (inserted) {
                mosaic.vertexMap[nextMapId] = mosaic.vertexes.size();
                mosaic.vertexes.emplace_back(t[k], nextMapId++);
                mosaic.vertexes.back().uv = uv[t[k]];
            }
            local[k] = it->second;
        }
        mosaic.faces.emplace_back(static_cast<uint32_t>(mosaic.faces.size()), f, t, local);
    }
    return mosaic;
}

ResampledSurface Resample(Mesh& mesh, const std::vector<Mosaic>& mosaics)
{
    mesh.updateVertexNormals();
    RegionResampleParams params;
    params.interiorFraction = 0.0;
    RegionResampler resampler(mesh, mosaics, params);
    resampler.sampleBlueNoise();
    resampler.relaxCvt();
    resampler.triangulate();
    resampler.lift();
    resampler.project(nullptr);
    resampler.splitRepeatedEdges();
    return resampler.reconstitute();
}

// Each flap below is a diamond between vertices 0 and 1, cut along its long diagonal. Its new triangulation is cut
// along the short one instead, which joins 0 and 1.
void AddFlap(Mesh& mesh, std::vector<Vector2d>& uv, float angle)
{
    const uint32_t first = static_cast<uint32_t>(mesh.vertexLocations.size());
    const Vector3f out(0.0f, std::cos(angle), std::sin(angle));
    mesh.vertexLocations.push_back(2.0f * out);
    mesh.vertexLocations.push_back(-2.0f * out);
    uv.push_back(Vector2d(0, 2));
    uv.push_back(Vector2d(0, -2));
    mesh.triIndexes.push_back(Vector3u(0, first + 1, first));
    mesh.triIndexes.push_back(Vector3u(1, first, first + 1));
}

void SplitsChordsOnAnotherBorder()
{
    // Regions 0 and 1 share the border 0-1. Region 2's new diagonal joins the same vertices.
    Mesh mesh;
    mesh.vertexLocations = {Vector3f(-1, 0, 0), Vector3f(1, 0, 0), Vector3f(0, 0, 3), Vector3f(0, 0, -3)};
    std::vector<Vector2d> uv = {Vector2d(-1, 0), Vector2d(1, 0), Vector2d(0, 3), Vector2d(0, -3)};
    mesh.triIndexes = {Vector3u(0, 1, 2), Vector3u(1, 0, 3)};
    AddFlap(mesh, uv, 0.0f);
    for (const Vector3u& t : mesh.triIndexes) {
        for (int k = 0; k < 3; k++) mesh.texcoords.push_back(uv[t[k]].cast<float>());
    }
    const Mesh input = mesh;
    CHECK(EdgesWithExtraFaces(input) == 0);
    const ResampledSurface out = Resample(mesh, {MakeMosaic(0, mesh, {0}, uv), MakeMosaic(1, mesh, {1}, uv),
                                                 MakeMosaic(2, mesh, {2, 3}, uv)});
    CHECK(EdgesWithExtraFaces(out.mesh) == 0);
    CHECK(OpenEdges(out.mesh) == OpenEdges(input));
    CHECK(std::abs(Area(out.mesh) - Area(input)) < 1e-5);
    // The new vertex is halfway along the diagonal, inside region 2.
    CHECK(out.mesh.vertexLocations.size() == input.vertexLocations.size() + 1);
    CHECK(out.mesh.triIndexes.size() == input.triIndexes.size() + 2);
    CHECK(std::count(out.faceRegion.begin(), out.faceRegion.end(), 2) == 4);
    CHECK(std::count(out.vertexRegion.begin(), out.vertexRegion.end(), 2) == 1);
    CHECK(out.mesh.texcoords.size() == 3 * out.mesh.triIndexes.size());
    for (size_t f = 0; f < out.mesh.triIndexes.size(); f++) {
        for (int k = 0; k < 3; k++) {
            const uint32_t v = out.mesh.triIndexes[f][k];
            if (out.vertexRegion[v] != 2) continue;
            CHECK(out.mesh.vertexLocations[v].norm() < 1e-6f);
            CHECK(out.mesh.texcoords[3 * f + k].norm() < 1e-6f);
        }
    }
}

void SplitsChordsOfSeveralRegions()
{
    // Three regions' new diagonals join 0 and 1. One can stay, and the others need vertices in different places.
    Mesh mesh;
    mesh.vertexLocations = {Vector3f(-1, 0, 0), Vector3f(1, 0, 0)};
    std::vector<Vector2d> uv = {Vector2d(-1, 0), Vector2d(1, 0)};
    for (int i = 0; i < 3; i++) AddFlap(mesh, uv, 1.0f * i);
    const Mesh input = mesh;
    CHECK(EdgesWithExtraFaces(input) == 0);
    const ResampledSurface out = Resample(mesh, {MakeMosaic(0, mesh, {0, 1}, uv), MakeMosaic(1, mesh, {2, 3}, uv),
                                                 MakeMosaic(2, mesh, {4, 5}, uv)});
    CHECK(EdgesWithExtraFaces(out.mesh) == 0);
    CHECK(OpenEdges(out.mesh) == OpenEdges(input));
    CHECK(std::abs(Area(out.mesh) - Area(input)) < 1e-5);
    CHECK(out.mesh.vertexLocations.size() == input.vertexLocations.size() + 2);
    std::set<Position> places;
    for (const Vector3f& p : out.mesh.vertexLocations) places.insert({p.x(), p.y(), p.z()});
    CHECK(places.size() == out.mesh.vertexLocations.size());
}

void KeepsTheBoundaryOfThinGaps()
{
    // A square with a gap between A-M-B and A-B. In UV, M is just on the wrong side of A-B, so the gap is inside out,
    // but far too thin to change the region's area noticeably.
    enum : uint32_t { A, M, B, TL, TR, BL, BR };
    Mesh mesh;
    const std::vector<Vector2d> uv = {Vector2d(-0.5, 0), Vector2d(0, -1e-7), Vector2d(0.5, 0), Vector2d(-1, 1),
                                      Vector2d(1, 1),    Vector2d(-1, -1),   Vector2d(1, -1)};
    for (const Vector2d& p : uv) mesh.vertexLocations.push_back(Vector3f(float(p.x()), float(p.y()), 0.0f));
    mesh.vertexLocations[M] = Vector3f(0.0f, 0.05f, 0.0f);
    mesh.triIndexes = {Vector3u(M, B, TR),  Vector3u(M, TR, TL), Vector3u(A, M, TL), Vector3u(B, A, BL),
                       Vector3u(B, BL, BR), Vector3u(A, TL, BL), Vector3u(B, BR, TR)};
    const Mesh input = mesh;
    CHECK(OpenEdges(input).size() == 7);
    const ResampledSurface out = Resample(mesh, {MakeMosaic(0, mesh, {0, 1, 2, 3, 4, 5, 6}, uv)});
    CHECK(EdgesWithExtraFaces(out.mesh) == 0);
    CHECK(OpenEdges(out.mesh) == OpenEdges(input));
}

// Two bumpy layers joined by small tunnels, with small holes. Regions meet at the same vertices on different sides
// of these, as they do in meshes of noisy scans.
Mesh LayersWithTunnels(int size, uint32_t seed)
{
    std::mt19937 rng(seed);
    const auto random = [&rng] { return static_cast<float>(rng() / 4294967296.0); };
    Mesh mesh;
    const uint32_t row = size + 1, layer = row * row;
    for (int side = 0; side < 2; side++) {
        for (int y = 0; y <= size; y++) {
            for (int x = 0; x <= size; x++) {
                const float z = std::sin(0.3f * x) * std::cos(0.25f * y) - 0.8f * side;
                mesh.vertexLocations.push_back(
                    Vector3f(x + 0.6f * (random() - 0.5f), y + 0.6f * (random() - 0.5f), z + 0.5f * random()));
            }
        }
    }
    std::set<uint32_t> used;  // no two holes or tunnels share a vertex, so there are no pinches
    for (int y = 0; y < size; y++) {
        for (int x = 0; x < size; x++) {
            const uint32_t a = y * row + x, b = a + 1, c = a + row, d = c + 1;
            for (const Vector3u& t : {Vector3u(a, b, d), Vector3u(a, d, c)}) {
                const Vector3u below(t.x() + layer, t.z() + layer, t.y() + layer);
                const bool inside = x > 0 && y > 0 && x < size - 1 && y < size - 1;
                const bool isFree = !used.count(t.x()) && !used.count(t.y()) && !used.count(t.z());
                const float choice = inside && isFree ? random() : 1.0f;
                if (choice < 0.4f) used.insert({t.x(), t.y(), t.z()});
                if (choice < 0.25f) {  // a tunnel
                    for (int k = 0; k < 3; k++) {
                        const uint32_t p = t[k], q = t[(k + 1) % 3];
                        mesh.triIndexes.push_back(Vector3u(p, q, q + layer));
                        mesh.triIndexes.push_back(Vector3u(p, q + layer, p + layer));
                    }
                    continue;
                }
                if (choice >= 0.33f) mesh.triIndexes.push_back(t);
                if (choice < 0.33f || choice >= 0.4f) mesh.triIndexes.push_back(below);
            }
        }
    }
    mesh.updateVertexNormals();
    mesh.texcoords.assign(3 * mesh.triIndexes.size(), Vector2f::Zero());  // skips the UV atlases
    return mesh;
}

void LevelsOfLayersWithTunnelsFit()
{
    // Without splitRepeatedEdges(), all of these have edges with extra faces, and cracks.
    for (uint32_t seed : {0u, 13u, 24u, 32u, 38u, 59u}) {
        const Mesh input = LayersWithTunnels(50, seed);
        CHECK(EdgesWithExtraFaces(input) == 0);
        MeshletParams params;
        params.maxDepth = 4;
        params.isometricUvs = false;
        params.relaxBorders = false;  // it can move vertices on open edges
        MeshletBuilder builder(params);
        builder.build(input);
        CHECK(builder.levels.size() >= 3);
        size_t extra = 0, changed = 0;
        for (const LodLevel& level : builder.levels) {
            extra += EdgesWithExtraFaces(level.simplified);
            changed += OpenEdges(level.simplified) != OpenEdges(input);
        }
        const int cracks = MeasureLevelCracks(builder.levels, builder.regionHierarchy).pairsWithCracks();
        std::printf("  seed %u: %zu edges with extra faces, %zu levels with other open edges, %d level pairs with cracks\n",
                    seed, extra, changed, cracks);
        CHECK(extra == 0);
        CHECK(changed == 0);
        CHECK(cracks == 0);
    }
}
}  // namespace

int main()
{
    const std::pair<const char*, void (*)()> tests[] = {
        {"SplitsChordsOnAnotherBorder", SplitsChordsOnAnotherBorder},
        {"SplitsChordsOfSeveralRegions", SplitsChordsOfSeveralRegions},
        {"KeepsTheBoundaryOfThinGaps", KeepsTheBoundaryOfThinGaps},
        {"LevelsOfLayersWithTunnelsFit", LevelsOfLayersWithTunnelsFit},
    };
    for (const auto& [name, test] : tests) {
        const int before = failures;
        test();
        std::printf("[%s] %s\n", failures == before ? " ok " : "FAIL", name);
    }
    return failures == 0 ? 0 : 1;
}

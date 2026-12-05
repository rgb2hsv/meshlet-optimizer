// Consumer smoke test: the packaged headers resolve under the spelling consumers use (<mesh/...>,
// <hierarchy/...>, which pull in Eigen, cereal, CDT, LBFGSpp and kdtree-cpp), and mopt_core links.
#include <hierarchy/MeshletBuilder.hpp>
#include <mesh/Mesh.hpp>

#include <cmath>
#include <cstdio>

int main()
{
    // A unit quad in the z = 0 plane, as two triangles.
    mopt::Mesh mesh;
    mesh.vertexLocations = {{0.f, 0.f, 0.f}, {1.f, 0.f, 0.f}, {1.f, 1.f, 0.f}, {0.f, 1.f, 0.f}};
    mesh.triIndexes = {{0u, 1u, 2u}, {0u, 2u, 3u}};
    mesh.updateVertexNormals();
    for (const auto& n : mesh.vertexNormals) {
        if (std::fabs(std::fabs(n[2]) - 1.0f) > 1e-5f) {
            std::puts("vertex normals are not +-z");
            return 1;
        }
    }
    std::puts("meshlet-optimizer test_package OK");
    return 0;
}

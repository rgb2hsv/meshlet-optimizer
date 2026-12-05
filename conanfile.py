from conan import ConanFile
from conan.tools.build import check_min_cppstd
from conan.tools.cmake import CMake, CMakeDeps, CMakeToolchain, cmake_layout


class MeshletOptimizerConan(ConanFile):
    name = "meshlet-optimizer"
    version = "0.1.0"
    description = "Meshlet hierarchy and chart builder (mopt_core)"
    license = "MIT"
    url = "https://github.com/rgb2hsv/meshlet-optimizer"
    package_type = "static-library"
    settings = "os", "arch", "compiler", "build_type"
    options = {"fPIC": [True, False], "openmp": [True, False], "with_app": [True, False]}
    default_options = {"fPIC": True, "openmp": True, "with_app": False}
    exports_sources = (
        "CMakeLists.txt", "src/*", "LICENSE", "assets/model/metasphere.ply",
        "external/CDT/CDT/include/*", "external/CDT/LICENSE",
        "external/LBFGSpp/include/*", "external/LBFGSpp/LICENSE.md",
        "external/meshoptimizer/demo/clusterlod.h",
    )

    def config_options(self):
        if self.settings.os == "Windows":
            del self.options.fPIC
        if self.settings.os == "Macos":
            # Apple clang ships no OpenMP runtime.
            self.options.openmp = False

    def validate(self):
        check_min_cppstd(self, 20)

    def requirements(self):
        self.requires("eigen/5.0.1", transitive_headers=True)
        self.requires("cereal/1.3.2", transitive_headers=True)
        self.requires("fmt/12.0.0", transitive_headers=True, transitive_libs=True)
        self.requires("happly/cci.20200822", transitive_headers=True)
        self.requires("meshoptimizer/1.3", transitive_headers=True, transitive_libs=True)
        self.requires("kdtree-cpp/0.1.0", transitive_headers=True)
        if self.options.with_app:
            self.requires("argparse/3.2", visible=False)

    def layout(self):
        cmake_layout(self)

    def generate(self):
        tc = CMakeToolchain(self)
        tc.cache_variables["MOPT_USE_CONAN"] = True
        tc.cache_variables["MOPT_BUILD_APP"] = bool(self.options.with_app)
        tc.cache_variables["MOPT_OPENMP"] = bool(self.options.openmp)
        tc.generate()
        CMakeDeps(self).generate()

    def build(self):
        cmake = CMake(self)
        cmake.configure()
        cmake.build()
        if self.options.with_app and not self.conf.get("tools.build:skip_test", default=True, check_type=bool):
            cmake.ctest()

    def package(self):
        CMake(self).install()

    def package_info(self):
        self.cpp_info.set_property("cmake_file_name", "meshlet-optimizer")
        core = self.cpp_info.components["mopt_core"]
        core.set_property("cmake_target_name", "meshlet-optimizer::mopt_core")
        core.libs = ["mopt_core"]
        core.includedirs = [
            "include/meshlet-optimizer",
            "include/meshlet-optimizer/third_party/CDT",
            "include/meshlet-optimizer/third_party/LBFGSpp",
        ]
        core.requires = ["eigen::eigen", "cereal::cereal", "fmt::fmt", "happly::happly",
                         "meshoptimizer::meshoptimizer", "kdtree-cpp::kdtree-cpp"]
        core.defines = ["EIGEN_INITIALIZE_MATRICES_BY_ZERO"]
        if self.settings.compiler == "msvc":
            core.defines += ["_USE_MATH_DEFINES", "NOMINMAX", "_CRT_SECURE_NO_WARNINGS"]
            core.cxxflags = ["/bigobj", "/utf-8", "/Zc:__cplusplus"]
        if self.options.openmp:
            if self.settings.compiler == "msvc":
                core.cxxflags.append("/openmp:llvm")
            else:
                core.cxxflags.append("-fopenmp")
                core.sharedlinkflags = ["-fopenmp"]
                core.exelinkflags = ["-fopenmp"]

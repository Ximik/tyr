#!/usr/bin/env python3
"""Exercise the real native Make rules with tiny sources in a temporary checkout.

No LibTorch, Lean, CUDA compilation, or workspace build artifacts are needed.
"""

from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import unittest


REPO = Path(__file__).resolve().parents[3]


class NativeBuildTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="tyr-native-build-")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.cc = self.root / "cc"
        for directory in ("cc/src", "cc/include/nested", "cc/tools",
                          "external/git/soxr", "external/git/gloo/gloo",
                          "external/git/cpp-httplib", "external/git/mbedtls/library",
                          "external/git/certifi/certifi", "external/git/miniaudio",
                          "external/git/zlib/contrib/minizip", "external/git/ffmpeg",
                          "external/wheels/torch/lib", "external/wheels/pyarrow",
                          "external/wheels/torch/include/torch/csrc/api/include/torch",
                          "lean/include"):
            (self.root / directory).mkdir(parents=True, exist_ok=True)
        (self.cc / "map").mkdir()
        for name in ("Makefile", "map/libTyrC.map", "map/libTyrC.exports"):
            shutil.copy(REPO / "cc" / name, self.cc / name)
        shutil.copy(REPO / "cc/tools/check_libstdcxx.sh", self.cc / "tools/check_libstdcxx.sh")
        (self.root / "external/git/soxr/CMakeLists.txt").touch()
        (self.root / "external/git/gloo/gloo/algorithm.h").touch()
        for name in ("cpp-httplib/httplib.h", "mbedtls/library/ssl_tls.c",
                     "certifi/certifi/cacert.pem", "miniaudio/miniaudio.c",
                     "zlib/zlib.h", "zlib/contrib/minizip/unzip.c", "ffmpeg/configure"):
            (self.root / "external/git" / name).touch()
        (self.root / "external/wheels/torch/include/torch/csrc/api/include/torch/torch.h").touch()
        arrow_libs = (("libarrow.2500.dylib", "libparquet.2500.dylib") if sys.platform == "darwin"
                      else ("libarrow.so.2500", "libparquet.so.2500"))
        for lib in arrow_libs:
            (self.root / "external/wheels/pyarrow" / lib).touch()
        self.header = self.cc / "include/nested/config.h"
        self.header.write_text("#define VALUE 3\n")
        (self.cc / "src/probe.cpp").write_text(
            '#include "nested/config.h"\nextern "C" int lean_tyr_probe() { return VALUE; }\n')
        # Apple's ar requires at least one member even for this unused fixture archive.
        for stub in ("soxr", "mbedtls", "miniaudio", "zlib", "minizip"):
            (self.cc / f"src/{stub}_stub.cpp").write_text(
                f'extern "C" int fixture_{stub}_stub() {{ return 0; }}\n')
        self.obj = self.cc / "build/probe.o"
        extension = "dylib" if sys.platform == "darwin" else "so"
        self.library = self.cc / f"build/libTyrC.{extension}"

    def make(self, target=None, jobs=1, **variables):
        target = target or str(self.library.relative_to(self.cc))
        defaults = {
            "LEAN_HOME": str(self.root / "lean"), "CUDA_HOME": "",
            "OBJ_FILES": "build/probe.o", "SRCS": "probe.cpp", "CU_SRCS": "",
            "MM_SRCS": "", "SOXR_SRCS": "", "SOXR_OBJS": "build/soxr_stub.o", "GPU": "H100",
            "MBEDTLS_OBJS": "build/mbedtls_stub.o", "MINIZIP_OBJS": "build/minizip_stub.o",
            "MINIAUDIO_OBJS": "build/miniaudio_stub.o", "ZLIB_OBJS": "build/zlib_stub.o",
            "FFMPEG_STAMP": "",
            "DEP_FILES": "build/probe.d build/soxr_stub.d", "DYLIB_LINK_FLAGS": "",
        }
        defaults.update(variables)
        result = subprocess.run(["make", "--no-print-directory", f"-j{jobs}", target] +
                                [f"{key}={value}" for key, value in defaults.items()],
                                cwd=self.cc, text=True, capture_output=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        return result

    def probe(self, library=None):
        (self.root / "main.cpp").write_text(
            '#include <cstdio>\nextern "C" int lean_tyr_probe();\nint main() { std::printf("%d", lean_tyr_probe()); }\n')
        subprocess.run(["c++", str(self.root / "main.cpp"), str(library or self.library),
                        "-o", str(self.root / "probe")], check=True, capture_output=True)
        return subprocess.check_output([str(self.root / "probe")], cwd=self.cc, text=True)

    def test_shared_library_tracks_its_dependency_archive(self):
        (self.cc / "src/probe.cpp").write_text(
            'extern "C" int fixture_dependency();\n'
            'extern "C" int lean_tyr_probe() { return fixture_dependency(); }\n')
        dependency_source = self.cc / "src/dependency.cpp"
        dependency_source.write_text('extern "C" int fixture_dependency() { return 3; }\n')
        dependency_archive = self.cc / "build/dependency/libfixture.a"
        shared = self.library
        settings = {
            "SOXR_OBJS": "build/dependency.o",
            "SOXR_LIB": "build/dependency/libfixture.a",
            "SOXR_LIBPATH": "build/dependency",
            "DYLIB_LINK_FLAGS": str(dependency_archive),
            "DEP_FILES": "build/probe.d build/dependency.d",
        }

        # Request the shared file directly: its own prerequisites must build
        # the archive before linking, even under parallel Make.
        self.make(str(shared.relative_to(self.cc)), jobs=4, **settings)
        self.assertEqual(self.probe(shared), "3")
        self.make("all", jobs=4, **settings)
        artifacts = [self.obj, dependency_archive, shared]
        original = [path.stat().st_mtime_ns for path in artifacts]
        self.make("all", jobs=4, **settings)
        self.assertEqual([path.stat().st_mtime_ns for path in artifacts], original,
                         "unchanged objects/archive/shared library must not rebuild")

        time.sleep(1.05)  # Whole-second mtime precision in Apple's Make 3.81.
        dependency_source.write_text('extern "C" int fixture_dependency() { return 17; }\n')
        self.make("all", jobs=4, **settings)
        changed = [path.stat().st_mtime_ns for path in artifacts]
        self.assertEqual(changed[0], original[0], "unrelated primary object rebuilt")
        self.assertNotEqual(changed[1], original[1], "dependency archive was not rebuilt")
        self.assertNotEqual(changed[2], original[2], "shared library did not relink")
        self.assertEqual(self.probe(shared), "17", "shared library retained old dependency code")
        self.make("all", jobs=4, **settings)
        self.assertEqual([path.stat().st_mtime_ns for path in artifacts], changed)

    def test_header_and_effective_configuration_invalidation(self):
        self.make()
        self.assertEqual(self.probe(), "3")
        first = self.obj.stat().st_mtime_ns
        self.make()
        self.assertEqual(self.obj.stat().st_mtime_ns, first, "unchanged build recompiled")

        # Apple's bundled GNU Make 3.81 compares mtimes at whole-second
        # precision. Separate edits from the preceding successful compile.
        time.sleep(1.05)
        self.header.write_text("#define VALUE 11\n")
        self.make()
        self.assertNotEqual(self.obj.stat().st_mtime_ns, first)
        self.assertEqual(self.probe(), "11")
        second = self.obj.stat().st_mtime_ns
        time.sleep(1.05)
        self.make(GPU="GB10")
        self.assertNotEqual(self.obj.stat().st_mtime_ns, second)
        self.assertIn("GPU_CODE=sm_121\n", (self.cc / "build/build-flags.txt").read_text())
        third = self.obj.stat().st_mtime_ns
        self.make(GPU="GB10")
        self.assertEqual(self.obj.stat().st_mtime_ns, third)

        # Dependency stubs allow a removed/renamed header when its consumer is
        # updated too; an old .d file must not break the incremental build.
        time.sleep(1.05)
        self.header.rename(self.header.with_name("renamed.h"))
        (self.cc / "src/probe.cpp").write_text(
            '#include "nested/renamed.h"\nextern "C" int lean_tyr_probe() { return VALUE; }\n')
        self.make(GPU="GB10")
        incremental = self.probe()
        shutil.rmtree(self.cc / "build")
        self.make(GPU="GB10")
        self.assertEqual(self.probe(), incremental)

    def test_configuration_values_are_shell_quoted(self):
        value = "-DNAME='quoted value' -DOTHER=literal"
        self.make("build/build-flags.txt", EXTRA_CXX_FLAGS=value)
        flags = (self.cc / "build/build-flags.txt").read_text().splitlines()
        self.assertIn("EXTRA_CXX_FLAGS=" + value, flags)

    def test_external_dir_override_and_c_api_exports(self):
        external = self.root / "shared_external"
        shutil.move(str(self.root / "external"), str(external))
        (self.cc / "src/probe.cpp").write_text(
            'extern "C" int lean_tyr_probe() { return 5; }\n'
            'extern "C" int tyr_c_probe_helper() { return 19; }\n'
            'extern "C" int private_hidden_helper() { return 23; }\n')
        self.make(TYR_EXTERNAL_DIR=str(external))
        self.assertEqual(self.probe(), "5")

        flags = (self.cc / "build/build-flags.txt").read_text()
        self.assertIn(f"TORCHDIR={external}/wheels/torch\n", flags)
        self.assertIn(f"ARROW_DIR={external}/wheels/pyarrow\n", flags)
        self.assertIn(f"SOXR_DIR={external}/git/soxr\n", flags)

        nm_args = (["nm", "-gU", str(self.library)] if sys.platform == "darwin"
                   else ["nm", "-D", "--defined-only", str(self.library)])
        symbols = subprocess.check_output(nm_args, text=True)
        self.assertIn("lean_tyr_probe", symbols)
        self.assertIn("tyr_c_probe_helper", symbols)
        self.assertNotIn("private_hidden_helper", symbols)


if __name__ == "__main__":
    unittest.main()

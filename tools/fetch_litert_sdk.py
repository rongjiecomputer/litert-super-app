#!/usr/bin/env python3
"""Download the LiteRT C/C++ SDK headers and prebuilt runtime libraries.

Run once after cloning (and again whenever LITERT_SNAPSHOT below changes):

    py -I tools/fetch_litert_sdk.py                 # headers + host platform
    py -I tools/fetch_litert_sdk.py --platform android_arm64
    py -I tools/fetch_litert_sdk.py --all           # every supported platform
    py -I tools/fetch_litert_sdk.py --source local  # DLLs from a LiteRT bazel build

The upstream archive is ~360 MB, but this script reads only the zip's central
directory plus the members it needs (HTTP range requests), so a typical run
downloads 40-60 MB.

Layout produced (both directories are git-ignored):

    litert_cc_sdk/              C/C++ headers + CMake files from the archive
                                (reference for lib/core/litert/ffi.dart)
    litert_runtime/<platform>/  libLiteRt + GPU accelerator libraries that the
                                platform builds bundle next to the app binary
                                (windows/CMakeLists.txt, macos/Runner Xcode
                                build phase, android/app/build.gradle.kts)

On Windows the GPU accelerator (WebGPU/D3D12 via Dawn) also needs the DirectX
Shader Compiler runtime (dxcompiler.dll, dxil.dll). They are copied from the
DirectXShaderCompiler GitHub release (pinned). The Windows SDK copy is only an
offline fallback: older SDK builds are too old for the accelerator.

--source local swaps the official prebuilts for the libraries of a local LiteRT
checkout built with bazel (--litert-dir or $LITERT_DIR, default ../LiteRT next
to this repository):

    bazel build -c opt //litert/c:libLiteRt.dll \
        //litert/runtime/accelerators/gpu:libLiteRtWebGpuAccelerator.dll

Headers listed in that checkout's litert_cc_sdk_{hdrs,srcs}.txt are copied over
the archive's, so headers and DLLs stay from the same source. Local mode copies
on every run (bazel-out changes under you) and, after the first run, stays
offline; switching from prebuilt to local reuses the existing headers, while
switching back to prebuilt re-fetches everything. Currently windows_x86_64 only.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import shutil
import stat
import sys
import urllib.request
import zipfile
from pathlib import Path

# Dated snapshot of the nightly prebuilts. Headers and runtime libraries must
# come from the same snapshot, so bump this deliberately, never use "latest".
LITERT_SNAPSHOT = "20261220"
LITERT_URL = (
    "https://storage.googleapis.com/litert/binaries/nightly/archive/"
    f"litert_prebuilts_{LITERT_SNAPSHOT}.zip"
)
# DirectX Shader Compiler runtime for the WebGPU/D3D12 accelerator. Dawn needs a
# recent build: the dxcompiler.dll in older Windows SDKs fails device creation
# with E_NOINTERFACE, so pin a release instead of using the SDK copy.
DXC_URL = (
    "https://github.com/microsoft/DirectXShaderCompiler/releases/download/"
    "v1.9.2609/dxc_2026_09_29.zip"
)

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_LITERT_DIR = ROOT.parent / "LiteRT"
SDK_DIR = ROOT / "litert_cc_sdk"
RUNTIME_DIR = ROOT / "litert_runtime"

# Archive sub-directories we know how to bundle.
PLATFORMS = ("windows_x86_64", "macos_arm64", "android_arm64")
RUNTIME_SUFFIXES = (".dll", ".dylib", ".so")
# Vendor NPU plugins are not used by this app; skip them to save space.
SKIP_MARKERS = ("Dispatch_", "CompilerPlugin_")
# LiteRT registers the first GPU accelerator library that loads, so Android
# bundles only the OpenCL/GL one (the WebGPU one is for Windows/Linux).
SKIP_BY_PLATFORM = {"android_arm64": ("WebGpu",)}
# Gradle's jniLibs wants <dir>/<abi>/lib*.so.
SUBDIR_BY_PLATFORM = {"android_arm64": "arm64-v8a"}


# Libraries to take from <litert>/bazel-bin for --source local, per platform.
LOCAL_LIBS = {
    "windows_x86_64": {
        "libLiteRt.dll": "litert/c/libLiteRt.dll",
        "libLiteRtWebGpuAccelerator.dll":
            "litert/runtime/accelerators/gpu/libLiteRtWebGpuAccelerator.dll",
    },
}


def host_platform() -> str:
    if sys.platform == "win32":
        return "windows_x86_64"
    if sys.platform == "darwin":
        return "macos_arm64"
    raise SystemExit("Unsupported host; pass --platform explicitly.")


class RangeFile(io.RawIOBase):
    """Seekable read-only file backed by HTTP range requests."""

    def __init__(self, url: str) -> None:
        self.url = url
        head = urllib.request.Request(url, method="HEAD")
        with urllib.request.urlopen(head) as r:
            self.size = int(r.headers["Content-Length"])
        self.pos = 0

    def seekable(self) -> bool:
        return True

    def readable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = 0) -> int:
        self.pos = {0: offset, 1: self.pos + offset, 2: self.size + offset}[whence]
        return self.pos

    def read(self, n: int = -1) -> bytes:
        if n < 0 or self.pos + n > self.size:
            n = self.size - self.pos
        if n <= 0:
            return b""
        out = bytearray()
        # Large members are fetched in chunks so a dropped connection only
        # costs one chunk.
        while n > 0:
            take = min(n, 8 << 20)
            end = self.pos + take - 1
            req = urllib.request.Request(
                self.url, headers={"Range": f"bytes={self.pos}-{end}"}
            )
            with urllib.request.urlopen(req) as r:
                chunk = r.read()
            if not chunk:
                break
            out += chunk
            self.pos += len(chunk)
            n -= len(chunk)
        return bytes(out)

    def readinto(self, b) -> int:
        data = self.read(len(b))
        b[: len(data)] = data
        return len(data)


def extract(z: zipfile.ZipFile, info: zipfile.ZipInfo, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    with z.open(info) as src, open(dest, "wb") as out:
        shutil.copyfileobj(src, out, 1 << 20)


def runtime_members(z: zipfile.ZipFile, platform: str) -> list[zipfile.ZipInfo]:
    prefix = platform + "/"
    found = []
    for info in z.infolist():
        name = info.filename
        if not name.startswith(prefix) or info.is_dir():
            continue
        base = name[len(prefix):]
        if "/" in base or not base.endswith(RUNTIME_SUFFIXES):
            continue
        if any(m in base for m in SKIP_MARKERS + SKIP_BY_PLATFORM.get(platform, ())):
            continue
        found.append(info)
    return found


def remove_tree(path: Path) -> None:
    # Windows refuses to unlink read-only files (e.g. libraries copied from
    # bazel-out by an earlier run or by hand).
    def clear_readonly(func, name, _exc):
        os.chmod(name, stat.S_IWRITE)
        func(name)

    shutil.rmtree(path, onexc=clear_readonly)


def copy_file(src: Path, dest: Path) -> None:
    # copyfile, not copy2: bazel outputs are read-only and that mode would make
    # the next run's rmtree fail on Windows.
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dest)
    print(f"  {src} ({src.stat().st_size / 1e6:.1f} MB)")


def local_dawn_dll(litert: Path) -> Path:
    # --config=dawn_from_source builds Dawn with CMake inside bazel's output
    # base; the webgpu_dawn.dll under bazel-bin is a 20 KB link stub.
    output_base = (litert / "bazel-out").resolve().parents[2]
    return (output_base / "external" / "dawn" / "_litert_dawn_build"
            / "Release" / "webgpu_dawn.dll")


def copy_local_runtime(platform: str, dest: Path, litert: Path) -> None:
    libs = LOCAL_LIBS.get(platform)
    if libs is None:
        raise SystemExit(f"--source local does not support {platform} yet.")
    bazel_bin = litert / "bazel-bin"
    if not bazel_bin.exists():
        raise SystemExit(
            f"{bazel_bin} not found: build LiteRT with bazel first (see --help)."
        )
    for name, rel in libs.items():
        src = bazel_bin / rel
        if not src.is_file():
            raise SystemExit(f"{src} not built: bazel build //{Path(rel).parent.as_posix()}:{name}")
        copy_file(src, dest / name)
    if platform == "windows_x86_64":
        dawn = local_dawn_dll(litert)
        if dawn.is_file():
            copy_file(dawn, dest / dawn.name)
        else:
            print(f"  warning: {dawn} missing; build with --config=dawn_from_source "
                  "or supply webgpu_dawn.dll yourself.")


def overlay_local_headers(litert: Path) -> None:
    n = 0
    for manifest in ("litert_cc_sdk_hdrs.txt", "litert_cc_sdk_srcs.txt"):
        for rel in (SDK_DIR / manifest).read_text().split():
            src = litert / rel
            if src.is_file():
                dest = SDK_DIR / rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(src, dest)
                n += 1
    print(f"  headers: {n} files from {litert}")


def fetch_sdk(force: bool, platforms: list[str], source: str, litert: Path) -> None:
    stamp = RUNTIME_DIR / ".snapshot"
    wanted = set(platforms)
    prev = json.loads(stamp.read_text()) if stamp.exists() and not force else {}
    # A different source (or snapshot) invalidates headers and libs together.
    current = (
        prev.get("source", "prebuilt") == source
        and (source == "local" or prev.get("snapshot") == LITERT_SNAPSHOT)
        and SDK_DIR.exists()
    )
    have = set(prev.get("platforms", [])) if current else set()
    missing = wanted if source == "local" else wanted - have
    if not missing and SDK_DIR.exists():
        print(f"LiteRT {LITERT_SNAPSHOT} already present for {sorted(wanted)}.")
        return

    archive: list[zipfile.ZipFile] = []

    def open_archive() -> zipfile.ZipFile:
        if not archive:
            print(f"Reading {LITERT_URL}")
            archive.append(zipfile.ZipFile(RangeFile(LITERT_URL)))
        return archive[0]

    # The header manifests only ship in the archive, but an existing tree already
    # has them and the local overlay replaces every file they list.
    reuse_headers = source == "local" and (SDK_DIR / "litert_cc_sdk_hdrs.txt").exists()
    if not current and not reuse_headers:
        z = open_archive()
        if SDK_DIR.exists():
            remove_tree(SDK_DIR)
        n = 0
        for info in z.infolist():
            if info.filename.startswith("litert_cc_sdk/") and not info.is_dir():
                extract(z, info, ROOT / info.filename)
                n += 1
        print(f"  headers: {n} files -> {SDK_DIR.relative_to(ROOT)}/")
    if source == "local":
        overlay_local_headers(litert)

    for platform in sorted(missing):
        root = RUNTIME_DIR / platform
        dest = root / SUBDIR_BY_PLATFORM.get(platform, "")
        # Repeated local runs overwrite in place so dxcompiler/dxil are kept
        # instead of being re-downloaded; any other switch starts clean.
        keep = source == "local" and prev.get("source") == "local"
        if root.exists() and not keep:
            remove_tree(root)
        if source == "local":
            copy_local_runtime(platform, dest, litert)
        else:
            z = open_archive()
            members = runtime_members(z, platform)
            if not members:
                raise SystemExit(f"No runtime libraries for {platform} in archive.")
            for info in members:
                print(f"  {info.filename} ({info.file_size / 1e6:.1f} MB)")
                extract(z, info, dest / Path(info.filename).name)
        if platform == "windows_x86_64":
            fetch_dxc(dest)

    RUNTIME_DIR.mkdir(exist_ok=True)
    stamp.write_text(
        json.dumps({
            "source": source,
            "snapshot": LITERT_SNAPSHOT if source == "prebuilt" else None,
            "platforms": sorted(have | wanted),
        })
    )


def fetch_dxc(dest: Path) -> None:
    names = ("dxcompiler.dll", "dxil.dll")
    if all((dest / n).exists() for n in names):
        print("  DirectXShaderCompiler runtime already present")
        return
    print("  DirectXShaderCompiler runtime")
    try:
        # GitHub's release redirect rejects HEAD, so fetch the 32 MB zip whole.
        with urllib.request.urlopen(DXC_URL, timeout=120) as r:
            z = zipfile.ZipFile(io.BytesIO(r.read()))
        for n in names:
            extract(z, z.getinfo(f"bin/x64/{n}"), dest / n)
        print(f"  {', '.join(names)} from {DXC_URL.rsplit('/', 1)[1]}")
        return
    except Exception as e:  # offline / GitHub unreachable: try the Windows SDK
        print(f"  download failed ({e}); trying the Windows SDK copy")
    kits = Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)"))
    redist = kits / "Windows Kits" / "10" / "Redist" / "D3D" / "x64"
    if not all((redist / n).exists() for n in names):
        raise SystemExit("dxcompiler.dll / dxil.dll unavailable (no network, no Windows SDK).")
    for n in names:
        shutil.copy2(redist / n, dest / n)
    print(f"  copied from {redist} (may be too old for the GPU accelerator)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument(
        "--platform", action="append", choices=PLATFORMS,
        help="runtime platform(s) to fetch (default: host)",
    )
    ap.add_argument("--all", action="store_true", help="fetch every platform")
    ap.add_argument("--force", action="store_true", help="re-download everything")
    ap.add_argument(
        "--source", choices=("prebuilt", "local"), default="prebuilt",
        help="official nightly prebuilts (default) or a local LiteRT bazel build",
    )
    ap.add_argument(
        "--litert-dir", type=Path,
        default=Path(os.environ.get("LITERT_DIR", DEFAULT_LITERT_DIR)),
        help="LiteRT checkout for --source local (default: $LITERT_DIR or ../LiteRT)",
    )
    args = ap.parse_args()
    platforms = list(PLATFORMS) if args.all else (args.platform or [host_platform()])
    fetch_sdk(args.force, platforms, args.source, args.litert_dir.resolve())
    print("Done.")


if __name__ == "__main__":
    main()

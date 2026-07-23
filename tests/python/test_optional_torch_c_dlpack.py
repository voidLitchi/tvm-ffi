# Licensed to the Apache Software Foundation (ASF) under one
# or more contributor license agreements.  See the NOTICE file
# distributed with this work for additional information
# regarding copyright ownership.  The ASF licenses this file
# to you under the Apache License, Version 2.0 (the
# "License"); you may not use this file except in compliance
# with the License.  You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing,
# software distributed under the License is distributed on an
# "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
# KIND, either express or implied.  See the License for the
# specific language governing permissions and limitations
# under the License.

from __future__ import annotations

import ctypes
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

try:
    import torch
    import torch.version
except ImportError:
    torch = None  # ty: ignore[invalid-assignment]


import tvm_ffi
from tvm_ffi import _optional_torch_c_dlpack

IS_WINDOWS = sys.platform.startswith("win")
IS_DARWIN = sys.platform == "darwin"


@pytest.mark.parametrize(
    (
        "has_existing_api",
        "cuda_available",
        "hip_version",
        "ascend_available",
        "is_windows",
        "is_darwin",
        "expected",
    ),
    [
        pytest.param(False, False, None, None, False, False, False, id="missing-api"),
        pytest.param(True, False, None, None, False, False, True, id="cpu"),
        pytest.param(True, True, None, None, False, False, True, id="cuda"),
        pytest.param(True, True, "6.3", None, False, False, False, id="rocm"),
        pytest.param(True, False, None, True, False, False, False, id="ascend"),
        pytest.param(
            True,
            False,
            None,
            True,
            True,
            False,
            True,
            id="ascend-windows-fallback",
        ),
        pytest.param(
            True,
            False,
            None,
            True,
            False,
            True,
            True,
            id="ascend-macos-fallback",
        ),
    ],
)
def test_should_use_existing_torch_dlpack_api(
    monkeypatch: pytest.MonkeyPatch,
    has_existing_api: bool,
    cuda_available: bool,
    hip_version: str | None,
    ascend_available: bool | None,
    is_windows: bool,
    is_darwin: bool,
    expected: bool,
) -> None:
    tensor_cls = type("Tensor", (), {})
    if has_existing_api:
        tensor_cls.__dlpack_c_exchange_api__ = object()
    torch_module = SimpleNamespace(
        Tensor=tensor_cls,
        cuda=SimpleNamespace(is_available=lambda: cuda_available),
        version=SimpleNamespace(hip=hip_version),
    )
    if ascend_available is not None:
        torch_module.npu = SimpleNamespace(is_available=lambda: ascend_available)
    monkeypatch.setattr(_optional_torch_c_dlpack, "IS_WINDOWS", is_windows)
    monkeypatch.setattr(_optional_torch_c_dlpack, "IS_DARWIN", is_darwin)

    assert _optional_torch_c_dlpack._should_use_existing_torch_dlpack_api(torch_module) is expected


@pytest.mark.skipif(torch is None, reason="torch is not installed")
@pytest.mark.parametrize(
    ("device_options", "expected"),
    [
        pytest.param((), (False, False, False), id="cpu"),
        pytest.param(("--build-with-cuda",), (True, False, False), id="cuda"),
        pytest.param(("--build-with-rocm",), (False, True, False), id="rocm"),
        pytest.param(("--build-with-ascend",), (False, False, True), id="ascend"),
    ],
)
def test_build_device_option_selection(
    monkeypatch: pytest.MonkeyPatch,
    device_options: tuple[str, ...],
    expected: tuple[bool, bool, bool],
) -> None:
    from tvm_ffi.utils import _build_optional_torch_c_dlpack  # noqa: PLC0415

    monkeypatch.setattr(_build_optional_torch_c_dlpack, "IS_WINDOWS", False)
    monkeypatch.setattr(_build_optional_torch_c_dlpack, "IS_DARWIN", False)
    args = _build_optional_torch_c_dlpack._parse_args(device_options)

    assert (
        args.build_with_cuda,
        args.build_with_rocm,
        args.build_with_ascend,
    ) == expected


@pytest.mark.skipif(torch is None, reason="torch is not installed")
@pytest.mark.parametrize(
    "device_options",
    [
        pytest.param(("--build-with-cuda", "--build-with-rocm"), id="cuda-rocm"),
        pytest.param(("--build-with-cuda", "--build-with-ascend"), id="cuda-ascend"),
        pytest.param(("--build-with-rocm", "--build-with-ascend"), id="rocm-ascend"),
        pytest.param(
            ("--build-with-cuda", "--build-with-rocm", "--build-with-ascend"),
            id="cuda-rocm-ascend",
        ),
    ],
)
def test_build_device_options_are_mutually_exclusive(
    monkeypatch: pytest.MonkeyPatch,
    device_options: tuple[str, ...],
) -> None:
    from tvm_ffi.utils import _build_optional_torch_c_dlpack  # noqa: PLC0415

    monkeypatch.setattr(_build_optional_torch_c_dlpack, "IS_WINDOWS", False)
    monkeypatch.setattr(_build_optional_torch_c_dlpack, "IS_DARWIN", False)

    with pytest.raises(SystemExit) as exc_info:
        _build_optional_torch_c_dlpack._parse_args(device_options)

    assert exc_info.value.code == 2


@pytest.mark.skipif(torch is None, reason="torch is not installed")
@pytest.mark.parametrize(
    ("is_windows", "is_darwin"),
    [
        pytest.param(True, False, id="windows"),
        pytest.param(False, True, id="macos"),
    ],
)
def test_ascend_build_is_rejected_on_unsupported_platforms(
    monkeypatch: pytest.MonkeyPatch,
    is_windows: bool,
    is_darwin: bool,
) -> None:
    from tvm_ffi.utils import _build_optional_torch_c_dlpack  # noqa: PLC0415

    monkeypatch.setattr(_build_optional_torch_c_dlpack, "IS_WINDOWS", is_windows)
    monkeypatch.setattr(_build_optional_torch_c_dlpack, "IS_DARWIN", is_darwin)

    with pytest.raises(SystemExit) as exc_info:
        _build_optional_torch_c_dlpack._parse_args(["--build-with-ascend"])

    assert exc_info.value.code == 2


@pytest.mark.skipif(torch is None, reason="torch is not installed")
def test_build_torch_c_dlpack_extension() -> None:
    assert torch is not None
    build_script = Path(tvm_ffi.__file__).parent / "utils" / "_build_optional_torch_c_dlpack.py"
    suffix = ".dll" if IS_WINDOWS else ".so"
    libname = f"libtorch_c_dlpack_addon_test{suffix}"
    args = [
        sys.executable,
        str(build_script),
        "--output-dir",
        "./output-dir",
        "--libname",
        libname,
    ]
    if torch.cuda.is_available():
        if torch.version.cuda is not None:
            args.append("--build-with-cuda")
        elif torch.version.hip is not None:
            args.append("--build-with-rocm")
        else:
            raise ValueError("Cannot determine whether to build with CUDA or ROCm.")
    elif (
        not IS_WINDOWS
        and not IS_DARWIN
        and hasattr(torch, "npu")
        and torch.npu.is_available()
    ):
        args.append("--build-with-ascend")
    subprocess.run(args, check=True)

    lib_path = str((Path("./output-dir") / libname).resolve())
    assert Path(lib_path).exists()

    lib = ctypes.CDLL(lib_path)
    func = lib.TorchDLPackExchangeAPIPtr
    func.restype = ctypes.c_int64
    ptr = func()
    assert ptr != 0


@pytest.mark.skipif(torch is None, reason="torch is not installed")
def test_parallel_build() -> None:
    build_script = Path(tvm_ffi.__file__).parent / "utils" / "_build_optional_torch_c_dlpack.py"
    num_processes = 4
    output_dir = "./output-dir-parallel"
    suffix = ".dll" if IS_WINDOWS else ".so"
    libname = f"libtorch_c_dlpack_addon_test{suffix}"
    processes = []
    for i in range(num_processes):
        p = subprocess.Popen(
            [sys.executable, str(build_script), "--output-dir", output_dir, "--libname", libname]
        )
        processes.append((p, output_dir))

    for p, output_dir in processes:
        p.wait()
        assert p.returncode == 0
    lib_path = str(Path(f"{output_dir}/{libname}").resolve())
    assert Path(lib_path).exists()


if __name__ == "__main__":
    pytest.main([__file__])

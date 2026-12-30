"""推理用的 CUDA 运行时。只在流程线程初始化，不在解码热路径上分配锁页内存。"""

from __future__ import annotations

import ctypes
from ctypes import byref, c_size_t, c_void_p

import numpy as np

_cuda = ctypes.CDLL("libcudart.so.12")

_H2D = 1
_D2H = 2
_CAPTURE_GLOBAL = 0

_cuda.cudaSetDevice.argtypes = [ctypes.c_int]
_cuda.cudaSetDevice.restype = ctypes.c_int
_cuda.cudaStreamCreate.argtypes = [ctypes.POINTER(c_void_p)]
_cuda.cudaStreamCreate.restype = ctypes.c_int
_cuda.cudaStreamSynchronize.argtypes = [c_void_p]
_cuda.cudaStreamSynchronize.restype = ctypes.c_int
_cuda.cudaStreamDestroy.argtypes = [c_void_p]
_cuda.cudaStreamDestroy.restype = ctypes.c_int
_cuda.cudaMalloc.argtypes = [ctypes.POINTER(c_void_p), c_size_t]
_cuda.cudaMalloc.restype = ctypes.c_int
_cuda.cudaFree.argtypes = [c_void_p]
_cuda.cudaFree.restype = ctypes.c_int
_cuda.cudaMallocHost.argtypes = [ctypes.POINTER(c_void_p), c_size_t]
_cuda.cudaMallocHost.restype = ctypes.c_int
_cuda.cudaFreeHost.argtypes = [c_void_p]
_cuda.cudaFreeHost.restype = ctypes.c_int
_cuda.cudaMemcpyAsync.argtypes = [c_void_p, c_void_p, c_size_t, ctypes.c_int, c_void_p]
_cuda.cudaMemcpyAsync.restype = ctypes.c_int
_cuda.cudaMemsetAsync.argtypes = [c_void_p, ctypes.c_uint, c_size_t, c_void_p]
_cuda.cudaMemsetAsync.restype = ctypes.c_int
_cuda.cudaStreamBeginCapture.argtypes = [c_void_p, ctypes.c_int]
_cuda.cudaStreamBeginCapture.restype = ctypes.c_int
_cuda.cudaStreamEndCapture.argtypes = [c_void_p, ctypes.POINTER(c_void_p)]
_cuda.cudaStreamEndCapture.restype = ctypes.c_int
_cuda.cudaGraphInstantiate.argtypes = [ctypes.POINTER(c_void_p), c_void_p, ctypes.c_ulonglong]
_cuda.cudaGraphInstantiate.restype = ctypes.c_int
_cuda.cudaGraphLaunch.argtypes = [c_void_p, c_void_p]
_cuda.cudaGraphLaunch.restype = ctypes.c_int
_cuda.cudaGraphExecDestroy.argtypes = [c_void_p]
_cuda.cudaGraphExecDestroy.restype = ctypes.c_int
_cuda.cudaGraphDestroy.argtypes = [c_void_p]
_cuda.cudaGraphDestroy.restype = ctypes.c_int


def set_device() -> None:
    _check(_cuda.cudaSetDevice(0), "cudaSetDevice")


def _check(err: int, what: str) -> None:
    if err != 0:
        raise RuntimeError(f"CUDA {what} 失败，错误码 {err}")


class CudaStream:
    def __init__(self) -> None:
        self._handle = c_void_p()
        _check(_cuda.cudaSetDevice(0), "cudaSetDevice")
        _check(_cuda.cudaStreamCreate(byref(self._handle)), "cudaStreamCreate")

    @property
    def handle(self) -> int:
        return self._handle.value or 0

    def sync(self) -> None:
        _check(_cuda.cudaStreamSynchronize(self._handle), "cudaStreamSynchronize")

    def destroy(self) -> None:
        if self._handle.value:
            _cuda.cudaStreamDestroy(self._handle)
            self._handle = c_void_p()


class CudaBuffer:
    def __init__(self, nbytes: int) -> None:
        self.nbytes = int(nbytes)
        self._ptr = c_void_p()
        _check(_cuda.cudaMalloc(byref(self._ptr), c_size_t(self.nbytes)), "cudaMalloc")

    @property
    def ptr(self) -> int:
        return self._ptr.value or 0

    def free(self) -> None:
        if self._ptr.value:
            _check(_cuda.cudaFree(self._ptr), "cudaFree")
            self._ptr = c_void_p()


class PinnedHostArray:
    def __init__(self, count: int, dtype: np.dtype | type) -> None:
        self.dtype = np.dtype(dtype)
        self.count = int(count)
        self.nbytes = self.count * int(self.dtype.itemsize)
        self._ptr = c_void_p()
        _check(_cuda.cudaMallocHost(byref(self._ptr), c_size_t(self.nbytes)), "cudaMallocHost")
        raw = (ctypes.c_byte * self.nbytes).from_address(self._ptr.value or 0)
        self.array = np.frombuffer(raw, dtype=self.dtype, count=self.count)

    def free(self) -> None:
        if self._ptr.value:
            _cuda.cudaFreeHost(self._ptr)
            self._ptr = c_void_p()
            self.array = np.empty(0, dtype=self.dtype)


class CudaGraphExec:
    def __init__(self, stream: CudaStream) -> None:
        self._stream = stream
        self._graph = c_void_p()
        self._exec = c_void_p()
        self.valid = False

    def capture(self, enqueue) -> bool:
        sh = self._stream._handle
        _check(_cuda.cudaStreamBeginCapture(sh, _CAPTURE_GLOBAL), "cudaStreamBeginCapture")
        enqueue()
        err = _cuda.cudaStreamEndCapture(sh, byref(self._graph))
        if err != 0:
            self.valid = False
            return False
        err = _cuda.cudaGraphInstantiate(byref(self._exec), self._graph, ctypes.c_ulonglong(0))
        self.valid = err == 0
        return self.valid

    def launch(self) -> None:
        if not self.valid:
            raise RuntimeError("CUDA graph 还没捕获")
        _check(_cuda.cudaGraphLaunch(self._exec, self._stream._handle), "cudaGraphLaunch")

    def destroy(self) -> None:
        if self._exec.value:
            _cuda.cudaGraphExecDestroy(self._exec)
            self._exec = c_void_p()
        if self._graph.value:
            _cuda.cudaGraphDestroy(self._graph)
            self._graph = c_void_p()
        self.valid = False


def memset_async(ptr: int, nbytes: int, stream: int) -> None:
    _check(
        _cuda.cudaMemsetAsync(c_void_p(ptr), 0, c_size_t(nbytes), c_void_p(stream)),
        "cudaMemsetAsync",
    )


def memcpy_h2d_async(dst: int, src: np.ndarray, nbytes: int, stream: int) -> None:
    host = src.ctypes.data_as(c_void_p)
    _check(
        _cuda.cudaMemcpyAsync(c_void_p(dst), host, c_size_t(nbytes), _H2D, c_void_p(stream)),
        "cudaMemcpyAsync H2D",
    )


def memcpy_d2h_async(dst: np.ndarray, src: int, nbytes: int, stream: int) -> None:
    host = dst.ctypes.data_as(c_void_p)
    _check(
        _cuda.cudaMemcpyAsync(host, c_void_p(src), c_size_t(nbytes), _D2H, c_void_p(stream)),
        "cudaMemcpyAsync D2H",
    )

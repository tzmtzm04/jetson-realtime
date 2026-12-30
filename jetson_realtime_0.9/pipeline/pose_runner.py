"""YOLO26-pose TensorRT。输入是已经 letterbox 的 RGB，按 NCHW float 除以 255。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import tensorrt as trt

from pipeline.cuda_runtime import (
    CudaBuffer,
    CudaGraphExec,
    CudaStream,
    PinnedHostArray,
    memcpy_d2h_async,
    memcpy_h2d_async,
    memset_async,
    set_device,
)


class PoseRunner:
    def __init__(self, engine_path: Path, eye: str = "") -> None:
        self.eye = eye
        self.engine_path = Path(engine_path).expanduser().resolve()
        if not self.engine_path.is_file():
            raise FileNotFoundError(f"找不到姿态引擎 {self.engine_path}")
        logger = trt.Logger(trt.Logger.WARNING)
        runtime = trt.Runtime(logger)
        self.engine = runtime.deserialize_cuda_engine(self.engine_path.read_bytes())
        if self.engine is None:
            raise RuntimeError(f"引擎打不开 {self.engine_path}")
        self.context = self.engine.create_execution_context()
        self.stream = CudaStream()
        self.input_name = ""
        self.output_name = ""
        self.input_h = 640
        self.input_w = 640
        self.batch_size = 1
        self._output_shape: tuple[int, ...] = ()
        self._device: dict[str, CudaBuffer] = {}
        self._host: dict[str, PinnedHostArray] = {}
        self._graph: CudaGraphExec | None = None
        self._detect_io()
        self._alloc()
        self._bind()
        self._warmup_graph()
        graph = "cuda_graph" if self._graph and self._graph.valid else "enqueue"
        tag = f"{self.eye} " if self.eye else ""
        print(
            f"姿态引擎 {tag}{self.engine_path.name} batch={self.batch_size} "
            f"{self.input_w}x{self.input_h} ({graph})",
            flush=True,
        )

    def close(self) -> None:
        graph = getattr(self, "_graph", None)
        if graph is not None:
            graph.destroy()
            self._graph = None
        for buf in getattr(self, "_device", {}).values():
            buf.free()
        self._device = {}
        for host in getattr(self, "_host", {}).values():
            host.free()
        self._host = {}
        stream = getattr(self, "stream", None)
        if stream is not None:
            stream.destroy()

    def _detect_io(self) -> None:
        outputs: list[str] = []
        shapes: dict[str, tuple[int, ...]] = {}
        for i in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(i)
            shape = tuple(int(x) for x in self.engine.get_tensor_shape(name))
            if self.engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
                self.input_name = name
                if len(shape) == 4:
                    self.batch_size = max(1, int(shape[0]))
                    self.input_h = int(shape[2])
                    self.input_w = int(shape[3])
            else:
                outputs.append(name)
                shapes[name] = shape
        if not outputs:
            raise RuntimeError(f"引擎没有输出 {self.engine_path}")
        self.output_name = outputs[0]
        self._output_shape = shapes[self.output_name]

    def _alloc(self) -> None:
        for i in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(i)
            shape = tuple(int(x) for x in self.engine.get_tensor_shape(name))
            dtype = np.dtype(trt.nptype(self.engine.get_tensor_dtype(name)))
            count = int(np.prod(shape))
            self._host[name] = PinnedHostArray(count, dtype)
            self._device[name] = CudaBuffer(count * int(dtype.itemsize))

    def _bind(self) -> None:
        for name, buf in self._device.items():
            self.context.set_tensor_address(name, buf.ptr)

    def _enqueue(self) -> None:
        self.context.execute_async_v3(self.stream.handle)

    def _warmup_graph(self) -> None:
        stream = self.stream.handle
        inp = self._device[self.input_name]
        memset_async(inp.ptr, inp.nbytes, stream)
        for _ in range(10):
            self._enqueue()
        out = self._host[self.output_name].array
        memcpy_d2h_async(out, self._device[self.output_name].ptr, out.nbytes, stream)
        self.stream.sync()
        graph = CudaGraphExec(self.stream)
        if graph.capture(self._enqueue):
            self._graph = graph
        else:
            graph.destroy()

    def infer_nchw(self, blob: np.ndarray) -> np.ndarray:
        """blob 是 (3,H,W) 或 batch 维和引擎一致的 NCHW float。可在别的线程调用。"""
        set_device()
        flat = np.ascontiguousarray(blob, dtype=np.float32).ravel()
        host = self._host[self.input_name].array
        if flat.size > host.size:
            raise ValueError(f"输入 {flat.size} 超过引擎缓冲 {host.size}")
        host[: flat.size] = flat
        return self.infer_pinned(host[: flat.size])

    def infer_pinned(self, host: np.ndarray) -> np.ndarray:
        """host 已在锁页内存，形状与引擎输入一致。不再做 CPU 拷贝。"""
        set_device()
        src = np.asarray(host, dtype=np.float32)
        if not src.flags.c_contiguous:
            raise ValueError("锁页输入必须紧凑")
        device = self._device[self.input_name]
        if int(src.nbytes) != int(device.nbytes):
            raise ValueError(f"锁页输入 {src.nbytes} 字节，引擎要 {device.nbytes}")
        stream = self.stream.handle
        memcpy_h2d_async(device.ptr, src.ravel(), int(src.nbytes), stream)
        if self._graph is not None and self._graph.valid:
            self._graph.launch()
        else:
            self._enqueue()
        out = self._host[self.output_name].array
        memcpy_d2h_async(out, self._device[self.output_name].ptr, out.nbytes, stream)
        self.stream.sync()
        return out.reshape(self._output_shape).copy()

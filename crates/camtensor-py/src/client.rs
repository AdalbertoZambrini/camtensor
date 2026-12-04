//! Data-plane client of `camtensor serve` (`camtensor.ServiceClient`):
//! batches of another process, in shared GPU memory (zero copy, DLPack /
//! `__cuda_array_interface__`) or host shared memory.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use pyo3::exceptions::{PyIndexError, PyRuntimeError, PyStopIteration, PyTimeoutError};
use pyo3::prelude::*;
use pyo3::types::PyTuple;

use camtensor::{DType, Detection, Device, Error, FrameMeta, Tensor, TensorDesc, TensorStorage};
use camtensor_client::{Client, ClientOptions, ImportedBuffer, Memory, RawBatch, RemoteItem};

use crate::{PyTensor, json_to_py, to_py};

type Shared = Arc<Mutex<Option<Client>>>;

fn lock(c: &Shared) -> std::sync::MutexGuard<'_, Option<Client>> {
    c.lock().unwrap_or_else(|e| e.into_inner())
}

fn closed() -> PyErr {
    PyRuntimeError::new_err("client closed")
}

/// An imported GPU slot as tensor storage (keeps the mapping alive).
#[derive(Debug)]
struct SlotMemory {
    buf: Arc<ImportedBuffer>,
    bytes: usize,
}

impl camtensor::core::DeviceMemory for SlotMemory {
    fn device_ptr(&self) -> u64 {
        self.buf.device_ptr()
    }
    fn byte_len(&self) -> usize {
        self.bytes
    }
    fn device_ordinal(&self) -> u32 {
        self.buf.device().ordinal()
    }
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

/// Connection to one output of a `camtensor serve` process.
#[pyclass(module = "camtensor._camtensor", name = "ServiceClient", frozen)]
pub(crate) struct PyServiceClient {
    inner: Shared,
    output: String,
    memory: Memory,
    fallback: Option<String>,
    tensor: camtensor::TensorSpec,
    max_batch: usize,
}

#[pymethods]
impl PyServiceClient {
    /// Subscribes to `output`. `address` is `host:port` or `unix:/path`
    /// (Linux). The token defaults to `$CAMTENSOR_TOKEN`. With `gpu=True`
    /// batches arrive in GPU memory shared with the service (same GPU),
    /// falling back to host memory with the reason in `fallback`.
    #[new]
    #[pyo3(signature = (output, address="127.0.0.1:7071", *, token=None, slots=4, device=None, gpu=false))]
    fn new(
        py: Python<'_>,
        output: &str,
        address: &str,
        token: Option<String>,
        slots: usize,
        device: Option<String>,
        gpu: bool,
    ) -> PyResult<Self> {
        let token = token.or_else(|| ClientOptions::from_env().token);
        let memory = if gpu { Memory::Cuda } else { Memory::Host };
        let opts = ClientOptions { slots, device, token, memory };
        let mut c = py.detach(|| Client::connect_with(address, output, &opts)).map_err(to_py)?;
        // Short waits so Ctrl+C is honoured while blocked in recv().
        c.set_timeout(Some(Duration::from_millis(200))).map_err(to_py)?;
        Ok(Self {
            output: c.output.clone(),
            memory: c.memory(),
            fallback: c.fallback().map(str::to_string),
            tensor: c.tensor,
            max_batch: c.max_batch,
            inner: Arc::new(Mutex::new(Some(c))),
        })
    }

    /// Output name.
    #[getter]
    fn output(&self) -> &str {
        &self.output
    }

    /// `"cuda"` (shared GPU memory) or `"host"` (shared host memory).
    #[getter]
    fn memory(&self) -> &'static str {
        match self.memory {
            Memory::Cuda => "cuda",
            Memory::Host => "host",
        }
    }

    /// Why GPU memory was asked for but host memory is used (else `None`).
    #[getter]
    fn fallback(&self) -> Option<&str> {
        self.fallback.as_deref()
    }

    /// Image format of the output (dict).
    #[getter]
    fn tensor_spec<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        json_to_py(py, &self.tensor)
    }

    /// Maximum batch size.
    #[getter]
    fn max_batch(&self) -> usize {
        self.max_batch
    }

    /// Waits for the next batch (`timeout` in seconds, `None` = forever).
    /// Release it (`batch.release()`, `with` block, or dropping it) once
    /// GPU work reading it has finished.
    #[pyo3(signature = (timeout=None))]
    fn recv(&self, py: Python<'_>, timeout: Option<f64>) -> PyResult<PyRemoteBatch> {
        let deadline = crate::deadline_arg(timeout)?;
        loop {
            let got = py.detach(|| {
                let mut g = lock(&self.inner);
                let c = g.as_mut().ok_or(Error::Closed)?;
                let raw = c.recv_raw()?;
                let t = tensor_of(c, &raw);
                Ok::<_, Error>((raw, t))
            });
            match got {
                Ok((raw, tensor)) => {
                    let tensor = match tensor {
                        Ok(t) => t,
                        Err(e) => {
                            let _ = lock(&self.inner).as_mut().map(|c| c.release(raw.slot));
                            return Err(to_py(e));
                        }
                    };
                    return Ok(PyRemoteBatch {
                        client: self.inner.clone(),
                        slot: raw.slot,
                        seq: raw.seq,
                        items: raw.items,
                        tensor,
                        released: AtomicBool::new(false),
                    });
                }
                Err(Error::Timeout) => {
                    py.check_signals()?;
                    if deadline.is_some_and(|d| Instant::now() >= d) {
                        return Err(PyTimeoutError::new_err("timed out"));
                    }
                }
                Err(Error::Closed) => return Err(closed()),
                Err(e) => return Err(to_py(e)),
            }
        }
    }

    fn __iter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }

    fn __next__(&self, py: Python<'_>) -> PyResult<PyRemoteBatch> {
        match self.recv(py, None) {
            Err(e) if e.to_string().contains("client closed") => Err(PyStopIteration::new_err(())),
            r => r,
        }
    }

    /// Publishes detections for an image (`meta` from `batch.items[i]["meta"]`,
    /// objects as `{"box": [x1, y1, x2, y2], "score": ..., "class": ...}` in
    /// tensor pixels).
    fn publish(
        &self,
        py: Python<'_>,
        meta: &Bound<'_, PyAny>,
        objects: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        let meta: FrameMeta = crate::publish::from_json(meta, "meta")?;
        let objects: Vec<Detection> = crate::publish::from_json(objects, "objects")?;
        py.detach(|| {
            let mut g = lock(&self.inner);
            g.as_mut().ok_or(Error::Closed)?.publish(&meta, &objects)
        })
        .map_err(to_py)
    }

    /// Closes the connection (also on garbage collection).
    fn close(&self, py: Python<'_>) {
        py.detach(|| drop(lock(&self.inner).take()));
    }

    fn __enter__(slf: Py<Self>) -> Py<Self> {
        slf
    }

    #[pyo3(signature = (*_args))]
    fn __exit__(&self, py: Python<'_>, _args: &Bound<'_, PyTuple>) {
        self.close(py);
    }

    fn __repr__(&self) -> String {
        format!("ServiceClient(output={:?}, memory={})", self.output, self.memory())
    }
}

/// The tensor of a received batch: the imported GPU slot itself (zero
/// copy), or a copy of the host slot.
fn tensor_of(c: &Client, raw: &RawBatch) -> camtensor::Result<Tensor> {
    let dtype: DType = serde_json::from_value(serde_json::Value::String(raw.dtype.clone()))
        .map_err(|_| Error::Ingest(format!("unknown dtype {}", raw.dtype)))?;
    if let Some(s) = c.cuda_slot(raw) {
        let desc = TensorDesc::contiguous(Device::Cuda(s.device), dtype, raw.shape);
        let mem = SlotMemory { buf: s.buf, bytes: s.bytes };
        return Tensor::from_storage(desc, TensorStorage::Device(Box::new(mem)));
    }
    let bytes = c.host_slot(raw).ok_or_else(|| Error::Ingest("batch outside the slots".into()))?;
    let buf = camtensor::AlignedBuf::zeroed(bytes.len());
    // SAFETY: `buf` was just allocated with `bytes.len()` bytes and is not
    // shared yet; the regions do not overlap.
    unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), buf.as_ptr(), bytes.len()) };
    let desc = TensorDesc::contiguous(Device::Cpu, dtype, raw.shape);
    Tensor::from_storage(desc, TensorStorage::Host(buf))
}

/// A batch received by a [`PyServiceClient`]. Holds a slot of the service
/// until released.
#[pyclass(module = "camtensor._camtensor", name = "RemoteBatch", frozen)]
pub(crate) struct PyRemoteBatch {
    client: Shared,
    slot: usize,
    seq: u64,
    items: Vec<RemoteItem>,
    tensor: Tensor,
    released: AtomicBool,
}

impl PyRemoteBatch {
    fn release_slot(&self) {
        if !self.released.swap(true, Ordering::AcqRel)
            && let Some(c) = lock(&self.client).as_mut()
        {
            let _ = c.release(self.slot);
        }
    }
}

impl Drop for PyRemoteBatch {
    fn drop(&mut self) {
        self.release_slot();
    }
}

#[pymethods]
impl PyRemoteBatch {
    /// The batch tensor: on the GPU, the shared slot itself (valid until
    /// `release()`; clone it to keep the data); on the host, a copy.
    #[getter]
    fn tensor(&self) -> PyTensor {
        PyTensor { inner: self.tensor.clone() }
    }

    /// Batch counter of the output.
    #[getter]
    fn seq(&self) -> u64 {
        self.seq
    }

    /// `[N, C, H, W]` or `[N, H, W, C]`.
    #[getter]
    fn shape(&self) -> Vec<usize> {
        self.tensor.shape().to_vec()
    }

    /// Device of the tensor (`cuda:N` or `cpu`).
    #[getter]
    fn device(&self) -> String {
        self.tensor.device().to_string()
    }

    /// Per-image `{"valid": bool, "meta": {...}}` dicts.
    #[getter]
    fn items<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        json_to_py(py, &self.items)
    }

    /// Publishes detections for image `index` (boxes in tensor pixels).
    fn publish(&self, py: Python<'_>, index: usize, objects: &Bound<'_, PyAny>) -> PyResult<()> {
        let item = self
            .items
            .get(index)
            .filter(|i| i.valid)
            .ok_or_else(|| PyIndexError::new_err("no valid image at this index"))?;
        let objects: Vec<Detection> = crate::publish::from_json(objects, "objects")?;
        py.detach(|| {
            let mut g = lock(&self.client);
            g.as_mut().ok_or(Error::Closed)?.publish(&item.meta, &objects)
        })
        .map_err(to_py)
    }

    /// Hands the slot back to the service (idempotent). GPU work reading
    /// the tensor must have finished (e.g. `torch.cuda.current_stream().synchronize()`).
    fn release(&self, py: Python<'_>) {
        py.detach(|| self.release_slot());
    }

    fn __enter__(slf: Py<Self>) -> Py<Self> {
        slf
    }

    #[pyo3(signature = (*_args))]
    fn __exit__(&self, py: Python<'_>, _args: &Bound<'_, PyTuple>) {
        self.release(py);
    }

    #[pyo3(signature = (*, stream=None, max_version=None, dl_device=None, copy=None))]
    fn __dlpack__<'py>(
        &self,
        py: Python<'py>,
        stream: Option<&Bound<'py, PyAny>>,
        max_version: Option<&Bound<'py, PyAny>>,
        dl_device: Option<&Bound<'py, PyAny>>,
        copy: Option<bool>,
    ) -> PyResult<Bound<'py, PyAny>> {
        self.tensor().__dlpack__(py, stream, max_version, dl_device, copy)
    }

    fn __dlpack_device__(&self) -> (i32, i32) {
        self.tensor().__dlpack_device__()
    }

    /// CUDA array interface of GPU batches (CuPy, Numba, `torch.as_tensor`).
    #[getter]
    fn __cuda_array_interface__<'py>(
        &self,
        py: Python<'py>,
    ) -> PyResult<Bound<'py, pyo3::types::PyDict>> {
        self.tensor().__cuda_array_interface__(py)
    }

    fn __repr__(&self) -> String {
        format!(
            "RemoteBatch(seq={}, shape={:?}, dtype={:?}, device={})",
            self.seq,
            self.tensor.shape(),
            self.tensor.dtype(),
            self.tensor.device()
        )
    }
}

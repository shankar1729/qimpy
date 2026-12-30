"""Portable `torch.compile` artifact cache management across MPI jobs."""

from collections import defaultdict
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager, nullcontext
import importlib.metadata
import os
from pathlib import Path
import re
import tempfile
import time
from typing import Any

from mpi4py import MPI
import torch

from qimpy.pre_init import __version__, log
from ._backend import get_compile_mode, is_torch_compile

__all__ = (
    "export_cache_bytes",
    "fresh_cache_context",
    "get_cache_path",
    "get_cache_tag",
    "get_default_cache_path",
    "load_cache",
    "merge_cache_blobs",
    "save_cache",
    "write_cache_blob",
)

_DISABLED_CACHE_VALUES = {"", "0", "false", "none", "off"}


def _sanitize_tag(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", value).strip("_")


def _get_device_tag(device: torch.device, use_accelerator: bool) -> str:
    """Return architecture identifier string for `device`."""
    if device.type == "cuda" and torch.cuda.is_available():
        dev = device if use_accelerator else 0
        if torch.version.hip is not None:
            props = torch.cuda.get_device_properties(dev)
            arch = (
                getattr(props, "gcnArchName", None) or f"cc{props.major}_{props.minor}"
            )
            tag = f"rocm_{arch}"
        else:
            major, minor = torch.cuda.get_device_capability(dev)
            tag = f"cuda_sm{major}{minor}"
        try:
            triton_ver = importlib.metadata.version("triton").split("+")[0]
            tag = f"{tag}_triton{triton_ver}"
        except importlib.metadata.PackageNotFoundError:
            pass
        return _sanitize_tag(tag)
    return _sanitize_tag(device.type)


def get_cache_tag(device: torch.device, use_accelerator: bool) -> str:
    """Build hardware-, backend-, and version-specific cache tag."""
    device_tag = _get_device_tag(device, use_accelerator)
    mode_tag = _sanitize_tag(get_compile_mode())
    torch_ver = _sanitize_tag(torch.__version__.split("+")[0])
    qimpy_ver = _sanitize_tag(__version__)
    return f"{device_tag}_{mode_tag}_torch{torch_ver}_qimpy{qimpy_ver}"


def get_default_cache_path(device: torch.device, use_accelerator: bool) -> Path:
    """Return default cache path `~/.cache/qimpy/torch_compile/<tag>.bin`."""
    tag = get_cache_tag(device, use_accelerator)
    return Path.home() / ".cache" / "qimpy" / "torch_compile" / f"{tag}.bin"


def get_cache_path(device: torch.device, use_accelerator: bool) -> Path | None:
    """Return path to persisted compile cache blob, or `None` if explicitly disabled.

    Reads `QIMPY_COMPILE_CACHE`: if unset, defaults to
    `~/.cache/qimpy/torch_compile/<tag>.bin`. Setting `QIMPY_COMPILE_CACHE` to
    empty, `"0"`, `"false"`, `"none"`, or `"off"` disables loading/defaulting.
    """
    env_path = os.environ.get("QIMPY_COMPILE_CACHE")
    if env_path is not None:
        stripped = env_path.strip()
        if stripped.lower() in _DISABLED_CACHE_VALUES:
            return None
        return Path(stripped).expanduser()
    return get_default_cache_path(device, use_accelerator)


def _get_inductor_cache_dir() -> str:
    """Return resolved Inductor local cache directory without forcing dir creation."""
    env_dir = os.environ.get("TORCHINDUCTOR_CACHE_DIR")
    if env_dir:
        return os.path.abspath(env_dir)
    try:
        from torch._inductor.runtime.cache_dir_utils import default_cache_dir

        return os.path.abspath(default_cache_dir())
    except ImportError:
        return os.path.abspath(os.path.join(tempfile.gettempdir(), "torchinductor"))


def load_cache(
    comm: MPI.Comm,
    comm_node: MPI.Comm,
    device: torch.device,
    use_accelerator: bool,
) -> bool:
    """Broadcast cached `torch.compile` artifacts over MPI and populate local cache.

    Rank 0 reads the persisted artifact blob read-only and broadcasts it in memory
    to all ranks. On each node, if ranks share `TORCHINDUCTOR_CACHE_DIR` (e.g. `/tmp`),
    only node-rank 0 unpacks the artifacts before an intra-node barrier to avoid
    concurrent writes and lock contention; if each rank has a distinct directory, every
    rank unpacks into its own directory. Returns `True` if cache artifacts were loaded.
    """
    if not is_torch_compile() or not hasattr(torch.compiler, "load_cache_artifacts"):
        return False
    cache_path = get_cache_path(device, use_accelerator)
    if cache_path is None:
        return False

    # Read persisted cache once on rank 0 and broadcast bytes over MPI:
    t0 = time.perf_counter()
    data: bytes | None = None
    if comm.rank == 0 and cache_path.is_file():
        try:
            data = cache_path.read_bytes()
        except OSError as exc:
            log.warning(f"Failed to read torch.compile cache {cache_path}: {exc}")
            data = None

    data = comm.bcast(data, root=0)
    if not data:
        return False

    # Avoid intra-node write races when ranks share the same local cache dir:
    node_dirs = comm_node.allgather(_get_inductor_cache_dir())
    shared_node_dir = len(set(node_dirs)) == 1
    should_populate = (comm_node.rank == 0) if shared_node_dir else True

    n_artifacts = 0
    error_msg: str | None = None
    if should_populate:
        try:
            info = torch.compiler.load_cache_artifacts(data)
            n_artifacts = _count_cache_info_artifacts(info)
        except Exception as exc:  # noqa: BLE001 - cache issues must not abort run
            error_msg = str(exc)

    if shared_node_dir:
        n_artifacts, error_msg = comm_node.bcast((n_artifacts, error_msg), root=0)

    if error_msg is not None:
        log.warning(
            f"Failed to populate torch.compile cache from {cache_path}: {error_msg}"
        )
        return False

    elapsed = time.perf_counter() - t0
    if comm.rank == 0:
        log.info(
            f"Loaded torch.compile cache ({len(data) / 1e6:.2f} MB, "
            f"{n_artifacts} artifacts) from {cache_path} in {elapsed:.2f}s."
        )
    return True


def _get_cache_artifact_manager() -> Any | None:
    """Import `CacheArtifactManager` safely across PyTorch 2.7+ import orders."""
    # Pre-import compiler subsystems so PyTorch 2.7 avoids circular imports in _cache:
    for mod_name in ("torch.compiler", "torch._dynamo", "torch._inductor.codecache"):
        try:
            __import__(mod_name)
        except ImportError:
            pass
    try:
        from torch.compiler._cache import CacheArtifactManager

        return CacheArtifactManager
    except ImportError:
        return None


@contextmanager
def fresh_cache_context() -> Iterator[None]:
    """Isolate `CacheArtifactManager` state across runs when supported by PyTorch."""
    manager = _get_cache_artifact_manager()
    if manager is not None and hasattr(manager, "with_fresh_cache"):
        with manager.with_fresh_cache():
            yield
        return
    if manager is not None and hasattr(manager, "clear"):
        manager.clear()
        try:
            yield
        finally:
            manager.clear()
        return
    with nullcontext():
        yield


def _count_cache_info_artifacts(info: Any) -> int:
    """Count artifacts in `CacheInfo` across PyTorch 2.7 (`*_artifacts`) and 2.8+."""
    if info is None:
        return 0
    artifacts = getattr(info, "artifacts", None)
    if isinstance(artifacts, Mapping):
        return sum(len(keys) for keys in artifacts.values())
    total = 0
    for attr in dir(info):
        if attr.endswith("_artifacts"):
            value = getattr(info, attr, None)
            if isinstance(value, (list, tuple, set)):
                total += len(value)
    return total


def export_cache_bytes() -> tuple[bytes, int]:
    """Serialize current session's `torch.compile` artifacts into `(bytes, count)`."""
    if not hasattr(torch.compiler, "save_cache_artifacts"):
        raise RuntimeError(
            "torch.compiler.save_cache_artifacts requires PyTorch >= 2.7."
        )
    saved = torch.compiler.save_cache_artifacts()
    if saved is None:
        return b"", 0
    data, info = saved
    return data, _count_cache_info_artifacts(info)


def merge_cache_blobs(blobs: Sequence[bytes]) -> tuple[bytes, int]:
    """Merge multiple `torch.compile` cache blobs, deduplicating by `(type, key)`."""
    non_empty = [blob for blob in blobs if blob]
    if not non_empty:
        return b"", 0

    manager = _get_cache_artifact_manager()
    if manager is None:
        raise RuntimeError(
            "Merging cache blobs requires torch.compiler._cache.CacheArtifactManager."
        )
    from torch.compiler._cache import CacheArtifact, _serialize_single_cache
    from torch.utils._appending_byte_serializer import AppendingByteSerializer

    # Deserialize and deduplicate artifacts across blobs by `(artifact_type, key)`:
    merged: dict[str, list[CacheArtifact]] = defaultdict(list)
    seen_keys: set[tuple[str, str]] = set()
    for blob in non_empty:
        artifacts = manager.deserialize(blob)
        if artifacts is None:
            raise RuntimeError("Failed to deserialize cache blob during merge.")
        for artifact_type, items in artifacts.items():
            for artifact in items:
                key = (artifact_type, artifact.key)
                if key not in seen_keys:
                    seen_keys.add(key)
                    merged[artifact_type].append(artifact)

    # Re-serialize deduplicated artifact groups into a single portable blob:
    if not merged:
        return b"", 0
    serializer: AppendingByteSerializer[tuple[str, list[CacheArtifact]]] = (
        AppendingByteSerializer(serialize_fn=_serialize_single_cache)
    )
    serializer.extend(merged.items())
    n_artifacts = sum(len(items) for items in merged.values())
    return serializer.to_bytes(), n_artifacts


def write_cache_blob(path: Path, data: bytes) -> None:
    """Atomically write cache blob `data` to `path` via temp file + `os.replace`."""
    # Write to same-directory temp file first so rename replaces atomically:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_fd, tmp_name = tempfile.mkstemp(
        dir=path.parent, prefix=f".{path.name}.", suffix=".tmp"
    )
    try:
        with os.fdopen(tmp_fd, "wb") as f:
            f.write(data)
            f.flush()
        os.replace(tmp_name, path)
    except Exception:
        if os.path.exists(tmp_name):
            os.remove(tmp_name)
        raise


def save_cache(path: Path) -> tuple[int, int]:
    """Serialize current session's `torch.compile` artifacts atomically to `path`.

    Returns `(num_bytes, num_artifacts)`. Writes via a same-directory temporary file
    and `os.replace` so shared filesystems do not require file locks.
    """
    data, n_artifacts = export_cache_bytes()
    if not data:
        return 0, 0
    write_cache_blob(path, data)
    return len(data), n_artifacts

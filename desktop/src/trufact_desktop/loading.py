"""Read-only adapter to the shared loader. GUI selections are one-based planes."""
from collections import defaultdict, deque
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
import numpy as np

from trufact_alignment.planes import Stack, load_stack

TIFF_EXTENSIONS = (".tif", ".tiff")
IMAGE_EXTENSIONS = (*TIFF_EXTENSIONS, ".png", ".jpg", ".jpeg", ".bmp")


@dataclass(frozen=True)
class LoadedImage:
    path: Path
    stack: Stack
    requested_channel: int
    paths: tuple = ()
    original_storage: tuple = ()

    def original_plane(self, index):
        image = self.stack[index].arr
        if not self.original_storage:
            return image
        storage = self.original_storage[index]
        return storage if isinstance(storage, np.ndarray) else image.astype(storage, copy=False)

    @property
    def sources(self):
        return self.paths or (self.path,)

    @property
    def name(self):
        return self.path.name if len(self.sources) == 1 else f"{len(self.sources)} images"

    @cached_property
    def _multifile_plane_paths(self):
        # The reader may sort numbered files; equal basenames retain input order.
        by_name = defaultdict(deque)
        for path in self.sources:
            by_name[path.name].append(path)
        return tuple(by_name[plane.src_name].popleft() for plane in self.stack.planes)

    def plane_path(self, index):
        return self.path if len(self.sources) == 1 else self._multifile_plane_paths[index]

    def plane_channel(self, index):
        files = self.stack.meta.get("files")
        return files[index].get("channel_used") if files else self.channel_used

    @property
    def is_tiff(self):
        return any(p.suffix.lower() in TIFF_EXTENSIONS for p in self.sources)

    @property
    def channel_count(self):
        # The shared reader reduces ordinary images to one intensity plane;
        # RGB components are not independently selectable saved TIFF channels.
        if not self.is_tiff:
            return 1
        if len(self.sources) > 1:
            counts = [f.get("n_channels") for f in self.stack.meta["files"]
                      if Path(f["name"]).suffix.lower() in TIFF_EXTENSIONS]
            multi = [n for n in counts if n is not None and n > 1]
            return min(multi) if multi else (None if None in counts else 1)
        # Missing C/S axes mean a single channel. Explicit None is unresolved.
        return self.stack.meta.get("n_channels", 1)

    @property
    def channel_used(self):
        return self.stack.meta.get("channel_used", self.requested_channel)


def read_image(path, channel=0):
    paths = tuple(Path(p).resolve() for p in (path if isinstance(path, (list, tuple)) else [path]))
    if not paths or any(p.suffix.lower() not in IMAGE_EXTENSIONS for p in paths):
        raise ValueError("Choose a TIFF, PNG, JPEG or BMP image.")
    stack = load_stack(list(paths) if len(paths) > 1 else paths[0], channel=channel, native_pixels=True)
    if not len(stack):
        raise ValueError("The file contains no readable image planes.")
    if any(plane.arr.ndim != 2 or 0 in plane.arr.shape for plane in stack):
        raise ValueError("The file did not resolve to two-dimensional image planes.")
    # Float32 remains the viewing, worker and cache contract. For a 16-bit stack
    # the dtype alone recovers every original pixel without storing a second stack.
    original_storage = []
    for plane in stack:
        native = plane.arr
        original_storage.append(native.dtype if np.can_cast(native.dtype, np.float32, casting="safe") else native)
        plane.arr = native.astype(np.float32, copy=False)
    return LoadedImage(paths[0], stack, channel, paths, tuple(original_storage))

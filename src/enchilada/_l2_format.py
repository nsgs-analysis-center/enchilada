"""The campaign output's format, and its writer.

The Wheel writes a folder through `_Recorder`; `enchilada.data.L2Data` reads
it back with the helpers here. Layout, format version 2:

    <folder>/campaign.json      the observation's grid and conventions, the home
                                grid, and for each block in registration order
                                its name, role, first step, grid and parameters
                                ([key, kind, shape] each)
    <folder>/blocks/<i>.arrows  block i's Arrow IPC stream, zstd-compressed: a
                                `step` column, then one column per parameter

A scalar parameter is a plain column and an array a fixed-size list of its
values in C order; complex values are stored as (real, imaginary) float64 pairs.
Shapes are fixed at registration, so a block whose source count varies pads to
its maximum. Rows are written in batches; a crash loses the rows not yet
written, and a reader trusts only the steps every block has written.
"""

from __future__ import annotations

import json
import math
import os
from collections.abc import Mapping
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import pyarrow as pa
import pyarrow.ipc as ipc

from enchilada.domains import Grid, WDMGrid

if TYPE_CHECKING:  # data.py imports this module
    from enchilada.block_state import Role
    from enchilada.data import L1Data

FORMAT = "enchilada-l2"
FORMAT_VERSION = 2
STORED_DTYPES: dict[str, np.dtype[Any]] = {
    "b": np.dtype(bool),
    "i": np.dtype(np.int64),
    "u": np.dtype(np.uint64),
    "f": np.dtype(np.float64),
    "c": np.dtype(np.complex128),
}
_METADATA = "campaign.json"
_WRITE_OPTIONS = ipc.IpcWriteOptions(compression="zstd")

# (key, dtype kind, shape) per parameter, in the order the block first gave them.
_Layout = tuple[tuple[str, str, tuple[int, ...]], ...]


def _enchilada_version() -> str:
    try:
        return version("enchilada")
    except PackageNotFoundError:  # pragma: no cover - source tree without install
        return "0+unknown"


def _grid_json(grid: Grid) -> dict[str, Any]:
    wdm = grid.wdm_grid
    return {
        "data_domain": grid.data_domain,
        "wdm_grid": (
            None
            if wdm is None
            else [wdm.num_frequency_divisions, wdm.num_time_divisions]
        ),
    }


def _grid_from_json(entry: Mapping[str, Any], observation: Mapping[str, Any]) -> Grid:
    """A recorded grid: its domain and divisions on the observation's samples."""
    wdm = entry["wdm_grid"]
    return Grid(
        entry["data_domain"],
        observation["num_time_samples"],
        observation["sample_rate_hz"],
        None
        if wdm is None
        else WDMGrid(num_frequency_divisions=wdm[0], num_time_divisions=wdm[1]),
    )


def _arrow_type(kind: str, shape: tuple[int, ...]) -> pa.DataType:
    base = pa.from_numpy_dtype(STORED_DTYPES["f" if kind == "c" else kind])
    if kind != "c" and not shape:
        return base
    return pa.list_(base, math.prod(shape) * (2 if kind == "c" else 1))


def _column(kind: str, shape: tuple[int, ...], values: list[np.ndarray]) -> pa.Array:
    """One parameter's values over several steps, as an Arrow column."""
    stacked = np.stack(values)
    if kind != "c" and not shape:
        return pa.array(stacked)
    flat = stacked.view(np.float64) if kind == "c" else stacked
    flat = flat.reshape(len(values), -1)
    return pa.FixedSizeListArray.from_arrays(
        pa.array(flat.reshape(-1)), type=_arrow_type(kind, shape)
    )


def _values(column: pa.ChunkedArray, kind: str, shape: tuple[int, ...]) -> np.ndarray:
    """A column back as a fresh array of shape `(rows, *shape)`."""
    rows = len(column)
    if kind != "c" and not shape:
        return np.array(column.to_numpy(), dtype=STORED_DTYPES[kind])
    combined = cast(pa.FixedSizeListArray, column.combine_chunks())
    flat = combined.flatten().to_numpy(zero_copy_only=False).reshape(rows, -1)
    if kind == "c":
        flat = np.ascontiguousarray(flat).view(np.complex128)
    return np.array(flat.reshape((rows, *shape)), dtype=STORED_DTYPES[kind])


def _write_json(folder: Path, metadata: Mapping[str, Any]) -> None:
    """Replace the metadata file in one step, so a reader never sees half of it."""
    partial = folder / (_METADATA + ".partial")
    partial.write_text(json.dumps(metadata, indent=1))
    os.replace(partial, folder / _METADATA)


def _read_json(path: Path) -> dict[str, Any]:
    metadata = json.loads(path.read_text())
    if metadata.get("format") != FORMAT:
        raise ValueError(f"{path.parent} is not an enchilada campaign folder")
    if metadata.get("format_version") != FORMAT_VERSION:
        raise ValueError(
            f"{path.parent} has format version {metadata.get('format_version')}; "
            f"this enchilada reads version {FORMAT_VERSION}"
        )
    return cast(dict[str, Any], metadata)


def _read_stream(path: Path) -> pa.Table | None:
    """Every complete batch of a stream; None before its schema is written.

    A batch cut short by a crash ends the table: what precedes it is intact.
    """
    with pa.OSFile(str(path), "rb") as source:
        try:
            reader = ipc.open_stream(source)
        except (pa.ArrowInvalid, OSError):
            return None
        batches = []
        while True:
            try:
                batches.append(reader.read_next_batch())
            except StopIteration:
                break
            except (pa.ArrowInvalid, OSError):
                break
        # One chunk per column: slicing a table of many small batches is slow.
        return pa.Table.from_batches(batches, schema=reader.schema).combine_chunks()


def _recordable_array(label: str, key: str, value: Any) -> np.ndarray:
    """`value` as an array of a recordable kind, or TypeError naming block and key."""
    try:
        array = np.asarray(value)
    except (TypeError, ValueError) as error:
        raise TypeError(
            f"{label} parameters[{key!r}] is not a regular numeric array ({error}); "
            "recorded parameters must be bool, integer, float or complex scalars or "
            "arrays"
        ) from error
    if array.dtype.kind not in STORED_DTYPES:
        raise TypeError(
            f"{label} parameters[{key!r}] has dtype {array.dtype}; recorded "
            "parameters must be bool, integer, float or complex scalars or arrays"
        )
    return array


@dataclass(frozen=True)
class _Encoded:
    """One block's parameters converted to their stored dtypes, in layout order."""

    layout: _Layout
    values: tuple[np.ndarray, ...]


@dataclass
class _Stream:
    """A registered block's open stream and the rows waiting to be written."""

    layout: _Layout
    schema: pa.Schema
    sink: pa.NativeFile
    writer: ipc.RecordBatchStreamWriter
    rows: list[tuple[int, _Encoded]]


class _Recorder:
    """Owns the campaign folder and appends to it; the Wheel's writer.

    Rows wait in memory and are written every `write_every` complete cycles,
    and whenever the Wheel calls `write` (after `add` and at the end of `run`)
    or `close`.
    """

    def __init__(
        self, folder: Path, metadata: dict[str, Any], write_every: int
    ) -> None:
        self._folder = folder
        self._metadata = metadata
        self._write_every = write_every
        self._streams: dict[str, _Stream] = {}
        self._num_steps = 0  # complete cycles taken, written or not
        self._written_steps = 0
        self._unwritten_cycles = 0
        self._failed: BaseException | None = None
        self._closed = False

    @classmethod
    def create(
        cls,
        path: str | os.PathLike[str],
        observed: L1Data,
        *,
        home_grid: Grid,
        write_every: int = 1,
    ) -> _Recorder:
        """Create the folder (refusing an existing path) and its metadata."""
        if (
            not isinstance(write_every, (int, np.integer))
            or isinstance(write_every, bool)
            or write_every < 1
        ):
            raise ValueError(
                f"write_every must be a positive integer, got {write_every!r}"
            )
        folder = Path(path)
        try:
            folder.mkdir()
        except FileExistsError:
            raise FileExistsError(
                f"{str(folder)!r} exists; the Wheel does not overwrite or resume a "
                "campaign, so name a new path"
            ) from None
        (folder / "blocks").mkdir()
        metadata = {
            "format": FORMAT,
            "format_version": FORMAT_VERSION,
            "enchilada_version": _enchilada_version(),
            "observation": {
                "num_time_samples": int(observed.num_time_samples),
                "sample_rate_hz": float(observed.sample_rate_hz),
                "start_time_gps": float(observed.start_time_gps),
                "tdi_generation": observed.tdi_generation,
                "physical_observable": observed.physical_observable,
                "channel_names": list(observed.channel_names),
                "grid": _grid_json(observed.grid),
            },
            "home_grid": _grid_json(home_grid),
            "blocks": [],
        }
        _write_json(folder, metadata)
        return cls(folder, metadata, int(write_every))

    def check_appendable(self, num_registered: int) -> None:
        """Raise if the recorder cannot take another record.

        That is: it is closed, an earlier write failed, or a block was adopted
        by the Wheel but never registered here (`num_registered` is the Wheel's
        block count).
        """
        if self._closed:
            raise ValueError(
                "the campaign output is closed; construct a new Wheel to record "
                "another campaign"
            )
        self._require_writable()
        if len(self._streams) != num_registered:
            raise RuntimeError(
                "an earlier add was interrupted after the block was adopted but "
                "before it was recorded; construct a new Wheel to record another "
                "campaign"
            )

    def _require_writable(self) -> None:
        if self._failed is not None:
            raise RuntimeError(
                "an earlier write to the campaign output failed; the output holds "
                f"steps 0 to {self._written_steps} but cannot be appended to; "
                "construct a new Wheel to record another campaign"
            ) from self._failed

    def encode(
        self,
        block_name: str,
        method_name: str,
        parameters: dict[str, Any],
        *,
        registering: bool,
    ) -> _Encoded:
        """Check `parameters` against the recordable rules and convert them.

        A registering block fixes its layout (keys, kinds and shapes) from these
        parameters; a registered block must match it. Raises TypeError or
        ValueError and stores nothing.
        """
        self._require_writable()
        label = f"{block_name}.{method_name}"
        arrays: dict[str, np.ndarray] = {}
        for key, value in parameters.items():
            if not isinstance(key, str):
                raise TypeError(
                    f"{label} parameters have a non-string key {key!r}; recorded "
                    "parameter names must be strings"
                )
            if key == "step":
                raise ValueError(
                    f"{label} parameters have the key 'step', which names the step "
                    "column of the campaign output"
                )
            arrays[key] = _recordable_array(label, key, value)
        if registering:
            # Refused here, before the Wheel commits, rather than by Arrow later.
            for key, array in arrays.items():
                try:
                    key.encode("utf-8")
                except UnicodeEncodeError:
                    raise ValueError(
                        f"{label} parameters have the key {key!r}, which is not "
                        "valid UTF-8; recorded parameter names must be"
                    ) from None
                if array.size == 0:
                    raise ValueError(
                        f"{label} parameters[{key!r}] has shape {array.shape}, which "
                        "holds no values; a recorded array needs at least one"
                    )
            layout: _Layout = tuple(
                (key, str(array.dtype.kind), array.shape)
                for key, array in arrays.items()
            )
        else:
            layout = self._streams[block_name].layout
            if set(arrays) != {key for key, _, _ in layout}:
                raise ValueError(
                    f"{label} parameters have keys {sorted(arrays)} but "
                    f"{block_name!r} registered {sorted(key for key, _, _ in layout)}; "
                    "the key set is fixed at registration"
                )
            for key, kind, shape in layout:
                array = arrays[key]
                if array.dtype.kind != kind:
                    raise ValueError(
                        f"{label} parameters[{key!r}] has kind {array.dtype.kind!r} "
                        f"but was registered with kind {kind!r}; publish the same "
                        "kind every call"
                    )
                if array.shape != shape:
                    raise ValueError(
                        f"{label} parameters[{key!r}] has shape {array.shape} but "
                        f"was registered with shape {shape}; shapes are fixed at "
                        "registration, so pad a varying array to its largest size"
                    )
        values = tuple(
            np.asarray(arrays[key], dtype=STORED_DTYPES[kind])
            for key, kind, _ in layout
        )
        return _Encoded(layout, values)

    def add_block(
        self, name: str, *, role: Role, grid: Grid, encoded: _Encoded
    ) -> None:
        """Register a block, open its stream and write its start (step = now)."""
        self._require_writable()
        try:
            index = len(self._streams)
            schema = pa.schema(
                [("step", pa.int64())]
                + [
                    (key, _arrow_type(kind, shape))
                    for key, kind, shape in encoded.layout
                ]
            )
            sink = pa.OSFile(str(self._folder / "blocks" / f"{index}.arrows"), "wb")
            writer = ipc.new_stream(sink, schema, options=_WRITE_OPTIONS)
            self._streams[name] = _Stream(
                encoded.layout, schema, sink, writer, [(self._num_steps, encoded)]
            )
            self._metadata["blocks"].append(
                {
                    "name": name,
                    "role": role,
                    "first_step": self._num_steps,
                    "grid": _grid_json(grid),
                    "parameters": [
                        [key, kind, list(shape)] for key, kind, shape in encoded.layout
                    ],
                }
            )
            _write_json(self._folder, self._metadata)
        except BaseException as error:
            self._failed = error
            raise
        self.write()

    def append_step(self, pending: dict[str, _Encoded]) -> None:
        """Take one complete cycle: a row per registered block."""
        self._require_writable()
        if set(pending) != set(self._streams):
            raise RuntimeError(
                "a step needs an entry for every registered block; got "
                f"{sorted(pending)} for {sorted(self._streams)}"
            )
        self._num_steps += 1
        for name, encoded in pending.items():
            self._streams[name].rows.append((self._num_steps, encoded))
        self._unwritten_cycles += 1
        if self._unwritten_cycles >= self._write_every:
            self.write()

    def write(self) -> None:
        """Write every waiting row; a no-op once closed or after a failed write."""
        if self._closed or self._failed is not None:
            return
        try:
            for stream in self._streams.values():
                if stream.rows:
                    stream.writer.write_batch(self._batch(stream))
                    stream.sink.flush()
                    stream.rows.clear()
        except BaseException as error:
            self._failed = error
            raise
        self._written_steps = self._num_steps
        self._unwritten_cycles = 0

    @staticmethod
    def _batch(stream: _Stream) -> pa.RecordBatch:
        columns = [pa.array([step for step, _ in stream.rows], pa.int64())]
        for position, (_, kind, shape) in enumerate(stream.layout):
            values = [encoded.values[position] for _, encoded in stream.rows]
            columns.append(_column(kind, shape, values))
        return pa.record_batch(columns, schema=stream.schema)

    def close(self) -> None:
        """Write what waits and close every stream. Idempotent."""
        if self._closed:
            return
        try:
            self.write()
        finally:
            self._closed = True
            for stream in self._streams.values():
                for close in (stream.writer.close, stream.sink.close):
                    try:
                        close()
                    except Exception:  # noqa: S110 - closing what a failure left
                        pass

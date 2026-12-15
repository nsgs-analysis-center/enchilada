"""The campaign output's format and the Wheel's writer.

A campaign folder holds `campaign.json` (the observation's grid and
conventions, the home grid, and each block's name, role, first step, grid and
parameter layout) and `blocks/<i>.arrows`, block i's zstd-compressed Arrow IPC
stream: a `step` column, then one column per parameter. Arrays are fixed-size
lists in C order; complex values are (real, imaginary) float64 pairs.
"""

from __future__ import annotations

import contextlib
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pyarrow as pa
import pyarrow.ipc as ipc

from enchilada.domains import Grid, WDMGrid

if TYPE_CHECKING:  # both import this module
    import os

    from enchilada.block import Role
    from enchilada.data import L1Data

FORMAT, FORMAT_VERSION = "enchilada-l2", 2
STORED_DTYPES: dict[str, np.dtype[Any]] = {
    kind: np.dtype(dtype)
    for kind, dtype in [
        ("b", bool),
        ("i", np.int64),
        ("u", np.uint64),
        ("f", np.float64),
        ("c", np.complex128),
    ]
}
_Rows = list[tuple[int, dict[str, np.ndarray]]]


def _grid_json(grid: Grid) -> list[Any]:
    wdm = grid.wdm_grid
    if wdm is None:
        return [grid.data_domain, None, None]
    return [grid.data_domain, wdm.num_frequency_divisions, wdm.num_time_divisions]


def _grid_from_json(entry: list[Any], observation: dict[str, Any]) -> Grid:
    domain, rows, columns = entry
    if rows is None:
        wdm = None
    else:
        wdm = WDMGrid(num_frequency_divisions=rows, num_time_divisions=columns)
    return Grid(
        domain, observation["num_time_samples"], observation["sample_rate_hz"], wdm
    )


def _column(values: list[np.ndarray]) -> pa.Array:
    """One parameter over several steps; an array becomes a fixed-size list."""
    stacked = np.stack(values)
    if stacked.dtype.kind == "c":
        stacked = stacked.reshape(len(values), -1).view(np.float64)
    if stacked.ndim == 1:
        return pa.array(stacked)
    flat = stacked.reshape(len(values), -1)
    return pa.FixedSizeListArray.from_arrays(pa.array(flat.ravel()), flat.shape[1])


def _batch(rows: _Rows) -> pa.RecordBatch:
    keys = list(rows[0][1])
    columns = [pa.array([step for step, _ in rows], pa.int64())]
    columns += [_column([values[key] for _, values in rows]) for key in keys]
    return pa.record_batch(columns, names=["step", *keys])


def _write_json(folder: Path, metadata: dict[str, Any]) -> None:
    """Replace campaign.json in one step, so a reader never sees half of it."""
    partial = folder / "campaign.json.partial"
    partial.write_text(json.dumps(metadata, indent=1), encoding="utf-8")
    Path(partial).replace(folder / "campaign.json")


def _read_json(path: Path) -> dict[str, Any]:
    metadata: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    if metadata.get("format") != FORMAT:
        raise ValueError(f"{path.parent} is not an enchilada campaign folder")
    if metadata.get("format_version") != FORMAT_VERSION:
        raise ValueError(
            f"{path.parent} has format version {metadata.get('format_version')}; "
            f"this enchilada reads version {FORMAT_VERSION}"
        )
    return metadata


def _read_block(
    path: Path, layout: list[Any]
) -> tuple[np.ndarray, dict[str, np.ndarray]] | None:
    """A block's steps and parameter arrays `(rows, *shape)`; None before any row.

    A batch cut short by a crash ends the read: what precedes it is intact.
    """
    with pa.OSFile(str(path)) as source:
        try:
            reader = ipc.open_stream(source)
        except (pa.ArrowInvalid, OSError):
            return None  # the schema is not written yet
        batches = []
        with contextlib.suppress(StopIteration, pa.ArrowInvalid, OSError):
            while True:
                batches.append(reader.read_next_batch())
        table = pa.Table.from_batches(batches, schema=reader.schema).combine_chunks()
    if not table.num_rows:
        return None
    columns = {}
    for key, kind, shape in layout:
        column = table.column(key).chunk(0)
        if isinstance(column, pa.FixedSizeListArray):
            column = column.flatten()
        values = column.to_numpy(zero_copy_only=False)
        if kind == "c":
            values = np.ascontiguousarray(values).view(np.complex128)
        columns[key] = np.array(
            values.reshape(table.num_rows, *shape), STORED_DTYPES[kind]
        )
    return table.column("step").to_numpy(), columns


class _Recorder:
    """The Wheel's writer: buffers rows and appends them to each block's stream.

    Rows are written every `write_every` complete cycles and whenever the Wheel
    calls `write` (after `add`, at the end of `run`) or `close`. A failed write
    breaks the recorder; the output keeps what was written.
    """

    def __init__(
        self,
        path: str | os.PathLike[str],
        observed: L1Data,
        home_grid: Grid,
        write_every: int,
    ) -> None:
        if (
            isinstance(write_every, bool)
            or not isinstance(write_every, (int, np.integer))
            or write_every < 1
        ):
            raise ValueError(
                f"write_every must be a positive integer, got {write_every!r}"
            )
        self._folder = Path(path)
        try:
            self._folder.mkdir()
        except FileExistsError:
            raise FileExistsError(
                f"{str(self._folder)!r} exists; name a new folder for the campaign"
            ) from None
        (self._folder / "blocks").mkdir()
        self._metadata: dict[str, Any] = {
            "format": FORMAT,
            "format_version": FORMAT_VERSION,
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
        _write_json(self._folder, self._metadata)
        self._write_every = int(write_every)
        self._streams: dict[str, tuple[pa.NativeFile, Any]] = {}
        self._layouts: dict[str, dict[str, Any]] = {}
        self._rows: dict[str, _Rows] = {}
        self._step = 0
        self._waiting = 0
        self._closed = False
        self._broken: BaseException | None = None

    def require_open(self) -> None:
        if self._closed:
            raise ValueError(
                "the campaign output is closed; construct a new Wheel to record "
                "another campaign"
            )
        if self._broken is not None:
            raise RuntimeError(
                "an earlier write to the campaign output failed; what was written "
                "stays readable; construct a new Wheel to record another campaign"
            ) from self._broken

    def encode(
        self, name: str, label: str, parameters: dict[str, Any]
    ) -> dict[str, np.ndarray]:
        """`parameters` as stored arrays, refused before the Wheel commits them.

        A new block's parameters fix its layout: keys, dtype kinds and shapes.
        """
        self.require_open()
        registered = self._layouts.get(name)
        try:
            arrays = {key: np.asarray(value) for key, value in parameters.items()}
            layout = {
                key: (array.dtype.kind, array.shape) for key, array in arrays.items()
            }
            if registered is not None and layout != registered:
                raise ValueError(f"layout {layout}, registered {registered}")
            if "step" in arrays or any(
                k not in STORED_DTYPES for k, _ in layout.values()
            ):
                raise ValueError(f"layout {layout}")
            encoded = {
                key: arrays[key].astype(STORED_DTYPES[arrays[key].dtype.kind])
                for key in (registered or arrays)
            }
            if registered is None:
                _batch([(0, encoded)])  # Arrow refuses what it cannot store
        except (TypeError, ValueError) as error:
            raise ValueError(
                f"{label} parameters cannot be recorded ({error}); keys must be "
                "strings other than 'step' and values non-empty bool, integer, "
                "float or complex scalars or arrays; keys, kinds and shapes are "
                "fixed at registration, so pad a varying array to its largest size"
            ) from error
        return encoded

    def add_block(
        self, name: str, role: Role, grid: Grid, encoded: dict[str, np.ndarray]
    ) -> None:
        """Open the block's stream and record its start at the current step."""
        self.require_open()
        try:
            path = self._folder / "blocks" / f"{len(self._streams)}.arrows"
            sink = pa.OSFile(str(path), "wb")
            schema = _batch([(self._step, encoded)]).schema
            options = ipc.IpcWriteOptions(compression="zstd")
            self._streams[name] = (sink, ipc.new_stream(sink, schema, options=options))
            self._layouts[name] = {
                k: (v.dtype.kind, v.shape) for k, v in encoded.items()
            }
            self._rows[name] = [(self._step, encoded)]
            self._metadata["blocks"].append(
                {
                    "name": name,
                    "role": role,
                    "first_step": self._step,
                    "grid": _grid_json(grid),
                    "parameters": [
                        [key, kind, list(shape)]
                        for key, (kind, shape) in self._layouts[name].items()
                    ],
                }
            )
            _write_json(self._folder, self._metadata)
        except BaseException as error:
            self._broken = error
            raise
        self.write()

    def append_step(self, rows: dict[str, dict[str, np.ndarray]]) -> None:
        """Take one complete cycle: a row for every block."""
        self._step += 1
        for name, encoded in rows.items():
            self._rows[name].append((self._step, encoded))
        self._waiting += 1
        if self._waiting >= self._write_every:
            self.write()

    def write(self) -> None:
        """Write every waiting row; does nothing once closed or broken."""
        if self._closed or self._broken is not None:
            return
        try:
            for name, (sink, writer) in self._streams.items():
                if self._rows[name]:
                    writer.write_batch(_batch(self._rows[name]))
                    sink.flush()
                    self._rows[name].clear()
        except BaseException as error:
            self._broken = error
            raise
        self._waiting = 0

    def close(self) -> None:
        """Write what waits and close every stream; idempotent."""
        if self._closed:
            return
        try:
            self.write()
        finally:
            self._closed = True
            for sink, writer in self._streams.values():
                for close in (writer.close, sink.close):
                    with contextlib.suppress(Exception):
                        close()

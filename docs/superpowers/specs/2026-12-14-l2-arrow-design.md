# Campaign output as Arrow streams

Date: 2026-12-14. Replaces the hand-written HDF5 recorder and reader
(`src/enchilada/l2.py`, format version 1) with a folder of Arrow IPC streams
that pandas reads.

## Decisions (the user's)

- A ready-made tabular format instead of enchilada's own data structures;
  parameters padded to their largest size.
- Streaming, "as long as it is fast": one Arrow IPC stream per block, appended
  in batches and readable while it is written.
- "Let the user choose how often to write out the L2 buffer":
  `Wheel(..., write_every=1)`.
- `output_path` is required ("l2 should not be None").
- `L2Data` lives in `data.py`, beside `L1Data`.

## Format, version 2

```
<folder>/campaign.json      observation grid and conventions, home grid, and per
                            block: name, role, first step, grid, parameters
                            ([key, kind, shape] each)
<folder>/blocks/<i>.arrows  block i's stream (zstd): `step`, then one column per
                            parameter
```

Scalars are plain columns, arrays fixed-size lists in C order, complex values
(real, imaginary) float64 pairs (Arrow has no complex type). Keys, dtype kinds
and shapes are fixed at registration; a block whose source count varies pads
to its maximum, with NaN for floats or its own mask parameter for ints and
bools. Files are numbered, so any block name works; `step` is reserved.

## Writing and reading

The Wheel buffers complete cycles and writes them every `write_every` cycles,
after each `add`, at the end of each `run` and at `close`. A crash loses the
rows not yet written; a batch cut short is ignored on reading. `num_steps` is
the smallest last step over the blocks, so a crash between two block files
never shows half a step. A failed write latches: later `add` and `run` raise.

`L2Data(path)` reads `campaign.json` and the streams, rereading a file only
when it changes, so `wheel.l2_data` is a live view. `table(name)` returns a pandas
DataFrame indexed by step; `chain` and `parameters` are unchanged; the rebuilds
(`states`, `covariance`, `residual`) need `observed_data` and go through the
Wheel's own state check and sums; `entries` is gone.

## Probe numbers (pyarrow 26, one 10-scalar block)

One batch per cycle carries about 600 bytes of bookkeeping: 656 B per cycle
uncompressed, 920 B with zstd; 100 cycles per batch, 86 B; Parquet written
once, 91 B. zstd saves only the NaN padding; MCMC values do not compress.
Writing took 40-130 microseconds per cycle, 0.8 ms for 8 x 10,000 values.

## Layout in the code

- `_l2_format.py`: format helpers and the Wheel's writer `_Recorder`.
- `data.py`: `L2Data`. It rebuilds through the Wheel's `_checked_state`,
  `_subtract` and sum trees, so a rebuilt state is checked and combined exactly
  as a published one; it imports `wheel` and `translation` inside the methods
  that need them, because both import `data`.
- h5py stays a core dependency (orbit and Mojito files); pyarrow and pandas
  join it.

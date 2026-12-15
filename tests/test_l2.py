"""The campaign output: the folder the Wheel writes and L2Data, which reads it."""

import contextlib
import json
import re
from dataclasses import replace

import numpy as np
import pyarrow as pa
import pytest

import enchilada._l2_format
import enchilada.data
import enchilada.translation
from conftest import make_observed, white_covariance
from enchilada import BlockState, L2Data, WDMGrid, Wheel, transform
from enchilada._l2_format import STORED_DTYPES

NF = 8  # the home grid's frequency divisions: 8 x 8 on 64 samples
CLOSED = "the campaign output is closed; construct a new Wheel to record another"
BROKEN = "an earlier write to the campaign output failed; what was written stays"
RULES = (
    "keys must be strings other than 'step' and values non-empty bool, integer, "
    "float or complex scalars or arrays; keys, kinds and shapes are fixed at "
    "registration, so pad a varying array to its largest size"
)
UNATTACHED = "no observed data attached; pass observed_data to L2Data.open"


def campaign(path, observed, **options):
    return Wheel(
        observed,
        output_path=path,
        num_frequency_divisions=NF,
        random_seed=0,
        **options,
    )


class Amplitude:
    """Signal block: a constant template of `amplitude` per channel on its grid."""

    role = "signal"

    def __init__(self, name, start, step=0.5):
        self.name, self.start, self.step = name, start, step
        self.calls = self.initial_calls = 0

    def _state(self, data, amplitude):
        return data.block_state(
            {ch: np.full_like(arr, amplitude) for ch, arr in data.channel_data.items()},
            parameters={"amplitude": float(amplitude)},
        )

    def state_from_parameters(self, parameters, reference_data):
        return self._state(reference_data, parameters["amplitude"])

    def initial_sample(self, conditional_residual, covariance, *, rng):
        self.initial_calls += 1
        return self._state(conditional_residual, self.start)

    def sample(self, conditional_residual, covariance, current_block_state, *, rng):
        self.calls += 1
        return self._state(
            conditional_residual,
            current_block_state.parameters["amplitude"] + self.step,
        )


class Level:
    """Noise block: white noise of variance `parameters['variance']`, +1 per sample."""

    role = "noise"

    def __init__(self, name, start):
        self.name, self.start = name, start

    def state_from_parameters(self, parameters, reference_data):
        variance = float(parameters["variance"])
        return BlockState(
            covariance=white_covariance(reference_data, variance),
            parameters={"variance": variance},
        )

    def initial_sample(self, conditional_residual, covariance, *, rng):
        return self.state_from_parameters(
            {"variance": self.start}, conditional_residual
        )

    def sample(self, conditional_residual, covariance, current_block_state, *, rng):
        return self.state_from_parameters(
            {"variance": current_block_state.parameters["variance"] + 1.0},
            conditional_residual,
        )


class Population:
    """Signal block without a template: up to three sources, padded with NaN."""

    name = "pop"
    role = "signal"

    @staticmethod
    def _state(count):
        frequencies = np.full(3, np.nan)
        frequencies[:count] = np.arange(1.0, count + 1)
        return BlockState(parameters={"count": count, "frequencies": frequencies})

    def state_from_parameters(self, parameters, reference_data):
        return self._state(int(parameters["count"]))

    def initial_sample(self, conditional_residual, covariance, *, rng):
        return self._state(2)

    def sample(self, conditional_residual, covariance, current_block_state, *, rng):
        return self._state((current_block_state.parameters["count"] + 1) % 4)


class Publishes:
    """Signal block without a template publishing `parameters(call)`; call 0 starts.

    Its samples draw from the RNG, so a leaked candidate RNG would show.
    """

    role = "signal"

    def __init__(self, name, parameters):
        self.name, self._parameters, self._calls = name, parameters, 0

    def _next(self):
        state = BlockState(parameters=self._parameters(self._calls))
        self._calls += 1
        return state

    def state_from_parameters(self, parameters, reference_data):
        return BlockState(parameters=dict(parameters))

    def initial_sample(self, conditional_residual, covariance, *, rng):
        return self._next()

    def sample(self, conditional_residual, covariance, current_block_state, *, rng):
        rng.standard_normal()
        return self._next()


@pytest.fixture
def recorded(tmp_path, observed):
    """A finished campaign of 3 steps: signal 'a' from step 0, noise 'late' from 2."""
    a, late = Amplitude("a", 1.0), Level("late", 2.0)
    with campaign(tmp_path / "c", observed) as wheel:
        wheel.add(a)
        wheel.run(2)
        wheel.add(late)
        wheel.run(1)
    return tmp_path / "c", a, late


def assert_rebuilds_wheel(wheel, blocks, l2=None):
    """`l2`'s latest rebuilt states, covariance and residual equal the Wheel's.

    Templates and the covariance sum are on the home grid in both, the
    residual on the observation grid; all agree bit for bit.
    """
    l2 = wheel.l2_data if l2 is None else l2
    channels = wheel.observed_data.channel_names
    assert l2.home_grid == wheel.home_grid
    states = l2.states(-1, blocks)
    for block in blocks:
        entry, state = wheel.ledger[block.name], states[block.name]
        if entry.template is None:
            assert state.template is None
        else:
            for ch in channels:
                np.testing.assert_array_equal(state.template[ch], entry.template[ch])
        if entry.covariance is None:
            assert state.covariance is None
        else:
            assert state.covariance.grid == entry.covariance.grid
            np.testing.assert_array_equal(
                state.covariance.blocks, entry.covariance.blocks
            )
    rebuilt = l2.covariance(-1, blocks)
    if wheel.covariance is None:
        assert rebuilt is None
    else:
        assert rebuilt.grid == wheel.covariance.grid == wheel.home_grid
        np.testing.assert_array_equal(rebuilt.blocks, wheel.covariance.blocks)
    found, expected = l2.residual(-1, blocks), wheel.working_residual
    assert found.grid == expected.grid == wheel.observed_data.grid
    for ch in channels:
        np.testing.assert_array_equal(found.channel_data[ch], expected.channel_data[ch])


def fail_writes_for(monkeypatch, wheel, name):
    """Writing block `name`'s waiting rows raises OSError, as a full disk would."""
    original = enchilada._l2_format._batch

    def batch(rows):
        if rows is wheel._recorder._rows.get(name):
            raise OSError("disk full")
        return original(rows)

    monkeypatch.setattr(enchilada._l2_format, "_batch", batch)


# ---- the folder the Wheel writes ---------------------------------------------


def test_the_folder_holds_the_metadata_and_one_stream_per_block(recorded):
    path = recorded[0]
    metadata = json.loads((path / "campaign.json").read_text())
    assert (metadata["format"], metadata["format_version"]) == ("enchilada-l2", 2)
    assert metadata["observation"]["grid"] == ["time", None, None]
    assert metadata["home_grid"] == ["wdm", NF, 8]
    assert metadata["blocks"][1] == {
        "name": "late",
        "role": "noise",
        "first_step": 2,
        "grid": ["time", None, None],
        "parameters": [["variance", "f", []]],
    }
    assert sorted(p.name for p in path.iterdir()) == ["blocks", "campaign.json"]
    assert sorted(p.name for p in (path / "blocks").iterdir()) == [
        "0.arrows",
        "1.arrows",
    ]


@pytest.mark.parametrize("existing", ["folder", "file"])
def test_an_existing_path_is_refused(tmp_path, observed, existing):
    path = tmp_path / "c"
    if existing == "folder":
        path.mkdir()
    else:
        path.write_text("keep")
    with pytest.raises(
        FileExistsError,
        match=re.escape(f"{str(path)!r} exists; name a new folder for the campaign"),
    ):
        campaign(path, observed)
    if existing == "folder":
        assert list(path.iterdir()) == []
    else:
        assert path.read_text() == "keep"


@pytest.mark.parametrize("write_every", [0, -1, 1.5, True, "2"])
def test_write_every_must_be_a_positive_integer(tmp_path, observed, write_every):
    with pytest.raises(
        ValueError,
        match=re.escape(f"write_every must be a positive integer, got {write_every!r}"),
    ):
        campaign(tmp_path / "c", observed, write_every=write_every)
    assert not (tmp_path / "c").exists()


@pytest.mark.parametrize(
    ("write_every", "shown"),
    [(1, [1, 2, 3, 4, 5]), (3, [0, 0, 3, 3, 3]), (np.int64(10), [0, 0, 0, 0, 0])],
)
def test_rows_are_written_every_write_every_cycles_and_at_the_end_of_run(
    tmp_path, observed, write_every, shown
):
    with campaign(tmp_path / "c", observed, write_every=write_every) as wheel:
        wheel.add(Amplitude("a", 1.0))
        assert wheel.l2_data.block_names == ("a",)  # add writes the start
        seen = []
        wheel.run(5, on_cycle_complete=lambda _, w: seen.append(w.l2_data.num_steps))
        assert seen == shown
        assert wheel.l2_data.num_steps == 5
        wheel.add(Amplitude("late", 1.0))
        assert wheel.l2_data.block_names == ("a", "late")
        assert wheel.l2_data.first_step("late") == 5


def test_run_writes_the_complete_cycles_that_wait_when_a_block_raises(
    tmp_path, observed
):
    class Explodes(Amplitude):
        armed = True

        def sample(self, *args, **kwargs):
            if self.armed and self.calls == 2:  # in the third cycle
                raise RuntimeError("boom")
            return super().sample(*args, **kwargs)

    wheel = campaign(tmp_path / "c", observed, write_every=10)
    first, second = Amplitude("first", 1.0), Explodes("second", 1.0)
    wheel.add(first)
    wheel.add(second)
    with pytest.raises(RuntimeError, match="boom"):
        wheel.run(5)
    assert wheel.ledger["first"].parameters == {"amplitude": 2.5}  # in memory
    l2 = wheel.l2_data
    assert l2.num_steps == 2  # the partial third cycle is not recorded
    np.testing.assert_array_equal(l2.chain("first", "amplitude"), [1.0, 1.5, 2.0])
    second.armed = False
    wheel.run(1)
    np.testing.assert_array_equal(l2.chain("first", "amplitude"), [1, 1.5, 2, 3])
    np.testing.assert_array_equal(l2.chain("second", "amplitude"), [1, 1.5, 2, 2.5])


def test_close_writes_what_waits_and_ends_recording(tmp_path, observed):
    wheel = campaign(tmp_path / "c", observed, write_every=10)
    block = Amplitude("a", 1.0)
    wheel.add(block)
    with pytest.raises(ValueError, match=re.escape(CLOSED)):
        wheel.run(5, on_cycle_complete=lambda index, w: index == 1 and w.close())
    assert block.calls == 2  # the third cycle is refused before sampling
    assert wheel.l2_data.num_steps == 2  # close wrote the two cycles that waited
    wheel.close()
    for attempt in (
        lambda: wheel.run(1),
        lambda: wheel.run(0),
        lambda: wheel.add(Amplitude("b", 1.0)),
    ):
        with pytest.raises(ValueError, match=re.escape(CLOSED)):
            attempt()
    np.testing.assert_array_equal(wheel.l2_data.chain("a", "amplitude"), [1, 1.5, 2])


@pytest.mark.parametrize("raises", [False, True])
def test_the_context_manager_closes_and_the_folder_reopens(tmp_path, observed, raises):
    path, block = tmp_path / "c", Amplitude("a", 1.0)
    with contextlib.suppress(KeyError):
        with campaign(path, observed) as wheel:
            wheel.add(block)
            wheel.run(2)
            if raises:
                raise KeyError("inside")
    with pytest.raises(ValueError, match=re.escape(CLOSED)):
        wheel.run(1)
    l2 = L2Data.open(path, observed_data=observed)
    assert l2.num_steps == 2
    np.testing.assert_array_equal(l2.chain("a", "amplitude"), [1.0, 1.5, 2.0])
    assert_rebuilds_wheel(wheel, [block], l2)


def test_a_block_added_after_cycles_starts_at_the_current_step(tmp_path, observed):
    with campaign(tmp_path / "c", observed) as wheel:
        early, late = Amplitude("early", 1.0), Amplitude("late", 10.0)
        wheel.add(early)
        wheel.run(2)
        wheel.add(late)
        assert wheel.l2_data.first_step("late") == 2
        wheel.run(1)
        l2 = wheel.l2_data
        np.testing.assert_array_equal(l2.chain("late", "amplitude"), [10, 10.5])
        assert l2.chain("early", "amplitude").shape == (4,)
        assert l2.parameters("late", 2) == {"amplitude": 10.0}
        with pytest.raises(ValueError, match="registered at step 2"):
            l2.states(1, [late])


def test_a_fixed_block_is_never_sampled_and_recorded_every_step(tmp_path, observed):
    with campaign(tmp_path / "c", observed) as wheel:
        blocks = [Level("fixed", 1.0), Level("sampled", 1.0), Amplitude("a", 1.0)]
        wheel.add(blocks[0], fixed=True)
        wheel.add(blocks[1])
        wheel.add(blocks[2], fixed=True)
        wheel.run(2)
        assert blocks[2].calls == 0
        l2 = wheel.l2_data
        np.testing.assert_array_equal(l2.chain("fixed", "variance"), [1, 1, 1])
        np.testing.assert_array_equal(l2.chain("sampled", "variance"), [1, 2, 3])
        np.testing.assert_array_equal(l2.chain("a", "amplitude"), [1, 1, 1])
        assert_rebuilds_wheel(wheel, blocks)


def test_any_block_name_is_recorded(tmp_path, observed):
    names = ("a/b", "../x", "bad\ud800", "step")
    with campaign(tmp_path / "c", observed) as wheel:
        for name in names:
            wheel.add(Amplitude(name, 1.0))
        wheel.run(1)
    l2 = L2Data.open(tmp_path / "c")
    assert l2.block_names == names
    for name in names:
        np.testing.assert_array_equal(l2.chain(name, "amplitude"), [1.0, 1.5])


# ---- what can be recorded ------------------------------------------------------


def every_kind(call):
    """Every recordable kind as scalars and arrays; the values change with `call`."""
    return {
        "flag": call % 2 == 0,
        "count": np.int8(call - 3),
        "smallest": np.iinfo(np.int64).min + call,
        "largest": np.uint64(2**64 - 1 - call),
        "x": np.float32(0.5 * call),
        "missing": np.nan,
        "z": np.complex64(call - 2j),
        "flags": np.array([True, call == 1]),
        "matrix": np.arange(6.0).reshape(2, 3) + call,
        "pairs": (np.arange(4).reshape(2, 2) + call) * (1 - 1j),
        "cube": np.arange(24, dtype=np.uint8).reshape(2, 3, 4) + call,
    }


@pytest.mark.parametrize("write_every", [1, 10])  # 10: steps 1 and 2 in one batch
def test_every_kind_round_trips_through_chain_parameters_and_table(
    tmp_path, observed, write_every
):
    path = tmp_path / "c"
    with campaign(path, observed, write_every=write_every) as wheel:
        wheel.add(Publishes("k", every_kind))
        rng_before = wheel._rng.bit_generator.state
        wheel.run(2)
    # An accepted sample's draw advances the RNG; the refusals below keep it.
    assert wheel._rng.bit_generator.state != rng_before
    l2 = L2Data.open(path)
    published = [every_kind(call) for call in range(3)]
    kinds = dict.fromkeys(["flag", "flags"], "b")
    kinds |= dict.fromkeys(["count", "smallest"], "i")
    kinds |= dict.fromkeys(["largest", "cube"], "u")
    kinds |= dict.fromkeys(["x", "missing", "matrix"], "f")
    kinds |= dict.fromkeys(["z", "pairs"], "c")
    frame = l2.table("k")
    assert frame.index.name == "step" and list(frame.index) == [0, 1, 2]
    assert list(frame.columns) == list(published[0])
    for key, kind in kinds.items():
        dtype = STORED_DTYPES[kind]
        chain = l2.chain("k", key)
        expected = np.stack([np.asarray(p[key], dtype) for p in published])
        assert chain.dtype == dtype and chain.shape == expected.shape
        np.testing.assert_array_equal(chain, expected)
        for step in range(3):
            value = l2.parameters("k", step)[key]
            assert value.dtype == dtype and value.shape == expected.shape[1:]
            np.testing.assert_array_equal(value, expected[step])
            np.testing.assert_array_equal(frame.loc[step, key], expected[step])
        if not expected.shape[1:]:
            assert isinstance(l2.parameters("k")[key], np.generic)
            assert frame[key].dtype == dtype
    schema = pa.ipc.open_stream((path / "blocks" / "0.arrows").read_bytes()).schema
    assert schema.names == ["step", *published[0]]
    assert schema.field("step").type == pa.int64()
    assert schema.field("flag").type == pa.bool_()
    assert schema.field("z").type == pa.list_(pa.float64(), 2)  # (re, im)
    assert schema.field("pairs").type == pa.list_(pa.float64(), 8)
    assert schema.field("cube").type == pa.list_(pa.uint64(), 24)


@pytest.mark.parametrize(
    "parameters",
    [
        {1: 2.0},
        {"step": 2.0},
        {"bad\ud800": 2.0},
        {"label": "two"},
        {"nested": {"a": 1}},
        {"nothing": None},
        {"ragged": [[1.0], [1.0, 2.0]]},
        {"empty": np.zeros((2, 0))},
    ],
    ids=["key", "step", "utf8", "string", "dict", "none", "ragged", "empty"],
)
def test_an_unrecordable_start_is_refused_and_changes_nothing(
    tmp_path, observed, parameters
):
    wheel = campaign(tmp_path / "c", observed)
    wheel.add(Amplitude("a", 1.0))
    rng_before = wheel._rng.bit_generator.state
    with pytest.raises(
        ValueError, match=re.escape("s.initial_sample parameters cannot be recorded (")
    ) as info:
        wheel.add(Publishes("s", lambda call: parameters))
    assert str(info.value).endswith(f"); {RULES}")
    assert "s" not in wheel.ledger
    assert wheel._rng.bit_generator.state == rng_before
    assert wheel.l2_data.block_names == ("a",)
    wheel.add(Amplitude("s", 1.0))
    wheel.run(1)
    assert wheel.l2_data.block_names == ("a", "s") and wheel.l2_data.num_steps == 1


@pytest.mark.parametrize(
    ("later", "layout"),
    [
        ({"x": 2.0}, "{'x': ('f', ())}"),
        ({"x": 2, "w": np.zeros(2)}, "{'x': ('i', ()), 'w': ('f', (2,))}"),
        ({"x": 2.0, "w": np.zeros(3)}, "{'x': ('f', ()), 'w': ('f', (3,))}"),
        (
            {"x": 2.0, "w": np.zeros(2), "step": 0},
            "{'x': ('f', ()), 'w': ('f', (2,)), 'step': ('i', ())}",
        ),
    ],
    ids=["keys", "kind", "shape", "step"],
)
def test_an_unrecordable_sample_changes_nothing(tmp_path, observed, later, layout):
    wheel = campaign(tmp_path / "c", observed)
    wheel.add(  # first in the cycle
        Publishes("b", lambda call: later if call else {"x": 1.0, "w": np.zeros(2)})
    )
    wheel.add(Level("noise", 1.0))
    rng_before = wheel._rng.bit_generator.state
    covariance_before = wheel.covariance.blocks.copy()
    registered = "{'x': ('f', ()), 'w': ('f', (2,))}"
    with pytest.raises(
        ValueError,
        match=re.escape(
            f"b.sample parameters cannot be recorded (layout {layout}, registered "
            f"{registered}); {RULES}"
        ),
    ):
        wheel.run(1)
    assert wheel.ledger["b"].parameters["x"] == 1.0
    assert wheel.ledger["noise"].parameters == {"variance": 1.0}
    assert wheel._rng.bit_generator.state == rng_before
    np.testing.assert_array_equal(wheel.covariance.blocks, covariance_before)
    assert wheel.l2_data.num_steps == 0
    np.testing.assert_array_equal(wheel.l2_data.chain("b", "x"), [1.0])


def test_a_refused_noise_sample_keeps_the_noise_sum(tmp_path, observed):
    class RelabelsNoise(Level):
        def sample(self, *args, **kwargs):
            state = super().sample(*args, **kwargs)  # variance 1 -> 2
            state.parameters["label"] = 1.0
            return state

    wheel = campaign(tmp_path / "c", observed)
    wheel.add(RelabelsNoise("noise", 1.0))
    covariance_before = wheel.covariance.blocks.copy()
    with pytest.raises(ValueError, match="noise.sample parameters cannot be recorded"):
        wheel.run(1)
    np.testing.assert_array_equal(wheel.covariance.blocks, covariance_before)


# ---- failures while writing ---------------------------------------------------


def test_a_failed_write_breaks_the_recorder_and_the_output_stays_readable(
    tmp_path, observed, monkeypatch
):
    path = tmp_path / "c"
    wheel = campaign(path, observed)
    a, b = Amplitude("a", 1.0), Amplitude("b", 1.0)
    wheel.add(a)
    wheel.add(b)
    wheel.run(2)
    fail_writes_for(monkeypatch, wheel, "b")
    with pytest.raises(OSError, match="disk full"):
        wheel.run(1)
    assert wheel.ledger["a"].parameters == {"amplitude": 2.5}  # memory is ahead
    assert wheel.l2_data.num_steps == 2  # 'a' wrote step 3, 'b' did not
    late = Amplitude("late", 1.0)
    for attempt in (lambda: wheel.run(1), lambda: wheel.add(late)):
        with pytest.raises(RuntimeError, match=re.escape(BROKEN)) as info:
            attempt()
        assert isinstance(info.value.__cause__, OSError)
    assert (a.calls, b.calls, late.initial_calls) == (3, 3, 0)
    wheel.close()
    l2 = L2Data.open(path)
    assert l2.num_steps == 2
    np.testing.assert_array_equal(l2.chain("a", "amplitude"), [1.0, 1.5, 2.0])


@pytest.mark.parametrize("failing", ["metadata", "first row"])
def test_a_block_whose_registration_failed_to_write_is_not_listed(
    tmp_path, observed, monkeypatch, failing
):
    wheel = campaign(tmp_path / "c", observed)
    wheel.add(Amplitude("a", 1.0))
    wheel.run(1)
    if failing == "metadata":

        def full_disk(*args):
            raise OSError("disk full")

        monkeypatch.setattr(enchilada._l2_format, "_write_json", full_disk)
    else:
        fail_writes_for(monkeypatch, wheel, "late")
    with pytest.raises(OSError, match="disk full"):
        wheel.add(Amplitude("late", 1.0))
    assert "late" in wheel.ledger  # adopted before the write
    assert wheel.l2_data.block_names == ("a",) and wheel.l2_data.num_steps == 1
    with pytest.raises(RuntimeError, match=re.escape(BROKEN)):
        wheel.run(1)


def test_close_closes_every_stream_when_one_cannot_close(tmp_path, observed):
    path = tmp_path / "c"
    wheel = campaign(path, observed)
    wheel.add(Amplitude("a", 1.0))
    wheel.add(Amplitude("b", 1.0))
    wheel.run(1)
    sinks = {name: sink for name, (sink, _) in wheel._recorder._streams.items()}
    sinks["a"].close()  # its writer can no longer end the stream
    wheel.close()
    assert sinks["b"].closed
    assert L2Data.open(path).num_steps == 1


# ---- reading a folder ---------------------------------------------------------


def test_the_reader_reports_the_campaign(recorded, observed):
    l2 = L2Data.open(recorded[0])
    assert l2.num_steps == 3
    assert l2.block_names == ("a", "late")
    assert l2.observation_grid == observed.grid
    assert l2.home_grid.data_domain == "wdm"
    assert l2.home_grid.wdm_grid == WDMGrid(
        num_frequency_divisions=NF, num_time_divisions=8
    )
    assert l2.channel_names == ("A", "E", "T")
    assert (l2.role("a"), l2.role("late")) == ("signal", "noise")
    assert (l2.first_step("a"), l2.first_step("late")) == (0, 2)
    assert l2.block_grid("late") == observed.grid
    frame = l2.table("late")
    assert frame.index.name == "step" and list(frame.index) == [2, 3]
    np.testing.assert_array_equal(frame["variance"], [2.0, 3.0])
    with pytest.raises(
        ValueError, match=re.escape("unknown block 'nobody'; recorded: ['a', 'late']")
    ):
        l2.role("nobody")


def test_steps_count_from_either_end(recorded):
    l2 = L2Data.open(recorded[0])
    assert l2.parameters("a", 0) == {"amplitude": 1.0}
    assert l2.parameters("a") == {"amplitude": 2.5}
    assert l2.parameters("a", -2) == {"amplitude": 2.0}
    assert l2.parameters("a", np.int64(-4)) == {"amplitude": 1.0}
    assert l2.parameters("late", 2) == {"variance": 2.0}
    np.testing.assert_array_equal(l2.chain("a", "amplitude"), [1.0, 1.5, 2.0, 2.5])
    np.testing.assert_array_equal(l2.chain("late", "variance"), [2.0, 3.0])
    for step in (4, -5):
        with pytest.raises(
            IndexError,
            match=re.escape(
                f"step {step} is out of range; the output holds steps 0 to 3"
            ),
        ):
            l2.parameters("a", step)
    with pytest.raises(
        ValueError,
        match=re.escape(
            "block 'late' was registered at step 2; it has no state at step 1"
        ),
    ):
        l2.parameters("late", -3)
    with pytest.raises(
        ValueError,
        match=re.escape("block 'a' has no parameter 'phase'; recorded: ['amplitude']"),
    ):
        l2.chain("a", "phase")
    for step in (1.5, True):
        with pytest.raises(TypeError, match="step must be an integer"):
            l2.parameters("a", step)


def test_a_reader_follows_the_campaign_and_rereads_only_changed_files(
    tmp_path, observed, monkeypatch
):
    path = tmp_path / "c"
    wheel = campaign(path, observed)
    wheel.add(Amplitude("a", 1.0))
    reader = L2Data.open(path)
    reads = []
    original = enchilada.data._read_block

    def counting(file, layout):
        reads.append(file.name)
        return original(file, layout)

    monkeypatch.setattr(enchilada.data, "_read_block", counting)
    assert reader.num_steps == 0
    assert reader.num_steps == 0
    assert reads == ["0.arrows"]
    wheel.run(2)
    assert reader.num_steps == 2 and reads == ["0.arrows"] * 2
    wheel.add(Amplitude("b", 1.0))
    assert reader.block_names == ("a", "b")
    wheel.close()


def test_the_reader_trusts_only_the_steps_every_block_wrote(tmp_path, observed):
    path = tmp_path / "c"
    files = [path / "blocks" / f"{index}.arrows" for index in range(3)]
    sizes = {}  # (block index, step) -> file size once the step is written

    def measure(_, wheel):
        for index in range(len(wheel.ledger)):
            sizes[index, wheel.l2_data.num_steps] = files[index].stat().st_size

    with campaign(path, observed) as wheel:
        wheel.add(Amplitude("a", 1.0))
        wheel.add(Amplitude("b", 1.0))
        measure(0, wheel)
        wheel.run(2, on_cycle_complete=measure)
        wheel.add(Amplitude("late", 1.0))
        measure(0, wheel)
        wheel.run(2, on_cycle_complete=measure)

    def cut(index, step):
        """Cut block `index`'s file inside the batch after `step`, as a crash would."""
        data = files[index].read_bytes()
        middle = (sizes[index, step] + sizes[index, step + 1]) // 2
        files[index].write_bytes(data[:middle])

    l2 = L2Data.open(path)
    assert l2.num_steps == 4
    cut(1, 3)  # 'b' lost step 4: no block shows it
    assert l2.num_steps == 3
    assert l2.block_names == ("a", "b", "late")
    np.testing.assert_array_equal(l2.chain("a", "amplitude"), [1.0, 1.5, 2.0, 2.5])
    np.testing.assert_array_equal(l2.chain("late", "amplitude"), [1.0, 1.5])
    assert l2.parameters("a") == {"amplitude": 2.5}
    cut(0, 1)  # 'a' lost the steps from 2, where 'late' starts
    assert l2.num_steps == 1
    assert l2.block_names == ("a", "b")
    np.testing.assert_array_equal(l2.chain("b", "amplitude"), [1.0, 1.5])


def test_a_stream_cut_anywhere_reads_as_its_complete_batches(tmp_path, observed):
    path = tmp_path / "c"
    with campaign(path, observed) as wheel:
        wheel.add(Amplitude("a", 1.0))
        wheel.run(2)
    file = path / "blocks" / "0.arrows"
    data = file.read_bytes()
    l2 = L2Data.open(path)
    rows = []
    for length in range(len(data) + 1):
        file.write_bytes(data[:length])
        chain = l2.chain("a", "amplitude") if l2.block_names else np.zeros(0)
        np.testing.assert_array_equal(chain, [1.0, 1.5, 2.0][: len(chain)])
        rows.append(len(chain))
    assert rows == sorted(rows) and set(rows) == {0, 1, 2, 3}


def test_a_folder_that_is_not_a_campaign_is_refused(tmp_path, recorded):
    (tmp_path / "empty").mkdir()
    (tmp_path / "other").mkdir()
    (tmp_path / "other" / "campaign.json").write_text('{"format": "something"}')
    for folder in ("missing", "empty", "other"):
        with pytest.raises(ValueError, match="is not an enchilada campaign folder"):
            L2Data(tmp_path / folder)
    (tmp_path / "unversioned").mkdir()
    (tmp_path / "unversioned" / "campaign.json").write_text(
        '{"format": "enchilada-l2"}'
    )
    with pytest.raises(ValueError, match="has format version None"):
        L2Data(tmp_path / "unversioned")
    metadata_file = recorded[0] / "campaign.json"
    metadata = json.loads(metadata_file.read_text())
    metadata["format_version"] = 1
    metadata_file.write_text(json.dumps(metadata))
    with pytest.raises(
        ValueError, match="has format version 1; this enchilada reads version 2"
    ):
        L2Data.open(recorded[0])


@pytest.mark.parametrize(
    "attached",
    [
        make_observed(np.random.default_rng(1), channel_names=("A", "E")),
        make_observed(np.random.default_rng(1)).to_frequency(),
        make_observed(np.random.default_rng(1), start_time_gps=10.0),
    ],
    ids=["channels", "grid", "start"],
)
def test_observed_data_must_match_the_campaign(recorded, attached):
    with pytest.raises(ValueError, match="observed_data does not match the campaign"):
        L2Data.open(recorded[0], observed_data=attached)


# ---- rebuilding through the blocks -------------------------------------------


def test_rebuilds_match_the_wheel_at_every_step(tmp_path, observed):
    path = tmp_path / "c"
    blocks = [Level("noise", 1.0), Level("floor", 2.0), Amplitude("t", 1.0)]
    blocks += [Population(), Amplitude("u", -0.25)]
    with campaign(path, observed) as wheel:
        for block in blocks:
            wheel.add(block)
        assert_rebuilds_wheel(wheel, blocks)
        wheel.run(3, on_cycle_complete=lambda _, w: assert_rebuilds_wheel(w, blocks))
        np.testing.assert_array_equal(wheel.l2_data.chain("pop", "count"), [2, 3, 0, 1])
        np.testing.assert_array_equal(
            wheel.l2_data.chain("pop", "frequencies")[3], [1.0, np.nan, np.nan]
        )
    assert_rebuilds_wheel(wheel, blocks, L2Data.open(path, observed_data=observed))


def test_rebuilds_match_the_wheel_across_grids(tmp_path, observed):
    blocks = [
        Level("noise", 1.0),
        Amplitude("a", 1.0),
        Amplitude("t", 0.75),
        Amplitude("f", 0.5),
        Amplitude("h", 0.25),
        Amplitude("w", 0.125),
    ]
    with campaign(tmp_path / "c", observed) as wheel:
        wheel.add(blocks[0], data_domain="frequency")
        wheel.add(blocks[1])
        wheel.add(blocks[2], data_domain="time")
        wheel.add(blocks[3], data_domain="frequency")
        wheel.add(blocks[4], data_domain="wdm")
        wheel.add(blocks[5], data_domain="wdm", num_frequency_divisions=4)
        wheel.run(2)
        l2 = wheel.l2_data
        assert l2.block_names == ("noise", "a", "t", "f", "h", "w")
        assert l2.block_grid("a") == observed.grid
        assert l2.block_grid("f") == observed.to_frequency().grid
        assert l2.block_grid("h") == wheel.home_grid
        assert l2.block_grid("w").wdm_grid == WDMGrid(
            num_frequency_divisions=4, num_time_divisions=16
        )
        assert_rebuilds_wheel(wheel, blocks)


@pytest.mark.parametrize(
    ("data_domain", "divisions"),
    [
        (None, {}),
        ("frequency", {}),
        ("wdm", {}),
        ("wdm", {"num_frequency_divisions": 4}),
    ],
    ids=["arrival", "frequency", "home", "other-wdm"],
)
def test_a_noise_block_on_any_grid_rebuilds_the_home_grid_sum(
    tmp_path, observed, data_domain, divisions
):
    with campaign(tmp_path / "c", observed) as wheel:
        blocks = [Level("noise", 1.0), Level("floor", 2.0), Amplitude("s", 0.5)]
        wheel.add(blocks[0], data_domain=data_domain, **divisions)
        wheel.add(blocks[1])
        wheel.add(blocks[2], data_domain=data_domain, **divisions)
        wheel.run(3)
        states = wheel.l2_data.states(-1, blocks)
        assert states["noise"].covariance.grid == wheel.l2_data.block_grid("noise")
        assert_rebuilds_wheel(wheel, blocks)


def test_rebuilds_take_the_blocks_and_need_the_observation(recorded, observed):
    path, a, late = recorded
    bare = L2Data.open(path)
    for method in (bare.states, bare.covariance, bare.residual):
        with pytest.raises(ValueError, match=re.escape(UNATTACHED)):
            method(3, [a, late])
    l2 = L2Data.open(path, observed_data=observed)
    states = l2.states(3, [late, a])
    assert list(states) == ["late", "a"]
    assert states["late"].template is None
    assert states["late"].covariance.grid == observed.grid
    np.testing.assert_array_equal(states["late"].covariance.A, 3.0)
    assert l2.covariance(1, [a]) is None  # before 'late' was registered
    expected = transform(
        white_covariance(observed, 2.0), "wdm", num_frequency_divisions=NF
    )
    np.testing.assert_array_equal(l2.covariance(2, [a, late]).blocks, expected.blocks)
    residual = l2.residual(3, [a, late])
    for ch in observed.channel_names:
        np.testing.assert_allclose(
            residual.channel_data[ch], observed.channel_data[ch] - 2.5, atol=1e-12
        )
    for method, given, missing in (
        (l2.covariance, [a], "noise block recorded there; missing ['late']"),
        (l2.residual, [late], "signal block recorded there; missing ['a']"),
    ):
        with pytest.raises(
            ValueError, match=re.escape(f"step 3 needs every {missing}")
        ):
            method(3, given)
    for given in ([Amplitude("ghost", 0.0)], [a, a]):
        with pytest.raises(
            ValueError,
            match=re.escape(
                f"block {given[-1].name!r} is repeated or not recorded; recorded: "
                "['a', 'late']"
            ),
        ):
            l2.states(3, given)
    with pytest.raises(TypeError, match="pass Block objects, not names"):
        l2.covariance(0, ["a"])


def test_the_observation_is_brought_home_once_per_reader(
    tmp_path, observed, monkeypatch
):
    with campaign(tmp_path / "c", observed) as wheel:
        block = Amplitude("h", 0.5)
        wheel.add(block, data_domain="wdm")
        wheel.run(1)
        transforms = []
        original = enchilada.translation._data_on_grid

        def counting(data, grid):
            if data.grid != grid:
                transforms.append(grid)
            return original(data, grid)

        monkeypatch.setattr(enchilada.translation, "_data_on_grid", counting)
        wheel.l2_data.states(-1, [block])
        residual = wheel.l2_data.residual(-1, [block])
        first = residual.channel_data["A"].copy()
        residual.channel_data["A"][...] = 0.0
        np.testing.assert_array_equal(
            wheel.l2_data.residual(-1, [block]).channel_data["A"], first
        )
        assert transforms.count(wheel.home_grid) == 1


def test_the_residual_is_float64_for_a_float32_observation(recorded, observed):
    path, a, late = recorded
    single = replace(
        observed,
        channel_data={
            ch: v.astype(np.float32) for ch, v in observed.channel_data.items()
        },
    )

    class Wide(Amplitude):
        def _state(self, data, amplitude):
            return data.block_state(
                {
                    ch: np.full(v.shape, amplitude)
                    for ch, v in data.channel_data.items()
                },
                parameters={"amplitude": float(amplitude)},
            )

    result = L2Data.open(path, observed_data=single).residual(3, [Wide("a", 1), late])
    assert all(v.dtype == np.float64 for v in result.channel_data.values())


class Wrong(Amplitude):
    def state_from_parameters(self, parameters, reference_data):
        return {"not": "a state"}


class OffGrid(Amplitude):
    def state_from_parameters(self, parameters, reference_data):
        return BlockState(
            template={ch: np.zeros(3) for ch in reference_data.channel_names}
        )


class NonFinite(Amplitude):
    def state_from_parameters(self, parameters, reference_data):
        return self._state(reference_data, np.nan)


class SignalWithCovariance(Amplitude):
    def state_from_parameters(self, parameters, reference_data):
        state = super().state_from_parameters(parameters, reference_data)
        return replace(state, covariance=white_covariance(reference_data, 1.0))


class NoiseWithTemplate(Level):
    def state_from_parameters(self, parameters, reference_data):
        state = super().state_from_parameters(parameters, reference_data)
        return replace(
            state, template={ch: 0 * v for ch, v in reference_data.channel_data.items()}
        )


class NoiseBare(Level):
    def state_from_parameters(self, parameters, reference_data):
        return BlockState(parameters={"variance": 1.0})


class TwoChannels(Level):
    def state_from_parameters(self, parameters, reference_data):
        two = make_observed(np.random.default_rng(1), channel_names=("A", "E"))
        return BlockState(covariance=white_covariance(two, 1.0))


class OtherGrid(Level):
    def state_from_parameters(self, parameters, reference_data):
        spectral = reference_data.to_frequency()
        return BlockState(covariance=white_covariance(spectral, 1.0))


class Huge(Level):  # finite on the time grid, infinite once on the home grid
    def state_from_parameters(self, parameters, reference_data):
        return BlockState(covariance=white_covariance(reference_data, 1e308))


class Writer(Amplitude):
    def state_from_parameters(self, parameters, reference_data):
        reference_data.channel_data["A"][0] = 1.0
        return super().state_from_parameters(parameters, reference_data)


@pytest.mark.parametrize(
    ("block", "error", "message"),
    [
        (Wrong("a", 1), TypeError, "a.state_from_parameters must return a BlockState"),
        (OffGrid("a", 1), ValueError, "length 3, expected 64"),
        (
            NonFinite("a", 1),
            ValueError,
            "a.state_from_parameters returned non-finite samples in channel 'A'",
        ),
        (
            SignalWithCovariance("a", 1),
            ValueError,
            (
                "a.state_from_parameters returned a covariance but 'a' declares "
                "role 'signal'"
            ),
        ),
        (
            NoiseWithTemplate("late", 1),
            ValueError,
            (
                "late.state_from_parameters returned a template but 'late' "
                "declares role 'noise'"
            ),
        ),
        (
            NoiseBare("late", 1),
            ValueError,
            (
                "late.state_from_parameters must return a covariance because "
                "'late' declares role 'noise'"
            ),
        ),
        (
            TwoChannels("late", 1),
            ValueError,
            (
                "late.state_from_parameters covariance channel_names ('A', 'E') "
                "do not match the data's ('A', 'E', 'T')"
            ),
        ),
        (OtherGrid("late", 1), ValueError, "covariance is on grid"),
        (
            Huge("late", 1),
            ValueError,
            (
                "late.state_from_parameters covariance does not translate onto "
                "the home grid"
            ),
        ),
        (Writer("a", 1), ValueError, "read-only"),
    ],
    ids=[
        "not-a-state",
        "off-grid",
        "non-finite",
        "signal-covariance",
        "noise-template",
        "noise-bare",
        "two-channels",
        "other-grid",
        "untranslatable",
        "writes-reference",
    ],
)
def test_a_bad_rebuild_is_refused_with_the_wheels_checks(
    recorded, observed, block, error, message
):
    before = {ch: v.copy() for ch, v in observed.channel_data.items()}
    l2 = L2Data.open(recorded[0], observed_data=observed)
    with np.errstate(over="ignore", invalid="ignore"):
        with pytest.raises(error, match=re.escape(message)):
            l2.states(3, [block])
    for ch, values in before.items():
        np.testing.assert_array_equal(observed.channel_data[ch], values)


def test_a_raising_rebuild_gains_a_note(recorded, observed):
    class Raises(Amplitude):
        def state_from_parameters(self, parameters, reference_data):
            raise RuntimeError("needs an orbit")

    l2 = L2Data.open(recorded[0], observed_data=observed)
    with pytest.raises(RuntimeError, match="needs an orbit") as info:
        l2.states(1, [Raises("a", 1.0)])
    assert info.value.__notes__ == ["while L2Data rebuilt 'a' at step 1"]


def test_a_late_block_fails_before_earlier_rebuilds(recorded, observed):
    path, _, late = recorded
    calls = []

    class Spy(Amplitude):
        def state_from_parameters(self, parameters, reference_data):
            calls.append(1)
            return super().state_from_parameters(parameters, reference_data)

    l2 = L2Data.open(path, observed_data=observed)
    with pytest.raises(ValueError, match="registered at step 2"):
        l2.states(1, [Spy("a", 1.0), late])
    assert calls == []


def test_parameters_resolve_the_step_before_a_write_can_land(tmp_path, observed):
    # A reader in another process can see a write land between two file reads.
    with campaign(tmp_path / "c", observed) as wheel:
        wheel.add(Amplitude("a", 1.0))
        reader = L2Data.open(tmp_path / "c")
        snapshot = reader._block

        def a_write_lands_after_the_snapshot(name):
            wheel.run(1)
            return snapshot(name)

        reader._block = a_write_lands_after_the_snapshot  # type: ignore[method-assign]
        assert reader.parameters("a") == {"amplitude": 1.0}  # step 0, resolved first
        assert reader.num_steps == 1

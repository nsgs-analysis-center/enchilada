"""Wheel: the block-state ledger, the data-minus-others handoff, and its guards.

Every campaign here lives on an 8-row WDM home grid while the observations
arrive on the time grid unless a test says otherwise, so the public views
(residuals, contributions, the covariance translated back) come back through
one exact inverse transform and are compared to rounding (`CLOSE`); ledger
entries and `observed_data` stay exact.
"""

import re
from dataclasses import dataclass, field, replace

import numpy as np
import pytest

from _campaign import fresh_output_path
from conftest import const_block_state, make_observed, starting_at, white_covariance
from enchilada import BlockState, Covariance, Wheel, transform
from enchilada.testing import EchoBlock

CLOSE = {"rtol": 1e-12, "atol": 1e-12}


class ConstBlock:
    """Returns a block state with the same signal value in every sample.

    The residual it is handed is already the data minus every other block; a
    real block would fit it. This one ignores it and returns its (constant)
    template, so its ledger entry carries that constant signal.
    """

    role = "signal"

    @dataclass
    class State:
        updates: int = 0
        metadata: dict = field(default_factory=lambda: {"model": "constant"})

    def __init__(self, name, value):
        self.name = name
        self.value = value
        self.state = self.State()

    def initial_sample(self, conditional_residual, covariance, *, rng):
        return replace(
            self._block_state(conditional_residual), parameters={"value": self.value}
        )

    def state_from_parameters(self, parameters, reference_data):
        return replace(self._block_state(reference_data), parameters=dict(parameters))

    def sample(self, conditional_residual, covariance, current_block_state, *, rng):
        self.state.updates += 1
        return replace(
            current_block_state,
            template=self._block_state(conditional_residual).template,
        )

    def _block_state(self, residual):
        return const_block_state(residual, self.value)


class LevelNoiseBlock:
    """A covariance level driven by a sampling-call counter."""

    role = "noise"

    @dataclass
    class State:
        updates: int = 0

    def __init__(self, name):
        self.name = name
        self.state = self.State()

    def initial_sample(self, conditional_residual, covariance, *, rng):
        return self.state_from_parameters({"level": 1.0}, conditional_residual)

    def state_from_parameters(self, parameters, reference_data):
        return BlockState(
            covariance=white_covariance(reference_data, float(parameters["level"])),
            parameters=dict(parameters),
        )

    def sample(self, conditional_residual, covariance, current_block_state, *, rng):
        self.state.updates += 1
        return self.state_from_parameters(
            {"level": float(self.state.updates + 1)}, conditional_residual
        )


class TestLedger:
    def test_residual_subtracts_every_template_but_the_excluded_one(self, rng):
        obs = make_observed(rng)
        wheel = Wheel(
            observed_data=obs,
            num_frequency_divisions=8,
            output_path=fresh_output_path(),
        )
        wheel.add(block_to_register=ConstBlock("a", 1.0))
        wheel.add(ConstBlock("b", 10.0))
        wheel.add(ConstBlock("c", 100.0))
        wheel.run(num_cycles=3)
        full = wheel.residual()
        # residual(exclude_block_name=b) = data minus a and c (101), b left in
        seen = wheel.residual(exclude_block_name="b")
        for ch in obs.channel_names:
            np.testing.assert_allclose(
                full.channel_data[ch], obs.channel_data[ch] - 111.0, **CLOSE
            )
            np.testing.assert_allclose(
                seen.channel_data[ch], obs.channel_data[ch] - 101.0, **CLOSE
            )

    def test_unknown_exclude_or_contribution_rejected(self, observed):
        wheel = Wheel(
            observed, num_frequency_divisions=8, output_path=fresh_output_path()
        )
        wheel.add(ConstBlock("a", 1.0))
        with pytest.raises(ValueError, match="unknown block"):
            wheel.residual(exclude_block_name="ghost")
        with pytest.raises(ValueError, match="unknown block"):
            wheel.contribution("ghost")

    def test_run_takes_a_non_negative_integer_cycle_count(self, observed):
        wheel = Wheel(
            observed, num_frequency_divisions=8, output_path=fresh_output_path()
        )
        block = ConstBlock("a", 1.0)
        wheel.add(block)
        with pytest.raises(ValueError, match="num_cycles"):
            wheel.run(-1)
        with pytest.raises(ValueError, match="num_cycles"):
            wheel.run(True)  # bool is not a cycle count  # ruff: ignore[FBT003]
        wheel.run(np.int64(2))
        assert block.state.updates == 2


class TestNoAddBack:
    def test_samples_see_latest_signals_in_registration_order(self, observed):
        seen = []

        class Growing(ConstBlock):
            def sample(
                self,
                conditional_residual,
                covariance,
                current_block_state,
                *,
                rng,
            ):
                seen.append((self.name, conditional_residual.channel_data["A"].copy()))
                self.state.updates += 1
                updates = self.state.updates
                return replace(
                    current_block_state,
                    template=const_block_state(
                        conditional_residual, self.value + updates
                    ).template,
                )

        wheel = Wheel(
            observed, num_frequency_divisions=8, output_path=fresh_output_path()
        )
        wheel.add(Growing("a", 2.0))
        wheel.add(Growing("b", 5.0))
        wheel.run(2)
        assert [name for name, _ in seen] == ["a", "b", "a", "b"]
        for (_, handed), subtracted in zip(seen, [5.0, 3.0, 6.0, 4.0], strict=True):
            np.testing.assert_allclose(
                handed, observed.channel_data["A"] - subtracted, **CLOSE
            )


class TestAtomicRegistration:
    def test_duplicate_name_rejected(self, observed):
        wheel = Wheel(
            observed, num_frequency_divisions=8, output_path=fresh_output_path()
        )
        wheel.add(EchoBlock(name="x"))
        with pytest.raises(ValueError, match="already registered"):
            wheel.add(EchoBlock(name="x"))

    def test_a_block_name_must_be_a_non_empty_string(self, observed):
        wheel = Wheel(
            observed, num_frequency_divisions=8, output_path=fresh_output_path()
        )
        nameless = EchoBlock("x")
        del nameless.name
        for name in ("", 5):
            block = EchoBlock("x")
            block.name = name
            with pytest.raises(ValueError, match="non-empty string"):
                wheel.add(block)
        with pytest.raises(ValueError, match="non-empty string, got None"):
            wheel.add(nameless)

    def test_invalid_start_leaves_wheel_untouched(self, observed):
        wheel = Wheel(
            observed, num_frequency_divisions=8, output_path=fresh_output_path()
        )
        wheel.add(ConstBlock("ok", 1.0))
        with pytest.raises(
            TypeError, match="bad.initial_sample must return a BlockState"
        ):
            wheel.add(starting_at(ConstBlock("bad", 0.0), "not a result"))
        with pytest.raises(ValueError, match="unknown block"):
            wheel.contribution("bad")  # not registered
        wheel.contribution("ok")  # the good one still is
        wheel.run(1)  # still healthy


class TestReturnedBlockStateValidation:
    def test_non_block_state_return_named(self, observed):
        class Bad(ConstBlock):
            def sample(
                self,
                conditional_residual,
                covariance,
                current_block_state,
                *,
                rng,
            ):
                return conditional_residual

        wheel = Wheel(
            observed, num_frequency_divisions=8, output_path=fresh_output_path()
        )
        wheel.add(Bad("bad", 0.0))
        with pytest.raises(TypeError, match="bad.sample must return a BlockState"):
            wheel.run(1)

    def test_missing_channel_rejected(self, observed):
        class Partial(ConstBlock):
            def sample(
                self,
                conditional_residual,
                covariance,
                current_block_state,
                *,
                rng,
            ):
                return BlockState(
                    template={"A": np.zeros(conditional_residual.num_time_samples)}
                )

        wheel = Wheel(
            observed, num_frequency_divisions=8, output_path=fresh_output_path()
        )
        wheel.add(Partial("partial", 0.0))
        with pytest.raises(ValueError, match="must match the run's channels"):
            wheel.run(1)


class TestExplicitNoise:
    def test_noise_block_contributes_zero_without_signal(self, observed):
        wheel = Wheel(
            observed, num_frequency_divisions=8, output_path=fresh_output_path()
        )
        wheel.add(LevelNoiseBlock("noise"))
        wheel.run(1)
        assert wheel.ledger["noise"].template is None
        for ch in observed.channel_names:
            np.testing.assert_array_equal(
                wheel.contribution("noise")[ch],
                np.zeros_like(observed.channel_data[ch]),
            )

    def test_sample_sees_current_noise(self, observed):
        levels = []

        class Recorder(ConstBlock):
            def sample(
                self,
                conditional_residual,
                covariance,
                current_block_state,
                *,
                rng,
            ):
                levels.append(float(covariance.A[0]))
                return super().sample(
                    conditional_residual,
                    covariance,
                    current_block_state,
                    rng=rng,
                )

        wheel = Wheel(
            observed, num_frequency_divisions=8, output_path=fresh_output_path()
        )
        wheel.add(LevelNoiseBlock("noise"))  # samples first each cycle
        wheel.add(Recorder("rec", 0.0))
        wheel.run(3)
        np.testing.assert_allclose(levels, [2.0, 3.0, 4.0], **CLOSE)


class TestBoundaryGuards:
    """The Wheel refuses returns that would silently corrupt other blocks."""

    def test_missing_state_from_parameters_is_caught_before_initial_sample(
        self, observed
    ):
        calls = []

        class NoRebuild:
            name = "norebuild"

            def initial_sample(self, conditional_residual, covariance, *, rng):
                calls.append("initial_sample")
                return BlockState()

            def sample(
                self, conditional_residual, covariance, current_block_state, *, rng
            ):
                return current_block_state

        wheel = Wheel(
            observed, num_frequency_divisions=8, output_path=fresh_output_path()
        )
        with pytest.raises(TypeError) as excinfo:
            wheel.add(NoRebuild())
        assert str(excinfo.value) == (
            "block 'norebuild' does not implement state_from_parameters; a Block "
            "needs name, role ('signal' or 'noise'), "
            "initial_sample(conditional_residual, covariance, *, rng), "
            "sample(conditional_residual, covariance, current_block_state, *, rng) "
            "and state_from_parameters(parameters, reference_data)."
        )
        assert calls == []
        assert len(wheel.ledger) == 0

    def test_real_frequency_domain_data_is_rejected(self, rng):
        # a real one-sided spectrum would let a block return `.real` and be
        # credited with the entire imaginary part as its model
        with pytest.raises(TypeError, match="real but data_domain='frequency'"):
            make_observed(
                rng,
                data_domain="frequency",
                channel_data={ch: np.zeros(33) for ch in ("A", "E", "T")},
                num_time_samples=64,
            )

    def test_wider_model_promotes_rather_than_raising(self, rng):
        # float32 observed + float64 template must promote, not fail the way
        # the old in-place subtraction did
        obs = make_observed(
            rng, channel_data={ch: np.zeros(64, np.float32) for ch in ("A", "E", "T")}
        )

        class Wider(ConstBlock):
            def sample(
                self,
                conditional_residual,
                covariance,
                current_block_state,
                *,
                rng,
            ):
                return conditional_residual.block_state(
                    {
                        ch: np.ones(64, np.float64)
                        for ch in conditional_residual.channel_data
                    },
                    parameters={"value": 0.0},
                )

        wheel = Wheel(obs, num_frequency_divisions=8, output_path=fresh_output_path())
        wheel.add(Wider("w", 0.0))
        wheel.run(1)
        assert wheel.residual().channel_data["A"].dtype == np.float64
        assert wheel.observed_data.channel_data["A"].dtype == np.float32  # left alone


def test_cancelling_signals_do_not_erase_the_observation(rng):
    observed = make_observed(
        rng, channel_data={name: np.ones(64) for name in ("A", "E", "T")}
    )
    wheel = Wheel(observed, num_frequency_divisions=8, output_path=fresh_output_path())
    wheel.add(ConstBlock("positive", 1e16))
    wheel.add(ConstBlock("negative", -1e16))
    np.testing.assert_allclose(wheel.residual().channel_data["A"], 1.0, **CLOSE)
    wheel.run(2)
    np.testing.assert_allclose(wheel.residual().channel_data["A"], 1.0, **CLOSE)


def level_on(residual, value):
    """A time-constant template of `value`, expressed on `residual`'s WDM grid.

    The residual is zeroed first because `const_block_state` only reads shapes,
    and a residual near -max would overflow `transform(..., "time")`.
    """
    zeros = replace(
        residual,
        channel_data={
            name: np.zeros_like(x) for name, x in residual.channel_data.items()
        },
    )
    time_reference = transform(zeros, "time")
    return transform(
        const_block_state(time_reference, value),
        residual.data_domain,
        reference_data=time_reference,
        num_frequency_divisions=residual.wdm_grid.num_frequency_divisions,
    )


def test_cached_signal_sums_follow_updates_withdrawals_and_failures(rng):
    observed = make_observed(
        rng, channel_data={name: np.full(64, 100.0) for name in ("A", "E", "T")}
    )

    class Changing(ConstBlock):
        def _block_state(self, residual):
            return level_on(residual, self.value)

        def sample(self, conditional_residual, covariance, current_block_state, *, rng):
            self.state.updates += 1
            count = self.state.updates
            if count == 2 and self.name == "4":
                # Signal leaves are finite individually, but their sum overflows.
                state = const_block_state(conditional_residual, np.finfo(float).max)
            elif count == 2:
                state = BlockState()
            else:
                state = level_on(conditional_residual, self.value + count)
            # The recorded parameter keys are fixed at registration.
            return replace(state, parameters={"value": self.value})

    class Enormous:
        """A home-grid leaf at the largest float: finite alone, infinite in a sum."""

        role = "signal"
        name = "overflow_guard"

        def initial_sample(self, conditional_residual, covariance, *, rng):
            return const_block_state(conditional_residual, np.finfo(float).max)

        def state_from_parameters(self, parameters, reference_data):
            # Stub: no test rebuilds this block's state.
            return BlockState(parameters=dict(parameters))

        def sample(self, conditional_residual, covariance, current_block_state, *, rng):
            return current_block_state

    wheel = Wheel(observed, num_frequency_divisions=8, output_path=fresh_output_path())
    # Every block works on the home grid itself (data_domain="wdm" without
    # counts). Every conditional residual that contains the enormous leaf
    # (about -max) is then never inverse-transformed; on the default grid the
    # run would fail at block 0 with "domain transformation produced non-finite
    # coefficients". The levels are time constants expressed on that grid.
    for index in range(9):
        wheel.add(Changing(str(index), float(index + 1)), data_domain="wdm")
    np.testing.assert_allclose(wheel.residual().channel_data["A"], 55.0, **CLOSE)
    wheel.run(1)
    np.testing.assert_allclose(wheel.residual().channel_data["A"], 46.0, **CLOSE)
    for index in range(9):
        np.testing.assert_allclose(
            wheel.residual(exclude_block_name=str(index)).channel_data["A"],
            48.0 + index,
            **CLOSE,
        )
    # Force an overflow in the candidate tree after its leaves pass validation.
    wheel.add(Enormous(), data_domain="wdm")
    before_failed_block = wheel.contribution("4")["A"]
    with pytest.raises(ValueError, match="residual in channel 'A' became non-finite"):
        wheel.run(1)
    np.testing.assert_array_equal(wheel.contribution("4")["A"], before_failed_block)
    # The first four withdrawals were accepted; the rejected candidate never
    # enters the cached sum. Excluding the enormous guard recovers the small sum.
    np.testing.assert_allclose(
        wheel.residual(exclude_block_name="overflow_guard").channel_data["A"],
        60.0,
        **CLOSE,
    )


def test_signal_aggregation_preserves_small_float32_contributions(rng):
    observed = make_observed(
        rng, channel_data={name: np.ones(64) for name in ("A", "E", "T")}
    )

    class NarrowSignal(ConstBlock):
        def _block_state(self, residual):
            return residual.block_state(
                {
                    name: np.full_like(
                        residual.channel_data[name], self.value, dtype=np.float32
                    )
                    for name in residual.channel_names
                }
            )

    wheel = Wheel(observed, num_frequency_divisions=8, output_path=fresh_output_path())
    for index, value in enumerate((1e8, 1.0, -1e8)):
        wheel.add(NarrowSignal(str(index), value), data_domain="wdm")
    # The leaves stay float32 on the home grid, so the tree's float64 promotion
    # is what keeps the residual accurate.
    assert wheel.ledger["1"].template["A"].dtype == np.float32
    np.testing.assert_allclose(
        wheel.residual().channel_data["A"],
        observed.channel_data["A"] - wheel.contribution("1")["A"],
        **CLOSE,
    )


class TestDocumentedContracts:
    """Guarantees the docstrings make that nothing else pins."""

    @pytest.mark.parametrize(("channel", "bad"), [("E", np.nan), ("T", -np.inf)])
    def test_non_finite_is_caught_in_any_channel_and_any_form(self, rng, channel, bad):
        obs = make_observed(rng)

        class Blowup(ConstBlock):
            def sample(
                self,
                conditional_residual,
                covariance,
                current_block_state,
                *,
                rng,
            ):
                tdi = {
                    ch: np.zeros_like(arr)
                    for ch, arr in conditional_residual.channel_data.items()
                }
                tdi[channel][3] = bad
                return conditional_residual.block_state(tdi)

        wheel = Wheel(obs, num_frequency_divisions=8, output_path=fresh_output_path())
        wheel.add(Blowup("b", 0.0))
        with pytest.raises(
            ValueError,
            match=re.escape(
                f"b.sample returned non-finite samples in channel {channel!r}"
            ),
        ):
            wheel.run(1)


class TestObservedDataIsChecked:
    """Wheel.__init__ checks the data itself, so the first block to touch it
    is not blamed by the return-value guard for damage it did not do."""

    def test_non_finite_observed_data_is_refused_at_construction(self, rng):
        """NaN is how a user marks a gap today, and gaps are not in the
        contract yet -- the error has to say so or it reads as a bug."""
        obs = make_observed(rng)
        obs.channel_data["E"][7] = np.nan
        with pytest.raises(
            ValueError,
            match=r"observed_data.channel_data\['E'\] has non-finite samples; "
            "enchilada has no data-quality mask",
        ):
            Wheel(obs, num_frequency_divisions=8, output_path=fresh_output_path())

    def test_a_covariance_subclass_or_edited_arrays_cannot_skip_validation(
        self, observed
    ):
        """Wheel copies through Covariance's own methods, so overriding copy()
        and check_compatible(), or editing the arrays of a published
        covariance, cannot store an unvalidated object."""

        class UncheckedCovariance(Covariance):
            def copy(self):
                return self

            def check_compatible(self, reference_data):
                pass

        # Published on the home grid itself, so no translation makes a fresh
        # plain Covariance and the identity assertions below bite.
        home_white = transform(
            white_covariance(observed, 2.0), "wdm", num_frequency_divisions=8
        )
        compatible = UncheckedCovariance(
            home_white.blocks,
            channel_names=observed.channel_names,
            grid=home_white.grid,
        )

        class PublishesCompatible(EchoBlock):
            role = "noise"

            def initial_sample(self, conditional_residual, covariance, *, rng):
                return BlockState(covariance=compatible)

            def sample(
                self, conditional_residual, covariance, current_block_state, *, rng
            ):
                return BlockState(covariance=compatible)

        wheel = Wheel(
            observed, num_frequency_divisions=8, output_path=fresh_output_path()
        )
        wheel.add(PublishesCompatible("noise"), data_domain="wdm")
        wheel.run(1)
        assert type(wheel._noise_sum.total) is Covariance
        assert wheel._noise_sum.total is not compatible
        compatible.blocks.setflags(write=True)
        compatible.A[0] = np.nan
        with pytest.raises(ValueError, match="blocks must be finite"):
            wheel.run(1)
        np.testing.assert_allclose(wheel.covariance.A, 2.0 / observed.fs, **CLOSE)


class _Poke(EchoBlock):
    """A rebuild that writes into the reference it is handed."""

    def state_from_parameters(self, parameters, reference_data):
        reference_data.channel_data["A"][0] = 123.0
        return super().state_from_parameters(parameters, reference_data)


def test_a_rebuild_cannot_edit_the_wheels_observation(observed, tmp_path):
    # On the home grid the rebuild receives the reader's cached home observation.
    with Wheel(
        observed, num_frequency_divisions=8, output_path=tmp_path / "campaign"
    ) as wheel:
        block = _Poke("poke")
        wheel.add(block, data_domain="wdm")
        before = wheel.observed_data
        with pytest.raises(ValueError, match="read-only"):
            wheel.l2_data.states(0, [block])
        for ch, values in before.channel_data.items():
            np.testing.assert_array_equal(wheel.observed_data.channel_data[ch], values)


def test_observed_data_must_be_l1data(tmp_path):
    with pytest.raises(TypeError, match="observed_data must be L1Data"):
        Wheel({"A": np.zeros(8)}, output_path=tmp_path / "c", num_frequency_divisions=2)  # type: ignore[arg-type]

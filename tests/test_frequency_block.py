"""examples/frequency_block.py: the Whittle weights, the exact conjugate draw,
the block's refusals and contract, and the campaign recovering the injection."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from conftest import make_observed as small_observed
from conftest import white_covariance
from enchilada import Block, Covariance, FixedNoiseBlock, L1Data, L2Data, transform
from enchilada.testing import check_block

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"


@pytest.fixture(scope="module")
def example():
    spec = importlib.util.spec_from_file_location(
        "frequency_block", EXAMPLES / "frequency_block.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def tiny_spectrum(num_time_samples, channel_data):
    """A frequency-grid L1Data at 1 Hz with hand-computable bins."""
    return L1Data(
        channel_data,
        sample_rate_hz=1.0,
        num_time_samples=num_time_samples,
        channel_names=tuple(channel_data),
        tdi_generation="2.0",
        physical_observable="fractional_frequency",
        data_domain="frequency",
    )


def unit_noise_window(num_time_samples=64):
    """Two channels of unit-variance white noise at 0.5 Hz (Nyquist 0.25 Hz)."""
    return small_observed(
        np.random.default_rng(0),
        num_time_samples=num_time_samples,
        channel_names=("A", "E"),
    )


def test_rfft_weights_count_each_bin_of_a_real_signal(example):
    np.testing.assert_array_equal(example.rfft_weights(4), [1.0, 2.0, 1.0])
    np.testing.assert_array_equal(example.rfft_weights(5), [1.0, 2.0, 2.0])


def test_the_block_is_a_block_with_validated_settings(example):
    block = example.FrequencySineBlock("sine", 0.05)
    assert isinstance(block, Block)
    assert block.role == "signal"
    assert (block.prior_std, block.start_amplitude) == (1.0, None)
    assert block.state.num_sample_calls == 0
    for settings in (
        dict(name=""),
        dict(frequency_hz=0.0),
        dict(frequency_hz=np.inf),
        dict(prior_std=-1.0),
        dict(prior_std=np.nan),
        dict(start_amplitude=np.nan),
    ):
        with pytest.raises(ValueError):
            example.FrequencySineBlock(
                **{"name": "sine", "frequency_hz": 0.05, **settings}
            )


@pytest.mark.parametrize(
    ("num_time_samples", "frequency_hz", "basis", "expected_precision"),
    [
        # sin(2 pi t / 4) at 1 Hz: bin 1 is -2j. Precision = prior 1/0.25 +
        # likelihood 2 * |-2j|^2 / 2 = 4; in the time domain sum(s^2) / sigma^2
        # = 2 / 0.5 with sigma^2 = C fs^2 / N = 2 / 4.
        (4, 0.25, [0.0, -2.0j, 0.0], 8.0),
        # sin(2 pi 0.4 t), 5 samples: the last bin, -2.5j, is interior and
        # counts twice; likelihood 2 * 6.25 / 2 = 6.25, in the time domain
        # 2.5 / 0.4 with sigma^2 = 2 / 5.
        (5, 0.4, [0.0, 0.0, -2.5j], 10.25),
    ],
)
def test_sample_draws_the_exact_conjugate_posterior(
    example, num_time_samples, frequency_hz, basis, expected_precision
):
    basis = np.asarray(basis)
    data = tiny_spectrum(num_time_samples, {"A": 4.0 * basis})
    noise = Covariance.like(data, {"A": np.full(basis.size, 2.0)})
    block = example.FrequencySineBlock("sine", frequency_hz, prior_std=0.5)
    start = block.initial_sample(data, noise, rng=np.random.default_rng(0))
    np.testing.assert_allclose(
        start.template["A"], start.parameters["amplitude"] * basis, atol=1e-12
    )
    # weighted data = 2 * Re(conj(h) 4h) / 2 = 4 |h|^2 at the one nonzero bin.
    expected_mean = 4.0 * float(np.sum(np.abs(basis) ** 2)) / expected_precision
    expected_std = expected_precision**-0.5
    moved = block.sample(data, noise, start, rng=np.random.default_rng(1))
    assert block.state.num_sample_calls == 1
    np.testing.assert_allclose(
        block.state.last_posterior_mean, expected_mean, rtol=1e-12
    )
    np.testing.assert_allclose(block.state.last_posterior_std, expected_std, rtol=1e-12)
    np.testing.assert_allclose(
        moved.template["A"], moved.parameters["amplitude"] * basis, atol=1e-12
    )
    draws = np.array(
        [
            block.sample(
                data, noise, start, rng=np.random.default_rng(seed)
            ).parameters["amplitude"]
            for seed in range(2000)
        ]
    )
    np.testing.assert_allclose(
        draws.mean(), expected_mean, atol=4 * expected_std / np.sqrt(2000), rtol=0
    )
    np.testing.assert_allclose(draws.std(), expected_std, rtol=0.1)


def test_initial_sample_renders_a_configured_start_or_a_prior_draw(example):
    basis = np.array([0.0, -2.0j, 0.0])
    data = tiny_spectrum(4, {"A": 0.0 * basis, "E": 0.0 * basis})
    configured = example.FrequencySineBlock("sine", 0.25, start_amplitude=1.5)
    start = configured.initial_sample(data, None, rng=np.random.default_rng(0))
    assert start.parameters == {"amplitude": 1.5}
    for name in ("A", "E"):
        np.testing.assert_allclose(start.template[name], 1.5 * basis, atol=1e-12)
    drawn = example.FrequencySineBlock("sine", 0.25, prior_std=0.5)
    draws = [
        drawn.initial_sample(data, None, rng=np.random.default_rng(seed)).parameters[
            "amplitude"
        ]
        for seed in (0, 0, 1)
    ]
    assert draws[0] == draws[1] != draws[2]
    assert draws[0] == np.random.default_rng(0).normal(0.0, 0.5)
    assert drawn.state.num_sample_calls == 0


def test_the_block_refuses_inputs_its_likelihood_cannot_use(example):
    window = unit_noise_window()
    spectrum = transform(window, "frequency")
    noise = Covariance.from_psd(spectrum, 2.0 / spectrum.fs)
    block = example.FrequencySineBlock("sine", 0.05)
    rng = np.random.default_rng(0)
    for elsewhere in (window, transform(window, "wdm", num_frequency_divisions=8)):
        with pytest.raises(ValueError, match="data_domain='frequency'"):
            block.initial_sample(elsewhere, None, rng=rng)
    with pytest.raises(ValueError, match="Nyquist"):
        example.FrequencySineBlock("sine", spectrum.fny).initial_sample(
            spectrum, noise, rng=rng
        )
    start = block.initial_sample(spectrum, None, rng=rng)
    with pytest.raises(ValueError, match="needs a noise covariance"):
        block.sample(spectrum, None, start, rng=rng)
    with pytest.raises(ValueError, match="grid"):
        block.sample(spectrum, white_covariance(window, 1.0), start, rng=rng)
    correlated = Covariance.like(
        spectrum, {"A": noise.A, "E": noise.E, "AE": 0.5 * noise.A}
    )
    with pytest.raises(ValueError, match="independent channels"):
        block.sample(spectrum, correlated, start, rng=rng)
    assert block.state.num_sample_calls == 0


def test_the_block_passes_check_block(example):
    spectrum = transform(unit_noise_window(), "frequency")
    noise = Covariance.from_psd(spectrum, 2.0 / spectrum.fs)
    block = example.FrequencySineBlock("sine", 0.05)
    check_block(
        block,
        spectrum,
        num_cycles=3,
        noise_blocks=(FixedNoiseBlock("noise", noise),),
        random_seed=1,
        num_frequency_divisions=8,
    )
    assert block.state.num_sample_calls == 3
    assert np.isfinite(block.state.last_posterior_std)


@pytest.mark.parametrize("num_time_samples", [64, 63])
def test_inner_product_matches_the_time_domain_sum(example, num_time_samples):
    window = unit_noise_window(num_time_samples)
    spectrum = transform(window, "frequency")
    sigma2 = 1.7
    noise = Covariance.from_psd(spectrum, 2 * sigma2 / spectrum.fs)
    block = example.FrequencySineBlock("sine", 0.05)
    unit = {name: block._basis(spectrum) for name in ("A", "E")}
    times_s = window.start_time_gps + np.arange(window.N) / window.fs
    sinusoid = np.sin(2 * np.pi * 0.05 * times_s)
    # Parseval: with white noise the Whittle inner product is the time-domain
    # sum over samples divided by the per-sample variance. The data's own norm
    # also exercises the DC and (even length only) Nyquist weights.
    data = spectrum.channel_data
    for first, second, expected in (
        (unit, data, sum(sinusoid @ window.channel_data[n] for n in ("A", "E"))),
        (unit, unit, 2 * np.sum(sinusoid**2)),
        (data, data, sum(np.sum(window.channel_data[n] ** 2) for n in ("A", "E"))),
    ):
        np.testing.assert_allclose(
            example.inner_product(first, second, spectrum, noise),
            expected / sigma2,
            rtol=1e-10,
        )


def test_the_campaign_recovers_the_injected_amplitude(example):
    truth = example.TRUTH
    observed = example.make_observed(seed=0)
    result = example.run_campaign(observed, n_cycles=300, random_seed=1)
    state = result["block"].state
    assert state.num_sample_calls == 300
    # The exact posterior is the time-domain conjugate update with the
    # simulation's own sigma: from_psd, the round trip through the WDM home
    # grid and the Whittle weights lose nothing for white noise.
    sinusoid = np.sin(
        2 * np.pi * truth["frequency_hz"] * np.arange(observed.N) / observed.fs
    )
    precision = 1.0 + 2 * np.sum(sinusoid**2) / truth["sigma"] ** 2
    projection = sum(sinusoid @ observed.channel_data[n] for n in ("A", "E"))
    mean, std = projection / truth["sigma"] ** 2 / precision, precision**-0.5
    np.testing.assert_allclose(state.last_posterior_mean, mean, rtol=1e-9)
    np.testing.assert_allclose(state.last_posterior_std, std, rtol=1e-9)
    # The data, not the prior (precision 1), decide; the injection is
    # recovered, and the chain samples the exact posterior.
    assert 1.0 < 1e-3 * std**-2
    assert abs(mean - truth["amplitude"]) < 4 * std
    assert abs(result["mean"] - mean) < 4 * std / np.sqrt(300)
    np.testing.assert_allclose(result["std"], std, rtol=0.25)


def test_the_campaign_records_to_a_chosen_folder(example, tmp_path):
    result = example.run_campaign(
        example.make_observed(seed=2), n_cycles=5, output_path=tmp_path / "run"
    )
    l2 = L2Data.open(tmp_path / "run")
    assert l2.block_names == ("noise", "sine")
    chain = l2.chain("sine", "amplitude")
    assert chain.shape == (6,)
    assert result["mean"] == pytest.approx(float(chain[1:].mean()))


def test_main_prints_the_chain_and_the_exact_posterior(example, capsys):
    example.main()
    out = capsys.readouterr().out
    assert "truth: amplitude = 0.2" in out
    assert "chain:" in out and "exact:" in out

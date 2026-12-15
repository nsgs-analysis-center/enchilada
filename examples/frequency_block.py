"""A signal block on the frequency grid: Whittle likelihood, exact conjugate draw.

`FrequencySineBlock` renders a sinusoid of one amplitude on rfft bins,
`dt * rfft(x)`, and draws the amplitude's exact conjugate posterior under the
Whittle likelihood and a Gaussian prior. It is a template to copy for a
frequency-grid block: replace the model (`_basis`, `state_from_parameters`,
`sample`), keep the checks and the contract, and reuse `rfft_weights` and
`inner_product` for the likelihood.

The data, the block and the Wheel stay apart: `make_observed` simulates white
noise plus an injected sinusoid; `run_campaign` takes the time series as an
argument, builds the noise covariance with `Covariance.from_psd`, registers a
FixedNoiseBlock holding it and the sine block, both with
data_domain="frequency", and reads the chain from `wheel.l2_data`. Run:

    uv run --no-sync python examples/frequency_block.py
"""

import tempfile
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from enchilada import BlockState, Covariance, FixedNoiseBlock, L1Data, Wheel, transform


def rfft_weights(num_time_samples: int) -> np.ndarray:
    """How often each rfft bin counts in a real signal's inner product: once at
    DC and at Nyquist (even `num_time_samples` only), twice elsewhere."""
    weights = np.full(num_time_samples // 2 + 1, 2.0)
    weights[0] = 1.0
    if num_time_samples % 2 == 0:
        weights[-1] = 1.0
    return weights


def inner_product(
    first: Mapping[str, np.ndarray],
    second: Mapping[str, np.ndarray],
    data: L1Data,
    covariance: Covariance,
) -> float:
    """The Whittle inner product of two signals on `data`'s frequency grid: the
    sum over channels and bins of `w_k Re(conj(first_k) second_k) / C_k`, with
    `w_k` from `rfft_weights` and `C_k` the bin variance, `(Tobs / 2) S(f_k)` for
    a one-sided PSD `S`. A residual `r` has log-likelihood
    `-0.5 * inner_product(r, r, ...)` up to a constant. Cross-channel terms are
    ignored, not refused: check for them first."""
    weights = rfft_weights(data.num_time_samples)
    total = 0.0
    for name in data.channel_names:
        overlap = np.real(np.conj(first[name]) * second[name])
        total += float(np.sum(weights * overlap / covariance.pair(name, name).real))
    return total


@dataclass
class FrequencySineBlock:
    """A sinusoid of one amplitude at `frequency_hz`, the same in every channel,
    with a zero-mean Gaussian prior of standard deviation `prior_std` (data
    units) on the amplitude. `start_amplitude` replaces the prior draw."""

    role = "signal"  # a class attribute: an annotation would make it a field

    name: str
    frequency_hz: float
    prior_std: float = 1.0
    start_amplitude: float | None = None

    @dataclass
    class State:
        """Diagnostics owned by the block; never published to the ledger."""

        num_sample_calls: int = 0
        last_posterior_mean: float | None = None
        last_posterior_std: float | None = None

    state: State = field(default_factory=State, init=False)

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("name must be a non-empty string")
        if not np.isfinite(self.frequency_hz) or self.frequency_hz <= 0:
            raise ValueError("frequency_hz must be finite and positive")
        if not np.isfinite(self.prior_std) or self.prior_std <= 0:
            raise ValueError("prior_std must be finite and positive")
        if self.start_amplitude is not None and not np.isfinite(self.start_amplitude):
            raise ValueError("start_amplitude must be finite")

    def _check_grid(self, data: L1Data) -> None:
        """What the model needs from the grid (it never reads values)."""
        if data.data_domain != "frequency":
            raise ValueError(
                f"{self.name}: needs frequency-grid data (register it with "
                f"Wheel.add(..., data_domain='frequency')); got {data.data_domain!r}"
            )
        if self.frequency_hz >= data.fny:
            raise ValueError(
                f"{self.name}: frequency_hz = {self.frequency_hz} is not below the "
                f"Nyquist frequency {data.fny} Hz"
            )

    def _check_noise(self, data: L1Data, covariance: Covariance | None) -> Covariance:
        """What the likelihood needs from the noise model."""
        if covariance is None:
            raise ValueError(
                f"{self.name}: the likelihood needs a noise covariance; register a "
                "noise block (a FixedNoiseBlock for a known PSD) before this block"
            )
        covariance.check_compatible(data)
        names = data.channel_names
        if np.any([covariance.pair(a, b) for a in names for b in names if a != b]):
            raise ValueError(f"{self.name}: needs independent channels")
        return covariance

    def _basis(self, data: L1Data) -> np.ndarray:
        """The unit-amplitude sinusoid as `dt * rfft`."""
        times_s = data.start_time_gps + np.arange(data.num_time_samples) * data.dt
        return data.dt * np.fft.rfft(np.sin(2 * np.pi * self.frequency_hz * times_s))

    def state_from_parameters(
        self, parameters: Mapping[str, Any], reference_data: L1Data
    ) -> BlockState:
        """The sinusoid at `parameters["amplitude"]`, from the grid alone: never
        the channel values, an rng or `self.state`."""
        self._check_grid(reference_data)
        amplitude = float(parameters["amplitude"])
        template = amplitude * self._basis(reference_data)
        return reference_data.block_state(
            dict.fromkeys(reference_data.channel_names, template),
            parameters={"amplitude": amplitude},
        )

    def initial_sample(
        self,
        conditional_residual: L1Data,
        covariance: Covariance | None,
        *,
        rng: np.random.Generator,
    ) -> BlockState:
        start = self.start_amplitude
        if start is None:
            start = rng.normal(0.0, self.prior_std)
        return self.state_from_parameters({"amplitude": start}, conditional_residual)

    def sample(
        self,
        conditional_residual: L1Data,
        covariance: Covariance | None,
        current_block_state: BlockState,
        *,
        rng: np.random.Generator,
    ) -> BlockState:
        """An exact draw from the conjugate posterior, so `current_block_state`
        is unused; an MCMC step would continue from its parameters."""
        data = conditional_residual
        self._check_grid(data)
        noise = self._check_noise(data, covariance)
        unit = dict.fromkeys(data.channel_names, self._basis(data))
        precision = self.prior_std**-2 + inner_product(unit, unit, data, noise)
        projection = inner_product(unit, data.channel_data, data, noise)
        mean, std = projection / precision, precision**-0.5
        moved = self.state_from_parameters({"amplitude": rng.normal(mean, std)}, data)
        # Commit diagnostics only once the new state is built.
        self.state.num_sample_calls += 1
        self.state.last_posterior_mean, self.state.last_posterior_std = mean, std
        return moved


TRUTH = {"amplitude": 0.2, "frequency_hz": 0.011, "sigma": 1.0}


def make_observed(seed: int = 0) -> L1Data:
    """White noise of standard deviation sigma plus the sinusoid, in A and E."""
    rng = np.random.default_rng(seed)
    fs, n = 0.1, 4096
    times_s = np.arange(n) / fs
    signal = TRUTH["amplitude"] * np.sin(2 * np.pi * TRUTH["frequency_hz"] * times_s)
    return L1Data(
        {ch: signal + rng.normal(0.0, TRUTH["sigma"], n) for ch in ("A", "E")},
        sample_rate_hz=fs,
        tdi_generation="2.0",
        physical_observable="fractional_frequency",
        start_time_gps=0.0,
    )


def run_campaign(
    observed: L1Data,
    n_cycles: int = 300,
    random_seed: int = 1,
    output_path: str | Path | None = None,
) -> dict[str, Any]:
    """Fit the sine at TRUTH's frequency beside known white noise of TRUTH's
    sigma; return the amplitude chain's mean and std and the block, whose
    `state` holds the exact posterior. `output_path` is a new campaign folder;
    None records to a temporary one removed at return."""
    # A number is a white one-sided PSD: 2 sigma**2 / fs for per-sample variance
    # sigma**2. The block receives it through the WDM home grid, which is exact
    # for white noise; a coloured PSD comes back averaged over each WDM band.
    psd = 2 * TRUTH["sigma"] ** 2 / observed.fs
    noise = Covariance.from_psd(transform(observed, "frequency"), psd)
    block = FrequencySineBlock("sine", TRUTH["frequency_hz"])
    with tempfile.TemporaryDirectory() as directory:
        with Wheel(
            observed,
            num_frequency_divisions=64,  # the WDM home grid: 64 rows x 64 columns
            random_seed=random_seed,
            output_path=output_path or Path(directory) / "campaign",
        ) as wheel:
            wheel.add(FixedNoiseBlock("noise", noise), data_domain="frequency")
            wheel.add(block, data_domain="frequency")
            wheel.run(n_cycles)
            # Row 0 is the prior start; every cycle is an exact posterior draw.
            chain = wheel.l2_data.chain("sine", "amplitude")[1:]
    return {"mean": float(chain.mean()), "std": float(chain.std()), "block": block}


def main() -> None:
    result = run_campaign(make_observed(seed=0))
    state = result["block"].state
    print(f"truth: amplitude = {TRUTH['amplitude']}")
    print(f"chain: {result['mean']:.4f} +/- {result['std']:.4f}")
    print(f"exact: {state.last_posterior_mean:.4f} +/- {state.last_posterior_std:.4f}")


if __name__ == "__main__":
    main()

"""Add a chosen sinusoid to a Mojito L1 window and write a new Mojito L1 file.

    uv run --no-sync python examples/simulate_mojito.py SOURCE.h5 OUTPUT.h5

The window read from SOURCE.h5 is the substrate: its noise, and any signal it
holds, stay in OUTPUT.h5, which holds the loaded channels for `load_mojito_l1`
to read like the source's. Each `Injection` renders its block at chosen
parameters on the grid the block asks for at `add`, and `contribution` brings
the template back to the time grid. The parameters are recorded at step 0 of
the campaign folder OUTPUT.h5.truth. The Wheel needs the window to split into
an even WDM grid. The block lives in toy_fit.py.
"""

import sys

from enchilada import Injection, Wheel, load_mojito_l1, write_mojito_l1
from toy_fit import SineBlock


def main(source, output, *, duration_s=86400.0, num_frequency_divisions=64):
    """Write `duration_s` of `source` plus a 5 mHz sinusoid to `output`."""
    data = load_mojito_l1(source, duration_s=duration_s)
    with Wheel(
        data,
        num_frequency_divisions=num_frequency_divisions,
        output_path=f"{output}.truth",
    ) as wheel:
        sine = SineBlock("sine", freq=5e-3)
        wheel.add(Injection(sine, {"amplitude": 1e-20}), data_domain="time")
        for name in wheel.ledger:
            for ch, values in wheel.contribution(name).items():
                data.channel_data[ch] += values
    write_mojito_l1(output, data, source=source)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("usage: simulate_mojito.py SOURCE.h5 OUTPUT.h5")
    main(*sys.argv[1:])

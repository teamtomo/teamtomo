import warnings

import pytest


@pytest.fixture(autouse=True)
def _ignore_mps_fft_resize():
    # torch 2.10's MPS FFT resizes its own output and warns about it
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="An output with one or more elements")
        yield

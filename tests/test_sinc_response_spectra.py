import numpy as np
import pytest

import eqsig
from eqsig import sdof
from eqsig.fns.time_step import sinc_interp_array


def _band_limited_motion(dt, duration=20.0):
    """Sum of sines from 2 to 18 Hz under a Hann window, sampled at dt (starts and ends at zero)."""
    t = np.arange(int(round(duration / dt)) + 1) * dt
    window = np.sin(np.pi * t / t[-1]) ** 2
    freqs = np.array([2.0, 5.0, 9.0, 13.0, 15.0, 18.0])
    phases = np.linspace(0.3, 2.9, len(freqs))
    acc = np.zeros_like(t)
    for f, p in zip(freqs, phases):
        acc += np.sin(2 * np.pi * f * t + p)
    return acc * window


def test_sinc_interp_array_keeps_the_original_samples():
    values = _band_limited_motion(0.02)
    fine = sinc_interp_array(values, 8)
    assert len(fine) == (len(values) - 1) * 8 + 1
    assert np.allclose(fine[::8], values, atol=1e-6 * np.max(np.abs(values)))


def test_sinc_interp_array_factor_one_returns_a_copy():
    values = np.array([0.0, 1.0, -1.0, 0.0])
    out = sinc_interp_array(values, 1)
    assert np.array_equal(out, values)
    assert out is not values
    with pytest.raises(ValueError):
        sinc_interp_array(values, 0)


def test_sinc_spectrum_recovers_a_coarsely_sampled_record():
    """A band-limited motion (< 18 Hz) sampled at dt = 0.02 s (Nyquist 25 Hz) holds all its content,
    so the spectrum should match the one from the finely sampled motion. Linear interpolation
    loses the content near Nyquist and reads low at short periods."""
    periods = np.array([0.05, 0.065, 0.08, 0.1, 0.2, 0.5, 1.0])
    xi = 0.05
    truth = sdof.pseudo_response_spectra(_band_limited_motion(0.0005), 0.0005, periods, xi)[2]
    coarse = _band_limited_motion(0.02)

    sinc = sdof.pseudo_response_spectra_sinc(coarse, 0.02, periods, xi)[2]
    assert np.allclose(sinc / truth, 1.0, atol=0.02), sinc / truth

    asig = eqsig.AccSignal(coarse, 0.02)
    asig.generate_response_spectrum(response_times=periods, xi=xi)  # default: linear
    linear_ratio = asig.s_a / truth
    assert linear_ratio[1] < 0.9, linear_ratio  # 0.065 s (15 Hz) reads at least 10% low


def test_acc_signal_sinc_option_matches_sdof_function():
    coarse = _band_limited_motion(0.02, duration=10.0)
    periods = np.array([0.0, 0.05, 0.1, 1.0])
    asig = eqsig.AccSignal(coarse, 0.02)
    asig.generate_response_spectrum(response_times=periods, xi=0.05, interp='sinc')
    expected = sdof.pseudo_response_spectra_sinc(coarse, 0.02, periods, 0.05)
    assert np.allclose(asig.s_a, expected[2])
    assert np.allclose(asig.s_d, expected[0])
    assert asig.s_a[0] == np.max(np.abs(coarse))  # period 0 is the PGA


def test_acc_signal_default_is_unchanged_and_bad_interp_raises():
    coarse = _band_limited_motion(0.02, duration=10.0)
    periods = np.array([0.05, 0.1, 1.0])
    a1 = eqsig.AccSignal(coarse, 0.02)
    a1.generate_response_spectrum(response_times=periods, xi=0.05)
    a2 = eqsig.AccSignal(coarse, 0.02)
    a2.generate_response_spectrum(response_times=periods, xi=0.05, interp='linear')
    assert np.array_equal(a1.s_a, a2.s_a)
    with pytest.raises(ValueError):
        a2.generate_response_spectrum(response_times=periods, xi=0.05, interp='cubic')


def test_peak_displacements_match_nigam_and_jennings():
    motion = _band_limited_motion(0.01, duration=10.0)
    periods = np.array([0.05, 0.1, 0.3, 1.0, 3.0])
    resp_u = sdof.nigam_and_jennings_response(motion, 0.01, periods, 0.05)[0]
    expected = np.max(np.abs(resp_u), axis=1)
    assert np.allclose(sdof.peak_displacements(motion, 0.01, periods, 0.05), expected, rtol=1e-6)

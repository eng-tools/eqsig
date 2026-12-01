import numpy as np

import eqsig


def time_series_from_motion(motion, dt):
    npts = len(motion)
    return np.linspace(0, dt * (npts + 1), npts)


def interp_array_to_approx_dt(values, dt, target_dt=0.01, even=True):
    """
    Interpolate an array of values to a new time step

    Similar to ``interp_to_approx_dt``

    Only a target time step is provided and the algorithm determines
     what time step is best to minimise loss of data from aliasing

    Parameters
    ----------
    values: array_like
        values of time series
    dt: float
        Time step
    target_dt: float
        Target time step
    even: bool
        If true then forces the number of time steps to be an even number

    Returns
    -------
    new_values: array_like
        Interpolated value of time series
    new_dt: float
        New time step of interpolate time series
    """
    factor = dt / target_dt
    if factor == 1:
        pass
    elif factor > 1:
        factor = int(np.ceil(factor))
    else:
        factor = 1 / np.floor(1 / factor)
    t_int = np.arange(len(values))
    new_npts = factor * len(values)
    if even:
        new_npts = 2 * int(new_npts / 2)
    t_db = np.arange(new_npts) / factor
    acc_interp = np.interp(t_db, t_int, values)
    return acc_interp, dt / factor


def sinc_interp_array(values, factor):
    """
    Band-limited (sinc) interpolation of an array to a time step ``factor`` times smaller

    Uses the FFT (``scipy.signal.resample``). Unlike linear interpolation, it keeps the
    frequency content up to the Nyquist frequency of the original time step, which matters
    for short-period response spectra of coarsely sampled records (Boore and Goulet, 2014).
    Zeros are appended before the FFT so that the end of the record does not wrap onto
    its start; the record should start and end near zero (as processed records do).

    Parameters
    ----------
    values: array_like
        values of time series
    factor: int
        Interpolation factor (>= 1), the new time step is ``dt / factor``

    Returns
    -------
    new_values: array_like
        Interpolated time series of length ``(len(values) - 1) * factor + 1``, so that
        every ``factor``-th value lies on an original sample
    """
    from scipy.signal import resample
    values = np.asarray(values, dtype=float)
    factor = int(factor)
    if factor < 1:
        raise ValueError('factor must be an integer >= 1, got %s' % factor)
    if factor == 1:
        return values.copy()
    npts = len(values)
    n_fft = 2 ** int(np.ceil(np.log2(2 * npts)))  # at least double the length, power of 2 for speed
    padded = np.zeros(n_fft)
    padded[:npts] = values
    fine = resample(padded, n_fft * factor)
    return fine[:(npts - 1) * factor + 1]


def interp_to_approx_dt(asig, target_dt=0.01, even=True):
    """
    Interpolate a signal to a new time step

    Only a target time step is provided and the algorithm determines
     what time step is best to minimise loss of data from aliasing

    Parameters
    ----------
    asig: eqsig.AccSignal
        Acceleration time series object
    target_dt: float
        Target time step
    even: bool
        If true then forces the number of time steps to be an even number

    Returns
    -------
    new_asig: eqsig.AccSignal
        Acceleration time series object of interpolated time series
    """
    acc_interp, dt_interp = interp_array_to_approx_dt(asig.values, asig.dt, target_dt=target_dt, even=even)
    return eqsig.AccSignal(acc_interp, dt_interp)


def resample_to_approx_dt(asig, target_dt=0.01, even=True):
    """
    Resample a signal assuming periodic to a new time step

    Only a target time step is provided and the algorithm determines
     what time step is best to minimise loss of data from aliasing

    Parameters
    ----------
    asig: eqsig.AccSignal
        Acceleration time series object
    target_dt: float
        Target time step
    even: bool
        If true then forces the number of time steps to be an even number

    Returns
    -------

    """
    from scipy.signal import resample
    factor = asig.dt / target_dt
    if factor == 1:
        pass
    elif factor > 1:
        factor = int(np.ceil(factor))
    else:
        factor = 1 / np.floor(1 / factor)
    new_npts = factor * asig.npts
    if even:
        new_npts = 2 * int(new_npts / 2)
    acc_interp = resample(asig.values, new_npts)
    return eqsig.AccSignal(acc_interp, asig.dt / factor)

"""Optional post-processing: Spectral Analysis.

Compute power spectral features (band power) for each ROI.

Which series (``spectral.band_power_series``, recorded in ``data/step7_band_power_series.json``):

- ``component_sum`` (default since 0.9.14, D6): a parcel's band power is the sum of the band powers of
  its x, y and z component series (``step6_roi_timeseries_vector.pkl``). Linear in source power, no
  orientation choice and no cancellation between components. A parcel with one component (fixed
  orientation; a one-direction Monte Carlo parcel) uses its signed series, which is that component.
- ``magnitude`` (before 0.9.14, fixed sampling): band power of the magnitude series, a norm, which
  mixes bands. Before 0.9.14 Monte Carlo runs took the signed series here; this option reproduces the
  fixed-sampling behaviour only.
"""

import json

import numpy as np
from scipy import signal


def run(config, previous_outputs):
    """
    Compute spectral features for each ROI.

    Parameters
    ----------
    config : Config
        Pipeline configuration
    previous_outputs : dict
        Outputs from previous steps containing:
        - 'roi_stcs': dict - ROI time courses
        - 'roi_labels': list - ROI names
        - 'epochs': mne.Epochs - the recording (for the sampling frequency); or, without it,
          'stc' or 'sfreq'. Monte Carlo and parcel-subspace runs have no 'stc'.

    Returns
    -------
    outputs : dict
        Dictionary containing:
        - 'roi_band_power': dict - Band power for each ROI and frequency band
        - 'frequency_bands': dict - Frequency band definitions
        - 'primary_band': str - Primary frequency band of interest
    """
    frequency_bands = config['spectral']['frequency_bands']
    primary_band = config['spectral']['primary_band']

    print(f"  Computing spectral features:")
    print(f"    Frequency bands: {', '.join(frequency_bands.keys())}")
    print(f"    Primary band: {primary_band}")

    # Extract inputs
    from ..config import BAND_POWER_SERIES_DEFAULT
    series = config['spectral'].get('band_power_series', BAND_POWER_SERIES_DEFAULT)
    roi_labels = previous_outputs['roi_labels']
    sfreq = sampling_frequency(previous_outputs)
    components = roi_series_for_band_power(previous_outputs, series)

    print(f"    Sampling frequency: {sfreq:.1f} Hz")
    used = sorted({k for k, _ in components.values()})
    print(f"    Band power from: {', '.join(used)} (spectral.band_power_series: {series})")

    # Compute band power for each ROI: summed over its component series
    roi_band_power = {}

    for roi_name in roi_labels:
        _, rows = components[roi_name]
        roi_band_power[roi_name] = {
            band_name: float(sum(compute_band_power(r, sfreq, fmin, fmax) for r in rows))
            for band_name, (fmin, fmax) in frequency_bands.items()}

    # Report statistics for primary band
    primary_powers = [roi_band_power[roi][primary_band] for roi in roi_labels]
    print(f"    {primary_band.capitalize()} band power: "
          f"mean={np.mean(primary_powers):.2e}, "
          f"median={np.median(primary_powers):.2e}")

    # Which series the band power was taken from: always written, like the ROI series themselves.
    from ..utils.io_utils import get_data_dir
    data_dir = get_data_dir(config)
    data_dir.mkdir(parents=True, exist_ok=True)
    (data_dir / BAND_POWER_SERIES_FILE).write_text(json.dumps(
        {'band_power_series': series,
         'parcels_by_series': {k: [r for r in roi_labels if components[r][0] == k] for k in used}},
        indent=2))

    # Save intermediate data and create visualizations
    if config['outputs'].get('save_intermediate', True):
        from ..utils.io_utils import save_pickle, get_data_dir, get_figures_dir
        from ..utils.step_visualizations import visualize_step7_band_power

        data_dir = get_data_dir(config)
        figures_dir = get_figures_dir(config)

        # Save band power data
        save_pickle(roi_band_power, data_dir / 'step7_band_power.pkl')
        print(f"    Saved: {data_dir / 'step7_band_power.pkl'}")

        # Create band power visualization
        fig = visualize_step7_band_power(roi_band_power, frequency_bands, figures_dir / 'step7_band_power.png')
        print(f"    Saved: {figures_dir / 'step7_band_power.png'}")
        import matplotlib.pyplot as plt
        plt.close(fig)

    return {
        'roi_band_power': roi_band_power,
        'frequency_bands': frequency_bands,
        'primary_band': primary_band
    }


BAND_POWER_SERIES_FILE = 'step7_band_power_series.json'


def roi_series_for_band_power(previous_outputs, series='component_sum'):
    """{parcel: (kind, rows)}: the series whose band powers are summed for each parcel.

    ``component_sum``: the parcel's component series from ``roi_stcs_vector`` (kind ``components``)
    where the run has one for it, else its signed series (kind ``signed``). ``magnitude``: the
    magnitude series (kind ``magnitude``).
    """
    labels = previous_outputs['roi_labels']
    if series == 'magnitude':
        mag = previous_outputs.get('roi_stcs_magnitude') or previous_outputs['roi_stcs']
        return {r: ('magnitude', [np.asarray(mag[r])]) for r in labels}
    if series != 'component_sum':
        raise ValueError(f"spectral.band_power_series must be component_sum or magnitude, not {series!r}")
    vec = previous_outputs.get('roi_stcs_vector') or {}
    signed = previous_outputs.get('roi_stcs_signed') or previous_outputs['roi_stcs']
    out = {}
    for r in labels:
        v = vec.get(r)
        if v is not None and np.ndim(v) == 2 and len(v) > 1:
            out[r] = ('components', list(np.asarray(v)))
        else:
            out[r] = ('signed', [np.asarray(signed[r])])
    return out


def sampling_frequency(previous_outputs):
    """The recording's sampling frequency, from the epochs, else the source estimate, else 'sfreq'.

    Read from the source estimate only until 0.9.4, so Monte Carlo and parcel-subspace runs, which
    solve no single grid and have no 'stc', crashed here.
    """
    epochs = previous_outputs.get('epochs')
    if epochs is not None:
        return float(epochs.info['sfreq'])
    stc = previous_outputs.get('stc')
    if stc is not None:
        return 1.0 / stc.tstep
    if previous_outputs.get('sfreq'):
        return float(previous_outputs['sfreq'])
    raise ValueError("spectral analysis needs the sampling frequency: no epochs, stc or sfreq")


def compute_band_power(timecourse, sfreq, fmin, fmax, method='welch'):
    """
    Compute power in a specific frequency band.

    Parameters
    ----------
    timecourse : ndarray, shape (n_times,)
        Time course data
    sfreq : float
        Sampling frequency in Hz
    fmin : float
        Lower frequency bound in Hz
    fmax : float
        Upper frequency bound in Hz
    method : str
        Method to compute power ('welch' or 'fft')

    Returns
    -------
    power : float
        Band power. ``welch``: the PSD integrated over the band (trapezoid), in squared units of
        the input, so a sine of amplitude A gives A**2 / 2. ``fft``: the mean periodogram value
        in the band, a different quantity.
    """
    if method == 'welch':
        # Use Welch's method for robust power spectral density estimation
        # Window length: min of signal length or 2 seconds
        nperseg = min(len(timecourse), int(2.0 * sfreq))

        freqs, psd = signal.welch(
            timecourse,
            fs=sfreq,
            nperseg=nperseg,
            noverlap=nperseg // 2,
            scaling='density'
        )

        # Find frequencies in band
        freq_mask = (freqs >= fmin) & (freqs <= fmax)

        # Integrate power in band (trapezoidal integration)
        # Use trapezoid (numpy 2.0+) or trapz (numpy <2.0) for compatibility
        trapz_func = getattr(np, 'trapezoid', getattr(np, 'trapz', None))
        band_power = trapz_func(psd[freq_mask], freqs[freq_mask])

    elif method == 'fft':
        # Simple FFT-based power estimation
        fft_vals = np.fft.rfft(timecourse)
        fft_freqs = np.fft.rfftfreq(len(timecourse), d=1.0/sfreq)

        # Power spectral density
        psd = np.abs(fft_vals) ** 2 / len(timecourse)

        # Find frequencies in band
        freq_mask = (fft_freqs >= fmin) & (fft_freqs <= fmax)

        # Mean power in band
        band_power = psd[freq_mask].mean()

    else:
        raise ValueError(f"Unknown method: {method}")

    return band_power


def compute_relative_band_power(timecourse, sfreq, fmin, fmax, total_band=(1, 100)):
    """
    Compute relative power in a frequency band (band power / total power).

    Parameters
    ----------
    timecourse : ndarray, shape (n_times,)
        Time course data
    sfreq : float
        Sampling frequency in Hz
    fmin : float
        Lower frequency bound of target band in Hz
    fmax : float
        Upper frequency bound of target band in Hz
    total_band : tuple
        Frequency range for total power normalization (fmin, fmax)

    Returns
    -------
    relative_power : float
        Relative power in the frequency band (0-1)
    """
    # Compute power in target band
    band_power = compute_band_power(timecourse, sfreq, fmin, fmax)

    # Compute total power
    total_power = compute_band_power(timecourse, sfreq, total_band[0], total_band[1])

    # Relative power
    if total_power > 0:
        relative_power = band_power / total_power
    else:
        relative_power = 0.0

    return relative_power

"""Step 1.5: EEG Data Loading.

Load EEG data from file and prepare epochs for inverse solution.
"""

import mne
import numpy as np
from pathlib import Path


def align_channels_to_info(inst, info, label="EEG"):
    """Reorder (and if necessary trim) an Epochs/Raw object to ``info``'s channel order.

    The forward solution is built from the electrode-registration ``info``, so
    its rows follow that channel order. The inverse step multiplies the
    operator by ``epochs.get_data()`` directly, which follows the *file's*
    channel order. Nothing used to reconcile the two, so a ``.set`` whose
    channels were stored in a different order (the eeg-preprocess output stores
    them E23, E22, E30, ...) silently paired every leadfield row with the wrong
    channel's data. Positions were copied by name, so the misalignment left no
    trace in the info either.

    Raises if any registered electrode is absent from the recording. Channels
    present in the recording but not registered are dropped, loudly.
    """
    wanted = list(info['ch_names'])
    have = list(inst.ch_names)

    missing = [c for c in wanted if c not in have]
    if missing:
        raise ValueError(
            f"{label} recording lacks {len(missing)} registered electrode(s): "
            f"{missing}. Recording channels: {have}. The forward solution is "
            f"built for the registered electrodes, so the data cannot be aligned."
        )

    extra = [c for c in have if c not in wanted]
    if extra:
        print(f"    ⚠️  Dropping {len(extra)} channel(s) not in the electrode "
              f"registration: {extra}")

    if have != wanted:
        if not extra:
            print(f"    Reordering channels to match electrode registration "
                  f"(file order started {have[:4]}..., registration order "
                  f"starts {wanted[:4]}...)")
        inst.reorder_channels(wanted)

    if list(inst.ch_names) != wanted:
        raise RuntimeError("channel alignment failed")  # pragma: no cover
    return inst


def handle_interpolated_channels(inst, config, eeg_file):
    """Detect interpolated channels and, under ``forward.interpolated_channels: drop``, remove them.

    Called after channel alignment and before the average reference, so the
    reference is taken over the channels that remain. Returns
    ``(excluded, report)``. The forward step drops the same rows from the
    leadfield. The electrode registration keeps every electrode, because the head
    model and source space are fitted to the whole array. See
    ``utils/interpolated_channels.py``.
    """
    from ..utils import interpolated_channels as ic

    fwd_cfg = config['forward']
    mode = fwd_cfg.get('interpolated_channels', 'drop')
    if mode not in ic.MODES:
        raise ValueError(f"forward.interpolated_channels must be one of {ic.MODES}, got {mode!r}")
    residual_max = float(fwd_cfg.get('interpolation_residual_max', ic.DEFAULT_RESIDUAL_MAX))

    report = ic.detect(inst, eeg_file, residual_max=residual_max)
    found = report['confirmed']
    if report['record'] == 'unavailable':
        print(f"    Interpolated channels: no EEGLAB removal record ({report['record_error']})")
    elif found:
        print(f"    Interpolated channels: {found} (listed in EEG.chaninfo.removedchans, "
              f"residual < {residual_max:g})")
    else:
        print("    Interpolated channels: none")
    if report['not_confirmed']:
        print(f"    ⚠️  Listed as removed but carrying independent signal, kept: "
              f"{report['not_confirmed']}")
    if report['unlisted_dependent']:
        print(f"    ⚠️  Not listed as removed but an affine combination of the others "
              f"(residual < {residual_max:g}), kept: {report['unlisted_dependent']}")

    excluded = list(found) if mode == 'drop' else []
    if excluded:
        if len(inst.ch_names) - len(excluded) < 3:
            raise ValueError(f"dropping interpolated channels {excluded} leaves fewer than 3 channels")
        inst.drop_channels(excluded)
        print(f"    Dropped {len(excluded)} interpolated channel(s) from the data and the "
              f"leadfield; {len(inst.ch_names)} remain")
    elif found:
        print("    Interpolated channels kept (forward.interpolated_channels: keep)")

    outputs = config.get('outputs') or {}
    if outputs.get('dir'):                         # a record: written even without intermediates
        from ..utils.io_utils import get_data_dir
        path = get_data_dir(config) / 'step2_interpolated_channels.json'
        ic.write_report(path, mode, report, excluded)
    return excluded, report


def run(config, previous_outputs):
    """
    Load EEG data and create epochs.

    Parameters
    ----------
    config : Config
        Pipeline configuration
    previous_outputs : dict
        Outputs from previous steps containing:
        - 'info': mne.Info - EEG measurement info from electrode registration

    Returns
    -------
    outputs : dict
        Dictionary containing:
        - 'epochs': mne.Epochs - EEG epochs
        - 'raw': mne.io.Raw - Raw EEG data (optional, if loaded from raw)
    """
    print("  Loading EEG Data")

    # Get EEG file path from config
    eeg_file = Path(config['inputs']['eeg_file'])

    if not eeg_file.exists():
        raise FileNotFoundError(f"EEG file not found: {eeg_file}")

    print(f"    EEG file: {eeg_file.name}")

    # Get info from electrode registration
    info = previous_outputs['info']

    # Checked here, not inside the loaders: their fallback from epochs to raw
    # would turn a bad value into "could not load".
    from ..utils.interpolated_channels import MODES
    mode = config['forward'].get('interpolated_channels', 'drop')
    if mode not in MODES:
        raise ValueError(f"forward.interpolated_channels must be one of {MODES}, got {mode!r}")

    # Read as epochs first (EEGLAB .set files can be epochs or raw). Only a failure to READ falls
    # back to the raw reader. Before 0.9.2 the whole epoched path sat in one try, so any later error
    # (a missing registered electrode, a bad interpolated-channel record) was replaced by the raw
    # reader's unrelated complaint about an epoched file.
    print(f"    Attempting to load as epochs...")
    try:
        epochs = mne.io.read_epochs_eeglab(str(eeg_file), verbose=False)
        epochs_error = None
    except Exception as e:                      # noqa: BLE001 - any read failure means "not epochs"
        epochs, epochs_error = None, e

    if epochs is not None:
        # Put the channels in the registration's order (the forward's row
        # order) before anything downstream reads the data array.
        align_channels_to_info(epochs, info)

        # Update channel info from electrode registration (has correct positions)
        for ch_idx, ch_name in enumerate(epochs.ch_names):
            info_idx = info['ch_names'].index(ch_name)
            epochs.info['chs'][ch_idx]['loc'] = info['chs'][info_idx]['loc']

        excluded, interp_report = handle_interpolated_channels(epochs, config, eeg_file)

        # Set average EEG reference (required for inverse modeling). The
        # projector is applied, not only added: the inverse multiplies
        # epochs.get_data(), which ignores an inactive projector, and the
        # forward step references the leadfield to match (X57).
        print(f"    Setting average EEG reference...")
        epochs.set_eeg_reference(projection=True, verbose=False)
        if config['forward'].get('average_reference', True):
            epochs.apply_proj(verbose=False)

        print(f"    ✓ Loaded epochs: {len(epochs)} epochs, {epochs.info['sfreq']} Hz")
        print(f"      Channels: {len(epochs.ch_names)}")
        print(f"      Time range: [{epochs.times[0]:.3f}, {epochs.times[-1]:.3f}] s")

        return {
            'epochs': epochs,
            'raw': None,
            'excluded_channels': excluded,
            'interpolated_channels': interp_report,
        }

    print(f"    Could not load as epochs ({type(epochs_error).__name__}: {epochs_error}), trying as raw...")
    try:
        raw = mne.io.read_raw_eeglab(str(eeg_file), preload=True, verbose=False)
    except Exception as e2:
        raise RuntimeError(f"Could not load EEG file as epochs ({epochs_error}) or raw ({e2})") from e2

    align_channels_to_info(raw, info)

    # Update channel info from electrode registration
    for ch_idx, ch_name in enumerate(raw.ch_names):
        info_idx = info['ch_names'].index(ch_name)
        raw.info['chs'][ch_idx]['loc'] = info['chs'][info_idx]['loc']

    excluded, interp_report = handle_interpolated_channels(raw, config, eeg_file)

    # Set average EEG reference (required for inverse modeling)
    print(f"    Setting average EEG reference...")
    raw.set_eeg_reference(projection=True, verbose=False)
    if config['forward'].get('average_reference', True):
        raw.apply_proj(verbose=False)

    print(f"    ✓ Loaded raw: {len(raw.ch_names)} channels, {raw.info['sfreq']} Hz, {raw.times[-1]:.2f}s")

    # Create epochs from raw data
    # Use a simple approach: create fixed-length epochs
    print(f"    Creating epochs from raw data...")

    # Create events every 1 second
    n_times = len(raw.times)
    sfreq = raw.info['sfreq']
    epoch_length = 1.0  # 1 second epochs
    n_samples_per_epoch = int(epoch_length * sfreq)

    # Create events at regular intervals
    n_epochs = n_times // n_samples_per_epoch
    events = np.zeros((n_epochs, 3), dtype=int)
    events[:, 0] = np.arange(n_epochs) * n_samples_per_epoch
    events[:, 2] = 1  # Event ID

    # Create epochs
    epochs = mne.Epochs(
        raw,
        events=events,
        event_id={'stim': 1},
        tmin=0,
        tmax=epoch_length - 1/sfreq,  # Just under 1 second
        baseline=None,
        preload=True,
        verbose=False
    )

    print(f"    ✓ Created {len(epochs)} epochs of {epoch_length}s each")

    return {
        'epochs': epochs,
        'raw': raw,
        'excluded_channels': excluded,
        'interpolated_channels': interp_report,
    }


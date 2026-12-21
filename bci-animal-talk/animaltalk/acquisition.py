"""EEG input: a real Cyton board over BrainFlow, or a simulator for testing."""

import time

import numpy as np

from .config import CYTON_EEG_CHANNELS, CYTON_SAMPLING_RATE


class HeadsetError(RuntimeError):
    """The headset cannot be opened, or it has stopped sending data. The message is plain English."""


NO_DATA_HELP = ("The headset stopped sending data. Check it is switched on, the electrodes are touching "
                "your head, and the USB dongle is plugged in.")


class CytonStream:
    """OpenBCI Cyton (8 channels, 250 Hz) through BrainFlow. Data is in microvolts."""

    def __init__(self, serial_port: str, board_id: int | None = None):
        from brainflow.board_shim import BoardIds, BoardShim, BrainFlowInputParams

        params = BrainFlowInputParams()
        params.serial_port = serial_port
        self.port = serial_port
        # board_id is only overridden by tests, which use BrainFlow's built-in fake board.
        self.board_id = BoardIds.CYTON_BOARD.value if board_id is None else board_id
        self.board = BoardShim(self.board_id, params)
        self.eeg_channels = BoardShim.get_eeg_channels(self.board_id)
        self.fs = BoardShim.get_sampling_rate(self.board_id)

    def __enter__(self):
        from brainflow.exit_codes import BrainFlowError

        try:
            self.board.prepare_session()
            try:
                self.board.start_stream()
            except BrainFlowError:
                self.board.release_session()
                raise
        except BrainFlowError as e:
            raise HeadsetError(
                f"Could not open the headset on {self.port}. Check the Cyton is switched on, the USB dongle is "
                "plugged in, and the port name is right (for example /dev/ttyUSB0, or COM3 on Windows)."
            ) from e
        return self

    def __exit__(self, *exc):
        self.board.stop_stream()
        self.board.release_session()

    def read(self, seconds: float, timeout: float | None = None) -> np.ndarray:
        """The NEXT `seconds` of brain signal, starting now.

        Anything already waiting in the buffer is thrown away first, so every
        reading is fresh. Two readings in a row never share any data, which is
        what makes "hold your gaze for two readings" a real confirmation.

        If the data does not arrive within `timeout` seconds (default: three times the reading plus
        5 seconds), raises HeadsetError instead of waiting forever."""
        n = int(seconds * self.fs)
        limit = time.monotonic() + (timeout if timeout is not None else 3 * seconds + 5.0)
        self.board.get_board_data()
        while self.board.get_board_data_count() < n:
            if time.monotonic() > limit:
                raise HeadsetError(NO_DATA_HELP)
            time.sleep(0.02)
        data = self.board.get_board_data(n)
        return data[self.eeg_channels, :][:, :n]


class SimulatedStream:
    """Fake 8-channel EEG with an SSVEP at `target_freq` on the occipital channels.

    Lets you test the whole pipeline without a headset.
    """

    def __init__(self, target_freq: float | None, snr: float = 0.6, seed: int | None = None):
        self.target_freq = target_freq
        self.snr = snr
        self.fs = CYTON_SAMPLING_RATE
        self.rng = np.random.default_rng(seed)
        self.t0 = 0.0

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        pass

    def read(self, seconds: float) -> np.ndarray:
        n = int(seconds * self.fs)
        t = self.t0 + np.arange(n) / self.fs
        self.t0 = t[-1] + 1 / self.fs
        eeg = self.rng.normal(0, 10.0, (CYTON_EEG_CHANNELS, n))           # background EEG, uV
        eeg += 8.0 * np.sin(2 * np.pi * 10.3 * t + self.rng.uniform(0, 6.28))  # alpha rhythm
        eeg += 20.0 * np.sin(2 * np.pi * 60.0 * t)                         # mains hum
        if self.target_freq:
            gains = np.array([0.4, 0.6, 1.0, 0.6, 0.4, 0.9, 1.0, 0.9])[:, None]
            ssvep = np.sin(2 * np.pi * self.target_freq * t) + 0.5 * np.sin(4 * np.pi * self.target_freq * t)
            eeg += self.snr * 10.0 * gains * ssvep
        return eeg

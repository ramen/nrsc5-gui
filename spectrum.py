"""Live FFT spectrum and rolling waterfall DSP helpers.

Mirrors the spectrum pipeline in nrsc5-studio (1024-point Hann-windowed FFT,
fftshifted around the tuned carrier, EMA-smoothed spectrum trace, and a
256-row rolling waterfall rendered through a 6-stop turbo colormap).
"""

import threading
import time

import numpy as np

FFT_SIZE = 1024
WATERFALL_ROWS = 256
TARGET_FPS = 30.0
SAMPLE_RATE_SPS = 1_488_375.0
DEFAULT_SMOOTHING_ALPHA = 0.5

DB_FLOOR = -80.0
DB_CEIL = -10.0

FM_TUNE_MIN_MHZ = 88.1
FM_TUNE_MAX_MHZ = 107.9
FM_TUNE_BASE_MHZ = 87.9
FM_TUNE_STEP_MHZ = 0.2

HD_SIDEBAND_INNER_HZ = 129_000.0
HD_SIDEBAND_OUTER_HZ = 199_000.0

_TURBO_STOPS = (
    (0, 0, 16),       # near-black at floor
    (32, 60, 160),    # deep blue
    (40, 200, 220),   # cyan
    (240, 220, 60),   # yellow
    (240, 80, 40),    # red-orange
    (255, 240, 220),  # near-white at ceiling
)


def _build_turbo_lut():
    lut = np.empty((256, 4), dtype=np.uint8)
    n = len(_TURBO_STOPS) - 1
    for v in range(256):
        t = v / 255.0
        scaled = t * n
        idx = min(int(scaled), n - 1)
        frac = scaled - idx
        r0, g0, b0 = _TURBO_STOPS[idx]
        r1, g1, b1 = _TURBO_STOPS[idx + 1]
        lut[v, 0] = int(round(r0 + (r1 - r0) * frac))
        lut[v, 1] = int(round(g0 + (g1 - g0) * frac))
        lut[v, 2] = int(round(b0 + (b1 - b0) * frac))
        lut[v, 3] = 255
    return lut


TURBO_LUT = _build_turbo_lut()


def turbo_colormap(value):
    """Map a 0..255 intensity to an (r, g, b, a) uint8 tuple."""
    idx = max(0, min(255, int(value)))
    r, g, b, a = TURBO_LUT[idx]
    return int(r), int(g), int(b), int(a)


def snap_fm_tune_mhz(mhz):
    """Clamp and snap an FM frequency (MHz) to the 200 kHz channel raster."""
    clamped = max(FM_TUNE_MIN_MHZ, min(FM_TUNE_MAX_MHZ, float(mhz)))
    slots = round((clamped - FM_TUNE_BASE_MHZ) / FM_TUNE_STEP_MHZ)
    snapped = FM_TUNE_BASE_MHZ + slots * FM_TUNE_STEP_MHZ
    return round(max(FM_TUNE_MIN_MHZ, min(FM_TUNE_MAX_MHZ, snapped)), 1)


def build_waterfall_rgba(waterfall, head):
    """Reorder ring rows newest-at-top and map intensities through TURBO_LUT."""
    rows = waterfall.shape[0]
    indices = (int(head) - 1 - np.arange(rows)) % rows
    ordered = waterfall[indices]
    return np.ascontiguousarray(TURBO_LUT[ordered])


class SpectrumSnapshot:
    def __init__(self):
        self.spectrum_db = np.full(FFT_SIZE, DB_FLOOR, dtype=np.float32)
        self.waterfall = np.zeros((WATERFALL_ROWS, FFT_SIZE), dtype=np.uint8)
        self.waterfall_head = 0
        self.sample_rate_sps = SAMPLE_RATE_SPS
        self.center_freq_hz = 0.0
        self.generation = 0


class SpectrumTap:
    def __init__(self, sample_rate_sps=SAMPLE_RATE_SPS, target_fps=TARGET_FPS):
        self._lock = threading.Lock()
        self._window = np.hanning(FFT_SIZE).astype(np.float32)
        self._spectrum_db = np.full(FFT_SIZE, DB_FLOOR, dtype=np.float32)
        self._waterfall = np.zeros((WATERFALL_ROWS, FFT_SIZE), dtype=np.uint8)
        self._waterfall_head = 0
        self._sample_rate_sps = float(sample_rate_sps)
        self._center_freq_hz = 0.0
        self._smoothing_alpha = DEFAULT_SMOOTHING_ALPHA
        self._last_fft_at = None
        self._min_period = 1.0 / float(target_fps)
        self._generation = 0

    def set_center_freq_hz(self, hz):
        with self._lock:
            self._center_freq_hz = float(hz)

    def set_smoothing_alpha(self, alpha):
        clamped = max(0.1, min(1.0, float(alpha)))
        with self._lock:
            self._smoothing_alpha = clamped

    def feed(self, iq_bytes, now=None):
        """Process a batch of interleaved unsigned 8-bit I/Q bytes.

        Throttled to target_fps; returns True when a new FFT row was computed.
        """
        byte_len = len(iq_bytes)
        needed = 2 * FFT_SIZE
        if byte_len < needed:
            return False

        ts = time.monotonic() if now is None else float(now)
        with self._lock:
            if self._last_fft_at is not None and (ts - self._last_fft_at) < self._min_period:
                return False
            self._last_fft_at = ts

            buf = np.frombuffer(iq_bytes, dtype=np.uint8, count=needed, offset=byte_len - needed)
            centered = (buf.astype(np.float32) - 127.5) * (1.0 / 127.5)
            iq = (centered[0::2] + 1j * centered[1::2]).astype(np.complex64)
            spec = np.fft.fftshift(np.fft.fft(iq * self._window))

            inv_n = 1.0 / FFT_SIZE
            power = (spec.real * spec.real + spec.imag * spec.imag) * (inv_n * inv_n)
            db = (10.0 * np.log10(power + 1e-30)).astype(np.float32)

            a = self._smoothing_alpha
            self._spectrum_db = (a * db + (1.0 - a) * self._spectrum_db).astype(np.float32)

            norm01 = np.clip((db - DB_FLOOR) / (DB_CEIL - DB_FLOOR), 0.0, 1.0)
            self._waterfall[self._waterfall_head] = np.rint(norm01 * 255.0).astype(np.uint8)
            self._waterfall_head = (self._waterfall_head + 1) % WATERFALL_ROWS
            self._generation += 1
            return True

    def snapshot_into(self, out):
        with self._lock:
            np.copyto(out.spectrum_db, self._spectrum_db)
            np.copyto(out.waterfall, self._waterfall)
            out.waterfall_head = self._waterfall_head
            out.sample_rate_sps = self._sample_rate_sps
            out.center_freq_hz = self._center_freq_hz
            out.generation = self._generation

import math
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np
from imgui_bundle import imgui

import nrsc5
import nrsc5_gui
import spectrum


def make_cu8_tone(freq_hz, sample_rate_sps=spectrum.SAMPLE_RATE_SPS, num_samples=spectrum.FFT_SIZE, amplitude=0.8):
    n = np.arange(num_samples, dtype=np.float64)
    phase = 2.0 * math.pi * freq_hz * n / sample_rate_sps
    i = np.clip(np.rint(127.5 + amplitude * 127.0 * np.cos(phase)), 0, 255).astype(np.uint8)
    q = np.clip(np.rint(127.5 + amplitude * 127.0 * np.sin(phase)), 0, 255).astype(np.uint8)
    interleaved = np.empty(num_samples * 2, dtype=np.uint8)
    interleaved[0::2] = i
    interleaved[1::2] = q
    return interleaved.tobytes()


class SpectrumDspTests(unittest.TestCase):
    def test_snap_fm_tune_mhz_clamps_and_snaps_to_200khz_raster(self):
        self.assertEqual(spectrum.snap_fm_tune_mhz(70.0), 88.1)
        self.assertEqual(spectrum.snap_fm_tune_mhz(120.0), 107.9)
        self.assertEqual(spectrum.snap_fm_tune_mhz(97.91), 97.9)
        self.assertEqual(spectrum.snap_fm_tune_mhz(88.24), 88.3)
        self.assertEqual(spectrum.snap_fm_tune_mhz(104.65), 104.7)

    def test_spectrum_tap_rejects_short_batches_and_throttles(self):
        tap = spectrum.SpectrumTap(target_fps=30.0)
        snap = spectrum.SpectrumSnapshot()

        self.assertFalse(tap.feed(b"\x80" * (2 * spectrum.FFT_SIZE - 2), now=1.0))
        tap.snapshot_into(snap)
        self.assertEqual(snap.generation, 0)

        tone = make_cu8_tone(200_000.0)
        self.assertTrue(tap.feed(tone, now=1.0))
        # Within 1/30s -> throttled
        self.assertFalse(tap.feed(tone, now=1.01))
        # After 1/30s -> accepted
        self.assertTrue(tap.feed(tone, now=1.04))

        tap.snapshot_into(snap)
        self.assertEqual(snap.generation, 2)
        self.assertEqual(snap.waterfall_head, 2)

    def test_spectrum_tap_places_tone_in_expected_fftshifted_bin(self):
        tap = spectrum.SpectrumTap()
        tap.set_smoothing_alpha(1.0)
        snap = spectrum.SpectrumSnapshot()

        tone_hz = 200_000.0
        tap.feed(make_cu8_tone(tone_hz), now=1.0)
        tap.snapshot_into(snap)

        peak_bin = int(np.argmax(snap.spectrum_db))
        expected_bin = spectrum.FFT_SIZE // 2 + round(tone_hz / (spectrum.SAMPLE_RATE_SPS / spectrum.FFT_SIZE))
        self.assertLessEqual(abs(peak_bin - expected_bin), 1)
        self.assertGreater(snap.spectrum_db[peak_bin], -20.0)

    def test_smoothing_only_affects_spectrum_line_not_waterfall(self):
        tap = spectrum.SpectrumTap()
        tap.set_smoothing_alpha(0.5)
        snap = spectrum.SpectrumSnapshot()

        tap.feed(make_cu8_tone(0.0, amplitude=0.8), now=1.0)
        tap.snapshot_into(snap)
        dc_bin = spectrum.FFT_SIZE // 2
        smoothed_first = float(snap.spectrum_db[dc_bin])
        raw_wf_first = int(snap.waterfall[0, dc_bin])

        # With alpha=0.5 from initial -80 dB floor, spectrum is halfway between -80 and raw peak,
        # while waterfall stores the full raw intensity immediately.
        self.assertGreater(raw_wf_first, 200)
        self.assertLess(smoothed_first, -20.0)

    def test_waterfall_ring_wraps_and_builds_newest_at_top_rgba(self):
        tap = spectrum.SpectrumTap(target_fps=1000.0)
        tap.set_smoothing_alpha(1.0)
        snap = spectrum.SpectrumSnapshot()

        quiet = make_cu8_tone(0.0, amplitude=0.0)
        loud = make_cu8_tone(0.0, amplitude=0.8)
        for i in range(spectrum.WATERFALL_ROWS + 3):
            batch = loud if i == spectrum.WATERFALL_ROWS + 2 else quiet
            self.assertTrue(tap.feed(batch, now=float(i) * 0.01))

        tap.snapshot_into(snap)
        self.assertEqual(snap.waterfall_head, 3)

        rgba = spectrum.build_waterfall_rgba(snap.waterfall, snap.waterfall_head)
        self.assertEqual(rgba.shape, (spectrum.WATERFALL_ROWS, spectrum.FFT_SIZE, 4))
        self.assertEqual(rgba.dtype, np.uint8)
        # Newest row (loud DC spike) is at row 0, older quiet rows below
        dc_bin = spectrum.FFT_SIZE // 2
        self.assertGreater(int(rgba[0, dc_bin, 0]), int(rgba[1, dc_bin, 0]))
        self.assertEqual(tuple(rgba[1, 0]), spectrum.turbo_colormap(snap.waterfall[1, 0]))


class SpectrumPopupUiTests(unittest.TestCase):
    def _make_gui(self):
        gui = nrsc5_gui.NRSC5GUI.__new__(nrsc5_gui.NRSC5GUI)
        gui.lock = nrsc5_gui.threading.RLock()
        gui.playing = True
        gui.frequency = 97.9
        gui.stream = 1
        gui.show_spectrum = True
        gui.focus_spectrum = False
        gui.spectrum_config = {
            "window_pos": [20, 20],
            "window_size": [640, 420],
            "smoothing_enabled": False,
            "smoothing_alpha": 0.5,
        }
        gui.spectrum_tap = spectrum.SpectrumTap(spectrum.SAMPLE_RATE_SPS)
        gui.spectrum_tap.set_center_freq_hz(gui.frequency * 1e6)
        gui.spectrum_snapshot = spectrum.SpectrumSnapshot()
        gui.spectrum_texture = None
        gui.spectrum_last_drawn_generation = -1
        return gui

    def test_iq_callback_feeds_spectrum_only_when_playing(self):
        gui = self._make_gui()
        tone = make_cu8_tone(150_000.0)

        gui.playing = False
        gui.callback(nrsc5.EventType.IQ, nrsc5.IQ(tone))
        gui.spectrum_tap.snapshot_into(gui.spectrum_snapshot)
        self.assertEqual(gui.spectrum_snapshot.generation, 0)

        gui.playing = True
        gui.callback(nrsc5.EventType.IQ, nrsc5.IQ(tone))
        gui.spectrum_tap.snapshot_into(gui.spectrum_snapshot)
        self.assertEqual(gui.spectrum_snapshot.generation, 1)

    def test_render_spectrum_caches_texture_per_generation_and_handles_click_to_tune(self):
        ctx = imgui.create_context()
        try:
            io = imgui.get_io()
            io.display_size = imgui.ImVec2(900, 700)
            io.backend_flags |= int(imgui.BackendFlags_.renderer_has_textures)
            io.delta_time = 0.016

            gui = self._make_gui()
            gui.spectrum_tap.feed(make_cu8_tone(200_000.0), now=1.0)

            uploads = []

            def fake_upload(rgba):
                uploads.append(rgba.shape)
                return SimpleNamespace(texture_id=lambda: 42, width=rgba.shape[1], height=rgba.shape[0])

            canvas_rect = {}
            orig_inv = nrsc5_gui.imgui.invisible_button

            def spy_inv(label, size, *args, **kwargs):
                res = orig_inv(label, size, *args, **kwargs)
                if label == "##spectrum_canvas":
                    canvas_rect["min"] = imgui.get_item_rect_min()
                    canvas_rect["max"] = imgui.get_item_rect_max()
                return res

            tuned = []
            gui.tune_from_spectrum = lambda mhz: tuned.append(mhz)

            with mock.patch.object(nrsc5_gui, "load_texture_from_rgba", side_effect=fake_upload), \
                 mock.patch.object(nrsc5_gui.imgui, "invisible_button", side_effect=spy_inv):
                for _ in range(3):
                    imgui.new_frame()
                    gui.render_spectrum()
                    imgui.end_frame()
                    imgui.render()

                # Uploaded only once across 3 identical frames
                self.assertEqual(len(uploads), 1)
                self.assertEqual(uploads[0], (spectrum.WATERFALL_ROWS, spectrum.FFT_SIZE, 4))

                # Advance generation -> triggers one more upload
                gui.spectrum_tap.feed(make_cu8_tone(-200_000.0), now=2.0)
                imgui.new_frame()
                gui.render_spectrum()
                imgui.end_frame()
                imgui.render()
                self.assertEqual(len(uploads), 2)

                # Click near right quarter of spectrum -> tunes above center frequency
                rmin = canvas_rect["min"]
                rmax = canvas_rect["max"]
                click_x = rmin.x + (rmax.x - rmin.x) * 0.75
                click_y = rmin.y + (rmax.y - rmin.y) * 0.20
                io.add_mouse_pos_event(click_x, click_y)
                io.add_mouse_button_event(0, True)
                imgui.new_frame()
                gui.render_spectrum()
                imgui.end_frame()
                imgui.render()

                io.add_mouse_button_event(0, False)
                imgui.new_frame()
                gui.render_spectrum()
                imgui.end_frame()
                imgui.render()

                self.assertEqual(len(tuned), 1)
                self.assertGreater(tuned[0], gui.frequency)
        finally:
            imgui.destroy_context(ctx)

    def test_tune_from_spectrum_restarts_playback_only_when_playing_and_changed(self):
        gui = self._make_gui()
        gui.stop_playback = mock.MagicMock()
        gui.start_playback = mock.MagicMock()

        gui.playing = True
        gui.tune_from_spectrum(97.92)  # snaps to 97.9 (unchanged)
        gui.stop_playback.assert_not_called()
        gui.start_playback.assert_not_called()

        gui.tune_from_spectrum(98.74)  # snaps to 98.7
        self.assertEqual(gui.frequency, 98.7)
        gui.stop_playback.assert_called_once()
        gui.start_playback.assert_called_once()


if __name__ == "__main__":
    unittest.main()

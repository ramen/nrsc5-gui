import ctypes
import unittest
from types import SimpleNamespace
from unittest import mock

from imgui_bundle import imgui

import nrsc5_gui


class TooltipViewportTests(unittest.TestCase):
    def test_compute_tooltip_pos_clamps_inside_viewport(self):
        # Track History window near right edge of screen: x=966, y=66, w=944, h=1004
        x, y = nrsc5_gui.compute_tooltip_pos(
            mouse_x=1890.0,
            mouse_y=110.0,
            tip_w=300.0,
            tip_h=28.0,
            vp_x=966.0,
            vp_y=66.0,
            vp_w=944.0,
            vp_h=1004.0,
            margin=4.0,
        )
        self.assertGreaterEqual(x, 970.0)
        self.assertLessEqual(x + 300.0, 966.0 + 944.0 - 4.0)
        self.assertEqual(y, 126.0)

        # Near bottom-right corner: flips above cursor and stays inside viewport
        x2, y2 = nrsc5_gui.compute_tooltip_pos(
            mouse_x=1890.0,
            mouse_y=1055.0,
            tip_w=300.0,
            tip_h=40.0,
            vp_x=966.0,
            vp_y=66.0,
            vp_w=944.0,
            vp_h=1004.0,
            margin=4.0,
        )
        self.assertLessEqual(x2 + 300.0, 966.0 + 944.0 - 4.0)
        self.assertLess(y2 + 40.0, 1055.0)
        self.assertGreaterEqual(y2, 70.0)

    def test_show_tooltip_headless_stays_within_window_viewport(self):
        ctx = imgui.create_context()
        try:
            io = imgui.get_io()
            io.display_size = imgui.ImVec2(1920, 1080)
            io.backend_flags |= int(imgui.BackendFlags_.renderer_has_textures)
            io.mouse_pos = imgui.ImVec2(1890, 110)

            settled_pos = None
            settled_size = None
            host_vp_id = None
            tip_vp_id = None

            for _ in range(2):
                imgui.new_frame()
                imgui.set_next_window_pos(imgui.ImVec2(0, 0))
                imgui.set_next_window_size(imgui.ImVec2(1920, 1080))
                imgui.begin("Track History")
                host_vp_id = imgui.get_window_viewport().id_
                nrsc5_gui.show_tooltip("Clear logged tracks for the current station")
                imgui.end()
                imgui.render()

            # Re-run one more frame to inspect tooltip pos/size inside begin_tooltip
            imgui.new_frame()
            imgui.set_next_window_pos(imgui.ImVec2(0, 0))
            imgui.set_next_window_size(imgui.ImVec2(1920, 1080))
            imgui.begin("Track History")
            nrsc5_gui.show_tooltip("Clear logged tracks for the current station")
            if imgui.begin_tooltip():
                tip_vp_id = imgui.get_window_viewport().id_
                settled_pos = imgui.get_window_pos()
                settled_size = imgui.get_window_size()
                imgui.end_tooltip()
            imgui.end()
            imgui.render()

            self.assertEqual(tip_vp_id, host_vp_id)
            self.assertGreaterEqual(settled_pos.x, 4.0)
            self.assertLessEqual(settled_pos.x + settled_size.x, 1920.0 - 4.0)
        finally:
            imgui.destroy_context(ctx)


class WindowOpacityTests(unittest.TestCase):
    def test_clamp_opacity(self):
        self.assertEqual(nrsc5_gui.clamp_opacity(-0.5), 0.0)
        self.assertEqual(nrsc5_gui.clamp_opacity(0.0), 0.0)
        self.assertEqual(nrsc5_gui.clamp_opacity(0.75), 0.75)
        self.assertEqual(nrsc5_gui.clamp_opacity(1.5), 1.0)

    def test_extract_platform_handle_supports_int_none_and_capsule(self):
        self.assertEqual(nrsc5_gui._extract_platform_handle(None), 0)
        self.assertEqual(nrsc5_gui._extract_platform_handle(0x1234), 0x1234)

        capsule_new = ctypes.pythonapi.PyCapsule_New
        capsule_new.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_void_p]
        capsule_new.restype = ctypes.py_object
        cap = capsule_new(ctypes.c_void_p(0xABCD), b"nb_handle", None)
        self.assertEqual(nrsc5_gui._extract_platform_handle(cap), 0xABCD)

    def test_apply_window_opacity_tracks_all_active_viewports(self):
        vp_main = SimpleNamespace(platform_window_created=True, platform_handle=0x1001)
        vp_map = SimpleNamespace(platform_window_created=True, platform_handle=0x1002)
        vp_pending = SimpleNamespace(platform_window_created=False, platform_handle=0x1003)
        pio = SimpleNamespace(viewports=[vp_main, vp_map, vp_pending])

        calls = []

        def fake_set_opacity(ptr, val):
            calls.append((ptr, round(val.value, 4)))

        applied = {}
        with mock.patch.object(nrsc5_gui.hello_imgui, "get_glfw_window_address", return_value=0x1001), \
             mock.patch.object(nrsc5_gui.imgui, "get_platform_io", return_value=pio), \
             mock.patch.object(nrsc5_gui, "_get_glfw_set_window_opacity", return_value=fake_set_opacity):
            nrsc5_gui.apply_window_opacity(0.8, applied)
            self.assertEqual(calls, [(0x1001, 0.8), (0x1002, 0.8)])
            self.assertEqual(applied, {0x1001: 0.8, 0x1002: 0.8})

            # Unchanged viewports are not updated redundantly
            calls.clear()
            nrsc5_gui.apply_window_opacity(0.8, applied)
            self.assertEqual(calls, [])

            # Closing a viewport prunes it, and resetting to 1.0 updates remaining ones
            pio.viewports = [vp_main]
            nrsc5_gui.apply_window_opacity(1.0, applied)
            self.assertEqual(calls, [(0x1001, 1.0)])
            self.assertEqual(applied, {0x1001: 1.0})


class MapViewerLayoutTests(unittest.TestCase):
    def test_compute_fit_size_preserves_aspect_without_upscale(self):
        self.assertEqual(nrsc5_gui.compute_fit_size(600, 600, 800, 700), (600.0, 600.0))
        self.assertEqual(nrsc5_gui.compute_fit_size(600, 600, 240, 320), (240.0, 240.0))
        w, h = nrsc5_gui.compute_fit_size(105, 350, 120, 175)
        self.assertAlmostEqual(w, 52.5)
        self.assertAlmostEqual(h, 175.0)
        self.assertEqual(nrsc5_gui.compute_fit_size(0, 100, 200, 200), (1.0, 1.0))

    def test_compute_map_viewer_layout_side_by_side_and_stacked(self):
        em = 15.0
        sx, sy = 8.0, 4.0

        # Default desktop window: side-by-side with full-width settings
        large = nrsc5_gui.compute_map_viewer_layout(766.0, 616.0, em, sx, sy)
        self.assertFalse(large["stacked"])
        self.assertAlmostEqual(large["settings_w"], 202.5)
        self.assertAlmostEqual(large["map_w"] + sx + large["settings_w"], 766.0)

        # Small square tile: side-by-side without horizontal overflow
        small_sq = nrsc5_gui.compute_map_viewer_layout(334.0, 334.0, em, sx, sy)
        self.assertFalse(small_sq["stacked"])
        self.assertAlmostEqual(small_sq["map_w"] + sx + small_sq["settings_w"], 334.0)
        self.assertGreaterEqual(small_sq["settings_w"], 10.5 * em)

        # Narrow tall tile: switches to stacked layout with split radar key
        narrow_tall = nrsc5_gui.compute_map_viewer_layout(264.0, 464.0, em, sx, sy)
        self.assertTrue(narrow_tall["stacked"])
        self.assertTrue(narrow_tall["settings_horizontal_key"])
        self.assertAlmostEqual(narrow_tall["map_h"] + sy + narrow_tall["settings_h"], 464.0)
        self.assertGreaterEqual(narrow_tall["map_h"], narrow_tall["settings_h"])

        # Ultra-narrow tile: stacked without split key
        ultra_narrow = nrsc5_gui.compute_map_viewer_layout(184.0, 334.0, em, sx, sy)
        self.assertTrue(ultra_narrow["stacked"])
        self.assertFalse(ultra_narrow["settings_horizontal_key"])
        self.assertAlmostEqual(ultra_narrow["map_h"] + sy + ultra_narrow["settings_h"], 334.0)


class PopupTitlebarTests(unittest.TestCase):
    def test_popup_windows_have_no_imgui_titlebar(self):
        ctx = imgui.create_context()
        try:
            io = imgui.get_io()
            io.display_size = imgui.ImVec2(900, 700)
            io.backend_flags |= int(imgui.BackendFlags_.renderer_has_textures)

            gui = nrsc5_gui.NRSC5GUI.__new__(nrsc5_gui.NRSC5GUI)
            gui.lock = nrsc5_gui.threading.RLock()
            gui.playing = False
            gui.frequency = 88.1
            gui.stream = 1
            gui.bookmarks = []
            gui.stream_info = {"callsign": ""}
            gui.map_data = {
                "viewer_config": {
                    "mode": 1,
                    "animate": False,
                    "scale": True,
                    "window_pos": [10, 10],
                    "window_size": [350, 350],
                    "animation_speed": 0.5,
                }
            }
            gui.weather_maps = []
            gui.show_map_viewer = True
            gui.focus_map_viewer = False
            gui.viewer_texture = None
            gui.radar_key_texture = None
            gui.show_track_log = True
            gui.focus_track_log = False
            gui.track_log_config = {
                "window_pos": [380, 10],
                "window_size": [400, 350],
                "view_mode": "timeline",
            }
            gui.play_log = nrsc5_gui.play_log.PlayLog()
            gui.track_log_export_dialog = None
            gui.track_log_status = ""
            gui.track_log_status_time = 0.0
            gui.show_spectrum = True
            gui.focus_spectrum = False
            gui.spectrum_config = {
                "window_pos": [50, 200],
                "window_size": [400, 300],
                "smoothing_enabled": False,
                "smoothing_alpha": 0.5,
            }
            gui.spectrum_tap = nrsc5_gui.spectrum.SpectrumTap()
            gui.spectrum_snapshot = nrsc5_gui.spectrum.SpectrumSnapshot()
            gui.spectrum_texture = None
            gui.spectrum_last_drawn_generation = -1
            gui.open_about_modal = True
            gui.logo_texture = None
            gui.open_error_modal = False
            gui.error_message = "Test error"

            for _ in range(2):
                imgui.new_frame()
                gui.render_map_viewer()
                gui.render_track_log()
                gui.render_spectrum()
                gui.render_about_modal()
                imgui.end_frame()
                imgui.render()

            map_win = imgui.internal.find_window_by_name("Map Viewer")
            tl_win = imgui.internal.find_window_by_name("Track History")
            spec_win = imgui.internal.find_window_by_name("Spectrogram")
            about_win = imgui.internal.find_window_by_name("About NRSC5 GUI")
            self.assertIsNotNone(map_win)
            self.assertIsNotNone(tl_win)
            self.assertIsNotNone(spec_win)
            self.assertIsNotNone(about_win)
            self.assertEqual(map_win.title_bar_height, 0.0)
            self.assertEqual(tl_win.title_bar_height, 0.0)
            self.assertEqual(spec_win.title_bar_height, 0.0)
            self.assertEqual(about_win.title_bar_height, 0.0)

            for cw in map_win.dc.child_windows:
                self.assertEqual(cw.scroll_max.x, 0.0)
        finally:
            imgui.destroy_context(ctx)


class ToolbarPopupToggleTests(unittest.TestCase):
    def _make_gui(self):
        gui = nrsc5_gui.NRSC5GUI.__new__(nrsc5_gui.NRSC5GUI)
        gui.playing = False
        gui.bookmarked = False
        gui.active_tab = 0
        gui.selected_bookmark = None
        gui.icon_weather_texture = None
        gui.show_map_viewer = False
        gui.focus_map_viewer = False
        gui.viewer_dirty = False
        gui.last_anim_time = 0.0
        gui.show_track_log = False
        gui.focus_track_log = False
        gui.show_spectrum = False
        gui.focus_spectrum = False
        gui.open_about_modal = False
        return gui

    def test_clicking_toolbar_buttons_toggles_popups_open_and_closed(self):
        ctx = imgui.create_context()
        try:
            io = imgui.get_io()
            io.display_size = imgui.ImVec2(800, 600)
            io.backend_flags |= int(imgui.BackendFlags_.renderer_has_textures)
            gui = self._make_gui()

            btn_centers = {}
            orig_button = nrsc5_gui.imgui.button

            def tracking_button(label, *args, **kwargs):
                res = orig_button(label, *args, **kwargs)
                rmin = imgui.get_item_rect_min()
                rmax = imgui.get_item_rect_max()
                btn_centers[label] = ((rmin.x + rmax.x) * 0.5, (rmin.y + rmax.y) * 0.5)
                return res

            def step(mouse_pos=None, mouse_down=False):
                if mouse_pos is not None:
                    io.add_mouse_pos_event(mouse_pos[0], mouse_pos[1])
                io.add_mouse_button_event(0, mouse_down)
                imgui.new_frame()
                imgui.set_next_window_pos(imgui.ImVec2(0, 0))
                imgui.set_next_window_size(imgui.ImVec2(800, 600))
                imgui.begin("Main")
                gui.render_toolbar()
                imgui.end()
                imgui.render()

            with mock.patch.object(nrsc5_gui.imgui, "button", side_effect=tracking_button):
                step()
                map_key = next(k for k in btn_centers if k.endswith("##btn_map"))
                log_key = next(k for k in btn_centers if k.endswith("##btn_track_log"))
                spec_key = next(k for k in btn_centers if k.endswith("##btn_spectrum"))

                # Click Map Viewer button -> opens
                step(btn_centers[map_key], True)
                step(btn_centers[map_key], False)
                self.assertTrue(gui.show_map_viewer)
                self.assertTrue(gui.viewer_dirty)

                # Click Map Viewer button again -> closes
                step(btn_centers[map_key], True)
                step(btn_centers[map_key], False)
                self.assertFalse(gui.show_map_viewer)
                self.assertFalse(gui.focus_map_viewer)

                # Click Track History button -> opens
                step(btn_centers[log_key], True)
                step(btn_centers[log_key], False)
                self.assertTrue(gui.show_track_log)

                # Click Track History button again -> closes
                step(btn_centers[log_key], True)
                step(btn_centers[log_key], False)
                self.assertFalse(gui.show_track_log)
                self.assertFalse(gui.focus_track_log)

                # Click Spectrogram button -> opens
                step(btn_centers[spec_key], True)
                step(btn_centers[spec_key], False)
                self.assertTrue(gui.show_spectrum)

                # Click Spectrogram button again -> closes
                step(btn_centers[spec_key], True)
                step(btn_centers[spec_key], False)
                self.assertFalse(gui.show_spectrum)
                self.assertFalse(gui.focus_spectrum)

            # Also verify the image_button branch for Map Viewer toggles open/closed
            gui.icon_weather_texture = SimpleNamespace(texture_id=lambda: 1)
            with mock.patch.object(nrsc5_gui.imgui, "image_button", side_effect=[True, True]):
                step()
                self.assertTrue(gui.show_map_viewer)
                step()
                self.assertFalse(gui.show_map_viewer)
        finally:
            imgui.destroy_context(ctx)


class TuningBarSpinTests(unittest.TestCase):
    def _make_gui(self):
        gui = nrsc5_gui.NRSC5GUI.__new__(nrsc5_gui.NRSC5GUI)
        gui.lock = nrsc5_gui.threading.RLock()
        gui.audio_cond = nrsc5_gui.threading.Condition()
        gui.audio_buffer = nrsc5_gui.collections.deque([b"old"])
        gui.audio_buffering = False
        gui.playing = True
        gui.frequency = 88.1
        gui.stream = 1
        gui.stream_num = 0
        gui.station_str = "88.1"
        gui.station_logos = {"88.1": ["", "", "", ""]}
        gui.aas_dir = None
        gui.bookmarks = []
        gui.bookmarked = False
        gui.last_xhdr = "x"
        gui.xhdr_changed = True
        gui.last_image = ""
        gui.pending_cover_path = ""
        gui.cover_texture_clear = False
        gui.stream_info = {
            "title": "Song",
            "album": "Album",
            "artist": "Artist",
            "cover": "c.jpg",
            "logo": "l.png",
            "bitrate": 48.0,
        }
        return gui

    def test_clicking_stream_plus_minus_immediately_switches_stream(self):
        ctx = imgui.create_context()
        try:
            io = imgui.get_io()
            io.display_size = imgui.ImVec2(800, 600)
            io.backend_flags |= int(imgui.BackendFlags_.renderer_has_textures)
            io.delta_time = 0.016
            gui = self._make_gui()

            rects = {}
            orig_input_int = nrsc5_gui.imgui.input_int

            def tracking_input_int(label, *args, **kwargs):
                res = orig_input_int(label, *args, **kwargs)
                rects[label] = (imgui.get_item_rect_min(), imgui.get_item_rect_max())
                return res

            def step(mouse_pos=None, mouse_down=False):
                if mouse_pos is not None:
                    io.add_mouse_pos_event(mouse_pos[0], mouse_pos[1])
                io.add_mouse_button_event(0, mouse_down)
                imgui.new_frame()
                imgui.set_next_window_pos(imgui.ImVec2(0, 0))
                imgui.set_next_window_size(imgui.ImVec2(800, 600))
                imgui.begin("Main")
                gui.render_tuning_bar()
                imgui.end()
                imgui.render()

            with mock.patch.object(nrsc5_gui.imgui, "input_int", side_effect=tracking_input_int), \
                 mock.patch.object(gui, "on_stream_changed", wraps=gui.on_stream_changed) as on_changed:
                step()
                rmin, rmax = rects["##stream"]
                fh = rmax.y - rmin.y
                cy = (rmin.y + rmax.y) * 0.5
                plus_pos = (rmax.x - fh * 0.5, cy)
                minus_pos = (rmax.x - fh * 1.5 - 4.0, cy)

                # Clicking + immediately updates stream & stream_num on mouse down
                step(plus_pos, True)
                self.assertEqual(gui.stream, 2)
                self.assertEqual(gui.stream_num, 1)
                self.assertEqual(on_changed.call_count, 1)
                self.assertEqual(len(gui.audio_buffer), 0)
                self.assertTrue(gui.audio_buffering)

                # Releasing + does not re-trigger on_stream_changed
                step(plus_pos, False)
                self.assertEqual(gui.stream, 2)
                self.assertEqual(on_changed.call_count, 1)

                # Clicking - switches back to stream 1
                step(minus_pos, True)
                step(minus_pos, False)
                self.assertEqual(gui.stream, 1)
                self.assertEqual(gui.stream_num, 0)
                self.assertEqual(on_changed.call_count, 2)

                # Clicking - at lower bound 1 stays clamped and does not fire on_stream_changed
                step(minus_pos, True)
                step(minus_pos, False)
                self.assertEqual(gui.stream, 1)
                self.assertEqual(gui.stream_num, 0)
                self.assertEqual(on_changed.call_count, 2)
        finally:
            imgui.destroy_context(ctx)

    def test_spin_float_wraps_frequency_on_step_button_clicks(self):
        ctx = imgui.create_context()
        try:
            io = imgui.get_io()
            io.display_size = imgui.ImVec2(800, 600)
            io.backend_flags |= int(imgui.BackendFlags_.renderer_has_textures)
            io.delta_time = 0.016
            gui = self._make_gui()
            gui.playing = False

            rects = {}
            orig_input_float = nrsc5_gui.imgui.input_float

            def tracking_input_float(label, *args, **kwargs):
                res = orig_input_float(label, *args, **kwargs)
                rects[label] = (imgui.get_item_rect_min(), imgui.get_item_rect_max())
                return res

            def step(mouse_pos=None, mouse_down=False):
                if mouse_pos is not None:
                    io.add_mouse_pos_event(mouse_pos[0], mouse_pos[1])
                io.add_mouse_button_event(0, mouse_down)
                imgui.new_frame()
                imgui.set_next_window_pos(imgui.ImVec2(0, 0))
                imgui.set_next_window_size(imgui.ImVec2(800, 600))
                imgui.begin("Main")
                gui.render_tuning_bar()
                imgui.end()
                imgui.render()

            with mock.patch.object(nrsc5_gui.imgui, "input_float", side_effect=tracking_input_float):
                step()
                rmin, rmax = rects["##freq"]
                fh = rmax.y - rmin.y
                cy = (rmin.y + rmax.y) * 0.5
                plus_pos = (rmax.x - fh * 0.5, cy)
                minus_pos = (rmax.x - fh * 1.5 - 4.0, cy)

                # Step down from 88.1 wraps immediately to 107.9
                step(minus_pos, True)
                self.assertEqual(gui.frequency, 107.9)
                step(minus_pos, False)
                self.assertEqual(gui.frequency, 107.9)

                # Step up from 107.9 wraps immediately to 88.1
                step(plus_pos, True)
                self.assertEqual(gui.frequency, 88.1)
                step(plus_pos, False)
                self.assertEqual(gui.frequency, 88.1)
        finally:
            imgui.destroy_context(ctx)


class AlbumArtScalingTests(unittest.TestCase):
    def test_album_art_scales_to_fit_large_and_small_windows(self):
        ctx = imgui.create_context()
        try:
            io = imgui.get_io()
            io.backend_flags |= int(imgui.BackendFlags_.renderer_has_textures)
            gui = nrsc5_gui.NRSC5GUI.__new__(nrsc5_gui.NRSC5GUI)
            gui.cover_texture = SimpleNamespace(texture_id=lambda: 1, width=200, height=100)

            drawn_sizes = []
            orig_image = nrsc5_gui.imgui.image

            def capture_image(tex_ref, size, *args, **kwargs):
                drawn_sizes.append((size.x, size.y))
                return orig_image(tex_ref, size, *args, **kwargs)

            with mock.patch.object(nrsc5_gui.imgui, "image", side_effect=capture_image):
                for win_w, win_h in ((900, 900), (200, 120)):
                    io.display_size = imgui.ImVec2(win_w, win_h)
                    for _ in range(2):
                        drawn_sizes.clear()
                        imgui.new_frame()
                        imgui.set_next_window_pos(imgui.ImVec2(0, 0))
                        imgui.set_next_window_size(imgui.ImVec2(win_w, win_h))
                        imgui.begin("Main")
                        imgui.begin_child("tab_container", imgui.ImVec2(0.0, 0.0))
                        gui.render_album_art_tab()
                        imgui.end_child()
                        imgui.end()
                        imgui.render()

                    draw_w, draw_h = drawn_sizes[-1]
                    main_win = imgui.internal.find_window_by_name("Main")
                    self.assertEqual(len(main_win.dc.child_windows), 1)
                    self.assertEqual(main_win.dc.child_windows[0].scroll_max.x, 0.0)
                    self.assertEqual(main_win.dc.child_windows[0].scroll_max.y, 0.0)
                    # Preserves 2:1 aspect ratio and scales up on 900x900, down on 200x120
                    self.assertAlmostEqual(draw_w / draw_h, 2.0, places=3)
                    if win_w == 900:
                        self.assertGreater(draw_w, 320.0)
                    else:
                        self.assertLess(draw_w, 200.0)
        finally:
            imgui.destroy_context(ctx)

    def test_album_art_uses_lanczos_resampling_and_caches_per_size(self):
        ctx = imgui.create_context()
        try:
            io = imgui.get_io()
            io.backend_flags |= int(imgui.BackendFlags_.renderer_has_textures)
            io.display_size = imgui.ImVec2(600, 600)
            gui = nrsc5_gui.NRSC5GUI.__new__(nrsc5_gui.NRSC5GUI)
            gui.cover_texture = None
            gui.cover_texture_size = None
            src_img = nrsc5_gui.Image.new("RGBA", (200, 200), (10, 20, 30, 255))
            gui.cover_source_image = src_img

            uploaded_sizes = []

            def fake_upload(pil_img):
                uploaded_sizes.append(pil_img.size)
                return SimpleNamespace(texture_id=lambda: 1, width=pil_img.width, height=pil_img.height)

            orig_image = nrsc5_gui.imgui.image
            with mock.patch.object(nrsc5_gui, "load_texture_from_pil", side_effect=fake_upload), \
                 mock.patch.object(nrsc5_gui.imgui, "image", side_effect=lambda t, s, *a, **k: orig_image(t, s, *a, **k)), \
                 mock.patch.object(src_img, "resize", wraps=src_img.resize) as spy_resize:
                for _ in range(3):
                    imgui.new_frame()
                    imgui.set_next_window_pos(imgui.ImVec2(0, 0))
                    imgui.set_next_window_size(imgui.ImVec2(600, 600))
                    imgui.begin("Main")
                    gui.render_album_art_tab()
                    imgui.end()
                    imgui.render()

                # Resized once with LANCZOS and cached across steady frames
                self.assertEqual(spy_resize.call_count, 1)
                self.assertEqual(spy_resize.call_args[0][1], nrsc5_gui.Image.Resampling.LANCZOS)
                self.assertEqual(len(uploaded_sizes), 1)
                self.assertGreater(uploaded_sizes[0][0], 200)
                self.assertEqual(gui.cover_texture_size, uploaded_sizes[0])

                # Resizing the window triggers a single new Lanczos rescale
                io.display_size = imgui.ImVec2(400, 400)
                imgui.new_frame()
                imgui.set_next_window_pos(imgui.ImVec2(0, 0))
                imgui.set_next_window_size(imgui.ImVec2(400, 400))
                imgui.begin("Main")
                gui.render_album_art_tab()
                imgui.end()
                imgui.render()

                self.assertEqual(spy_resize.call_count, 2)
                self.assertEqual(len(uploaded_sizes), 2)
                self.assertLess(uploaded_sizes[1][0], uploaded_sizes[0][0])
        finally:
            imgui.destroy_context(ctx)

    def test_tabs_have_no_redundant_headings(self):
        ctx = imgui.create_context()
        try:
            io = imgui.get_io()
            io.display_size = imgui.ImVec2(400, 300)
            io.backend_flags |= int(imgui.BackendFlags_.renderer_has_textures)
            gui = nrsc5_gui.NRSC5GUI.__new__(nrsc5_gui.NRSC5GUI)
            gui.lock = nrsc5_gui.threading.RLock()
            gui.cover_texture = None
            gui.playing = False
            gui.gain = 0.0
            gui.auto_gain = True
            gui.ppm_error = 0
            gui.rtl_device = 0
            gui.map_data = {"map_mode": 0}
            gui.map_thumb_texture = None
            info = {
                "callsign": "KJZZ",
                "slogan": "",
                "bitrate": 48.0,
                "mer": [0.0, 0.0],
                "ber": [0.0, 0.0, 0.0, 0.0],
                "gain": 0.0,
            }

            with mock.patch.object(nrsc5_gui.imgui, "separator_text") as spy_sep:
                imgui.new_frame()
                imgui.set_next_window_pos(imgui.ImVec2(0, 0))
                imgui.set_next_window_size(imgui.ImVec2(400, 300))
                imgui.begin("Main")
                gui.render_album_art_tab()
                gui.render_info_tab(info)
                gui.render_settings_tab(info)
                gui.render_maps_tab()
                imgui.end()
                imgui.render()

            spy_sep.assert_not_called()
        finally:
            imgui.destroy_context(ctx)


class ShowAlbumDisplayTests(unittest.TestCase):
    def test_show_album_defaults_to_false(self):
        self.assertFalse(nrsc5_gui.NRSC5GUI.SHOW_ALBUM)

    def test_track_info_respects_show_album(self):
        info = {"title": "Track Title", "artist": "Track Artist", "album": "Track Album"}
        for show_album, expected_ids in (
            (False, ["##track_title", "##track_artist"]),
            (True, ["##track_title", "##track_artist", "##track_album"]),
        ):
            ctx = imgui.create_context()
            try:
                io = imgui.get_io()
                io.display_size = imgui.ImVec2(400, 300)
                io.backend_flags |= int(imgui.BackendFlags_.renderer_has_textures)
                gui = nrsc5_gui.NRSC5GUI.__new__(nrsc5_gui.NRSC5GUI)
                gui.SHOW_ALBUM = show_album

                seen_inputs = []
                orig_input_text = nrsc5_gui.imgui.input_text

                def capture_input_text(label, *args, **kwargs):
                    seen_inputs.append(label)
                    return orig_input_text(label, *args, **kwargs)

                with mock.patch.object(nrsc5_gui.imgui, "input_text", side_effect=capture_input_text):
                    imgui.new_frame()
                    imgui.set_next_window_pos(imgui.ImVec2(0, 0))
                    imgui.set_next_window_size(imgui.ImVec2(400, 300))
                    imgui.begin("Main")
                    gui.render_track_info(info)
                    imgui.end()
                    imgui.render()

                self.assertEqual(seen_inputs, expected_ids)
            finally:
                imgui.destroy_context(ctx)

    def test_track_log_timeline_respects_show_album(self):
        entry = nrsc5_gui.play_log.PlayEntry(
            ts_millis=1700000000000,
            title="Track Title",
            artist="Track Artist",
            frequency=88.1,
            stream=1,
            album="Track Album",
        )
        for show_album, expected_cols in (
            (False, ["Time", "Title", "Artist"]),
            (True, ["Time", "Title", "Artist", "Album"]),
        ):
            ctx = imgui.create_context()
            try:
                io = imgui.get_io()
                io.display_size = imgui.ImVec2(500, 300)
                io.backend_flags |= int(imgui.BackendFlags_.renderer_has_textures)
                gui = nrsc5_gui.NRSC5GUI.__new__(nrsc5_gui.NRSC5GUI)
                gui.SHOW_ALBUM = show_album

                setup_cols = []
                rendered_texts = []
                orig_setup_col = nrsc5_gui.imgui.table_setup_column
                orig_text_unformatted = nrsc5_gui.imgui.text_unformatted

                def capture_setup_col(label, *args, **kwargs):
                    setup_cols.append(label)
                    return orig_setup_col(label, *args, **kwargs)

                def capture_text(text, *args, **kwargs):
                    rendered_texts.append(text)
                    return orig_text_unformatted(text, *args, **kwargs)

                with mock.patch.object(nrsc5_gui.imgui, "table_setup_column", side_effect=capture_setup_col), \
                     mock.patch.object(nrsc5_gui.imgui, "text_unformatted", side_effect=capture_text):
                    imgui.new_frame()
                    imgui.set_next_window_pos(imgui.ImVec2(0, 0))
                    imgui.set_next_window_size(imgui.ImVec2(500, 300))
                    imgui.begin("Track History")
                    gui._render_track_log_timeline([entry])
                    imgui.end()
                    imgui.render()

                self.assertEqual(setup_cols, expected_cols)
                self.assertIn("Track Title", rendered_texts)
                self.assertIn("Track Artist", rendered_texts)
                if show_album:
                    self.assertIn("Track Album", rendered_texts)
                else:
                    self.assertNotIn("Track Album", rendered_texts)
            finally:
                imgui.destroy_context(ctx)


class TabPaddingAndMapsScalingTests(unittest.TestCase):
    def _make_gui(self):
        gui = nrsc5_gui.NRSC5GUI.__new__(nrsc5_gui.NRSC5GUI)
        gui.lock = nrsc5_gui.threading.RLock()
        gui.SHOW_ALBUM = False
        gui.playing = False
        gui.active_tab = 0
        gui.gain = 0.0
        gui.auto_gain = True
        gui.ppm_error = 0
        gui.rtl_device = 0
        gui.bookmarks = []
        gui.selected_bookmark = None
        gui.editing_bookmark = None
        gui.cover_texture = SimpleNamespace(texture_id=lambda: 1, width=200, height=200)
        gui.cover_source_image = None
        gui.map_data = {"map_mode": 0}
        gui.map_thumb_texture = SimpleNamespace(texture_id=lambda: 2, width=600, height=600)
        gui.map_thumb_source_image = None
        gui.map_thumb_texture_size = None
        return gui

    def test_album_art_tab_has_consistent_padding_between_tab_bar_and_track_info(self):
        info = {
            "callsign": "KJZZ",
            "slogan": "",
            "title": "Song",
            "artist": "Artist",
            "album": "",
            "bitrate": 48.0,
            "mer": [0.0, 0.0],
            "ber": [0.0, 0.0, 0.0, 0.0],
            "gain": 0.0,
        }
        for win_w, win_h in ((944, 1004), (400, 620)):
            ctx = imgui.create_context()
            try:
                io = imgui.get_io()
                io.display_size = imgui.ImVec2(win_w, win_h)
                io.backend_flags |= int(imgui.BackendFlags_.renderer_has_textures)
                gui = self._make_gui()
                style = imgui.get_style()

                rects = {}
                orig_tab_item = nrsc5_gui.imgui.begin_tab_item_simple
                orig_image = nrsc5_gui.imgui.image
                orig_sep_text = nrsc5_gui.imgui.separator_text

                def capture_tab_item(label, *args, **kwargs):
                    res = orig_tab_item(label, *args, **kwargs)
                    if label == "Album Art":
                        rects["tab_max_y"] = imgui.get_item_rect_max().y
                    return res

                def capture_image(tex_ref, size, *args, **kwargs):
                    res = orig_image(tex_ref, size, *args, **kwargs)
                    rects["img_min_y"] = imgui.get_item_rect_min().y
                    rects["img_max_y"] = imgui.get_item_rect_max().y
                    return res

                def capture_sep_text(label, *args, **kwargs):
                    res = orig_sep_text(label, *args, **kwargs)
                    if label == "Track Info":
                        rects["sep_min_y"] = imgui.get_item_rect_min().y
                        rects["sep_max_y"] = imgui.get_item_rect_max().y
                    return res

                with mock.patch.object(nrsc5_gui.imgui, "begin_tab_item_simple", side_effect=capture_tab_item), \
                     mock.patch.object(nrsc5_gui.imgui, "image", side_effect=capture_image), \
                     mock.patch.object(nrsc5_gui.imgui, "separator_text", side_effect=capture_sep_text):
                    for _ in range(2):
                        imgui.new_frame()
                        imgui.set_next_window_pos(imgui.ImVec2(0, 0))
                        imgui.set_next_window_size(imgui.ImVec2(win_w, win_h))
                        imgui.begin("Main")
                        bottom_h = (
                            imgui.get_text_line_height_with_spacing() * 2.0
                            + imgui.get_frame_height_with_spacing() * 2.0
                            + style.item_spacing.y * 4.0
                        )
                        gui.render_tabs(info, bottom_h)
                        gui.render_track_info(info)
                        imgui.end()
                        imgui.render()

                top_gap = rects["img_min_y"] - rects["tab_max_y"]
                sep_mid_y = (rects["sep_min_y"] + rects["sep_max_y"]) * 0.5
                bottom_gap_to_heading_line = sep_mid_y - rects["img_max_y"]
                self.assertGreater(top_gap, style.item_spacing.y)
                self.assertAlmostEqual(top_gap, bottom_gap_to_heading_line, delta=2.0)
            finally:
                imgui.destroy_context(ctx)

    def test_maps_tab_scales_image_with_consistent_padding(self):
        ctx = imgui.create_context()
        try:
            io = imgui.get_io()
            io.backend_flags |= int(imgui.BackendFlags_.renderer_has_textures)
            gui = self._make_gui()
            src_img = nrsc5_gui.Image.new("RGBA", (600, 600), (20, 40, 60, 255))
            gui.map_thumb_source_image = src_img
            gui.map_thumb_texture = None

            uploaded_sizes = []

            def fake_upload(pil_img):
                uploaded_sizes.append(pil_img.size)
                return SimpleNamespace(texture_id=lambda: 2, width=pil_img.width, height=pil_img.height)

            drawn = []
            orig_image = nrsc5_gui.imgui.image
            orig_radio = nrsc5_gui.imgui.radio_button
            radio_rects = []

            def capture_image(tex_ref, size, *args, **kwargs):
                res = orig_image(tex_ref, size, *args, **kwargs)
                drawn.append((size.x, size.y, imgui.get_item_rect_min().y, imgui.get_item_rect_max().y))
                return res

            def capture_radio(label, active):
                res = orig_radio(label, active)
                radio_rects.append((imgui.get_item_rect_min().y, imgui.get_item_rect_max().y))
                return res

            with mock.patch.object(nrsc5_gui, "load_texture_from_pil", side_effect=fake_upload), \
                 mock.patch.object(nrsc5_gui.imgui, "image", side_effect=capture_image), \
                 mock.patch.object(nrsc5_gui.imgui, "radio_button", side_effect=capture_radio), \
                 mock.patch.object(src_img, "resize", wraps=src_img.resize) as spy_resize:
                for win_w, win_h in ((900, 900), (280, 220)):
                    io.display_size = imgui.ImVec2(win_w, win_h)
                    for _ in range(2):
                        drawn.clear()
                        radio_rects.clear()
                        imgui.new_frame()
                        imgui.set_next_window_pos(imgui.ImVec2(0, 0))
                        imgui.set_next_window_size(imgui.ImVec2(win_w, win_h))
                        imgui.begin("Main")
                        imgui.begin_child("tab_container", imgui.ImVec2(0.0, 0.0))
                        if imgui.begin_tab_bar("main_tabs"):
                            if imgui.begin_tab_item_simple("Maps"):
                                tab_max_y = imgui.get_item_rect_max().y
                                imgui.dummy(imgui.ImVec2(0.0, imgui.get_style().item_spacing.y))
                                gui.render_maps_tab()
                                imgui.end_tab_item()
                            imgui.end_tab_bar()
                        child_win = imgui.internal.get_current_window()
                        imgui.end_child()
                        imgui.end()
                        imgui.render()

                    draw_w, draw_h, img_min_y, img_max_y = drawn[-1]
                    self.assertEqual(child_win.scroll_max.y, 0.0)
                    self.assertAlmostEqual(draw_w, draw_h, places=1)
                    if win_w == 900:
                        self.assertGreater(draw_w, 600.0)
                        top_gap = img_min_y - tab_max_y
                        map_to_radio_gap = radio_rects[0][0] - img_max_y
                        self.assertAlmostEqual(top_gap, map_to_radio_gap, delta=1.0)
                    else:
                        self.assertLess(draw_w, 200.0)

                # Resized twice (900x900 upscale, 280x220 downscale) with LANCZOS and cached on steady frames
                self.assertEqual(spy_resize.call_count, 2)
                self.assertEqual(spy_resize.call_args[0][1], nrsc5_gui.Image.Resampling.LANCZOS)
                self.assertEqual(len(uploaded_sizes), 2)
        finally:
            imgui.destroy_context(ctx)

    def test_sync_dynamic_textures_loads_full_resolution_map_source(self):
        gui = nrsc5_gui.NRSC5GUI.__new__(nrsc5_gui.NRSC5GUI)
        gui.lock = nrsc5_gui.threading.RLock()
        gui.playing = False
        gui.xhdr_changed = False
        gui.cover_texture_clear = False
        gui.pending_cover_path = ""
        gui.map_thumb_dirty = True
        gui.map_thumb_texture = "stale_tex"
        gui.map_thumb_texture_size = (200, 200)
        gui.map_thumb_source_image = None
        gui.viewer_dirty = False
        gui.viewer_cache = {}
        gui.viewer_cache_scale = True
        gui.viewer_cache_weather_id = ""
        gui.show_map_viewer = False
        gui.weather_maps = []
        gui.map_data = {
            "map_mode": 0,
            "weather_now": "",
            "weather_id": "",
            "viewer_config": {"mode": 0, "animate": False, "scale": True, "animation_speed": 0.5},
        }
        src_img = nrsc5_gui.Image.new("RGBA", (600, 600), (1, 2, 3, 255))
        with mock.patch.object(nrsc5_gui, "load_pil_image", return_value=src_img) as spy_load:
            gui.sync_dynamic_textures()

        spy_load.assert_called_once_with(nrsc5_gui.os.path.join("map", "traffic_map.png"))
        self.assertIs(gui.map_thumb_source_image, src_img)
        self.assertIsNone(gui.map_thumb_texture)
        self.assertIsNone(gui.map_thumb_texture_size)

    def test_main_window_has_no_spurious_vertical_scrollbar(self):
        info = {
            "callsign": "KMXP-FM",
            "slogan": "Mix 96.9",
            "title": "Song",
            "artist": "Artist",
            "album": "Album",
            "bitrate": 48.0,
            "mer": [14.0, 14.0],
            "ber": [0.0, 0.0, 0.0, 0.0],
            "gain": 25.0,
        }
        for show_album in (False, True):
            for win_w, win_h in ((400, 620), (944, 1004)):
                ctx = imgui.create_context()
                try:
                    io = imgui.get_io()
                    io.display_size = imgui.ImVec2(win_w, win_h)
                    io.backend_flags |= int(imgui.BackendFlags_.renderer_has_textures)
                    gui = self._make_gui()
                    gui.SHOW_ALBUM = show_album
                    gui.playing = True
                    gui.bookmarked = False
                    gui.frequency = 96.9
                    gui.stream = 2
                    gui.icon_weather_texture = None
                    gui.show_map_viewer = False
                    gui.show_track_log = False
                    gui.show_spectrum = False

                    for _ in range(2):
                        imgui.new_frame()
                        imgui.set_next_window_pos(imgui.ImVec2(0, 0))
                        imgui.set_next_window_size(imgui.ImVec2(win_w, win_h))
                        imgui.begin("Main")
                        gui.render_toolbar()
                        gui.render_tuning_bar()
                        bottom_h = gui._compute_bottom_bar_height()
                        gui.render_tabs(info, bottom_h)
                        gui.render_track_info(info)
                        gui.render_status_bar(info)
                        main_win = imgui.internal.get_current_window()
                        imgui.end()
                        imgui.render()

                    self.assertEqual(main_win.scroll_max.y, 0.0)
                finally:
                    imgui.destroy_context(ctx)


if __name__ == "__main__":
    unittest.main()

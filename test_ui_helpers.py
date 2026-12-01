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
            gui.open_about_modal = True
            gui.logo_texture = None
            gui.open_error_modal = False
            gui.error_message = "Test error"

            for _ in range(2):
                imgui.new_frame()
                gui.render_map_viewer()
                gui.render_track_log()
                gui.render_about_modal()
                imgui.end_frame()
                imgui.render()

            map_win = imgui.internal.find_window_by_name("Map Viewer")
            tl_win = imgui.internal.find_window_by_name("Track History")
            about_win = imgui.internal.find_window_by_name("About NRSC5 GUI")
            self.assertIsNotNone(map_win)
            self.assertIsNotNone(tl_win)
            self.assertIsNotNone(about_win)
            self.assertEqual(map_win.title_bar_height, 0.0)
            self.assertEqual(tl_win.title_bar_height, 0.0)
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

            # Also verify the image_button branch for Map Viewer toggles open/closed
            gui.icon_weather_texture = SimpleNamespace(texture_id=lambda: 1)
            with mock.patch.object(nrsc5_gui.imgui, "image_button", side_effect=[True, True]):
                step()
                self.assertTrue(gui.show_map_viewer)
                step()
                self.assertFalse(gui.show_map_viewer)
        finally:
            imgui.destroy_context(ctx)


if __name__ == "__main__":
    unittest.main()

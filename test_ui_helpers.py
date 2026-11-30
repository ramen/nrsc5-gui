import unittest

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


if __name__ == "__main__":
    unittest.main()

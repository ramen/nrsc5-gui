#!/usr/bin/env python3

#    NRSC5 GUI - A graphical interface for nrsc5
#    Copyright (C) 2017-2019  Cody Nybo & Clayton Smith
#
#    This program is free software: you can redistribute it and/or modify
#    it under the terms of the GNU General Public License as published by
#    the Free Software Foundation, either version 3 of the License, or
#    (at your option) any later version.
#
#    This program is distributed in the hope that it will be useful,
#    but WITHOUT ANY WARRANTY; without even the implied warranty of
#    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
#    GNU General Public License for more details.
#
#    You should have received a copy of the GNU General Public License
#    along with this program.  If not, see <https://www.gnu.org/licenses/>.

import collections
import ctypes
import ctypes.util
import glob
import io
import json
import logging
import math
import os
import queue
import re
import sys
import threading
import time
from datetime import datetime, timezone

import numpy as np
from PIL import Image, ImageFont, ImageDraw
import pyaudio
import imgui_bundle
from imgui_bundle import imgui, immapp, hello_imgui, icons_fontawesome_6, portable_file_dialogs as pfd

import nrsc5
import play_log
import spectrum


def load_pil_image(path):
    """Load an image file into an RGBA PIL Image."""
    if not path or not os.path.isfile(path):
        return None
    try:
        with Image.open(path) as img:
            return img.convert("RGBA")
    except Exception as exc:
        logging.error("Failed to load image %s: %s", path, exc)
        return None


def load_texture_from_rgba(rgba):
    """Upload an HxWx4 uint8 RGBA numpy array to a GPU texture (GUI thread only)."""
    try:
        if not hello_imgui.get_glfw_window_address():
            return None
    except RuntimeError:
        return None
    arr = np.ascontiguousarray(rgba, dtype=np.uint8)
    return hello_imgui.create_texture_gpu_from_rgba_data(arr)


def load_texture_from_pil(pil_img):
    """Upload a PIL Image to a GPU texture (must be called on the GUI thread)."""
    rgba = pil_img.convert("RGBA")
    return load_texture_from_rgba(np.array(rgba, dtype=np.uint8))


def load_texture_from_file(path, resize=None):
    """Load an image file into a GPU texture (must be called on the GUI thread)."""
    if not path or not os.path.isfile(path):
        return None
    try:
        with Image.open(path) as img:
            if resize is not None:
                img = img.resize(resize, Image.Resampling.LANCZOS)
            return load_texture_from_pil(img)
    except Exception as exc:
        logging.error("Failed to load image %s: %s", path, exc)
        return None


def pack_station_id(frequency, stream):
    return int((frequency + 0.005) * 100) + int(stream)


def compute_fit_size(src_w, src_h, max_w, max_h, allow_upscale=False):
    if src_w <= 0.0 or src_h <= 0.0 or max_w <= 0.0 or max_h <= 0.0:
        return 1.0, 1.0
    scale = min(max_w / src_w, max_h / src_h)
    if not allow_upscale:
        scale = min(1.0, scale)
    return max(1.0, src_w * scale), max(1.0, src_h * scale)


def compute_map_viewer_layout(avail_w, avail_h, em, spacing_x, spacing_y):
    avail_w = max(1.0, float(avail_w))
    avail_h = max(1.0, float(avail_h))
    em = max(1.0, float(em))

    settings_ideal_w = 13.5 * em
    settings_min_w = 10.5 * em
    stacked = avail_w < 21.0 * em or (avail_w < 25.0 * em and avail_h > avail_w * 1.15)

    if stacked:
        ideal_settings_h = 13.0 * em
        map_h = max(avail_h * 0.52, avail_h - ideal_settings_h - spacing_y)
        map_h = min(map_h, max(1.0, avail_h - spacing_y - 1.0))
        settings_h = max(1.0, avail_h - map_h - spacing_y)
        return {
            "stacked": True,
            "map_w": avail_w,
            "map_h": map_h,
            "settings_w": avail_w,
            "settings_h": settings_h,
            "settings_horizontal_key": avail_w >= 14.5 * em,
        }

    settings_w = min(settings_ideal_w, max(settings_min_w, avail_w * 0.36))
    settings_w = min(settings_w, max(1.0, avail_w - spacing_x - 1.0))
    map_w = max(1.0, avail_w - settings_w - spacing_x)
    return {
        "stacked": False,
        "map_w": map_w,
        "map_h": avail_h,
        "settings_w": settings_w,
        "settings_h": avail_h,
        "settings_horizontal_key": False,
    }


def compute_tooltip_pos(mouse_x, mouse_y, tip_w, tip_h, vp_x, vp_y, vp_w, vp_h, margin=4.0):
    min_x = vp_x + margin
    min_y = vp_y + margin
    max_x = max(min_x, vp_x + vp_w - tip_w - margin)
    max_y = max(min_y, vp_y + vp_h - tip_h - margin)

    pos_x = max(min_x, min(mouse_x + 16.0, max_x))
    pos_y = mouse_y + 16.0
    if pos_y + tip_h > vp_y + vp_h - margin:
        pos_y = mouse_y - tip_h - 8.0
    pos_y = max(min_y, min(pos_y, max_y))
    return pos_x, pos_y


def show_tooltip(text):
    """Render a tooltip clamped inside the host window's viewport so Dear ImGui
    never spawns a separate OS/X11 viewport window (which tiling WMs may tile)."""
    if not text:
        return
    vp = imgui.get_window_viewport()
    style = imgui.get_style()
    pad = style.window_padding
    vp_w = vp.work_size.x
    vp_h = vp.work_size.y
    margin = 4.0
    if vp_w > margin * 2.0 and vp_h > margin * 2.0:
        max_text_w = max(80.0, vp_w - (pad.x + margin) * 2.0)
        text_sz = imgui.calc_text_size(text, False, max_text_w)
        tip_w = min(vp_w - margin * 2.0, text_sz.x + pad.x * 2.0)
        tip_h = min(vp_h - margin * 2.0, text_sz.y + pad.y * 2.0)
        mouse = imgui.get_mouse_pos()
        pos_x, pos_y = compute_tooltip_pos(
            mouse.x, mouse.y, tip_w, tip_h, vp.work_pos.x, vp.work_pos.y, vp_w, vp_h, margin=margin
        )
        imgui.set_next_window_viewport(vp.id_)
        imgui.set_next_window_pos(imgui.ImVec2(pos_x, pos_y), imgui.Cond_.always)
        need_wrap = text_sz.x >= max_text_w - 1.0
    else:
        max_text_w = 0.0
        need_wrap = False

    if imgui.begin_tooltip():
        if need_wrap:
            imgui.push_text_wrap_pos(pad.x + max_text_w + 2.0)
        imgui.text_unformatted(text)
        if need_wrap:
            imgui.pop_text_wrap_pos()
        imgui.end_tooltip()


def begin_viewport_context_popup(popup_id):
    if imgui.is_item_hovered(imgui.HoveredFlags_.allow_when_blocked_by_popup) and imgui.is_mouse_released(
        imgui.MouseButton_.right
    ):
        imgui.open_popup(popup_id)
    if imgui.is_popup_open(popup_id):
        imgui.set_next_window_viewport(imgui.get_window_viewport().id_)
    return imgui.begin_popup(popup_id)


_glfw_set_window_opacity_fn = None
_glfw_opacity_lookup_done = False

_PyCapsule_GetName = ctypes.pythonapi.PyCapsule_GetName
_PyCapsule_GetName.argtypes = [ctypes.py_object]
_PyCapsule_GetName.restype = ctypes.c_char_p

_PyCapsule_GetPointer = ctypes.pythonapi.PyCapsule_GetPointer
_PyCapsule_GetPointer.argtypes = [ctypes.py_object, ctypes.c_char_p]
_PyCapsule_GetPointer.restype = ctypes.c_void_p


def clamp_opacity(opacity):
    return max(0.0, min(1.0, float(opacity)))


def _extract_platform_handle(handle):
    if not handle:
        return 0
    if isinstance(handle, int):
        return handle
    try:
        name = _PyCapsule_GetName(handle)
        ptr = _PyCapsule_GetPointer(handle, name)
        return int(ptr or 0)
    except (ValueError, TypeError, ctypes.ArgumentError):
        return 0


def _get_glfw_set_window_opacity():
    global _glfw_set_window_opacity_fn, _glfw_opacity_lookup_done
    if _glfw_opacity_lookup_done:
        return _glfw_set_window_opacity_fn
    _glfw_opacity_lookup_done = True

    bundle_dir = os.path.dirname(imgui_bundle.__file__)
    candidates = [
        os.path.join(bundle_dir, name)
        for name in ("libglfw.so.3", "libglfw.so", "libglfw.3.dylib", "libglfw.dylib", "glfw3.dll")
    ]
    sys_glfw = ctypes.util.find_library("glfw")
    if sys_glfw:
        candidates.append(sys_glfw)

    for path in candidates:
        if os.path.isabs(path) and not os.path.isfile(path):
            continue
        try:
            lib = ctypes.CDLL(path)
            fn = lib.glfwSetWindowOpacity
            fn.argtypes = [ctypes.c_void_p, ctypes.c_float]
            fn.restype = None
            _glfw_set_window_opacity_fn = fn
            return fn
        except (OSError, AttributeError):
            continue
    return None


def apply_window_opacity(opacity, applied_windows=None):
    """Apply OS window opacity (0.0-1.0) to all active GLFW viewport windows."""
    opacity = clamp_opacity(opacity)
    if applied_windows is None:
        applied_windows = {}
    if opacity >= 1.0 and not applied_windows:
        return

    try:
        if not hello_imgui.get_glfw_window_address():
            return
    except RuntimeError:
        return

    active_ptrs = set()
    for vp in imgui.get_platform_io().viewports:
        if not vp.platform_window_created or not vp.platform_handle:
            continue
        ptr = _extract_platform_handle(vp.platform_handle)
        if not ptr:
            continue
        active_ptrs.add(ptr)
        if applied_windows.get(ptr) != opacity and (opacity < 1.0 or ptr in applied_windows):
            set_opacity = _get_glfw_set_window_opacity()
            if set_opacity is None:
                break
            set_opacity(ptr, ctypes.c_float(opacity))
            applied_windows[ptr] = opacity

    for ptr in list(applied_windows):
        if ptr not in active_ptrs:
            del applied_windows[ptr]


class NRSC5GUI:
    AUDIO_SAMPLE_RATE = 44100
    AUDIO_SAMPLES_PER_FRAME = 2048
    AUDIO_PREBUFFER_FRAMES = 4
    AUDIO_BUFFER_MAX_FRAMES = 32
    AUDIO_FRAMES_PER_BUFFER = AUDIO_SAMPLES_PER_FRAME * 2
    MAP_FILE = "map.png"
    VERSION = "2.0.0"
    WINDOW_OPACITY = 0.8  # Window opacity for all windows (0.0 = transparent, 1.0 = opaque)
    SHOW_ALBUM = False  # Show Album field in Track Info and Track History displays

    log_level = 20  # decrease to 10 to enable debug logs

    def __init__(self):
        logging.basicConfig(
            level=self.log_level,
            format="%(asctime)s %(levelname)-5s %(filename)s:%(lineno)d: %(message)s",
            datefmt="%H:%M:%S",
        )

        self.lock = threading.RLock()
        self.radio = None
        self.audio_cond = threading.Condition()
        self.audio_buffer = collections.deque()
        self.audio_buffering = True
        self.audio_stop = False
        self.audio_overruns = 0
        self.audio_underruns = 0
        self.audio_thread = threading.Thread(target=self.audio_worker, daemon=True)
        self.lot_queue = queue.Queue(maxsize=64)
        self.lot_thread = threading.Thread(target=self.lot_worker, daemon=True)
        self.playing = False

        # Tuning & settings
        self.frequency = 88.1
        self.stream = 1
        self.gain = 0.0
        self.auto_gain = True
        self.ppm_error = 0
        self.rtl_device = 0

        # Window geometry
        self.main_window_pos = (40, 40)
        self.main_window_size = (400, 620)
        self.has_saved_window_pos = False
        self._applied_window_opacity = {}

        # Playback state
        self.image_changed = False
        self.xhdr_changed = False
        self.last_image = ""
        self.last_xhdr = ""
        self.station_str = ""
        self.stream_num = 0
        self.bookmarks = []
        self.station_logos = {}
        self.bookmarked = False
        self.selected_bookmark = None
        self.editing_bookmark = None
        self.edit_name_buf = ""
        self.focus_edit_bookmark = False
        self.active_tab = 0

        # Map data
        self.weather_maps = []
        self.traffic_map = Image.new("RGB", (600, 600), "white")
        self.map_tiles = [[0, 0, 0], [0, 0, 0], [0, 0, 0]]
        self.map_data = {
            "map_mode": 1,
            "weather_time": 0,
            "weather_pos": [0, 0, 0, 0],
            "weather_now": "",
            "weather_id": "",
            "viewer_config": {
                "mode": 1,
                "animate": False,
                "scale": True,
                "window_pos": [678, 64],
                "window_size": [782, 632],
                "animation_speed": 0.5,
            },
        }

        # Map viewer & dialog state
        self.show_map_viewer = False
        self.focus_map_viewer = False
        self.show_track_log = False
        self.focus_track_log = False
        self.track_log_config = {
            "window_pos": [460, 64],
            "window_size": [600, 460],
            "retention_hours": play_log.DEFAULT_RETENTION_HOURS,
            "view_mode": "timeline",
        }
        self.show_spectrum = False
        self.focus_spectrum = False
        self.spectrum_config = {
            "window_pos": [460, 64],
            "window_size": [780, 520],
            "smoothing_enabled": False,
            "smoothing_alpha": spectrum.DEFAULT_SMOOTHING_ALPHA,
        }
        self.spectrum_tap = spectrum.SpectrumTap(spectrum.SAMPLE_RATE_SPS)
        self.spectrum_snapshot = spectrum.SpectrumSnapshot()
        self.spectrum_texture = None
        self.spectrum_last_drawn_generation = -1
        self.play_log = play_log.PlayLog(retention_hours=play_log.DEFAULT_RETENTION_HOURS)
        self.play_log_dirty = False
        self.track_log_export_dialog = None
        self.track_log_status = ""
        self.track_log_status_time = 0.0
        self.open_about_modal = False
        self.error_message = ""
        self.open_error_modal = False

        # Texture & dirty flags (GUI thread only)
        self.cover_texture = None
        self.cover_source_image = None
        self.cover_texture_size = None
        self.cover_texture_clear = False
        self.pending_cover_path = ""
        self.map_thumb_texture = None
        self.map_thumb_source_image = None
        self.map_thumb_texture_size = None
        self.map_thumb_dirty = True
        self.viewer_texture = None
        self.viewer_dirty = True
        self.viewer_cache = {}
        self.viewer_cache_scale = None
        self.viewer_cache_weather_id = ""
        self.map_index = 0
        self.last_anim_time = time.monotonic()

        self.icon_weather_texture = None
        self.logo_texture = None
        self.radar_key_texture = None
        self.static_textures_loaded = False

        self.aas_dir = None
        self.map_dir = None

        self.init_stream_info()
        self.load_settings()
        self.spectrum_tap.set_center_freq_hz(float(self.frequency) * 1e6)
        self.apply_spectrum_smoothing()
        self.process_weather_maps()
        self.audio_thread.start()
        self.lot_thread.start()

    def init_stream_info(self):
        with self.lock:
            self.stream_info = {
                "callsign": "",
                "slogan": "",
                "title": "",
                "album": "",
                "artist": "",
                "cover": "",
                "logo": "",
                "bitrate": 0.0,
                "mer": [0.0, 0.0],
                "ber": [0.0, 0.0, 0.0, 0.0],
                "gain": 0.0,
            }
            self.streams = [{}, {}, {}, {}]
            self.traffic_port = -1
            self.weather_port = -1
            self.last_image = ""
            self.last_xhdr = ""
            self.xhdr_changed = False
            self.pending_cover_path = ""
            self.cover_texture_clear = True

    def load_settings(self):
        try:
            with open("station_logos.json", mode="r") as file:
                self.station_logos = json.load(file)
        except (OSError, json.decoder.JSONDecodeError):
            logging.warning("Unable to load station logo database")

        try:
            with open("config.json", mode="r") as file:
                config = json.load(file)

                if "map_data" in config and isinstance(config["map_data"], dict):
                    loaded_map = config["map_data"]
                    viewer_cfg = loaded_map.get("viewer_config", {})
                    self.map_data.update({k: v for k, v in loaded_map.items() if k != "viewer_config"})
                    if isinstance(viewer_cfg, dict):
                        self.map_data["viewer_config"].update(viewer_cfg)

                if "width" in config and "height" in config:
                    self.main_window_size = (max(320, int(config["width"])), max(400, int(config["height"])))
                if "window_x" in config and "window_y" in config:
                    self.main_window_pos = (int(config["window_x"]), int(config["window_y"]))
                    self.has_saved_window_pos = True

                self.frequency = round(float(config.get("frequency", self.frequency)), 1)
                self.stream = max(1, min(4, int(config.get("stream", self.stream))))
                self.stream_num = self.stream - 1
                self.gain = float(config.get("gain", self.gain))
                self.auto_gain = bool(config.get("auto_gain", self.auto_gain))
                self.ppm_error = int(config.get("ppm_error", self.ppm_error))
                self.rtl_device = int(config.get("rtl", self.rtl_device))
                self.bookmarks = list(config.get("bookmarks", []))

                if "track_log_config" in config and isinstance(config["track_log_config"], dict):
                    loaded_tl = config["track_log_config"]
                    pos = loaded_tl.get("window_pos")
                    if isinstance(pos, list) and len(pos) == 2:
                        self.track_log_config["window_pos"] = [int(pos[0]), int(pos[1])]
                    sz = loaded_tl.get("window_size")
                    if isinstance(sz, list) and len(sz) == 2:
                        self.track_log_config["window_size"] = [max(360, int(sz[0])), max(240, int(sz[1]))]
                    if "retention_hours" in loaded_tl:
                        self.track_log_config["retention_hours"] = play_log.clamp_retention(loaded_tl["retention_hours"])
                    if loaded_tl.get("view_mode") in ("timeline", "top_played"):
                        self.track_log_config["view_mode"] = loaded_tl["view_mode"]

                if "spectrum_config" in config and isinstance(config["spectrum_config"], dict):
                    loaded_sp = config["spectrum_config"]
                    pos = loaded_sp.get("window_pos")
                    if isinstance(pos, list) and len(pos) == 2:
                        self.spectrum_config["window_pos"] = [int(pos[0]), int(pos[1])]
                    sz = loaded_sp.get("window_size")
                    if isinstance(sz, list) and len(sz) == 2:
                        self.spectrum_config["window_size"] = [max(360, int(sz[0])), max(240, int(sz[1]))]
                    if "smoothing_enabled" in loaded_sp:
                        self.spectrum_config["smoothing_enabled"] = bool(loaded_sp["smoothing_enabled"])
                    if "smoothing_alpha" in loaded_sp:
                        alpha = float(loaded_sp["smoothing_alpha"])
                        snapped = round(max(0.1, min(1.0, alpha)) * 10.0) / 10.0
                        self.spectrum_config["smoothing_alpha"] = max(0.1, min(1.0, snapped))
        except (OSError, json.decoder.JSONDecodeError, ValueError, TypeError):
            logging.warning("Unable to load config")

        self.play_log = play_log.PlayLog.load(
            play_log.PlayLog.DEFAULT_FILENAME,
            retention_hours=self.track_log_config["retention_hours"],
        )

        base_dir = os.path.dirname(os.path.abspath(__file__))
        self.aas_dir = os.path.join(base_dir, "aas")
        if not os.path.isdir(self.aas_dir):
            try:
                os.mkdir(self.aas_dir)
            except OSError:
                logging.error("Unable to create AAS directory")
                self.aas_dir = None

        self.map_dir = os.path.join(base_dir, "map")
        if not os.path.isdir(self.map_dir):
            try:
                os.mkdir(self.map_dir)
            except OSError:
                logging.error("Unable to create map directory")
                self.map_dir = None

    def display_logo(self):
        with self.lock:
            logo_name = ""
            if self.station_str in self.station_logos:
                logo_name = self.station_logos[self.station_str][self.stream_num]
            elif str(self.frequency) in self.station_logos:
                logo_name = self.station_logos[str(self.frequency)][self.stream_num]
            else:
                self.station_logos[self.station_str] = ["", "", "", ""]

            if logo_name and self.aas_dir is not None:
                logo_path = os.path.join(self.aas_dir, logo_name)
                if os.path.isfile(logo_path):
                    self.stream_info["logo"] = logo_name
                    self.pending_cover_path = logo_path
                    self.last_image = logo_name
                    return

            self.pending_cover_path = ""
            self.last_image = ""
            self.cover_texture_clear = True

    def update_bookmarked_state(self):
        station_id = pack_station_id(self.frequency, self.stream)
        self.bookmarked = any(b[2] == station_id for b in self.bookmarks)

    def start_playback(self):
        if self.playing:
            return

        self.clear_audio_buffer()
        self.playing = True
        self.spectrum_tap.set_center_freq_hz(float(self.frequency) * 1e6)
        with self.lock:
            self.last_xhdr = ""
            self.station_str = f"{self.frequency:.1f}"
            self.stream_num = int(self.stream) - 1

        try:
            self.play()
        except Exception as exc:
            logging.error("Playback failed: %s", exc)
            if self.radio is not None:
                try:
                    self.radio.close()
                except Exception:
                    pass
                self.radio = None
            self.playing = False
            self.clear_audio_buffer()
            self.error_message = str(exc)
            self.open_error_modal = True
            return

        self.display_logo()
        self.update_bookmarked_state()

    def stop_playback(self):
        if not self.playing:
            return

        self.playing = False
        if self.radio:
            try:
                self.radio.stop()
                self.radio.close()
            except Exception as exc:
                logging.warning("Error stopping radio: %s", exc)
            self.radio = None

        self.clear_audio_buffer()
        self.init_stream_info()
        self.bookmarked = False

    def play(self):
        self.radio = nrsc5.NRSC5(lambda evt_type, evt: self.callback(evt_type, evt))
        self.radio.open(int(self.rtl_device))
        self.radio.set_auto_gain(self.auto_gain)
        self.radio.set_freq_correction(int(self.ppm_error))

        if not self.auto_gain:
            with self.lock:
                self.stream_info["gain"] = float(self.gain)
            self.radio.set_gain(float(self.gain))

        self.radio.set_frequency(float(self.frequency) * 1e6)
        self.radio.start()

    def on_stream_changed(self):
        with self.lock:
            self.last_xhdr = ""
            self.xhdr_changed = False
            self.stream_info["title"] = ""
            self.stream_info["album"] = ""
            self.stream_info["artist"] = ""
            self.stream_info["cover"] = ""
            self.stream_info["logo"] = ""
            self.stream_info["bitrate"] = 0.0
            self.stream_num = int(self.stream) - 1
        self.clear_audio_buffer()
        if self.playing:
            self.display_logo()
            self.update_bookmarked_state()

    def add_bookmark(self):
        station_id = pack_station_id(self.frequency, self.stream)
        with self.lock:
            callsign = self.stream_info["callsign"]
        bookmark = [
            f"{self.frequency:4.1f}-{self.stream:1d}",
            callsign,
            station_id,
        ]
        self.bookmarks.append(bookmark)
        self.bookmarked = True

    def delete_bookmark(self, station_id=None):
        if station_id is None:
            if self.active_tab != 3:
                station_id = pack_station_id(self.frequency, self.stream)
            else:
                station_id = self.selected_bookmark

        if station_id is None:
            return

        for i, bm in enumerate(self.bookmarks):
            if bm[2] == station_id:
                self.bookmarks.pop(i)
                break

        if self.selected_bookmark == station_id:
            self.selected_bookmark = None
        if self.editing_bookmark == station_id:
            self.editing_bookmark = None

        if self.playing:
            self.update_bookmarked_state()

    def play_bookmark(self, station_id):
        self.frequency = round(float(int(station_id / 10) / 10.0), 1)
        self.stream = int(station_id % 10)
        if self.playing:
            self.stop_playback()
        self.start_playback()

    def process_traffic_map(self, filename, data):
        regex = re.compile(r"^TMT_.*_([1-3])_([1-3])_(\d{8}_\d{4}).*$")
        match = regex.match(filename)

        if match:
            tile_x = int(match.group(1)) - 1
            tile_y = int(match.group(2)) - 1
            utc_time = datetime.strptime(match.group(3), "%Y%m%d_%H%M").replace(tzinfo=timezone.utc)
            timestamp = int(utc_time.timestamp())

            if self.map_tiles[tile_x][tile_y] == timestamp:
                return

            logging.debug("Got traffic map tile: %s, %s", tile_x, tile_y)

            self.map_tiles[tile_x][tile_y] = timestamp
            with Image.open(io.BytesIO(data)) as tile_img:
                self.traffic_map.paste(tile_img, (tile_y * 200, tile_x * 200))

            if self.check_tiles(timestamp):
                logging.debug("Got complete traffic map")
                self.traffic_map.save(os.path.join("map", "traffic_map.png"))
                with self.lock:
                    if self.map_data["map_mode"] == 0:
                        self.map_thumb_dirty = True
                    if self.map_data["viewer_config"]["mode"] == 0:
                        self.viewer_dirty = True

    def process_weather_overlay(self, filename, data):
        regex = re.compile(r"^DWRO_(.*)_.*_(\d{8}_\d{4}).*$")
        match = regex.match(filename)

        if match:
            utc_time = datetime.strptime(match.group(2), "%Y%m%d_%H%M").replace(tzinfo=timezone.utc)
            timestamp = int(utc_time.timestamp())
            with self.lock:
                map_id = self.map_data["weather_id"]
                weather_pos = list(self.map_data["weather_pos"])
                prev_time = self.map_data["weather_time"]

            if match.group(1) != map_id:
                logging.error("Received weather overlay with the wrong ID: %s", match.group(1))
                return

            if prev_time == timestamp:
                return

            logging.debug("Got weather overlay")

            with self.lock:
                self.map_data["weather_time"] = timestamp
            weather_map_path = os.path.join("map", f"weather_map_{map_id}_{timestamp}.png")

            try:
                map_path = os.path.join("map", "base_map_" + map_id + ".png")
                if not os.path.isfile(map_path):
                    self.make_base_map(map_id, weather_pos)

                with Image.open(map_path) as base_img:
                    img_map = base_img.convert("RGBA")
                timestamp_pos = (img_map.size[0] - 235, img_map.size[1] - 29)
                img_ts = self.make_timestamp(utc_time.astimezone(), img_map.size, timestamp_pos)
                with Image.open(io.BytesIO(data)) as radar_src:
                    img_radar = radar_src.convert("RGBA").resize(img_map.size, Image.Resampling.LANCZOS)
                img_map = Image.alpha_composite(img_map, img_radar)
                img_map = Image.alpha_composite(img_map, img_ts)
                img_map.save(weather_map_path)

                with self.lock:
                    self.map_data["weather_now"] = weather_map_path
                self.process_weather_maps()
                with self.lock:
                    if self.map_data["map_mode"] == 1:
                        self.map_thumb_dirty = True
                    if self.map_data["viewer_config"]["mode"] == 1:
                        self.viewer_dirty = True
                        self.map_index = max(0, len(self.weather_maps) - 1)
            except OSError:
                logging.error("Error creating weather map")
                with self.lock:
                    self.map_data["weather_time"] = 0

    def process_weather_info(self, data):
        weather_id = None
        weather_pos = None

        for line in data.decode(errors="replace").split("\n"):
            if "DWR_Area_ID=" in line:
                regex = re.compile(r'^DWR_Area_ID="(.+)"$')
                match = regex.match(line)
                if match:
                    weather_id = match.group(1)
            elif "Coordinates=" in line:
                regex = re.compile(r"^Coordinates=.*\((.*),(.*)\).*\((.*),(.*)\).*$")
                match = regex.match(line)
                if match:
                    weather_pos = [float(match.group(i)) for i in range(1, 5)]

        if weather_id is not None and weather_pos is not None:
            with self.lock:
                changed = (
                    self.map_data["weather_id"] != weather_id
                    or self.map_data["weather_pos"] != weather_pos
                )
                if changed:
                    logging.debug("Got position: (%s, %s) (%s, %s)", *weather_pos)
                    self.map_data["weather_id"] = weather_id
                    self.map_data["weather_pos"] = weather_pos
                    self.weather_maps = []

            if changed:
                self.make_base_map(weather_id, weather_pos)
                self.process_weather_maps()

    def process_weather_maps(self):
        number_of_maps = 0
        regex = re.compile(r"^weather_map_([a-zA-Z0-9]+)_([0-9]+)\.png$")
        now = time.time()
        files = glob.glob(os.path.join("map", "weather_map_") + "*.png")
        files.sort()

        with self.lock:
            current_id = self.map_data["weather_id"]

        for file in files:
            match = regex.match(os.path.basename(file))
            if match:
                map_id = match.group(1)
                timestamp = int(match.group(2))

                if now - timestamp > 60 * 60 * 12:
                    try:
                        with self.lock:
                            if file in self.weather_maps:
                                self.weather_maps.remove(file)
                        os.remove(file)
                        logging.debug("Deleted old weather map: %s", file)
                    except OSError:
                        logging.error("Failed to delete old weather map: %s", file)
                elif map_id == current_id:
                    with self.lock:
                        if file not in self.weather_maps:
                            self.weather_maps.append(file)
                    number_of_maps += 1

        logging.debug("Found %s weather maps", number_of_maps)

    @staticmethod
    def map_image_coordinates(lat_degrees, lon_degrees):
        """convert latitude & longitude to x & y coordinates in the map"""
        first_tile_x, first_tile_y = 35, 84
        zoom_level = 8
        tile_size = 256

        map_x = (1 + math.radians(lon_degrees) / math.pi) / 2
        map_y = (1 - math.asinh(math.tan(math.radians(lat_degrees))) / math.pi) / 2
        tile_x = map_x * (2 ** zoom_level) - first_tile_x
        tile_y = map_y * (2 ** zoom_level) - first_tile_y
        return int(round(tile_x * tile_size)), int(round(tile_y * tile_size))

    def make_base_map(self, map_id, pos):
        """crop the map to the area needed for weather radar"""
        map_path = os.path.join("map", "base_map_" + map_id + ".png")
        if os.path.isfile(self.MAP_FILE):
            if not os.path.isfile(map_path):
                logging.debug("Creating new map: %s", map_path)
                map_upper_left = self.map_image_coordinates(pos[0], pos[1])
                map_lower_right = self.map_image_coordinates(pos[2], pos[3])
                with Image.open(self.MAP_FILE) as full_map:
                    map_img = full_map.crop(map_upper_left + map_lower_right)
                    map_img.save(map_path)
                logging.debug("Finished creating map")
        else:
            logging.error("Map file not found: %s", self.MAP_FILE)
            ul = self.map_image_coordinates(pos[0], pos[1])
            lr = self.map_image_coordinates(pos[2], pos[3])
            w = max(1, abs(lr[0] - ul[0]))
            h = max(1, abs(lr[1] - ul[1]))
            map_img = Image.new("RGBA", (w, h), "white")
            map_img.save(map_path)

    def check_tiles(self, timestamp):
        for i in range(3):
            for j in range(3):
                if self.map_tiles[i][j] != timestamp:
                    return False
        return True

    @staticmethod
    def make_timestamp(local_time, size, pos):
        pos_x, pos_y = pos
        text = datetime.strftime(local_time, "%Y-%m-%d %H:%M")
        img_ts = Image.new("RGBA", size, (0, 0, 0, 0))
        draw = ImageDraw.Draw(img_ts)
        font = ImageFont.truetype("DejaVuSansMono.ttf", 24)
        draw.rectangle((pos_x, pos_y, pos_x + 231, pos_y + 25), outline="black", fill=(128, 128, 128, 96))
        draw.text((pos_x + 3, pos_y), text, fill="black", font=font)
        return img_ts

    def clear_audio_buffer(self):
        with self.audio_cond:
            self.audio_buffer.clear()
            self.audio_buffering = True
            self.audio_cond.notify_all()

    def enqueue_audio(self, data):
        with self.audio_cond:
            if self.audio_stop:
                return
            if len(self.audio_buffer) >= self.AUDIO_BUFFER_MAX_FRAMES:
                self.audio_buffer.popleft()
                self.audio_overruns += 1
                if self.audio_overruns == 1 or self.audio_overruns % 50 == 0:
                    logging.debug("Audio buffer overrun (dropped oldest frame, total=%d)", self.audio_overruns)
            self.audio_buffer.append(data)
            self.audio_cond.notify()

    def audio_worker(self):
        audio = pyaudio.PyAudio()
        try:
            index = audio.get_default_output_device_info()["index"]
            stream = audio.open(
                format=pyaudio.paInt16,
                channels=2,
                rate=self.AUDIO_SAMPLE_RATE,
                frames_per_buffer=self.AUDIO_FRAMES_PER_BUFFER,
                output_device_index=index,
                output=True,
            )
        except OSError:
            logging.warning("No audio output device available")
            stream = None

        while True:
            with self.audio_cond:
                while True:
                    if self.audio_stop:
                        samples = None
                        break
                    if self.audio_buffering:
                        if len(self.audio_buffer) >= self.AUDIO_PREBUFFER_FRAMES:
                            self.audio_buffering = False
                            samples = self.audio_buffer.popleft()
                            break
                    elif self.audio_buffer:
                        samples = self.audio_buffer.popleft()
                        break
                    else:
                        self.audio_buffering = True
                        self.audio_underruns += 1
                        if self.audio_underruns == 1 or self.audio_underruns % 50 == 0:
                            logging.debug("Audio buffer underrun (re-buffering, total=%d)", self.audio_underruns)
                    self.audio_cond.wait()

            if samples is None:
                break

            if stream:
                try:
                    stream.write(samples)
                except OSError as exc:
                    logging.warning("Audio output error: %s", exc)

        if stream:
            stream.stop_stream()
            stream.close()
        audio.terminate()

    def lot_worker(self):
        while True:
            item = self.lot_queue.get()
            if item is None:
                self.lot_queue.task_done()
                break
            try:
                port, name, data, traffic_port, weather_port, streams_snapshot, station_str = item
                self._process_lot_event(port, name, data, traffic_port, weather_port, streams_snapshot, station_str)
            except Exception as exc:
                logging.error("Error processing LOT event: %s", exc)
            finally:
                self.lot_queue.task_done()

    def _process_lot_event(self, port, name, data, traffic_port, weather_port, streams_snapshot, station_str):
        if self.map_dir is not None:
            if port == traffic_port and name.startswith("TMT_"):
                self.process_traffic_map(name, data)
            elif port == weather_port:
                if name.startswith("DWRO_"):
                    self.process_weather_overlay(name, data)
                elif name.startswith("DWRI_"):
                    self.process_weather_info(data)

        if self.aas_dir is not None:
            path = os.path.join(self.aas_dir, name)
            for i, stream in enumerate(streams_snapshot):
                if port == stream.get("image"):
                    logging.debug("Got album cover: %s", name)
                    with open(path, "wb") as file:
                        file.write(data)
                    with self.lock:
                        if self.playing and self.station_str == station_str and i == self.stream_num:
                            self.stream_info["cover"] = name
                elif port == stream.get("logo"):
                    logging.debug("Got station logo: %s", name)
                    with open(path, "wb") as file:
                        file.write(data)
                    with self.lock:
                        self.station_logos.setdefault(station_str, ["", "", "", ""])
                        self.station_logos[station_str][i] = name
                        if self.playing and self.station_str == station_str and i == self.stream_num:
                            self.stream_info["logo"] = name

    def update_bitrate(self, bits):
        kbps = bits * self.AUDIO_SAMPLE_RATE / self.AUDIO_SAMPLES_PER_FRAME / 1000
        if self.stream_info["bitrate"] == 0:
            self.stream_info["bitrate"] = kbps
        else:
            self.stream_info["bitrate"] = 0.99 * self.stream_info["bitrate"] + 0.01 * kbps

    def update_ber(self, cber):
        ber = self.stream_info["ber"]
        if ber[0] == ber[1] == ber[2] == ber[3] == 0:
            ber[0] = cber
            ber[1] = cber
            ber[2] = cber
            ber[3] = cber
        else:
            ber[0] = cber
            ber[1] = 0.9 * ber[1] + 0.1 * cber
            if cber < ber[2]:
                ber[2] = cber
            if cber > ber[3]:
                ber[3] = cber

    def callback(self, evt_type, evt):
        if evt_type == nrsc5.EventType.LOST_DEVICE:
            logging.warning("Lost RTL-SDR device")
        elif evt_type == nrsc5.EventType.IQ:
            if self.playing:
                self.spectrum_tap.feed(evt.data)
        elif evt_type == nrsc5.EventType.SYNC:
            if self.radio:
                gain = self.radio.get_gain()
                with self.lock:
                    self.stream_info["gain"] = gain
        elif evt_type == nrsc5.EventType.LOST_SYNC:
            pass
        elif evt_type == nrsc5.EventType.MER:
            with self.lock:
                self.stream_info["mer"] = [evt.lower, evt.upper]
        elif evt_type == nrsc5.EventType.BER:
            with self.lock:
                self.update_ber(evt.cber)
        elif evt_type == nrsc5.EventType.HDC:
            with self.lock:
                if evt.program == self.stream_num:
                    self.update_bitrate(len(evt.data) * 8)
        elif evt_type == nrsc5.EventType.AUDIO:
            if self.playing and evt.program == self.stream_num:
                self.enqueue_audio(evt.data)
        elif evt_type == nrsc5.EventType.ID3:
            with self.lock:
                if evt.program == self.stream_num:
                    if evt.title:
                        self.stream_info["title"] = evt.title
                    if evt.artist:
                        self.stream_info["artist"] = evt.artist
                    if evt.album:
                        self.stream_info["album"] = evt.album
                    if evt.xhdr and evt.xhdr.param != self.last_xhdr:
                        self.last_xhdr = evt.xhdr.param
                        self.xhdr_changed = True
                        logging.debug("XHDR changed: %s", evt.xhdr.param)
                if self.playing and 0 <= evt.program < 4:
                    title = (evt.title or "").strip()
                    artist = (evt.artist or "").strip()
                    album = (evt.album or "").strip()
                    if title and artist:
                        if self.play_log.try_push(
                            play_log.now_millis(),
                            title,
                            artist,
                            self.frequency,
                            evt.program + 1,
                            album=album,
                            call_sign=self.stream_info["callsign"],
                            slogan=self.stream_info["slogan"],
                        ):
                            self.play_log_dirty = True
        elif evt_type == nrsc5.EventType.SIG:
            with self.lock:
                for service in evt:
                    if service.type == nrsc5.ServiceType.AUDIO and 1 <= service.number <= len(self.streams):
                        for component in service.components:
                            if component.type == nrsc5.ComponentType.DATA:
                                if component.data.mime == nrsc5.MIMEType.PRIMARY_IMAGE:
                                    self.streams[service.number - 1]["image"] = component.data.port
                                elif component.data.mime == nrsc5.MIMEType.STATION_LOGO:
                                    self.streams[service.number - 1]["logo"] = component.data.port
                    elif service.type == nrsc5.ServiceType.DATA:
                        for component in service.components:
                            if component.type == nrsc5.ComponentType.DATA:
                                if component.data.mime == nrsc5.MIMEType.TTN_STM_TRAFFIC:
                                    self.traffic_port = component.data.port
                                elif component.data.mime == nrsc5.MIMEType.TTN_STM_WEATHER:
                                    self.weather_port = component.data.port
        elif evt_type == nrsc5.EventType.LOT:
            logging.debug("LOT port=%s", evt.port)

            with self.lock:
                job = (
                    evt.port,
                    evt.name,
                    evt.data,
                    self.traffic_port,
                    self.weather_port,
                    [dict(s) for s in self.streams],
                    self.station_str,
                )
            try:
                self.lot_queue.put_nowait(job)
            except queue.Full:
                logging.warning("LOT queue full; dropping %s", evt.name)
        elif evt_type == nrsc5.EventType.SIS:
            with self.lock:
                if evt.name:
                    self.stream_info["callsign"] = evt.name
                if evt.slogan:
                    self.stream_info["slogan"] = evt.slogan

    # ------------------------------------------------------------------
    # Texture synchronization (GUI thread only)
    # ------------------------------------------------------------------

    def ensure_static_textures(self):
        if self.static_textures_loaded:
            return
        self.static_textures_loaded = True
        self.icon_weather_texture = load_texture_from_file("weather.png")
        self.logo_texture = load_texture_from_file("logo.png")
        self.radar_key_texture = load_texture_from_file("radar_key.png")

    def sync_dynamic_textures(self):
        with self.lock:
            pending_cover = self.pending_cover_path
            self.pending_cover_path = ""
            clear_cover = self.cover_texture_clear
            self.cover_texture_clear = False

            if self.playing and self.xhdr_changed:
                image_path = ""
                image = ""
                if self.last_xhdr == 0:
                    image = self.stream_info["cover"]
                    if image and self.aas_dir:
                        image_path = os.path.join(self.aas_dir, image)
                elif self.last_xhdr == 1:
                    image = self.stream_info["logo"]
                    if image and self.aas_dir:
                        image_path = os.path.join(self.aas_dir, image)
                    if not image_path or not os.path.isfile(image_path):
                        clear_cover = True

                if self.last_image != image and image_path and os.path.isfile(image_path):
                    self.xhdr_changed = False
                    self.last_image = image
                    pending_cover = image_path
                    clear_cover = False
                    logging.debug("Image changed: %s", image)

            map_thumb_dirty = self.map_thumb_dirty
            self.map_thumb_dirty = False
            map_mode = self.map_data["map_mode"]
            weather_now = self.map_data["weather_now"]

            viewer_dirty = self.viewer_dirty
            self.viewer_dirty = False
            viewer_cfg = dict(self.map_data["viewer_config"])
            weather_id = self.map_data["weather_id"]
            weather_maps = list(self.weather_maps)

        if clear_cover:
            self.cover_texture = None
            self.cover_source_image = None
            self.cover_texture_size = None
        if pending_cover:
            img = load_pil_image(pending_cover)
            if img is not None:
                self.cover_source_image = img
                self.cover_texture = None
                self.cover_texture_size = None

        if map_thumb_dirty:
            thumb_path = os.path.join("map", "traffic_map.png") if map_mode == 0 else weather_now
            self.map_thumb_source_image = load_pil_image(thumb_path)
            self.map_thumb_texture = None
            self.map_thumb_texture_size = None

        # Invalidate radar frame cache if scale or station area changed
        if self.viewer_cache_scale != viewer_cfg["scale"] or self.viewer_cache_weather_id != weather_id:
            self.viewer_cache.clear()
            self.viewer_cache_scale = viewer_cfg["scale"]
            self.viewer_cache_weather_id = weather_id
            viewer_dirty = True

        # Handle radar animation timing in Map Viewer
        if self.show_map_viewer and viewer_cfg["mode"] == 1 and viewer_cfg["animate"] and weather_maps:
            if self.map_index >= len(weather_maps):
                self.map_index = 0
                viewer_dirty = True
            now = time.monotonic()
            delay = 2.0 if self.map_index == len(weather_maps) - 1 else float(viewer_cfg["animation_speed"])
            if now - self.last_anim_time >= delay:
                self.last_anim_time = now
                self.map_index = (self.map_index + 1) % len(weather_maps)
                viewer_dirty = True

        if viewer_dirty:
            if viewer_cfg["mode"] == 0:
                self.viewer_texture = load_texture_from_file(os.path.join("map", "traffic_map.png"))
            else:
                if viewer_cfg["animate"] and weather_maps:
                    idx = max(0, min(self.map_index, len(weather_maps) - 1))
                    filename = weather_maps[idx]
                    resize = (600, 600) if viewer_cfg["scale"] else None
                    cache_key = (filename, resize)
                    tex = self.viewer_cache.get(cache_key)
                    if tex is None:
                        tex = load_texture_from_file(filename, resize)
                        if tex is not None:
                            if len(self.viewer_cache) >= 128:
                                self.viewer_cache.clear()
                            self.viewer_cache[cache_key] = tex
                    if tex is not None:
                        self.viewer_texture = tex
                    else:
                        with self.lock:
                            self.map_data["viewer_config"]["animate"] = False
                        self.map_index = 0
                        self.viewer_texture = None
                else:
                    resize = (600, 600) if viewer_cfg["scale"] else None
                    self.viewer_texture = load_texture_from_file(weather_now, resize)

    # ------------------------------------------------------------------
    # ImGui UI helpers
    # ------------------------------------------------------------------

    @staticmethod
    def spin_float(label, value, step, step_fast, min_val, max_val, fmt, wrap=False, width=130.0):
        imgui.set_next_item_width(width)
        changed, new_val = imgui.input_float(label, float(value), step, step_fast, fmt)
        result = float(value)
        committed = False
        if changed:
            if wrap and imgui.is_item_active():
                if new_val < min_val - 1e-4:
                    new_val = max_val
                elif new_val > max_val + 1e-4:
                    new_val = min_val
            new_val = max(min_val, min(max_val, float(new_val)))
            result = round(new_val, 2)
            committed = True
        elif imgui.is_item_deactivated_after_edit():
            result = round(max(min_val, min(max_val, result)), 2)
            committed = True
        return committed, result

    @staticmethod
    def spin_int(label, value, step, step_fast, min_val, max_val, width=110.0):
        imgui.set_next_item_width(width)
        changed, new_val = imgui.input_int(label, int(value), step, step_fast)
        result = int(value)
        committed = False
        if changed:
            result = max(min_val, min(max_val, int(new_val)))
            committed = True
        elif imgui.is_item_deactivated_after_edit():
            result = max(min_val, min(max_val, result))
            committed = True
        return committed, result

    def can_delete_bookmark(self):
        if self.active_tab != 3:
            return bool(self.playing and self.bookmarked)
        return self.selected_bookmark is not None

    def toggle_map_viewer(self):
        if self.show_map_viewer:
            self.show_map_viewer = False
            self.focus_map_viewer = False
        else:
            self.show_map_viewer = True
            self.viewer_dirty = True
            self.last_anim_time = time.monotonic()

    def toggle_track_log(self):
        if self.show_track_log:
            self.show_track_log = False
            self.focus_track_log = False
        else:
            self.show_track_log = True

    def apply_spectrum_smoothing(self):
        alpha = (
            self.spectrum_config["smoothing_alpha"]
            if self.spectrum_config.get("smoothing_enabled", False)
            else 1.0
        )
        self.spectrum_tap.set_smoothing_alpha(alpha)

    def toggle_spectrum(self):
        if self.show_spectrum:
            self.show_spectrum = False
            self.focus_spectrum = False
        else:
            self.show_spectrum = True

    def tune_from_spectrum(self, mhz):
        target = spectrum.snap_fm_tune_mhz(mhz)
        prev = round(float(self.frequency), 1)
        self.frequency = target
        if self.playing and target != prev:
            self.stop_playback()
            self.start_playback()

    # ------------------------------------------------------------------
    # Rendering
    # ------------------------------------------------------------------

    def render_toolbar(self):
        btn_h = imgui.get_frame_height() + 6.0
        btn_w = max(36.0, immapp.em_size(2.2))

        imgui.begin_disabled(self.playing)
        if imgui.button(f"{icons_fontawesome_6.ICON_FA_PLAY}##play", imgui.ImVec2(btn_w, btn_h)):
            self.start_playback()
        imgui.end_disabled()
        if imgui.is_item_hovered(imgui.HoveredFlags_.allow_when_disabled):
            show_tooltip("Play")

        imgui.same_line()
        imgui.begin_disabled(not self.playing)
        if imgui.button(f"{icons_fontawesome_6.ICON_FA_STOP}##stop", imgui.ImVec2(btn_w, btn_h)):
            self.stop_playback()
        imgui.end_disabled()
        if imgui.is_item_hovered(imgui.HoveredFlags_.allow_when_disabled):
            show_tooltip("Stop")

        imgui.same_line()
        imgui.text_disabled("|")
        imgui.same_line()

        imgui.begin_disabled(not self.playing or self.bookmarked)
        if imgui.button(f"{icons_fontawesome_6.ICON_FA_STAR}##bookmark", imgui.ImVec2(btn_w, btn_h)):
            self.add_bookmark()
        imgui.end_disabled()
        if imgui.is_item_hovered(imgui.HoveredFlags_.allow_when_disabled):
            show_tooltip("Bookmark Station")

        imgui.same_line()
        imgui.begin_disabled(not self.can_delete_bookmark())
        if imgui.button(f"{icons_fontawesome_6.ICON_FA_TRASH}##delete_bm", imgui.ImVec2(btn_w, btn_h)):
            self.delete_bookmark()
        imgui.end_disabled()
        if imgui.is_item_hovered(imgui.HoveredFlags_.allow_when_disabled):
            show_tooltip("Delete Bookmark")

        imgui.same_line()
        imgui.text_disabled("|")
        imgui.same_line()

        if self.icon_weather_texture is not None:
            icon_sz = max(16.0, btn_h - 8.0)
            if imgui.image_button("##btn_map", imgui.ImTextureRef(self.icon_weather_texture.texture_id()), imgui.ImVec2(icon_sz, icon_sz)):
                self.toggle_map_viewer()
        else:
            if imgui.button(f"{icons_fontawesome_6.ICON_FA_MAP}##btn_map", imgui.ImVec2(btn_w, btn_h)):
                self.toggle_map_viewer()
        if imgui.is_item_hovered():
            show_tooltip("Weather and Traffic Map Viewer")

        imgui.same_line()
        if imgui.button(f"{icons_fontawesome_6.ICON_FA_CLOCK_ROTATE_LEFT}##btn_track_log", imgui.ImVec2(btn_w, btn_h)):
            self.toggle_track_log()
        if imgui.is_item_hovered():
            show_tooltip("Recently Played Tracks")

        imgui.same_line()
        if imgui.button(f"{icons_fontawesome_6.ICON_FA_CHART_AREA}##btn_spectrum", imgui.ImVec2(btn_w, btn_h)):
            self.toggle_spectrum()
        if imgui.is_item_hovered():
            show_tooltip("Spectrogram and Waterfall")

        imgui.same_line()
        if imgui.button(f"{icons_fontawesome_6.ICON_FA_CIRCLE_INFO}##about", imgui.ImVec2(btn_w, btn_h)):
            self.open_about_modal = True
        if imgui.is_item_hovered():
            show_tooltip("About")

        imgui.separator()

    def render_tuning_bar(self):
        imgui.align_text_to_frame_padding()
        imgui.text("Frequency")
        imgui.same_line()
        imgui.begin_disabled(self.playing)
        committed, val = self.spin_float("##freq", self.frequency, 0.2, 1.0, 88.1, 107.9, "%.1f", wrap=True, width=immapp.em_size(7.8))
        self.frequency = round(val, 1) if committed else val
        imgui.end_disabled()

        imgui.same_line(spacing=immapp.em_size(1.0))
        imgui.align_text_to_frame_padding()
        imgui.text("Stream")
        imgui.same_line()
        committed_s, new_stream = self.spin_int("##stream", self.stream, 1, 1, 1, 4, width=immapp.em_size(6.2))
        if committed_s and new_stream != self.stream:
            self.stream = new_stream
            self.on_stream_changed()

    def _render_scaled_image(self, src_attr, tex_attr, size_attr, max_w, max_h, empty_msg):
        cur = imgui.get_cursor_pos()
        src_img = getattr(self, src_attr, None)
        tex = getattr(self, tex_attr, None)
        if src_img is not None:
            tex_w, tex_h = float(src_img.width), float(src_img.height)
            draw_w, draw_h = compute_fit_size(tex_w, tex_h, max_w, max_h, allow_upscale=True)
            io = imgui.get_io()
            fb_x = max(1.0, float(io.display_framebuffer_scale.x))
            fb_y = max(1.0, float(io.display_framebuffer_scale.y))
            target_px = (max(1, int(round(draw_w * fb_x))), max(1, int(round(draw_h * fb_y))))
            if tex is None or getattr(self, size_attr, None) != target_px:
                img = src_img if target_px == src_img.size else src_img.resize(target_px, Image.Resampling.LANCZOS)
                new_tex = load_texture_from_pil(img)
                if new_tex is not None:
                    setattr(self, tex_attr, new_tex)
                    setattr(self, size_attr, target_px)
                    tex = new_tex
        elif tex is not None:
            tex_w = float(getattr(tex, "width", 0) or 0)
            tex_h = float(getattr(tex, "height", 0) or 0)
            if tex_w <= 0.0 or tex_h <= 0.0:
                tex_w, tex_h = 1.0, 1.0
            draw_w, draw_h = compute_fit_size(tex_w, tex_h, max_w, max_h, allow_upscale=True)

        if tex is not None:
            offset_x = max(0.0, (max_w - draw_w) * 0.5)
            offset_y = max(0.0, (max_h - draw_h) * 0.5)
            imgui.set_cursor_pos(imgui.ImVec2(cur.x + offset_x, cur.y + offset_y))
            imgui.image(imgui.ImTextureRef(tex.texture_id()), imgui.ImVec2(draw_w, draw_h))
        else:
            sz = imgui.calc_text_size(empty_msg)
            imgui.set_cursor_pos(
                imgui.ImVec2(cur.x + max(0.0, (max_w - sz.x) * 0.5), cur.y + max(0.0, (max_h - sz.y) * 0.5))
            )
            imgui.text_disabled(empty_msg)

    def render_album_art_tab(self):
        avail = imgui.get_content_region_avail()
        self._render_scaled_image(
            "cover_source_image",
            "cover_texture",
            "cover_texture_size",
            avail.x,
            avail.y,
            "No Album Art",
        )

    def render_info_tab(self, info):
        ber = [info["ber"][i] * 100.0 for i in range(4)]

        if imgui.begin_table("station_info_tbl", 3, imgui.TableFlags_.sizing_stretch_prop):
            imgui.table_setup_column("Label", imgui.TableColumnFlags_.width_fixed, immapp.em_size(5.5))
            imgui.table_setup_column("Val1", imgui.TableColumnFlags_.width_stretch)
            imgui.table_setup_column("Val2", imgui.TableColumnFlags_.width_stretch)

            imgui.table_next_row()
            imgui.table_next_column()
            imgui.text("Name:")
            imgui.table_next_column()
            imgui.text(info["callsign"])

            imgui.table_next_row()
            imgui.table_next_column()
            imgui.text("Slogan:")
            imgui.table_next_column()
            slogan = info["slogan"]
            avail_w = imgui.get_content_region_avail().x + imgui.get_column_width(2)
            if slogan:
                text_sz = imgui.calc_text_size(slogan)
                if text_sz.x > avail_w and avail_w > 20:
                    # Truncate cleanly with ellipsis
                    clipped = slogan
                    while len(clipped) > 1 and imgui.calc_text_size(clipped + "...").x > avail_w:
                        clipped = clipped[:-1]
                    imgui.text(clipped + "...")
                else:
                    imgui.text(slogan)
                if imgui.is_item_hovered():
                    show_tooltip(slogan)

            imgui.table_next_row()
            imgui.table_next_column()
            imgui.text("Bit Rate:")
            imgui.table_next_column()
            imgui.text(f"{info['bitrate']:3.1f} kbps" if self.playing else "")
            if imgui.is_item_hovered():
                show_tooltip("Audio Bit Rate")

            imgui.end_table()

        imgui.spacing()
        imgui.separator()
        imgui.spacing()

        if imgui.begin_table("signal_info_tbl", 3, imgui.TableFlags_.sizing_stretch_same):
            imgui.table_setup_column("Label", imgui.TableColumnFlags_.width_fixed, immapp.em_size(5.5))
            imgui.table_setup_column("Col1", imgui.TableColumnFlags_.width_stretch)
            imgui.table_setup_column("Col2", imgui.TableColumnFlags_.width_stretch)

            imgui.table_next_row()
            imgui.table_next_column()
            imgui.text("MER:")
            imgui.table_next_column()
            imgui.text(f"{info['mer'][0]:1.2f} dB" if self.playing else "")
            if imgui.is_item_hovered():
                show_tooltip("Modulation Error Ratio (Lower)")
            imgui.table_next_column()
            imgui.text(f"{info['mer'][1]:1.2f} dB" if self.playing else "")
            if imgui.is_item_hovered():
                show_tooltip("Modulation Error Ratio (Upper)")

            imgui.table_next_row()
            imgui.table_next_column()
            imgui.text("BER:")
            imgui.table_next_column()
            imgui.text(f"{ber[0]:1.3f}% (Now)" if self.playing else "")
            if imgui.is_item_hovered():
                show_tooltip("Bit Error Rate")
            imgui.table_next_column()
            imgui.text(f"{ber[1]:1.3f}% (Avg)" if self.playing else "")
            if imgui.is_item_hovered():
                show_tooltip("Bit Error Rate (Average)")

            imgui.table_next_row()
            imgui.table_next_column()
            imgui.text("")
            imgui.table_next_column()
            imgui.text(f"{ber[2]:1.3f}% (Min)" if self.playing else "")
            if imgui.is_item_hovered():
                show_tooltip("Bit Error Rate (Minimum)")
            imgui.table_next_column()
            imgui.text(f"{ber[3]:1.3f}% (Max)" if self.playing else "")
            if imgui.is_item_hovered():
                show_tooltip("Bit Error Rate (Maximum)")

            imgui.end_table()

    def render_settings_tab(self, info):
        if imgui.begin_table("settings_tbl", 3, imgui.TableFlags_.sizing_fixed_fit):
            imgui.table_setup_column("Label", imgui.TableColumnFlags_.width_fixed, immapp.em_size(6.0))
            imgui.table_setup_column("Input", imgui.TableColumnFlags_.width_fixed, immapp.em_size(8.0))
            imgui.table_setup_column("Extra", imgui.TableColumnFlags_.width_stretch)

            # Gain
            imgui.table_next_row()
            imgui.table_next_column()
            imgui.align_text_to_frame_padding()
            imgui.text("Gain")
            imgui.table_next_column()
            display_gain = info["gain"] if (self.playing and self.auto_gain) else self.gain
            imgui.begin_disabled(self.playing or self.auto_gain)
            _, new_gain = self.spin_float("##gain", display_gain, 0.1, 1.0, 0.0, 49.6, "%.1f", width=immapp.em_size(7.5))
            if not (self.playing or self.auto_gain):
                self.gain = new_gain
            imgui.end_disabled()
            if imgui.is_item_hovered(imgui.HoveredFlags_.allow_when_disabled):
                show_tooltip("RF Gain (dBm)")

            imgui.table_next_column()
            imgui.begin_disabled(self.playing)
            _, self.auto_gain = imgui.checkbox("Auto", self.auto_gain)
            imgui.end_disabled()
            if imgui.is_item_hovered(imgui.HoveredFlags_.allow_when_disabled):
                show_tooltip("Automatic Gain")

            # PPM Error
            imgui.table_next_row()
            imgui.table_next_column()
            imgui.align_text_to_frame_padding()
            imgui.text("PPM Error")
            imgui.table_next_column()
            imgui.begin_disabled(self.playing)
            _, self.ppm_error = self.spin_int("##ppm", self.ppm_error, 1, 10, -1000, 1000, width=immapp.em_size(7.5))
            imgui.end_disabled()
            if imgui.is_item_hovered(imgui.HoveredFlags_.allow_when_disabled):
                show_tooltip("Crystal Error Correction (PPM)")
            imgui.table_next_column()
            imgui.align_text_to_frame_padding()
            imgui.text("PPM")

            # RTL Device
            imgui.table_next_row()
            imgui.table_next_column()
            imgui.align_text_to_frame_padding()
            imgui.text("RTL Device")
            imgui.table_next_column()
            imgui.begin_disabled(self.playing)
            _, self.rtl_device = self.spin_int("##rtl", self.rtl_device, 1, 16, 0, 255, width=immapp.em_size(7.5))
            imgui.end_disabled()
            if imgui.is_item_hovered(imgui.HoveredFlags_.allow_when_disabled):
                show_tooltip("RTL-SDR Device Number (Default = 0)")

            imgui.end_table()

    def render_bookmarks_tab(self):
        table_flags = (
            imgui.TableFlags_.sortable
            | imgui.TableFlags_.row_bg
            | imgui.TableFlags_.borders_inner_v
            | imgui.TableFlags_.borders_outer
            | imgui.TableFlags_.scroll_y
            | imgui.TableFlags_.resizable
        )
        if imgui.begin_table("bookmarks_table", 2, table_flags):
            imgui.table_setup_scroll_freeze(0, 1)
            imgui.table_setup_column("Station", imgui.TableColumnFlags_.default_sort | imgui.TableColumnFlags_.width_fixed, immapp.em_size(5.5))
            imgui.table_setup_column("Name", imgui.TableColumnFlags_.width_stretch)
            imgui.table_headers_row()

            sort_specs = imgui.table_get_sort_specs()
            if sort_specs and sort_specs.specs_dirty:
                if sort_specs.specs_count > 0:
                    spec = sort_specs.get_specs(0)
                    reverse = spec.sort_direction == imgui.SortDirection.descending
                    if spec.column_index == 0:
                        self.bookmarks.sort(key=lambda b: b[2], reverse=reverse)
                    elif spec.column_index == 1:
                        self.bookmarks.sort(key=lambda b: b[1].lower(), reverse=reverse)
                sort_specs.specs_dirty = False

            to_play = None
            to_delete = None

            for bm in self.bookmarks:
                station_str, name, station_id = bm[0], bm[1], bm[2]
                is_selected = self.selected_bookmark == station_id
                is_editing = self.editing_bookmark == station_id

                imgui.table_next_row()
                imgui.table_next_column()
                sel_flags = (
                    imgui.SelectableFlags_.span_all_columns
                    | imgui.SelectableFlags_.allow_double_click
                    | imgui.SelectableFlags_.allow_overlap
                )
                clicked, _ = imgui.selectable(f"{station_str}##bm_{station_id}", is_selected, sel_flags)
                if clicked:
                    self.selected_bookmark = station_id
                    if imgui.is_mouse_double_clicked(0) and not is_editing:
                        to_play = station_id

                if begin_viewport_context_popup(f"bm_ctx_{station_id}"):
                    self.selected_bookmark = station_id
                    if imgui.menu_item_simple("Play"):
                        to_play = station_id
                    if imgui.menu_item_simple("Rename"):
                        self.editing_bookmark = station_id
                        self.edit_name_buf = name
                        self.focus_edit_bookmark = True
                    if imgui.menu_item_simple("Delete"):
                        to_delete = station_id
                    imgui.end_popup()

                imgui.table_next_column()
                if is_editing:
                    if self.focus_edit_bookmark:
                        imgui.set_keyboard_focus_here()
                        self.focus_edit_bookmark = False
                    imgui.set_next_item_width(-1.0)
                    submitted, self.edit_name_buf = imgui.input_text(
                        f"##edit_bm_{station_id}",
                        self.edit_name_buf,
                        imgui.InputTextFlags_.enter_returns_true | imgui.InputTextFlags_.auto_select_all,
                    )
                    if imgui.is_key_pressed(imgui.Key.escape):
                        self.editing_bookmark = None
                    elif submitted or imgui.is_item_deactivated_after_edit():
                        bm[1] = self.edit_name_buf
                        self.editing_bookmark = None
                else:
                    imgui.text(name)

            if (
                self.selected_bookmark is not None
                and self.editing_bookmark is None
                and imgui.is_window_focused(imgui.FocusedFlags_.root_and_child_windows)
                and imgui.is_key_pressed(imgui.Key.f2)
            ):
                for bm in self.bookmarks:
                    if bm[2] == self.selected_bookmark:
                        self.editing_bookmark = bm[2]
                        self.edit_name_buf = bm[1]
                        self.focus_edit_bookmark = True
                        break

            imgui.end_table()

            if to_delete is not None:
                self.delete_bookmark(to_delete)
            if to_play is not None:
                self.play_bookmark(to_play)

    def render_maps_tab(self):
        with self.lock:
            map_mode = self.map_data["map_mode"]

        avail = imgui.get_content_region_avail()
        style = imgui.get_style()
        frame_h = imgui.get_frame_height()
        radio_gap = style.item_spacing.y * 3.0
        img_avail_h = max(1.0, avail.y - frame_h - radio_gap)

        cur = imgui.get_cursor_pos()
        self._render_scaled_image(
            "map_thumb_source_image",
            "map_thumb_texture",
            "map_thumb_texture_size",
            avail.x,
            img_avail_h,
            "No Map Image",
        )

        imgui.set_cursor_pos(imgui.ImVec2(cur.x, cur.y + max(0.0, avail.y - frame_h)))
        radio_spacing = 16.0
        row_w = (
            frame_h * 2.0
            + style.item_inner_spacing.x * 2.0
            + imgui.calc_text_size("Traffic Map").x
            + imgui.calc_text_size("Weather Radar").x
            + radio_spacing
        )
        imgui.set_cursor_pos_x(cur.x + max(0.0, (avail.x - row_w) * 0.5))
        if imgui.radio_button("Traffic Map", map_mode == 0):
            with self.lock:
                self.map_data["map_mode"] = 0
                self.map_thumb_dirty = True
        imgui.same_line(spacing=radio_spacing)
        if imgui.radio_button("Weather Radar", map_mode == 1):
            with self.lock:
                self.map_data["map_mode"] = 1
                self.map_thumb_dirty = True

    def render_track_info(self, info):
        imgui.separator_text("Track Info")
        if imgui.begin_table("track_info_tbl", 2, imgui.TableFlags_.sizing_fixed_fit):
            imgui.table_setup_column("Label", imgui.TableColumnFlags_.width_fixed, immapp.em_size(3.8))
            imgui.table_setup_column("Field", imgui.TableColumnFlags_.width_stretch)

            fields = [("Title", "title"), ("Artist", "artist")]
            if self.SHOW_ALBUM:
                fields.append(("Album", "album"))

            for lbl, key in fields:
                imgui.table_next_row()
                imgui.table_next_column()
                imgui.align_text_to_frame_padding()
                imgui.text(lbl)
                imgui.table_next_column()
                imgui.set_next_item_width(-1.0)
                imgui.input_text(f"##track_{key}", info[key], imgui.InputTextFlags_.read_only)

            imgui.end_table()

    def render_status_bar(self, info):
        imgui.separator()
        ber_avg = info["ber"][1] * 100.0
        if imgui.begin_table("statusbar_tbl", 4, imgui.TableFlags_.sizing_stretch_prop):
            imgui.table_setup_column("Callsign", imgui.TableColumnFlags_.width_stretch)
            imgui.table_setup_column("Bitrate", imgui.TableColumnFlags_.width_stretch)
            imgui.table_setup_column("Gain", imgui.TableColumnFlags_.width_stretch)
            imgui.table_setup_column("Error", imgui.TableColumnFlags_.width_stretch)

            imgui.table_next_row()
            imgui.table_next_column()
            imgui.text(info["callsign"] if self.playing else "")
            if imgui.is_item_hovered():
                show_tooltip("Station Callsign")

            imgui.table_next_column()
            imgui.text(f"{info['bitrate']:3.1f} kbps" if self.playing else "")
            if imgui.is_item_hovered():
                show_tooltip("Current Bitrate")

            imgui.table_next_column()
            if self.playing and self.auto_gain:
                imgui.text(f"{info['gain']:2.1f}dB")
                if imgui.is_item_hovered():
                    show_tooltip("Automatic Gain")

            imgui.table_next_column()
            if self.playing:
                err_txt = f"{ber_avg:2.2f}% Error"
                col_w = imgui.get_content_region_avail().x
                txt_w = imgui.calc_text_size(err_txt).x
                if col_w > txt_w:
                    imgui.set_cursor_pos_x(imgui.get_cursor_pos_x() + col_w - txt_w)
                imgui.text(err_txt)
                if imgui.is_item_hovered():
                    show_tooltip("Average Error Rate")

            imgui.end_table()

    def render_map_viewer(self):
        if not self.show_map_viewer:
            return

        with self.lock:
            viewer_cfg = self.map_data["viewer_config"]
            pos = viewer_cfg["window_pos"]
            size = viewer_cfg["window_size"]

        imgui.set_next_window_pos(imgui.ImVec2(float(pos[0]), float(pos[1])), imgui.Cond_.appearing)
        imgui.set_next_window_size(imgui.ImVec2(float(size[0]), float(size[1])), imgui.Cond_.appearing)
        if self.focus_map_viewer:
            imgui.set_next_window_focus()
            self.focus_map_viewer = False

        flags = (
            imgui.WindowFlags_.no_docking
            | imgui.WindowFlags_.no_collapse
            | imgui.WindowFlags_.no_resize
            | imgui.WindowFlags_.no_title_bar
        )
        expanded, still_open = imgui.begin("Map Viewer", True, flags)
        if expanded:
            vp = imgui.get_window_viewport()
            main_vp = imgui.get_main_viewport()
            cur_pos = imgui.get_window_pos()
            cur_size = imgui.get_window_size()
            if vp.id_ != main_vp.id_ and vp.platform_window_created and vp.size.x > 0 and vp.size.y > 0:
                if abs(cur_size.x - vp.size.x) > 1.0 or abs(cur_size.y - vp.size.y) > 1.0:
                    imgui.set_window_size(vp.size)
                if abs(cur_pos.x - vp.pos.x) > 1.0 or abs(cur_pos.y - vp.pos.y) > 1.0:
                    imgui.set_window_pos(vp.pos)
                cur_pos = vp.pos
                cur_size = vp.size
            with self.lock:
                self.map_data["viewer_config"]["window_pos"] = [int(cur_pos.x), int(cur_pos.y)]
                self.map_data["viewer_config"]["window_size"] = [int(cur_size.x), int(cur_size.y)]
                mode = self.map_data["viewer_config"]["mode"]
                scale = self.map_data["viewer_config"]["scale"]
                animate = self.map_data["viewer_config"]["animate"]
                speed = self.map_data["viewer_config"]["animation_speed"]

            style = imgui.get_style()
            avail = imgui.get_content_region_avail()
            layout = compute_map_viewer_layout(
                avail.x, avail.y, immapp.em_size(1.0), style.item_spacing.x, style.item_spacing.y
            )
            stacked = layout["stacked"]

            # Map Image pane (left when side-by-side, top when stacked)
            map_pane_size = imgui.ImVec2(0.0, layout["map_h"]) if stacked else imgui.ImVec2(layout["map_w"], 0.0)
            fit_map = (mode == 0) or scale
            map_pane_flags = imgui.WindowFlags_.none if fit_map else imgui.WindowFlags_.horizontal_scrollbar
            imgui.begin_child("map_viewer_pane", map_pane_size, imgui.ChildFlags_.borders, map_pane_flags)
            if self.viewer_texture is not None:
                tex_w = float(self.viewer_texture.width)
                tex_h = float(self.viewer_texture.height)
                child_avail = imgui.get_content_region_avail()
                if fit_map:
                    draw_w, draw_h = compute_fit_size(tex_w, tex_h, child_avail.x, child_avail.y)
                else:
                    draw_w, draw_h = tex_w, tex_h
                if child_avail.x > draw_w:
                    imgui.set_cursor_pos_x(imgui.get_cursor_pos_x() + (child_avail.x - draw_w) * 0.5)
                if child_avail.y > draw_h:
                    imgui.set_cursor_pos_y(imgui.get_cursor_pos_y() + (child_avail.y - draw_h) * 0.5)
                imgui.image(imgui.ImTextureRef(self.viewer_texture.texture_id()), imgui.ImVec2(draw_w, draw_h))
            else:
                msg = "No map image available"
                child_avail = imgui.get_content_region_avail()
                sz = imgui.calc_text_size(msg)
                if sz.x <= child_avail.x:
                    imgui.set_cursor_pos(
                        imgui.ImVec2(max(0.0, (child_avail.x - sz.x) * 0.5), max(0.0, (child_avail.y - sz.y) * 0.5))
                    )
                    imgui.text_disabled(msg)
                else:
                    imgui.push_style_color(imgui.Col_.text, style.color_(imgui.Col_.text_disabled))
                    imgui.text_wrapped(msg)
                    imgui.pop_style_color()
            imgui.end_child()

            if not stacked:
                imgui.same_line()

            # Settings pane (right when side-by-side, bottom when stacked)
            settings_pane_size = imgui.ImVec2(0.0, 0.0) if stacked else imgui.ImVec2(layout["settings_w"], 0.0)
            imgui.begin_child("map_settings_pane", settings_pane_size, imgui.ChildFlags_.borders)
            imgui.separator_text("Settings")

            use_split_key = (
                stacked
                and layout["settings_horizontal_key"]
                and mode == 1
                and self.radar_key_texture is not None
            )
            if use_split_key:
                key_col_w = min(immapp.em_size(5.5), max(immapp.em_size(3.5), imgui.get_content_region_avail().x * 0.34))
                table_open = imgui.begin_table("map_settings_split", 2, imgui.TableFlags_.sizing_fixed_fit)
                if table_open:
                    imgui.table_setup_column("Ctrl", imgui.TableColumnFlags_.width_stretch)
                    imgui.table_setup_column("Key", imgui.TableColumnFlags_.width_fixed, key_col_w)
                    imgui.table_next_row()
                    imgui.table_next_column()
                    ctrl_start_y = imgui.get_cursor_pos_y()
            else:
                table_open = False

            self._render_map_viewer_controls(mode, scale, animate, speed)

            if use_split_key and table_open:
                ctrl_h = max(immapp.em_size(6.0), imgui.get_cursor_pos_y() - ctrl_start_y)
                imgui.table_next_column()
                avail_k = imgui.get_content_region_avail()
                key_w, key_h = compute_fit_size(
                    float(self.radar_key_texture.width),
                    float(self.radar_key_texture.height),
                    max(1.0, avail_k.x),
                    ctrl_h,
                )
                if ctrl_h > key_h:
                    imgui.set_cursor_pos_y(imgui.get_cursor_pos_y() + (ctrl_h - key_h) * 0.5)
                imgui.set_cursor_pos_x(imgui.get_cursor_pos_x() + max(0.0, (avail_k.x - key_w) * 0.5))
                imgui.image(imgui.ImTextureRef(self.radar_key_texture.texture_id()), imgui.ImVec2(key_w, key_h))
                imgui.end_table()
            elif mode == 1 and self.radar_key_texture is not None:
                src_w = float(self.radar_key_texture.width)
                src_h = float(self.radar_key_texture.height)
                avail_s = imgui.get_content_region_avail()
                min_readable_h = min(src_h, immapp.em_size(6.0))
                target_h = max(min_readable_h, avail_s.y) if avail_s.y > 0.0 else min_readable_h
                key_w, key_h = compute_fit_size(src_w, src_h, max(1.0, avail_s.x), target_h)
                if avail_s.y > key_h + 8.0:
                    imgui.set_cursor_pos_y(imgui.get_cursor_pos_y() + avail_s.y - key_h)
                imgui.set_cursor_pos_x(imgui.get_cursor_pos_x() + max(0.0, (avail_s.x - key_w) * 0.5))
                imgui.image(imgui.ImTextureRef(self.radar_key_texture.texture_id()), imgui.ImVec2(key_w, key_h))

            imgui.end_child()

        imgui.end()
        if not still_open:
            self.show_map_viewer = False

    def _render_map_viewer_controls(self, mode, scale, animate, speed):
        if imgui.radio_button("Weather Radar", mode == 1):
            with self.lock:
                self.map_data["viewer_config"]["mode"] = 1
                self.viewer_dirty = True
                self.last_anim_time = time.monotonic()
        if imgui.is_item_hovered():
            show_tooltip("Display Weather Radar")

        if imgui.radio_button("Traffic Map", mode == 0):
            with self.lock:
                self.map_data["viewer_config"]["mode"] = 0
                self.viewer_dirty = True
        if imgui.is_item_hovered():
            show_tooltip("Display Traffic Map")

        changed_scale, new_scale = imgui.checkbox("Scale Radar", scale)
        if changed_scale:
            with self.lock:
                self.map_data["viewer_config"]["scale"] = new_scale
                self.viewer_dirty = True
        if imgui.is_item_hovered():
            show_tooltip("Scale radar to fit window (max 600x600 px)")

        changed_anim, new_anim = imgui.checkbox("Animate Radar", animate)
        if changed_anim:
            with self.lock:
                self.map_data["viewer_config"]["animate"] = new_anim
                if not new_anim:
                    self.map_index = max(0, len(self.weather_maps) - 1)
                else:
                    self.last_anim_time = time.monotonic()
                self.viewer_dirty = True
        if imgui.is_item_hovered():
            show_tooltip("Play the animated radar")

        imgui.separator()
        imgui.text("Animation Speed")
        spin_w = min(immapp.em_size(9.5), max(immapp.em_size(5.0), imgui.get_content_region_avail().x))
        committed_spd, new_spd = self.spin_float("##anim_speed", speed, 0.05, 0.25, 0.10, 2.00, "%.2f", width=spin_w)
        if committed_spd:
            with self.lock:
                self.map_data["viewer_config"]["animation_speed"] = new_spd
        elif new_spd != speed:
            with self.lock:
                self.map_data["viewer_config"]["animation_speed"] = new_spd
        if imgui.is_item_hovered():
            show_tooltip("Time between frames (seconds)")

    def current_station_display(self):
        freq = round(float(self.frequency), 1)
        stream = int(self.stream)
        label = f"{freq:.1f}-{stream}"
        with self.lock:
            callsign = self.stream_info["callsign"].strip() if self.playing else ""
        if callsign:
            return f"{label} ({callsign})"
        station_id = pack_station_id(freq, stream)
        for bm in self.bookmarks:
            if len(bm) >= 3 and bm[2] == station_id and bm[1]:
                return f"{label} ({bm[1]})"
        return label

    def render_track_log(self):
        if self.track_log_export_dialog is not None and self.track_log_export_dialog.ready(0):
            export_path = self.track_log_export_dialog.result()
            self.track_log_export_dialog = None
            if export_path:
                try:
                    with self.lock:
                        count = self.play_log.export_csv(export_path, self.frequency, self.stream)
                    self.track_log_status = f"Exported {count} {'play' if count == 1 else 'plays'}"
                except OSError as exc:
                    self.track_log_status = f"Export failed: {exc}"
                self.track_log_status_time = time.monotonic()

        if not self.show_track_log:
            return

        pos = self.track_log_config["window_pos"]
        size = self.track_log_config["window_size"]
        imgui.set_next_window_pos(imgui.ImVec2(float(pos[0]), float(pos[1])), imgui.Cond_.appearing)
        imgui.set_next_window_size(imgui.ImVec2(float(size[0]), float(size[1])), imgui.Cond_.appearing)
        if self.focus_track_log:
            imgui.set_next_window_focus()
            self.focus_track_log = False

        flags = (
            imgui.WindowFlags_.no_docking
            | imgui.WindowFlags_.no_collapse
            | imgui.WindowFlags_.no_resize
            | imgui.WindowFlags_.no_title_bar
        )
        expanded, still_open = imgui.begin("Track History", True, flags)
        if expanded:
            vp = imgui.get_window_viewport()
            main_vp = imgui.get_main_viewport()
            cur_pos = imgui.get_window_pos()
            cur_size = imgui.get_window_size()
            if vp.id_ != main_vp.id_ and vp.platform_window_created and vp.size.x > 0 and vp.size.y > 0:
                if abs(cur_size.x - vp.size.x) > 1.0 or abs(cur_size.y - vp.size.y) > 1.0:
                    imgui.set_window_size(vp.size)
                if abs(cur_pos.x - vp.pos.x) > 1.0 or abs(cur_pos.y - vp.pos.y) > 1.0:
                    imgui.set_window_pos(vp.pos)
                cur_pos = vp.pos
                cur_size = vp.size
            self.track_log_config["window_pos"] = [int(cur_pos.x), int(cur_pos.y)]
            self.track_log_config["window_size"] = [int(cur_size.x), int(cur_size.y)]

            with self.lock:
                station_entries = self.play_log.entries_for_station(self.frequency, self.stream)
                cur_hours = self.play_log.retention_hours

            view_mode = self.track_log_config.get("view_mode", "timeline")

            # Header strip
            imgui.align_text_to_frame_padding()
            imgui.text(self.current_station_display())
            imgui.same_line()
            imgui.text_disabled("|")
            imgui.same_line()

            is_timeline = view_mode == "timeline"
            if is_timeline:
                imgui.push_style_color(imgui.Col_.button, imgui.get_style().color_(imgui.Col_.button_active))
            if imgui.button("Timeline##log_mode_timeline"):
                self.track_log_config["view_mode"] = "timeline"
                view_mode = "timeline"
            if is_timeline:
                imgui.pop_style_color()

            imgui.same_line()
            is_top = view_mode == "top_played"
            if is_top:
                imgui.push_style_color(imgui.Col_.button, imgui.get_style().color_(imgui.Col_.button_active))
            if imgui.button("Top Played##log_mode_top"):
                self.track_log_config["view_mode"] = "top_played"
                view_mode = "top_played"
            if is_top:
                imgui.pop_style_color()

            imgui.same_line()
            imgui.text_disabled("|")
            imgui.same_line()

            play_count = len(station_entries)
            imgui.align_text_to_frame_padding()
            imgui.text_disabled(f"{play_count} {'play' if play_count == 1 else 'plays'}")

            imgui.same_line()
            if imgui.button(f"rolling {play_log.format_retention(cur_hours)}##log_retention"):
                imgui.open_popup("track_log_retention_popup")
            if imgui.is_item_hovered():
                show_tooltip(
                    "How far back the log keeps entries before pruning them.\n"
                    "Capped at 5,000 entries regardless of window."
                )
            if imgui.is_popup_open("track_log_retention_popup"):
                imgui.set_next_window_viewport(imgui.get_window_viewport().id_)
            if imgui.begin_popup("track_log_retention_popup"):
                imgui.text_disabled("Rolling window")
                imgui.separator()
                for hours in play_log.RETENTION_CHOICES:
                    if imgui.menu_item_simple(play_log.format_retention(hours), None, hours == cur_hours):
                        if hours != cur_hours:
                            with self.lock:
                                pruned = self.play_log.set_retention_hours(hours)
                                self.track_log_config["retention_hours"] = self.play_log.retention_hours
                                if pruned:
                                    self.play_log_dirty = True
                imgui.end_popup()

            imgui.same_line()
            imgui.begin_disabled(play_count == 0)
            if imgui.button(f"{icons_fontawesome_6.ICON_FA_FLOPPY_DISK} Export CSV##log_export"):
                self.track_log_export_dialog = pfd.save_file(
                    "Export Track History CSV",
                    play_log.suggested_csv_filename(),
                    ["CSV Files", "*.csv", "All Files", "*"],
                )
            imgui.end_disabled()
            if imgui.is_item_hovered(imgui.HoveredFlags_.allow_when_disabled):
                show_tooltip("Export current station's track history to CSV")

            imgui.same_line()
            imgui.begin_disabled(play_count == 0)
            if imgui.button(f"{icons_fontawesome_6.ICON_FA_TRASH} Clear##log_clear"):
                with self.lock:
                    if self.play_log.clear_station(self.frequency, self.stream):
                        self.play_log_dirty = True
                station_entries = []
                self.track_log_status = "Cleared station history"
                self.track_log_status_time = time.monotonic()
            imgui.end_disabled()
            if imgui.is_item_hovered(imgui.HoveredFlags_.allow_when_disabled):
                show_tooltip("Clear logged tracks for the current station")

            if self.track_log_status:
                if time.monotonic() - self.track_log_status_time > 5.0:
                    self.track_log_status = ""
                else:
                    imgui.same_line()
                    imgui.align_text_to_frame_padding()
                    imgui.text(self.track_log_status)

            imgui.separator()

            if not station_entries:
                avail = imgui.get_content_region_avail()
                msg1 = "No tracks logged for this station yet."
                msg2 = "Tune to a station with HD metadata and listen for a song change."
                sz1 = imgui.calc_text_size(msg1)
                sz2 = imgui.calc_text_size(msg2)
                cur_y = imgui.get_cursor_pos_y()
                imgui.set_cursor_pos_y(cur_y + max(20.0, (avail.y - (sz1.y + sz2.y + 8.0)) * 0.4))
                imgui.set_cursor_pos_x(imgui.get_cursor_pos_x() + max(0.0, (avail.x - sz1.x) * 0.5))
                imgui.text_disabled(msg1)
                imgui.set_cursor_pos_x(imgui.get_cursor_pos_x() + max(0.0, (avail.x - sz2.x) * 0.5))
                imgui.text_disabled(msg2)
            elif view_mode == "top_played":
                self._render_track_log_top_played(station_entries)
            else:
                self._render_track_log_timeline(station_entries)

        imgui.end()
        if not still_open:
            self.show_track_log = False

    def _render_track_log_timeline(self, station_entries):
        table_flags = (
            imgui.TableFlags_.row_bg
            | imgui.TableFlags_.borders_inner_v
            | imgui.TableFlags_.borders_outer
            | imgui.TableFlags_.scroll_y
            | imgui.TableFlags_.resizable
        )
        col_count = 4 if self.SHOW_ALBUM else 3
        if imgui.begin_table("track_log_timeline_tbl", col_count, table_flags):
            imgui.table_setup_scroll_freeze(0, 1)
            imgui.table_setup_column("Time", imgui.TableColumnFlags_.width_fixed, immapp.em_size(4.0))
            imgui.table_setup_column("Title", imgui.TableColumnFlags_.width_stretch)
            imgui.table_setup_column("Artist", imgui.TableColumnFlags_.width_stretch)
            if self.SHOW_ALBUM:
                imgui.table_setup_column("Album", imgui.TableColumnFlags_.width_stretch)
            imgui.table_headers_row()

            sel_flags = imgui.SelectableFlags_.span_all_columns | imgui.SelectableFlags_.allow_overlap
            for idx, entry in enumerate(reversed(station_entries)):
                imgui.table_next_row()
                imgui.table_next_column()
                imgui.selectable(f"{play_log.fmt_local_hhmm(entry.ts_millis)}##tl_{idx}", False, sel_flags)
                if imgui.is_item_hovered():
                    show_tooltip(play_log.fmt_local_datetime(entry.ts_millis))
                if begin_viewport_context_popup(f"tl_ctx_{idx}"):
                    if imgui.menu_item_simple("Copy \"Artist - Title\""):
                        imgui.set_clipboard_text(f"{entry.artist} - {entry.title}")
                    imgui.end_popup()
                imgui.table_next_column()
                imgui.text_unformatted(entry.title)
                imgui.table_next_column()
                imgui.text_unformatted(entry.artist)
                if self.SHOW_ALBUM:
                    imgui.table_next_column()
                    imgui.text_unformatted(entry.album)

            imgui.end_table()

    def _render_track_log_top_played(self, station_entries):
        groups = {}
        for entry in station_entries:
            key = (entry.artist, entry.title)
            grp = groups.get(key)
            if grp is None:
                groups[key] = {
                    "artist": entry.artist,
                    "title": entry.title,
                    "album": entry.album,
                    "plays": 1,
                    "last_ts": entry.ts_millis,
                }
            else:
                grp["plays"] += 1
                if entry.ts_millis >= grp["last_ts"]:
                    grp["last_ts"] = entry.ts_millis
                    if entry.album:
                        grp["album"] = entry.album

        rows = sorted(groups.values(), key=lambda g: (g["plays"], g["last_ts"]), reverse=True)

        table_flags = (
            imgui.TableFlags_.row_bg
            | imgui.TableFlags_.borders_inner_v
            | imgui.TableFlags_.borders_outer
            | imgui.TableFlags_.scroll_y
            | imgui.TableFlags_.resizable
        )
        if imgui.begin_table("track_log_top_tbl", 4, table_flags):
            imgui.table_setup_scroll_freeze(0, 1)
            imgui.table_setup_column("Plays", imgui.TableColumnFlags_.width_fixed, immapp.em_size(3.5))
            imgui.table_setup_column("Title", imgui.TableColumnFlags_.width_stretch)
            imgui.table_setup_column("Artist", imgui.TableColumnFlags_.width_stretch)
            imgui.table_setup_column("Last", imgui.TableColumnFlags_.width_fixed, immapp.em_size(4.0))
            imgui.table_headers_row()

            sel_flags = imgui.SelectableFlags_.span_all_columns | imgui.SelectableFlags_.allow_overlap
            for idx, grp in enumerate(rows):
                imgui.table_next_row()
                imgui.table_next_column()
                imgui.selectable(f"{grp['plays']}##top_{idx}", False, sel_flags)
                if begin_viewport_context_popup(f"top_ctx_{idx}"):
                    if imgui.menu_item_simple("Copy \"Artist - Title\""):
                        imgui.set_clipboard_text(f"{grp['artist']} - {grp['title']}")
                    imgui.end_popup()
                imgui.table_next_column()
                imgui.text_unformatted(grp["title"])
                imgui.table_next_column()
                imgui.text_unformatted(grp["artist"])
                imgui.table_next_column()
                imgui.text_unformatted(play_log.fmt_local_hhmm(grp["last_ts"]))
                if imgui.is_item_hovered():
                    show_tooltip(play_log.fmt_local_datetime(grp["last_ts"]))

            imgui.end_table()

    def render_spectrum(self):
        if not self.show_spectrum:
            return

        pos = self.spectrum_config["window_pos"]
        size = self.spectrum_config["window_size"]
        imgui.set_next_window_pos(imgui.ImVec2(float(pos[0]), float(pos[1])), imgui.Cond_.appearing)
        imgui.set_next_window_size(imgui.ImVec2(float(size[0]), float(size[1])), imgui.Cond_.appearing)
        if self.focus_spectrum:
            imgui.set_next_window_focus()
            self.focus_spectrum = False

        flags = (
            imgui.WindowFlags_.no_docking
            | imgui.WindowFlags_.no_collapse
            | imgui.WindowFlags_.no_resize
            | imgui.WindowFlags_.no_title_bar
        )
        expanded, still_open = imgui.begin("Spectrogram", True, flags)
        if expanded:
            vp = imgui.get_window_viewport()
            main_vp = imgui.get_main_viewport()
            cur_pos = imgui.get_window_pos()
            cur_size = imgui.get_window_size()
            if vp.id_ != main_vp.id_ and vp.platform_window_created and vp.size.x > 0 and vp.size.y > 0:
                if abs(cur_size.x - vp.size.x) > 1.0 or abs(cur_size.y - vp.size.y) > 1.0:
                    imgui.set_window_size(vp.size)
                if abs(cur_pos.x - vp.pos.x) > 1.0 or abs(cur_pos.y - vp.pos.y) > 1.0:
                    imgui.set_window_pos(vp.pos)
                cur_pos = vp.pos
                cur_size = vp.size
            self.spectrum_config["window_pos"] = [int(cur_pos.x), int(cur_pos.y)]
            self.spectrum_config["window_size"] = [int(cur_size.x), int(cur_size.y)]

            # Header strip
            imgui.align_text_to_frame_padding()
            imgui.text(f"{self.frequency:.1f} MHz")
            imgui.same_line()
            imgui.text_disabled("span 1.488 Msps")
            imgui.same_line()
            imgui.text_disabled("Click to tune" if self.playing else "(stopped \u2014 press Play to feed the FFT)")
            imgui.same_line()
            imgui.text_disabled("|")
            imgui.same_line()

            smoothing_enabled = bool(self.spectrum_config.get("smoothing_enabled", False))
            changed_en, new_en = imgui.checkbox("Spectrum Smoothing", smoothing_enabled)
            if changed_en:
                self.spectrum_config["smoothing_enabled"] = new_en
                self.apply_spectrum_smoothing()

            imgui.same_line()
            smoothing_alpha = float(self.spectrum_config.get("smoothing_alpha", spectrum.DEFAULT_SMOOTHING_ALPHA))
            slider_val = max(0.1, min(1.0, round((1.1 - smoothing_alpha) * 10.0) / 10.0))
            imgui.begin_disabled(not new_en)
            imgui.set_next_item_width(immapp.em_size(6.5))
            changed_sl, new_slider = imgui.slider_float("##spectrum_smoothing_alpha", slider_val, 0.1, 1.0, "")
            imgui.end_disabled()
            if imgui.is_item_hovered(imgui.HoveredFlags_.allow_when_disabled):
                show_tooltip("Spectrum smoothing strength")
            if changed_sl:
                snapped_slider = round(max(0.1, min(1.0, new_slider)) * 10.0) / 10.0
                self.spectrum_config["smoothing_alpha"] = max(0.1, min(1.0, round(1.1 - snapped_slider, 1)))
                self.apply_spectrum_smoothing()

            imgui.separator()

            self.spectrum_tap.snapshot_into(self.spectrum_snapshot)
            avail = imgui.get_content_region_avail()
            canvas_w = max(64.0, float(avail.x))
            canvas_h = max(64.0, float(avail.y))
            imgui.invisible_button("##spectrum_canvas", imgui.ImVec2(canvas_w, canvas_h))
            clicked = imgui.is_item_clicked(imgui.MouseButton_.left)
            p_min = imgui.get_item_rect_min()
            p_max = imgui.get_item_rect_max()

            left = p_min.x
            right = p_max.x
            width = max(1.0, right - left)
            split_y = p_min.y + (p_max.y - p_min.y) * 0.40
            spec_top = p_min.y
            spec_bot = max(spec_top + 1.0, split_y)
            spec_h = max(1.0, spec_bot - spec_top)
            wf_top = min(p_max.y - 1.0, split_y + 2.0)
            wf_bot = p_max.y

            dl = imgui.get_window_draw_list()
            dl.push_clip_rect(p_min, p_max, True)

            # Panel backgrounds
            dl.add_rect_filled(imgui.ImVec2(left, spec_top), imgui.ImVec2(right, spec_bot), imgui.IM_COL32(8, 10, 16, 255), 2.0)
            dl.add_rect_filled(imgui.ImVec2(left, wf_top), imgui.ImVec2(right, wf_bot), imgui.IM_COL32(4, 5, 10, 255), 2.0)

            db_top = -10.0
            db_bot = -100.0
            db_span = db_top - db_bot

            def db_to_y(db_val):
                t = max(0.0, min(1.0, (db_val - db_bot) / db_span))
                return spec_bot - t * spec_h

            font = imgui.get_font()
            font_sz = max(1.0, float(imgui.get_font_size()))
            small_font_sz = max(9.0, font_sz * 0.72)

            # dB gridlines every 20 dB
            grid_col = imgui.IM_COL32(28, 36, 52, 255)
            db_label_col = imgui.IM_COL32(110, 130, 160, 255)
            for db_mark in (-10, -30, -50, -70, -90):
                y = db_to_y(float(db_mark))
                dl.add_line(imgui.ImVec2(left, y), imgui.ImVec2(right, y), grid_col, 0.8)
                dl.add_text(
                    font,
                    small_font_sz,
                    imgui.ImVec2(left + 4.0, max(spec_top, y - small_font_sz - 1.0)),
                    db_label_col,
                    f"{db_mark}",
                )

            # HD digital sideband shading (±129..±199 kHz from carrier)
            sample_rate = float(self.spectrum_snapshot.sample_rate_sps)
            if sample_rate > 1.0:
                nyquist = sample_rate * 0.5

                def hz_to_x(hz):
                    t = max(0.0, min(1.0, (hz + nyquist) / (2.0 * nyquist)))
                    return left + t * width

                hd_col = imgui.IM_COL32(80, 160, 255, 18)
                dl.add_rect_filled(
                    imgui.ImVec2(hz_to_x(-spectrum.HD_SIDEBAND_OUTER_HZ), spec_top),
                    imgui.ImVec2(hz_to_x(-spectrum.HD_SIDEBAND_INNER_HZ), spec_bot),
                    hd_col,
                )
                dl.add_rect_filled(
                    imgui.ImVec2(hz_to_x(spectrum.HD_SIDEBAND_INNER_HZ), spec_top),
                    imgui.ImVec2(hz_to_x(spectrum.HD_SIDEBAND_OUTER_HZ), spec_bot),
                    hd_col,
                )

            # Spectrum trace + gradient fill mesh
            spec = self.spectrum_snapshot.spectrum_db
            n_bins = int(len(spec))
            if n_bins > 0:
                columns = max(64, min(n_bins, int(round(width))))
                xs = np.linspace(left, right, columns, dtype=np.float32)
                bin_edges = (np.arange(columns + 1) * n_bins) // columns
                peaks = np.empty(columns, dtype=np.float32)
                for i in range(columns):
                    b0 = int(bin_edges[i])
                    b1 = max(b0 + 1, min(n_bins, int(bin_edges[i + 1])))
                    peaks[i] = float(np.max(spec[b0:b1]))

                hs = np.clip((peaks - db_bot) / db_span, 0.0, 1.0)
                ys_top = spec_bot - hs * spec_h

                uv = imgui.get_font_tex_uv_white_pixel()
                bot_col = imgui.IM_COL32(20, 50, 120, 30)
                base_vtx = dl._vtx_current_idx
                dl.prim_reserve((columns - 1) * 6, columns * 2)

                trace_pts = []
                for i in range(columns):
                    x_f = float(xs[i])
                    y_f = float(ys_top[i])
                    h = float(hs[i])
                    top_col = imgui.IM_COL32(
                        int(round(20.0 + 60.0 * h)),
                        int(round(50.0 + 100.0 * h)),
                        int(round(120.0 + 135.0 * h)),
                        int(round(30.0 + 170.0 * h)),
                    )
                    dl.prim_write_vtx(imgui.ImVec2(x_f, y_f), uv, top_col)
                    dl.prim_write_vtx(imgui.ImVec2(x_f, spec_bot), uv, bot_col)
                    trace_pts.append(imgui.ImVec2(x_f, y_f))

                for i in range(1, columns):
                    p = base_vtx + (i - 1) * 2
                    q = p + 1
                    r = p + 2
                    s = p + 3
                    dl.prim_write_idx(p)
                    dl.prim_write_idx(q)
                    dl.prim_write_idx(s)
                    dl.prim_write_idx(p)
                    dl.prim_write_idx(s)
                    dl.prim_write_idx(r)

                dl.add_polyline(trace_pts, imgui.IM_COL32(220, 230, 255, 255), 1.2, 0)

            # FM 200 kHz channel raster lines & frequency labels
            center_mhz = (
                self.spectrum_snapshot.center_freq_hz / 1_000_000.0
                if self.spectrum_snapshot.center_freq_hz > 0.0
                else float(self.frequency)
            )
            half_span_mhz = (sample_rate / 2.0 / 1_000_000.0) if sample_rate > 1.0 else 0.0
            view_min_mhz = center_mhz - half_span_mhz
            view_max_mhz = center_mhz + half_span_mhz
            if view_max_mhz > view_min_mhz:
                first_slot = math.ceil((view_min_mhz - spectrum.FM_TUNE_BASE_MHZ) / spectrum.FM_TUNE_STEP_MHZ)
                last_slot = math.floor((view_max_mhz - spectrum.FM_TUNE_BASE_MHZ) / spectrum.FM_TUNE_STEP_MHZ)
                raster_col = imgui.IM_COL32(36, 48, 70, 255)
                freq_label_col = imgui.IM_COL32(150, 170, 200, 255)
                freq_scale = small_font_sz / font_sz
                for slot in range(first_slot, last_slot + 1):
                    mhz = spectrum.FM_TUNE_BASE_MHZ + slot * spectrum.FM_TUNE_STEP_MHZ
                    t = max(0.0, min(1.0, (mhz - view_min_mhz) / (view_max_mhz - view_min_mhz)))
                    x = left + t * width
                    dl.add_line(imgui.ImVec2(x, spec_top), imgui.ImVec2(x, spec_bot), raster_col, 0.8)
                    lbl = f"{mhz:.1f}"
                    lbl_w = imgui.calc_text_size(lbl).x * freq_scale
                    dl.add_text(
                        font,
                        small_font_sz,
                        imgui.ImVec2(x - lbl_w * 0.5, max(spec_top, spec_bot - small_font_sz - 2.0)),
                        freq_label_col,
                        lbl,
                    )

            # Waterfall texture (rebuilt only when tap generation advances)
            gen = self.spectrum_snapshot.generation
            if self.spectrum_texture is None or self.spectrum_last_drawn_generation != gen:
                rgba = spectrum.build_waterfall_rgba(
                    self.spectrum_snapshot.waterfall,
                    self.spectrum_snapshot.waterfall_head,
                )
                tex = load_texture_from_rgba(rgba)
                if tex is not None:
                    self.spectrum_texture = tex
                    self.spectrum_last_drawn_generation = gen

            if self.spectrum_texture is not None:
                dl.add_image(
                    imgui.ImTextureRef(self.spectrum_texture.texture_id()),
                    imgui.ImVec2(left, wf_top),
                    imgui.ImVec2(right, wf_bot),
                )

            # Center-frequency carrier marker across both halves
            cx = left + width * 0.5
            center_col = imgui.IM_COL32(255, 60, 60, 110)
            dl.add_line(imgui.ImVec2(cx, spec_top), imgui.ImVec2(cx, spec_bot), center_col, 1.0)
            dl.add_line(imgui.ImVec2(cx, wf_top), imgui.ImVec2(cx, wf_bot), center_col, 1.0)

            dl.pop_clip_rect()

            if clicked and sample_rate > 1.0:
                mouse = imgui.get_mouse_pos()
                if left <= mouse.x <= right and spec_top <= mouse.y <= wf_bot:
                    t = max(0.0, min(1.0, (mouse.x - left) / width))
                    clicked_mhz = center_mhz - half_span_mhz + t * 2.0 * half_span_mhz
                    self.tune_from_spectrum(clicked_mhz)

        imgui.end()
        if not still_open:
            self.show_spectrum = False

    def render_about_modal(self):
        if self.open_about_modal:
            imgui.open_popup("About NRSC5 GUI")
            self.open_about_modal = False

        if imgui.is_popup_open("About NRSC5 GUI"):
            imgui.set_next_window_viewport(imgui.get_window_viewport().id_)
        flags = (
            imgui.WindowFlags_.always_auto_resize
            | imgui.WindowFlags_.no_saved_settings
            | imgui.WindowFlags_.no_title_bar
        )
        opened, _ = imgui.begin_popup_modal("About NRSC5 GUI", None, flags)
        if opened:
            if self.logo_texture is not None:
                avail_w = imgui.get_content_region_avail().x
                logo_sz = 96.0
                imgui.set_cursor_pos_x(imgui.get_cursor_pos_x() + max(0.0, (avail_w - logo_sz) * 0.5))
                imgui.image(imgui.ImTextureRef(self.logo_texture.texture_id()), imgui.ImVec2(logo_sz, logo_sz))

            imgui.text(f"NRSC5 GUI {self.VERSION}")
            imgui.text("A graphical interface for nrsc5.")
            imgui.text("Copyright (C) 2017-2019 Cody Nybo & Clayton Smith")
            imgui.text_link_open_url("https://github.com/cmnybo/nrsc5-gui", "https://github.com/cmnybo/nrsc5-gui")
            imgui.separator()
            imgui.text("Authors:")
            imgui.bullet_text("Cody Nybo <cmnybo@gmail.com>")
            imgui.bullet_text("Clayton Smith <argilo@gmail.com>")
            imgui.separator()

            imgui.begin_child("license_text", imgui.ImVec2(420, 120), imgui.ChildFlags_.borders)
            imgui.text_wrapped(
                "NRSC5 GUI is free software: you can redistribute it and/or modify "
                "it under the terms of the GNU General Public License as published by "
                "the Free Software Foundation, either version 3 of the License, or "
                "(at your option) any later version.\n\n"
                "This program is distributed in the hope that it will be useful, "
                "but WITHOUT ANY WARRANTY; without even the implied warranty of "
                "MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the "
                "GNU General Public License for more details."
            )
            imgui.end_child()

            imgui.spacing()
            if imgui.button("Close", imgui.ImVec2(100, 0)) or imgui.is_key_pressed(imgui.Key.escape):
                imgui.close_current_popup()
            imgui.end_popup()

    def render_error_modal(self):
        if self.open_error_modal:
            imgui.open_popup("Error")
            self.open_error_modal = False

        if imgui.is_popup_open("Error"):
            imgui.set_next_window_viewport(imgui.get_window_viewport().id_)
        flags = (
            imgui.WindowFlags_.always_auto_resize
            | imgui.WindowFlags_.no_saved_settings
            | imgui.WindowFlags_.no_title_bar
        )
        opened, _ = imgui.begin_popup_modal("Error", None, flags)
        if opened:
            imgui.separator_text("Error")
            imgui.text_wrapped(self.error_message)
            imgui.spacing()
            if imgui.button("OK", imgui.ImVec2(100, 0)) or imgui.is_key_pressed(imgui.Key.escape):
                imgui.close_current_popup()
            imgui.end_popup()

    def render_tabs(self, info, bottom_h=0.0):
        style = imgui.get_style()
        tab_pad = style.item_spacing.y
        imgui.begin_child("tab_container", imgui.ImVec2(0.0, -bottom_h))
        if imgui.begin_tab_bar("main_tabs"):
            if imgui.begin_tab_item_simple("Album Art"):
                self.active_tab = 0
                imgui.dummy(imgui.ImVec2(0.0, tab_pad))
                self.render_album_art_tab()
                imgui.end_tab_item()
            if imgui.begin_tab_item_simple("Info"):
                self.active_tab = 1
                imgui.dummy(imgui.ImVec2(0.0, tab_pad))
                self.render_info_tab(info)
                imgui.end_tab_item()
            if imgui.begin_tab_item_simple("Settings"):
                self.active_tab = 2
                imgui.dummy(imgui.ImVec2(0.0, tab_pad))
                self.render_settings_tab(info)
                imgui.end_tab_item()
            if imgui.begin_tab_item_simple("Bookmarks"):
                self.active_tab = 3
                imgui.dummy(imgui.ImVec2(0.0, tab_pad))
                self.render_bookmarks_tab()
                imgui.end_tab_item()
            if imgui.begin_tab_item_simple("Maps"):
                self.active_tab = 4
                imgui.dummy(imgui.ImVec2(0.0, tab_pad))
                self.render_maps_tab()
                imgui.end_tab_item()
            imgui.end_tab_bar()
        imgui.end_child()

    def _compute_bottom_bar_height(self):
        style = imgui.get_style()
        row_h = imgui.get_frame_height() + style.cell_padding.y * 2.0
        status_h = imgui.get_text_line_height() + style.cell_padding.y * 2.0
        sep_text_h = imgui.get_text_line_height() + style.separator_text_padding.y * 2.0
        track_info_rows = 3.0 if self.SHOW_ALBUM else 2.0
        return (
            sep_text_h
            + row_h * track_info_rows
            + 1.0
            + status_h
            + style.item_spacing.y * 4.0
        )

    def show_gui(self):
        self.ensure_static_textures()
        self.sync_dynamic_textures()

        play_log_snapshot = None
        with self.lock:
            if self.play_log_dirty:
                play_log_snapshot = play_log.PlayLog(
                    path=self.play_log.path,
                    retention_hours=self.play_log.retention_hours,
                )
                play_log_snapshot.entries = list(self.play_log.entries)
                self.play_log_dirty = False
        if play_log_snapshot is not None:
            play_log_snapshot.save()

        vp = imgui.get_main_viewport()
        self.main_window_pos = (int(vp.pos.x), int(vp.pos.y))
        self.main_window_size = (int(vp.size.x), int(vp.size.y))

        # Keep idle FPS responsive enough for smooth radar animation when active
        runner_params = hello_imgui.get_runner_params()
        with self.lock:
            animating = (
                self.show_map_viewer
                and self.map_data["viewer_config"]["mode"] == 1
                and self.map_data["viewer_config"]["animate"]
                and len(self.weather_maps) > 1
            )
        runner_params.fps_idling.enable_idling = not (animating or (self.show_spectrum and self.playing))
        runner_params.fps_idling.fps_idle = 10.0

        with self.lock:
            info = {
                "callsign": self.stream_info["callsign"],
                "slogan": self.stream_info["slogan"],
                "title": self.stream_info["title"],
                "artist": self.stream_info["artist"],
                "album": self.stream_info["album"],
                "bitrate": self.stream_info["bitrate"],
                "mer": list(self.stream_info["mer"]),
                "ber": list(self.stream_info["ber"]),
                "gain": self.stream_info["gain"],
            }

        self.render_toolbar()
        self.render_tuning_bar()

        # Reserve space at the bottom for Track Info + Status Bar
        bottom_h = self._compute_bottom_bar_height()

        self.render_tabs(info, bottom_h)

        self.render_track_info(info)
        self.render_status_bar(info)

        self.render_map_viewer()
        self.render_track_log()
        self.render_spectrum()
        self.render_about_modal()
        self.render_error_modal()

    def shutdown(self):
        self.playing = False

        if self.radio:
            try:
                self.radio.stop()
                self.radio.close()
            except Exception as exc:
                logging.warning("Error closing radio on shutdown: %s", exc)
            self.radio = None

        # Stop audio worker cleanly
        with self.audio_cond:
            self.audio_buffer.clear()
            self.audio_stop = True
            self.audio_cond.notify_all()
        self.audio_thread.join(timeout=2.0)

        # Drain LOT queue cleanly before sending sentinel
        while not self.lot_queue.empty():
            try:
                self.lot_queue.get_nowait()
                self.lot_queue.task_done()
            except queue.Empty:
                break
        self.lot_queue.put(None)
        self.lot_thread.join(timeout=2.0)

        # Release GPU textures while rendering backend is still alive
        self.cover_texture = None
        self.cover_source_image = None
        self.cover_texture_size = None
        self.map_thumb_texture = None
        self.map_thumb_source_image = None
        self.map_thumb_texture_size = None
        self.viewer_texture = None
        self.viewer_cache.clear()
        self.icon_weather_texture = None
        self.logo_texture = None
        self.radar_key_texture = None
        self.spectrum_texture = None

        try:
            with self.lock:
                self.play_log.prune()
                self.play_log.save()
                self.play_log_dirty = False

            with open("config.json", mode="w") as file:
                sorted_bookmarks = sorted(self.bookmarks, key=lambda t: t[2])
                config = {
                    "config_version": self.VERSION,
                    "window_x": self.main_window_pos[0],
                    "window_y": self.main_window_pos[1],
                    "width": self.main_window_size[0],
                    "height": self.main_window_size[1],
                    "frequency": self.frequency,
                    "stream": int(self.stream),
                    "gain": self.gain,
                    "auto_gain": self.auto_gain,
                    "ppm_error": int(self.ppm_error),
                    "rtl": int(self.rtl_device),
                    "bookmarks": sorted_bookmarks,
                    "map_data": self.map_data,
                    "track_log_config": self.track_log_config,
                    "spectrum_config": self.spectrum_config,
                }
                json.dump(config, file, indent=2)

            with open("station_logos.json", mode="w") as file:
                json.dump(self.station_logos, file, indent=2)
        except OSError:
            logging.error("Unable to save config")

    def run(self):
        params = hello_imgui.RunnerParams()
        params.app_window_params.window_title = "NRSC5 GUI"
        params.app_window_params.window_geometry.size = self.main_window_size
        if self.has_saved_window_pos:
            params.app_window_params.window_geometry.position = self.main_window_pos
            params.app_window_params.window_geometry.position_mode = hello_imgui.WindowPositionMode.from_coords
        params.app_window_params.window_geometry.window_size_measure_mode = (
            hello_imgui.WindowSizeMeasureMode.screen_coords
        )
        params.imgui_window_params.default_imgui_window_type = (
            hello_imgui.DefaultImGuiWindowType.provide_full_screen_window
        )
        params.imgui_window_params.enable_viewports = True
        params.callbacks.default_icon_font = hello_imgui.DefaultIconFont.font_awesome6
        params.callbacks.post_init = self._configure_imgui
        params.callbacks.show_gui = self.show_gui
        params.callbacks.after_swap = self._apply_window_opacity
        params.callbacks.before_exit = self.shutdown
        params.ini_disable = True

        immapp.run(params)

    def _apply_window_opacity(self):
        apply_window_opacity(self.WINDOW_OPACITY, self._applied_window_opacity)

    def _configure_imgui(self):
        io = imgui.get_io()
        io.config_flags &= ~int(imgui.ConfigFlags_.docking_enable)
        io.config_windows_resize_from_edges = False
        io.config_viewports_no_auto_merge = True
        io.config_viewports_no_decoration = False
        io.config_viewports_no_default_parent = True
        io.config_viewports_platform_focus_sets_focus = False
        self._apply_window_opacity()


if __name__ == "__main__":
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    nrsc5_gui = NRSC5GUI()
    nrsc5_gui.run()

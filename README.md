# nrsc5-gui (ImGui Fork)

A personal fork of [nrsc5-gui](https://github.com/cmnybo/nrsc5-gui) — a graphical interface for [nrsc5](https://github.com/theori-io/nrsc5) for listening to FM HD Radio stations with an RTL-SDR dongle.

This fork replaces the original GTK/Glade interface with [Dear ImGui](https://github.com/ocornut/imgui) (via [imgui-bundle](https://pthom.github.io/imgui_bundle/)) and adds several features inspired by [nrsc5-studio](https://github.com/LTCAshraven/nrsc5-studio), including a live spectrogram/waterfall display and persistent track history logging.

> **Note:** This is a personal fork tailored to my own setup and preferences. You are welcome to use or modify it, **but it is provided as-is with no support promised.**

![nrsc5-gui](screenshots/nrsc5_gui.png)

## What Changed From Upstream

- **Dear ImGui UI (`imgui-bundle`)**: Dropped GTK and `.glade` layouts in favor of a self-contained GPU-rendered ImGui interface with multi-viewport popup windows, Font Awesome 6 icons, and tiling-window-manager-friendly popup/tooltip behavior.
- **Spectrogram & Waterfall (`spectrum.py`)**: Live 1.488 Msps I/Q FFT spectrum trace and 256-row rolling turbo-colormap waterfall with HD sideband markers, optional EMA smoothing, and click-to-tune snapping to the 200 kHz FM raster.
- **Track History (`play_log.py`)**: Per-station play log with Timeline and Top Played views, station-ID metadata filtering, deduplication/rate-limiting, configurable rolling retention (`1h`–`7d`), clipboard copy, and CSV export.
- **Audio & Event Buffering**: Pre-buffered PyAudio output (`AUDIO_PREBUFFER_FRAMES = 4`, bounded 32-frame queue) and a background LOT worker thread so disk I/O and map/image decoding do not stall `nrsc5` callbacks.
- **UI Tweaks**: Scaled album art (including upscaling to fit the pane), toggleable toolbar popups, optional Album display (`NRSC5GUI.SHOW_ALBUM`), and configurable window opacity (`NRSC5GUI.WINDOW_OPACITY` in `nrsc5_gui.py`).

## Dependencies

- **Python 3** (developed and tested on Python 3.13)
- **[nrsc5](https://github.com/theori-io/nrsc5)** (`libnrsc5.so` on Linux, `libnrsc5.dylib` on macOS, or `libnrsc5.dll` on Windows, installed somewhere on your dynamic library search path) + an RTL-SDR dongle and drivers
- Python packages:
  - `imgui-bundle`
  - `numpy`
  - `Pillow`
  - `pyaudio` (requires PortAudio)

Example installation on Linux (after building/installing `nrsc5` and PortAudio):

```bash
pip install imgui-bundle numpy Pillow pyaudio
```

## Running

Make sure the directory containing `nrsc5_gui.py` is writable (runtime files are stored alongside the script), then run:

```bash
python3 nrsc5_gui.py
```

On first run, the application creates `config.json`, `play_log.json`, `station_logos.json`, `aas/` (downloaded album art and station logos), and `map/` (traffic and weather radar maps) in the repository directory.

## Features & Usage

### Tuning & Main Window
- **Toolbar**: Play/Stop playback, Bookmark/Delete Bookmark, and toggle the **Map Viewer**, **Track History**, **Spectrogram**, and **About** windows.
- **Tuning Bar**: Set the FM **Frequency** (`88.1`–`107.9` MHz in `0.2` MHz steps; locked while playing) and select the HD **Stream** (`1`–`4`; switchable while playing).
- **Tabs**:
  - **Album Art**: Displays and scales the current track's album cover or station logo.
  - **Info**: Shows station callsign, slogan, audio bitrate, lower/upper MER (dB), and current/avg/min/max BER (%).
  - **Settings**: Configure RF **Gain** or **Auto** gain, crystal **PPM Error**, and **RTL Device** index (locked while playing).
  - **Bookmarks**: Sortable station list. Double-click a row to play; right-click for Play/Rename/Delete, or press `F2` to rename the selected bookmark.
  - **Maps**: Displays and scales the Traffic Map or Weather Radar.
- **Track Info & Status Bar**: Displays current Title, Artist (and optionally Album when `NRSC5GUI.SHOW_ALBUM = True`), callsign, bitrate, auto gain, and average error rate.

### Spectrogram & Waterfall
Open from the chart icon in the toolbar while playing (or stopped to inspect the last frame):
- **Top panel**: 1024-point Hann-windowed FFT centered on the tuned frequency (`1.488 Msps` span), 20 dB gridlines, shaded HD digital sidebands (`±129–199 kHz`), and 200 kHz FM channel markers.
- **Bottom panel**: 256-row rolling waterfall using a turbo colormap (newest data at the top).
- **Spectrum Smoothing**: Enable and adjust the EMA smoothing strength slider in the header (applies to the spectrum line only; the waterfall always shows raw intensity).
- **Click-to-Tune**: Left-click anywhere on the spectrogram or waterfall to snap to the nearest 200 kHz FM channel and retune.

### Track History
Open from the history icon in the toolbar:
- **Views**: Switch between **Timeline** (most recent first, hover time for full timestamp) and **Top Played** (aggregated play counts and last-played time) for the currently tuned `frequency-stream`.
- **Copy**: Right-click any row to copy `"Artist - Title"` to the clipboard.
- **Retention**: Click the rolling window button (`1h`, `6h`, `12h`, `24h`, `48h`, `72h`, `7d`; capped at 5,000 entries total). Persisted in `play_log.json`.
- **Export / Clear**: Export the current station's log to CSV or clear its history.

### Traffic & Weather Maps
When tuned to stations broadcasting TTN/iHeartMedia traffic or weather radar data:
- **Map Viewer**: Open from the weather icon in the toolbar to view full-size **Weather Radar** (with `radar_key.png` legend) or **Traffic Map**.
- **Options**: Toggle **Scale Radar** (fit to window, up to 600×600), **Animate Radar** (plays back up to 12 hours of cached radar frames), and **Animation Speed** (`0.10`–`2.00` seconds per frame).
- **Custom Base Map**: Weather overlays are composited onto a cropped region of `map.png` (OpenStreetMap zoom level 8, tiles `(35, 84)` to `(81, 110)`). You can regenerate `map.png` with `python3 build_map.py` or replace `map.png` with your own tile export; delete `map/base_map_*.png` afterward so cropped base maps are regenerated.

### Window Opacity & Album Display
By default, `NRSC5GUI.WINDOW_OPACITY` in `nrsc5_gui.py` is set to `0.8`. Change it to `1.0` if you want fully opaque windows.

By default, `NRSC5GUI.SHOW_ALBUM` in `nrsc5_gui.py` is set to `False`, hiding the Album field in Track Info and Track History. Change it to `True` to display the Album field.

## Tests

Run the unit test suite (covers DSP/spectrum logic, track history logging, audio/LOT buffering, and UI layout/helpers):

```bash
python3 -m unittest discover -s . -p "test_*.py"
```

## Credits & License

- Original `nrsc5-gui` by Cody Nybo and Clayton Smith ([cmnybo/nrsc5-gui](https://github.com/cmnybo/nrsc5-gui))
- `nrsc5` library by [theori-io/nrsc5](https://github.com/theori-io/nrsc5)
- Spectrogram/waterfall and track history features inspired by [nrsc5-studio](https://github.com/LTCAshraven/nrsc5-studio)

Licensed under the **GNU General Public License v3.0 (GPL-3.0)**, inherited from upstream `nrsc5-gui`.


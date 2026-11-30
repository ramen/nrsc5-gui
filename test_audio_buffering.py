import collections
import os
import queue
import tempfile
import threading
import time
import unittest
from unittest import mock

import nrsc5
import nrsc5_gui


class FakeStream:
    def __init__(self, written_event=None):
        self.written = []
        self.stopped = False
        self.closed = False
        self.lock = threading.Lock()
        self.written_event = written_event

    def write(self, data):
        with self.lock:
            self.written.append(data)
            if self.written_event is not None:
                self.written_event.set()

    def stop_stream(self):
        self.stopped = True

    def close(self):
        self.closed = True


class FakePyAudio:
    def __init__(self, stream):
        self._stream = stream
        self.open_kwargs = None
        self.terminated = False

    def get_default_output_device_info(self):
        return {"index": 0}

    def open(self, **kwargs):
        self.open_kwargs = kwargs
        return self._stream

    def terminate(self):
        self.terminated = True


def make_test_gui(fake_stream):
    fake_pa = FakePyAudio(fake_stream)
    with mock.patch("nrsc5_gui.pyaudio.PyAudio", return_value=fake_pa), \
         mock.patch.object(nrsc5_gui.NRSC5GUI, "load_settings"), \
         mock.patch.object(nrsc5_gui.NRSC5GUI, "process_weather_maps"):
        gui = nrsc5_gui.NRSC5GUI()
    return gui, fake_pa


def shutdown_test_gui(gui):
    with gui.audio_cond:
        gui.audio_buffer.clear()
        gui.audio_stop = True
        gui.audio_cond.notify_all()
    gui.audio_thread.join(timeout=2.0)

    while not gui.lot_queue.empty():
        try:
            gui.lot_queue.get_nowait()
            gui.lot_queue.task_done()
        except queue.Empty:
            break
    gui.lot_queue.put(None)
    gui.lot_thread.join(timeout=2.0)


class AudioBufferingTests(unittest.TestCase):
    def test_prebuffers_and_recovers_after_underrun(self):
        written_event = threading.Event()
        stream = FakeStream(written_event=written_event)
        gui, fake_pa = make_test_gui(stream)
        try:
            self.assertEqual(fake_pa.open_kwargs["frames_per_buffer"], gui.AUDIO_FRAMES_PER_BUFFER)

            # Fewer than AUDIO_PREBUFFER_FRAMES must stay buffered without writing
            for i in range(gui.AUDIO_PREBUFFER_FRAMES - 1):
                gui.enqueue_audio(f"f{i}".encode())
            time.sleep(0.05)
            with stream.lock:
                self.assertEqual(stream.written, [])
            self.assertEqual(gui.audio_underruns, 0)

            # Reaching AUDIO_PREBUFFER_FRAMES triggers playback of all buffered frames
            gui.enqueue_audio(b"f_trigger")
            self.assertTrue(written_event.wait(timeout=1.0))
            deadline = time.monotonic() + 1.0
            while time.monotonic() < deadline:
                with stream.lock:
                    if len(stream.written) == gui.AUDIO_PREBUFFER_FRAMES:
                        break
                time.sleep(0.01)

            with stream.lock:
                self.assertEqual(
                    stream.written,
                    [f"f{i}".encode() for i in range(gui.AUDIO_PREBUFFER_FRAMES - 1)] + [b"f_trigger"],
                )

            # Wait briefly for audio_worker to hit empty buffer and re-enter pre-buffering
            deadline = time.monotonic() + 1.0
            while time.monotonic() < deadline and not gui.audio_buffering:
                time.sleep(0.01)
            self.assertTrue(gui.audio_buffering)
            self.assertGreaterEqual(gui.audio_underruns, 1)

            # A single new frame should be held in pre-buffer rather than immediately written
            written_event.clear()
            gui.enqueue_audio(b"after_underrun")
            time.sleep(0.05)
            with stream.lock:
                self.assertEqual(len(stream.written), gui.AUDIO_PREBUFFER_FRAMES)
        finally:
            shutdown_test_gui(gui)

        self.assertTrue(stream.stopped)
        self.assertTrue(stream.closed)
        self.assertTrue(fake_pa.terminated)

    def test_overrun_drops_oldest_frame_without_blocking(self):
        stream = FakeStream()
        gui, _ = make_test_gui(stream)
        try:
            # Hold audio_cond or pause worker? Even simpler: stop audio_worker first or test buffer cap
            with gui.audio_cond:
                gui.audio_stop = True
                gui.audio_cond.notify_all()
            gui.audio_thread.join(timeout=2.0)

            with gui.audio_cond:
                gui.audio_stop = False

            total = gui.AUDIO_BUFFER_MAX_FRAMES + 5
            for i in range(total):
                gui.enqueue_audio(f"frame-{i}".encode())

            self.assertEqual(len(gui.audio_buffer), gui.AUDIO_BUFFER_MAX_FRAMES)
            self.assertEqual(gui.audio_overruns, 5)
            self.assertEqual(gui.audio_buffer[0], b"frame-5")
            self.assertEqual(gui.audio_buffer[-1], f"frame-{total - 1}".encode())
        finally:
            shutdown_test_gui(gui)

    def test_stream_change_clears_buffer_and_resets_prebuffer(self):
        stream = FakeStream()
        gui, _ = make_test_gui(stream)
        try:
            with gui.audio_cond:
                gui.audio_buffering = False
                gui.audio_buffer.extend([b"old1", b"old2"])

            gui.stream = 2
            gui.on_stream_changed()

            with gui.audio_cond:
                self.assertEqual(len(gui.audio_buffer), 0)
                self.assertTrue(gui.audio_buffering)
        finally:
            shutdown_test_gui(gui)

    def test_lot_event_offloaded_and_ignores_stale_station_cover(self):
        stream = FakeStream()
        gui, _ = make_test_gui(stream)
        try:
            with tempfile.TemporaryDirectory() as tmpdir:
                gui.aas_dir = tmpdir
                gui.playing = True
                gui.station_str = "91.5"
                gui.stream_num = 1
                gui.streams[1]["image"] = 5101

                # Simulate LOT callback on station 91.5, stream 1
                lot_evt = nrsc5.LOT(5101, 42, nrsc5.MIMEType.JPEG, "cover.jpg", b"jpegdata")
                gui.callback(nrsc5.EventType.LOT, lot_evt)

                # Wait for lot_worker to process
                gui.lot_queue.join()
                self.assertTrue(os.path.isfile(os.path.join(tmpdir, "cover.jpg")))
                self.assertEqual(gui.stream_info["cover"], "cover.jpg")

                # If station changed before queued LOT runs, stream_info["cover"] must not be clobbered
                gui.station_str = "94.5"
                gui._process_lot_event(
                    5101, "old_cover.jpg", b"olddata", -1, -1, [{}, {"image": 5101}, {}, {}], "91.5"
                )
                self.assertEqual(gui.stream_info["cover"], "cover.jpg")
        finally:
            shutdown_test_gui(gui)


if __name__ == "__main__":
    unittest.main()

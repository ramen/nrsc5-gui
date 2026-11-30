import csv
import os
import tempfile
import unittest

import play_log


class PlayLogTests(unittest.TestCase):
    def test_station_string_filtering(self):
        self.assertTrue(play_log.is_likely_station_string("KEGL 97.1", call_sign="KEGL", frequency=97.1))
        self.assertTrue(play_log.is_likely_station_string("103.7 The Mix", frequency=103.7))
        self.assertTrue(play_log.is_likely_station_string("More Music FM", frequency=99.9))
        self.assertTrue(play_log.is_likely_station_string("HD2 Rocks", frequency=99.9))
        self.assertTrue(play_log.is_likely_station_string("Public Radio", slogan="Public Radio"))
        self.assertFalse(play_log.is_likely_station_string("Bohemian Rhapsody", call_sign="KEGL", frequency=97.1))
        self.assertFalse(play_log.is_likely_station_string("It's a Long Way", call_sign="AB", frequency=99.9))

    def test_dedup_and_rate_limit_per_station(self):
        log = play_log.PlayLog(path="")
        t0 = 1_700_000_000_000

        # First entry on 91.5-2
        self.assertTrue(log.try_push(t0, "Song A", "Artist 1", 91.5, 2, album="Album X", call_sign="KJZZ"))
        # Same song on a different stream (91.5-1) milliseconds later is allowed
        self.assertTrue(log.try_push(t0 + 100, "Song A", "Artist 1", 91.5, 1, call_sign="KJZZ"))
        # Same song on same station is deduped
        self.assertFalse(log.try_push(t0 + 60_000, "Song A", "Artist 1", 91.5, 2, call_sign="KJZZ"))
        # Different song on same station within 30s rate-limit is rejected
        self.assertFalse(log.try_push(t0 + 5_000, "Song B", "Artist 2", 91.5, 2, call_sign="KJZZ"))
        # Different song after 30s is accepted
        self.assertTrue(log.try_push(t0 + 31_000, "Song B", "Artist 2", 91.5, 2, call_sign="KJZZ"))

        entries_915_2 = log.entries_for_station(91.5, 2)
        self.assertEqual([e.title for e in entries_915_2], ["Song A", "Song B"])
        self.assertEqual(len(log.entries_for_station(91.5, 1)), 1)

    def test_persistence_pruning_clear_and_csv_export(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            log_path = os.path.join(tmpdir, "play_log.json")
            csv_path = os.path.join(tmpdir, "out.csv")

            now = play_log.now_millis()
            old_ts = now - (25 * 3600 * 1000)
            recent_ts = now - (60 * 1000)

            log = play_log.PlayLog(path=log_path, retention_hours=24)
            log.entries.append(play_log.PlayEntry(old_ts, "Old Song", "Old Artist", 91.5, 2))
            self.assertTrue(log.try_push(recent_ts, "New Song", "New Artist", 91.5, 2, album="New Album"))
            self.assertTrue(log.try_push(recent_ts, "Other Song", "Other Artist", 100.7, 1))
            log.save()

            loaded = play_log.PlayLog.load(log_path, retention_hours=24)
            self.assertEqual(len(loaded.entries_for_station(91.5, 2)), 1)
            self.assertEqual(loaded.entries_for_station(91.5, 2)[0].title, "New Song")
            self.assertEqual(len(loaded.entries_for_station(100.7, 1)), 1)

            exported_count = loaded.export_csv(csv_path, frequency=91.5, stream=2)
            self.assertEqual(exported_count, 1)
            with open(csv_path, "r", encoding="utf-8", newline="") as f:
                rows = list(csv.reader(f))
            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[1][1:5], ["New Artist", "New Song", "New Album", "91.5-2"])

            self.assertTrue(loaded.clear_station(91.5, 2))
            self.assertEqual(len(loaded.entries_for_station(91.5, 2)), 0)
            self.assertEqual(len(loaded.entries_for_station(100.7, 1)), 1)


if __name__ == "__main__":
    unittest.main()

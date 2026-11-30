import csv
import json
import logging
import os
import re
import time
from collections import deque
from dataclasses import asdict, dataclass
from datetime import datetime

DEFAULT_RETENTION_HOURS = 24
MIN_RETENTION_HOURS = 1
MAX_RETENTION_HOURS = 168
RETENTION_CHOICES = (1, 6, 12, 24, 48, 72, 168)

HARD_CAP = 5000
PUSH_RATE_LIMIT_MS = 30_000

_BROADCAST_TOKENS = frozenset({"fm", "am", "mhz", "hd1", "hd2", "hd3", "hd4"})
_TOKEN_SPLIT_RE = re.compile(r"[^a-z0-9]+")


def now_millis() -> int:
    return int(time.time() * 1000)


def clamp_retention(hours: int) -> int:
    try:
        h = int(hours)
    except (TypeError, ValueError):
        return DEFAULT_RETENTION_HOURS
    return max(MIN_RETENTION_HOURS, min(MAX_RETENTION_HOURS, h))


def format_retention(hours: int) -> str:
    if hours >= 24 and hours % 24 == 0:
        days = hours // 24
        return f"{days}d"
    return f"{hours}h"


def fmt_local_hhmm(ts_millis: int) -> str:
    try:
        return datetime.fromtimestamp(ts_millis / 1000.0).strftime("%H:%M")
    except (OSError, OverflowError, ValueError):
        return ""


def fmt_local_datetime(ts_millis: int) -> str:
    try:
        return datetime.fromtimestamp(ts_millis / 1000.0).strftime("%Y-%m-%d %H:%M:%S")
    except (OSError, OverflowError, ValueError):
        return ""


def fmt_local_iso(ts_millis: int) -> str:
    try:
        return datetime.fromtimestamp(ts_millis / 1000.0).astimezone().isoformat(timespec="seconds")
    except (OSError, OverflowError, ValueError):
        return ""


def suggested_csv_filename() -> str:
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    return f"nrsc5-gui-playlog-{stamp}.csv"


def station_key(frequency: float, stream: int) -> tuple[int, int]:
    return (int(round(float(frequency) * 10)), int(stream))


def is_likely_station_string(
    field: str,
    call_sign: str = "",
    frequency: float = 0.0,
    slogan: str = "",
) -> bool:
    """Heuristic filter for station IDs/slogans wedged into title/artist fields."""
    stripped = field.strip()
    if not stripped:
        return False
    lower = stripped.lower()

    cs = call_sign.strip().lower()
    if len(cs) >= 3 and cs in lower:
        return True

    sl = slogan.strip().lower()
    if len(sl) >= 3 and lower == sl:
        return True

    if frequency > 0.0:
        freq_str = f"{frequency:.1f}"
        if freq_str in lower:
            return True

    for word in _TOKEN_SPLIT_RE.split(lower):
        if word in _BROADCAST_TOKENS:
            return True

    return False


@dataclass
class PlayEntry:
    ts_millis: int
    title: str
    artist: str
    frequency: float
    stream: int
    album: str = ""

    @property
    def station_label(self) -> str:
        return f"{self.frequency:.1f}-{self.stream}"

    @property
    def station_key(self) -> tuple[int, int]:
        return station_key(self.frequency, self.stream)


class PlayLog:
    DEFAULT_FILENAME = "play_log.json"

    def __init__(self, path: str = DEFAULT_FILENAME, retention_hours: int = DEFAULT_RETENTION_HOURS):
        self.path = path
        self.entries: deque[PlayEntry] = deque()
        self.retention_hours = clamp_retention(retention_hours)

    @classmethod
    def load(cls, path: str = DEFAULT_FILENAME, retention_hours: int = DEFAULT_RETENTION_HOURS) -> "PlayLog":
        log = cls(path=path, retention_hours=retention_hours)
        if path and os.path.isfile(path):
            try:
                with open(path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                raw_entries = data.get("entries", []) if isinstance(data, dict) else []
                for item in raw_entries:
                    if not isinstance(item, dict):
                        continue
                    try:
                        entry = PlayEntry(
                            ts_millis=int(item["ts_millis"]),
                            title=str(item["title"]),
                            artist=str(item["artist"]),
                            frequency=round(float(item["frequency"]), 1),
                            stream=int(item["stream"]),
                            album=str(item.get("album", "")),
                        )
                    except (KeyError, TypeError, ValueError):
                        continue
                    if entry.title and entry.artist:
                        log.entries.append(entry)
            except (OSError, json.JSONDecodeError, TypeError, ValueError) as exc:
                logging.warning("Unable to load play log %s: %s", path, exc)
        log.prune()
        return log

    def save(self) -> None:
        if not self.path:
            return
        parent = os.path.dirname(os.path.abspath(self.path))
        if parent and not os.path.isdir(parent):
            try:
                os.makedirs(parent, exist_ok=True)
            except OSError:
                return
        payload = {"entries": [asdict(e) for e in self.entries]}
        tmp_path = f"{self.path}.tmp"
        try:
            with open(tmp_path, "w", encoding="utf-8") as f:
                json.dump(payload, f, indent=2)
            os.replace(tmp_path, self.path)
        except OSError as exc:
            logging.warning("Unable to save play log %s: %s", self.path, exc)

    def set_retention_hours(self, hours: int, current_millis: int | None = None) -> bool:
        self.retention_hours = clamp_retention(hours)
        return self.prune(current_millis)

    def prune(self, current_millis: int | None = None) -> bool:
        now_ms = now_millis() if current_millis is None else current_millis
        cutoff = now_ms - (self.retention_hours * 3600 * 1000)
        removed = False
        while self.entries and self.entries[0].ts_millis < cutoff:
            self.entries.popleft()
            removed = True
        return removed

    def try_push(
        self,
        ts_millis: int,
        title: str,
        artist: str,
        frequency: float,
        stream: int,
        album: str = "",
        call_sign: str = "",
        slogan: str = "",
    ) -> bool:
        title = title.strip()
        artist = artist.strip()
        album = album.strip()
        if not title or not artist:
            return False

        freq = round(float(frequency), 1)
        stream = int(stream)

        if is_likely_station_string(title, call_sign, freq, slogan) or is_likely_station_string(
            artist, call_sign, freq, slogan
        ):
            return False

        key = station_key(freq, stream)
        for last in reversed(self.entries):
            if last.station_key == key:
                if last.title == title and last.artist == artist:
                    return False
                if (ts_millis - last.ts_millis) < PUSH_RATE_LIMIT_MS:
                    return False
                break

        self.entries.append(
            PlayEntry(
                ts_millis=int(ts_millis),
                title=title,
                artist=artist,
                frequency=freq,
                stream=stream,
                album=album,
            )
        )
        while len(self.entries) > HARD_CAP:
            self.entries.popleft()
        self.prune(ts_millis)
        return True

    def entries_for_station(self, frequency: float, stream: int) -> list[PlayEntry]:
        key = station_key(frequency, stream)
        return [e for e in self.entries if e.station_key == key]

    def clear_station(self, frequency: float, stream: int) -> bool:
        key = station_key(frequency, stream)
        kept = [e for e in self.entries if e.station_key != key]
        if len(kept) == len(self.entries):
            return False
        self.entries = deque(kept)
        return True

    def clear_all(self) -> None:
        self.entries.clear()

    def export_csv(self, path: str, frequency: float | None = None, stream: int | None = None) -> int:
        if frequency is not None and stream is not None:
            rows = self.entries_for_station(frequency, stream)
        else:
            rows = list(self.entries)

        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["timestamp_iso", "artist", "title", "album", "station", "frequency_mhz", "stream"])
            for e in rows:
                writer.writerow(
                    [
                        fmt_local_iso(e.ts_millis),
                        e.artist,
                        e.title,
                        e.album,
                        e.station_label,
                        f"{e.frequency:.1f}",
                        e.stream,
                    ]
                )
        return len(rows)

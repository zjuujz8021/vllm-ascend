# SPDX-License-Identifier: Apache-2.0
"""Average the request traces in one D node's local directory by decode round."""

import fcntl
import json
import logging
from collections import Counter, defaultdict
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

logger = logging.getLogger(__name__)
FIELDS = ("scratch_hit", "scratch_miss", "fixed_hit", "live_hit")
COUNT_FIELDS = ("topk_total", *FIELDS)


def _mean_record(step, sums):
    return {
        "round": step,
        "sample_count": sums["samples"],
        "topk_total": sums["topk_total"] / sums["samples"],
        "cache_miss_rate": sums["cache_miss_rate"] / sums["valid_rates"] if sums["valid_rates"] else None,
        **{field: sums[field] / sums["samples"] for field in FIELDS},
    }


def _add_sample(sums, row):
    sums.update({field: row[field] for field in COUNT_FIELDS})
    sums["samples"] += 1
    if row["cache_miss_rate"] is not None:
        sums["cache_miss_rate"] += row["cache_miss_rate"]
        sums["valid_rates"] += 1


@contextmanager
def atomic_text_file(path):
    with TemporaryDirectory(dir=path.parent) as staging:
        temporary = Path(staging) / path.name
        with temporary.open("w", encoding="utf-8") as stream:
            yield stream
        temporary.replace(path)


class NodeRoundSummary:
    def __init__(self, directory):
        self.directory = directory
        self.output = directory / "total.jsonl"
        self.offsets = {}
        self.rounds = defaultdict(Counter)

    def publish(self):
        if not self.directory.is_dir():
            return
        try:
            # Local DP replicas have independent writers. Serialize snapshots
            # so an older view cannot overwrite a newer one.
            with (self.directory / ".total.lock").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                self._update()
                with atomic_text_file(self.output) as out:
                    overall = Counter()
                    for step, sums in sorted(self.rounds.items()):
                        record = _mean_record(step, sums)
                        out.write(json.dumps(record) + "\n")
                        _add_sample(overall, record)
                    if overall:
                        out.write(json.dumps(_mean_record("all", overall)) + "\n")
        except (OSError, ValueError, KeyError):
            logger.exception("Could not summarize DCP KV hit traces in %s", self.directory)

    def _update(self):
        # An idle replica may already have summarized most of a long run.
        # Reopen only files with new rows; rebuild if input traces were replaced.
        files = {}
        for path in self.directory.glob("*.jsonl"):
            if path != self.output:
                stat = path.stat()
                files[path, stat.st_dev, stat.st_ino] = stat.st_size
        if any(files.get(key, -1) < offset for key, offset in self.offsets.items()):
            self.offsets.clear()
            self.rounds.clear()
        for key, size in files.items():
            offset = self.offsets.get(key, 0)
            if offset == size:
                continue
            with key[0].open("rb") as stream:
                stream.seek(offset)
                while stream.tell() < size:
                    line = stream.readline()
                    if not line.endswith(b"\n"):
                        break
                    row = json.loads(line)
                    # Older request traces recorded counts without a miss rate.
                    if "cache_miss_rate" not in row:
                        row["cache_miss_rate"] = row["scratch_miss"] / row["topk_total"] if row["topk_total"] else None
                    _add_sample(self.rounds[row["round"]], row)
                    self.offsets[key] = stream.tell()

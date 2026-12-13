"""Bounded RAM cache of exact, valid Sentinel coarse states. No cached encounters."""
import hashlib
import threading
from collections import OrderedDict, defaultdict
from datetime import timedelta

import numpy as np

from app import config
from app.services import compute_metrics, orbit_service, satellite_service

_WIDTH = 256
# Two FP64 vectors and one validity byte per minute, plus key/array/LRU overhead.
_BLOCK_BYTES = _WIDTH * 49 + 1024
_lock = threading.Lock()
_blocks = OrderedDict()


def clear():
    with _lock:
        _blocks.clear()


def _segments(times):
    start = times[0]
    # Preserve the seconds and microseconds of the original UTC grid.
    minute = start.toordinal() * 1440 + start.hour * 60 + start.minute
    offset = minute % _WIDTH
    for left in range(-offset, len(times), _WIDTH):
        begin = max(0, left)
        end = min(len(times), left + _WIDTH)
        yield start + timedelta(minutes=left), slice(begin, end), slice(begin-left, end-left)


def window(records, times, job, reference):
    """Recompute gaps only. A failed window uses the original warning/mask path."""
    capacity = config.SENTINEL_STATE_CACHE_MIB * 1048576 // _BLOCK_BYTES
    free = compute_metrics.memory()[1]
    if not capacity or (free is not None and free < 1024):
        clear()
        return reference(records, times)
    if not times or any(b - a != timedelta(minutes=1) for a, b in zip(times, times[1:])):
        return reference(records, times)

    # Only Sentinel takes this lock. Manual work never waits on the state cache.
    with _lock:
        while len(_blocks) > capacity:
            _blocks.popitem(last=False)
        ts = satellite_service.get_shared_timescale()
        segments = list(_segments(times))
        keys = []
        for rec in records:
            version = hashlib.sha256(repr((rec.epoch, sorted(rec.raw_omm.items()))).encode()).digest()
            keys.append((rec.norad_cat_id, version, ts, config.FAST_SGP4, "SGP4-GCRS-f64"))
        shape = (len(records), len(times))
        pos = np.empty((*shape, 3))
        vel = np.empty_like(pos)
        valid = np.zeros(shape, dtype=bool)
        missing = defaultdict(list)
        for row, identity in enumerate(keys):
            for stamp, dst, src in segments:
                key = identity, stamp
                block = _blocks.get(key)
                if block is not None:
                    _blocks.move_to_end(key)
                    pos[row, dst], vel[row, dst], valid[row, dst] = (a[src] for a in block)
            gaps = np.flatnonzero(~valid[row])
            if gaps.size:
                # Coalesce fragmented misses to keep the number of calls bounded.
                missing[int(gaps[0]), int(gaps[-1])+1].append(row)

        computed = 0
        for (lo, hi), rows in missing.items():
            if job.interrupted():
                return pos, vel, valid, []
            result = orbit_service.propagate_batch([records[r] for r in rows], times[lo:hi])
            if result.warnings or not result.validity_mask.all():
                return reference(records, times)
            pos[rows, lo:hi] = result.positions_km
            vel[rows, lo:hi] = result.velocities_km_s
            valid[rows, lo:hi] = True
            computed += len(rows) * (hi-lo)
            del result
        if not job.interrupted():
            for rows in missing.values():
                for row in rows:
                    for stamp, src, dst in segments:
                        key = keys[row], stamp
                        if key not in _blocks:
                            if len(_blocks) >= capacity:
                                _blocks.popitem(last=False)
                            _blocks[key] = (np.empty((_WIDTH, 3)), np.empty((_WIDTH, 3)),
                                            np.zeros(_WIDTH, dtype=bool))
                        p, v, ok = _blocks[key]
                        p[dst], v[dst], ok[dst] = pos[row, src], vel[row, src], True
            job.reused_states += valid.size - computed
            job.coarse_states += valid.size
        return pos, vel, valid, []

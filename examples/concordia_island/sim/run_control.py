# Copyright 2026 DeepMind Technologies Limited.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Controls for long runs: clean early stop and logs streamed to disk."""

from collections.abc import Sequence
import datetime
import json
import os
import signal
import threading
from typing import Any

from absl import logging

STOP_FILE = 'STOP'


class EarlyStop:
  """Ends a run cleanly, so the final survey and all outputs are still written.

  A stop is requested by creating ``<output_dir>/STOP``, by sending the process
  SIGTERM, or by the simulated clock reaching ``stop_at``. The engine then sees
  the game master asking to terminate and returns normally.
  """

  def __init__(self, output_dir: str, stop_at: str = ''):
    self._stop_file = os.path.join(output_dir, STOP_FILE)
    self._stop_at = (
        datetime.datetime.fromisoformat(stop_at) if stop_at else None
    )
    self._event = threading.Event()
    self.reason = ''
    if os.path.exists(self._stop_file):
      os.remove(self._stop_file)  # Left over from an earlier run.

  def request(self, reason: str) -> None:
    if not self._event.is_set():
      self.reason = reason
      self._event.set()
      logging.info('Stopping the run early: %s', reason)

  def check(self, sim_now: datetime.datetime | None = None) -> bool:
    if os.path.exists(self._stop_file):
      self.request('STOP file')
    if self._stop_at and sim_now and sim_now >= self._stop_at:
      self.request(f'reached --stop_at={self._stop_at.isoformat()}')
    return self._event.is_set()

  def install(self, engine: Any) -> None:
    """Makes `engine` terminate once a stop has been requested."""
    original = engine.terminate

    def terminate(game_master, verbose=False):
      return self.check() or original(game_master, verbose)

    engine.terminate = terminate
    if threading.current_thread() is threading.main_thread():
      signal.signal(signal.SIGTERM, lambda *_: self.request('SIGTERM'))


class LogStreamer:
  """Writes each turn's log to disk instead of keeping it all in memory.

  The async engine otherwise holds every turn's full log, prompts included,
  until the run ends, and each component keeps every value it has logged.
  """

  def __init__(self, output_dir: str, engine: Any, agents: Sequence[Any]):
    self._path = os.path.join(output_dir, 'raw_log.jsonl')
    self._collector = getattr(engine, '_collector', None)
    self._agents = list(agents)
    self._lock = threading.Lock()
    self.entries_written = 0
    with open(self._path, 'w', encoding='utf-8'):
      pass

  def flush(self, sanitize=lambda entry: entry) -> None:
    with self._lock:
      if self._collector is not None:
        entries: list[Any] = []
        self._collector.materialize(entries)
        with open(self._path, 'a', encoding='utf-8') as f:
          for entry in entries:
            f.write(json.dumps(sanitize(dict(entry)), default=str) + '\n')
        self.entries_written += len(entries)
      # Only the latest value of each log channel is ever read back.
      for agent in self._agents:
        measurements = getattr(agent, 'measurements', None)
        if measurements is None:
          continue
        for channel in measurements.available_channels():
          del measurements.get_channel(channel)[:-1]

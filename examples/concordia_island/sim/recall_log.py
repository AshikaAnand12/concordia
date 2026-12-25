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

"""Records when marked memories (e.g. rehearsals) are retrieved.

A retrieval means a memory was returned to a component; it does not show that
the model used it.
"""

import collections
from collections.abc import Callable, Iterator
import contextlib
import json
import re
import threading
from typing import Any

_METHODS = ('retrieve_associative', 'retrieve_recent', 'scan')
_STAMP_RE = re.compile(r'^\[([^\]]+)\]')
_local = threading.local()


@contextlib.contextmanager
def unrecorded() -> Iterator[None]:
  """Retrievals made inside this block are not counted."""
  previous = getattr(_local, 'off', False)
  _local.off = True
  try:
    yield
  finally:
    _local.off = previous


class RecallLog:
  """Counts retrievals from memory banks and logs those hitting `marker`."""

  def __init__(
      self, path: str, marker: str, clock: Callable[[], str] = lambda: ''
  ):
    self._path = path
    self._marker = marker
    self._clock = clock
    self._lock = threading.Lock()
    self._counts: dict[str, collections.Counter] = {}
    with open(path, 'w', encoding='utf-8'):
      pass

  def watch(self, agent_name: str, bank: Any) -> None:
    counts = self._counts.setdefault(agent_name, collections.Counter())
    for method in _METHODS:
      original = getattr(bank, method)
      setattr(bank, method, self._wrap(agent_name, method, original, counts))

  def _wrap(self, agent_name, method, original, counts):
    def wrapped(*args, **kwargs):
      result = original(*args, **kwargs)
      if not getattr(_local, 'off', False):
        self._record(agent_name, method, result, counts)
      return result

    return wrapped

  def _record(self, agent_name, method, result, counts) -> None:
    stamps = []
    for memory in result:
      if self._marker in memory:
        match = _STAMP_RE.match(memory)
        stamps.append(match.group(1) if match else '')
    with self._lock:
      counts[f'{method}_calls'] += 1
      if not stamps:
        return
      counts[f'{method}_calls_with_marked_memory'] += 1
      with open(self._path, 'a', encoding='utf-8') as f:
        f.write(
            json.dumps({
                'sim_time': self._clock(),
                'agent': agent_name,
                'method': method,
                'recalled': stamps,
            })
            + '\n'
        )

  def summary(self) -> dict[str, dict[str, int]]:
    with self._lock:
      return {name: dict(c) for name, c in self._counts.items()}

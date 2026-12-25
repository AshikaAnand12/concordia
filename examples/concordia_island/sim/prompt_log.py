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

"""Logs prompts, to measure how often rehearsal memories reach the model.

Every action decision's prompt is logged, and so is any other prompt that
contains a rehearsal. A rehearsal is found by its own wording, so one that a
component summarised or paraphrased first is not counted. A rehearsal being in
a prompt does not show that the model used it.
"""

import collections
from collections.abc import Callable, Collection, Iterator, Mapping, Sequence
import contextlib
import json
import re
import threading
from typing import Any

from concordia.language_model import language_model
from typing_extensions import override

ACTION = 'action'
REHEARSAL_EXERCISE = 'rehearsal_exercise'
OTHER = 'other'

_local = threading.local()


@contextlib.contextmanager
def purpose(
    name: str, agent: str = ''
) -> Iterator[dict[str, Any]]:
  """Labels the model calls made by this thread inside the block."""
  previous = getattr(_local, 'scope', None)
  _local.scope = {'purpose': name, 'agent': agent, 'own_rehearsal': False}
  try:
    yield _local.scope
  finally:
    _local.scope = previous


class PromptLog:
  """Writes prompts to a JSONL file and counts those holding a rehearsal."""

  def __init__(self, path: str, marker: str):
    self._path = path
    # Matches the opening of a rehearsal memory: its time stamp and owner.
    self._rehearsal_re = re.compile(
        r'\[([^\]\n]+)\] Before going to sleep, ([^\n]+?) '
        + re.escape(marker)
    )
    self._clock: Callable[[], str] = lambda: ''
    self._lock = threading.Lock()
    self._counts: dict[str, collections.Counter] = collections.defaultdict(
        collections.Counter
    )
    with open(path, 'w', encoding='utf-8'):
      pass

  def set_clock(self, clock: Callable[[], str]) -> None:
    self._clock = clock

  def wrap(
      self, model: language_model.LanguageModel
  ) -> language_model.LanguageModel:
    return _LoggedModel(model, self)

  def watch(self, agent_name: str, act_component: Any) -> None:
    """Marks the model calls made to decide `agent_name`'s actions."""
    original = act_component.get_action_attempt

    def get_action_attempt(*args, **kwargs):
      with purpose(ACTION, agent_name) as scope:
        result = original(*args, **kwargs)
      with self._lock:
        self._counts[agent_name]['action_decisions'] += 1
        if scope['own_rehearsal']:
          self._counts[agent_name]['action_decisions_with_rehearsal'] += 1
      return result

    act_component.get_action_attempt = get_action_attempt

  def record(self, method: str, prompt: str, response: str | None) -> None:
    """Logs one model call if it is an action or contains a rehearsal."""
    scope = getattr(_local, 'scope', None) or {'purpose': OTHER, 'agent': ''}
    found = self._rehearsal_re.findall(prompt)
    if not found and scope['purpose'] != ACTION:
      return
    owners = {owner for _, owner in found}
    if scope['agent'] in owners:
      scope['own_rehearsal'] = True
    entry = {
        'sim_time': self._clock(),
        'purpose': scope['purpose'],
        'agent': scope['agent'],
        'method': method,
        'rehearsals': [{'agent': o, 'stamp': s} for s, o in found],
        'prompt': prompt,
        'response': response,
    }
    with self._lock:
      # Action decisions are counted once each, in `watch`.
      if scope['purpose'] != ACTION:
        for owner in owners:
          self._counts[owner][f"{scope['purpose']}_calls_with_rehearsal"] += 1
      with open(self._path, 'a', encoding='utf-8') as f:
        f.write(json.dumps(entry) + '\n')

  def summary(self) -> dict[str, dict[str, int]]:
    with self._lock:
      return {name: dict(c) for name, c in self._counts.items()}


class _LoggedModel(language_model.LanguageModel):
  """Passes calls to a model and reports them to a PromptLog."""

  def __init__(self, model: language_model.LanguageModel, log: PromptLog):
    self._model = model
    self._log = log

  @override
  def sample_text(
      self,
      prompt: str,
      *,
      max_tokens: int = language_model.DEFAULT_MAX_TOKENS,
      terminators: Collection[str] = language_model.DEFAULT_TERMINATORS,
      temperature: float = language_model.DEFAULT_TEMPERATURE,
      top_p: float = language_model.DEFAULT_TOP_P,
      top_k: int = language_model.DEFAULT_TOP_K,
      timeout: float = language_model.DEFAULT_TIMEOUT_SECONDS,
      seed: int | None = None,
  ) -> str:
    response = None
    try:
      response = self._model.sample_text(
          prompt,
          max_tokens=max_tokens,
          terminators=terminators,
          temperature=temperature,
          top_p=top_p,
          top_k=top_k,
          timeout=timeout,
          seed=seed,
      )
      return response
    finally:
      self._log.record('sample_text', prompt, response)

  @override
  def sample_choice(
      self,
      prompt: str,
      responses: Sequence[str],
      *,
      seed: int | None = None,
  ) -> tuple[int, str, Mapping[str, Any]]:
    choice = None
    try:
      result = self._model.sample_choice(prompt, responses, seed=seed)
      choice = result[1]
      return result
    finally:
      self._log.record('sample_choice', prompt, choice)

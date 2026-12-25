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

"""NightlyRescripting: an optional pre-sleep positive-rescripting exercise.

An experimental manipulation for treated agents. Once per simulated day, in
the last waking tick (9-11 PM with the default 2-hour ticks), the agent:

  1. Checks whether it had an interaction today that left it with a negative
     emotion (anger, hurt, sadness, embarrassment, anxiety, frustration).
  2. If so, recalls the single most upsetting interaction.
  3. Mentally rehearses two or three more constructive ways it could have
     reacted (reappraisal, calm assertiveness, self-compassion) and how the
     interaction might then have gone.

The rehearsal is added to the agent's associative memory in plain, everyday
words so it can be retrieved on later days and influence behaviour. The entry
deliberately carries no tag or technique name: the agent reads its memories, so
a label would tell it that it is receiving an intervention. The memory of what actually happened is kept: the rehearsal is an
imagined alternative, not a rewrite of the facts.

Time cost: the exercise occupies ``duration_ticks`` of the last waking tick
(0.5 = the final hour, 1.0 = the whole tick). The clock only advances in
whole ticks, so this is expressed to the agent as a constraint on what it does
in that tick, and the memory entry is time-stamped when the exercise starts.

Only something that happened today is rehearsed. The model sees today's
memories and no older ones, and the chosen moment is then checked: a moment
that was only remembered or talked about today, in which nobody else did
anything hurtful, or that an earlier night already covered, is skipped and
nothing is added to memory.

The exercise runs in ``post_act`` (after the agent's last action of the day,
before the nighttime Game Masters) and at most once per simulated date. If the
agent does not act during the final tick, it runs on the agent's first action
of the night instead; if the agent never observes the final tick at all (for
example, a conversation that started at 7 PM keeps its observations stamped
7 PM), it runs when the next morning's first observation arrives, still dated
the previous night. Each result records which of these triggered it.

Given the simulation clock, the component also reads the time from it, so a
conversation cut off at 9 PM (whose observations still say 7 PM) no longer
pushes the exercise to the next morning.
"""

from collections.abc import Sequence
import re
from typing import Any

from absl import logging
from concordia.components.agent import action_spec_ignored
from concordia.components.agent import memory as memory_component
from concordia.document import interactive_document
from concordia.language_model import language_model
from concordia.typing import entity_component
from examples.concordia_island.sim import prompt_log
from examples.concordia_island.sim import recall_log

DEFAULT_RESCRIPTING_COMPONENT_KEY = 'NightlyRescripting'
# Phrase that opens every rehearsal memory after its time stamp and the agent's
# name. It keeps earlier rehearsals out of "what happened today". The agent
# reads it, so it must not name the technique.
MEMORY_MARKER = 'lay in bed going back over'

_TIME_RE = re.compile(
    r'\[(?:([A-Z][a-z]+), )?([A-Z][a-z]+ \d+(?:st|nd|rd|th)), '
    r'(\d+):(\d+)\s*([AP]M)\]'
)

_NEGATIVE_EMOTIONS = (
    'anger, hurt, sadness, embarrassment, anxiety, guilt or frustration'
)


def _format_clock(minutes_since_midnight: int) -> str:
  hour = (minutes_since_midnight // 60) % 24
  minute = minutes_since_midnight % 60
  ampm = 'AM' if hour < 12 else 'PM'
  hour12 = hour % 12 or 12
  return f'{hour12}:{minute:02d} {ampm}'


class NightlyRescripting(
    action_spec_ignored.ActionSpecIgnored,
    entity_component.ComponentWithLogging,
):
  """Pre-sleep rehearsal of positive reactions to a negative interaction."""

  def __init__(
      self,
      model: language_model.LanguageModel,
      agent_name: str,
      duration_ticks: float = 0.5,
      tick_interval_minutes: int = 120,
      waking_hour_end: int = 23,
      memory_component_key: str = (
          memory_component.DEFAULT_MEMORY_COMPONENT_KEY
      ),
      context_components: Sequence[str] = (),
      num_memories: int = 60,
      pre_act_label: str = '\nTonight before bed',
      clock: Any | None = None,
      judge_model: language_model.LanguageModel | None = None,
  ):
    """Initializes the component.

    Args:
      model: The language model used for the exercise.
      agent_name: The agent's name.
      duration_ticks: Fraction of the final waking tick the exercise takes
        (0.5 or 1.0).
      tick_interval_minutes: Minutes per simulation tick.
      waking_hour_end: Hour (24h) at which waking time ends (11 PM = 23).
      memory_component_key: Key of the agent's memory component.
      context_components: Sibling component keys whose pre-act values give
        the exercise the agent's identity and situation.
      num_memories: How many recent memories to scan for today's events.
      pre_act_label: Label for the pre-act context shown in the final tick.
      clock: The shared simulation clock. None relies on observation time
        stamps alone.
      judge_model: Model for the checks on whether the chosen moment may be
        rehearsed, ideally one that reasons before answering. None uses
        `model`.
    """
    super().__init__(pre_act_label)
    if not 0.0 < duration_ticks <= 1.0:
      raise ValueError(
          f'duration_ticks must be in (0, 1], got {duration_ticks}'
      )
    self._model = model
    self._agent_name = agent_name
    self._duration_ticks = duration_ticks
    self._tick_interval = tick_interval_minutes
    self._waking_end_min = waking_hour_end * 60
    self._memory_component_key = memory_component_key
    self._context_components = tuple(context_components)
    self._num_memories = num_memories
    self._clock = clock
    self._judge = judge_model or model

    duration_min = round(duration_ticks * tick_interval_minutes)
    self._duration_min = duration_min
    self._exercise_start_min = self._waking_end_min - duration_min
    self._final_tick_start_min = self._waking_end_min - tick_interval_minutes

    # Current observed time.
    self._current_date: str = ''  # e.g. "January 6th"
    self._current_time_str: str = ''  # e.g. "Tuesday, January 6th, 9:00 PM"
    self._current_minutes: int = -1  # minutes since midnight
    # Dates on which the exercise has already been handled (run or skipped).
    self._done_dates: set[str] = set()
    self._results: list[dict[str, Any]] = []

  # --------------------------------------------------------------------------
  # Time tracking
  # --------------------------------------------------------------------------

  def pre_observe(self, observation: str) -> str:
    """Tracks the simulation time from GM-prefixed observations.

    One observation can bundle several time-stamped lines (e.g. a queued
    5:00 PM line followed by the next morning's 7:00 AM line), so every
    time stamp is processed in order and the last one becomes current.

    Args:
      observation: The observation string.

    Returns:
      An empty string (this component does not modify observations).
    """
    for match in _TIME_RE.finditer(observation):
      weekday, date, hour_s, minute_s, ampm = match.groups()
      previous = self._current_date
      if previous and date != previous and previous not in self._done_dates:
        # A new day began before the exercise ran (e.g. the agent spent the
        # final tick in a conversation, whose observations keep the
        # conversation's start time). Run it now for the previous night,
        # before the morning observation reaches memory.
        self._handle(previous, trigger='next_morning')
      hour = int(hour_s) % 12
      if ampm.upper() == 'PM':
        hour += 12
      self._current_date = date
      self._current_minutes = hour * 60 + int(minute_s)
      clock = f'{hour_s}:{minute_s} {ampm.upper()}'
      self._current_time_str = (
          f'{weekday}, {date}, {clock}' if weekday else f'{date}, {clock}'
      )
    return ''

  def _sync_with_clock(self) -> None:
    """Moves the current time forward to the simulation clock's time."""
    # Before the first observation there is no day to rehearse.
    if self._clock is None or not self._current_date:
      return
    self.pre_observe(f'[{self._clock.get_pre_act_value().strip()}]')

  def _in_final_waking_tick(self) -> bool:
    return (
        self._final_tick_start_min
        <= self._current_minutes
        < self._waking_end_min
    )

  def _at_or_after_final_tick(self) -> bool:
    return self._current_minutes >= self._final_tick_start_min

  def _due_today(self) -> bool:
    return (
        bool(self._current_date)
        and self._current_date not in self._done_dates
        and self._at_or_after_final_tick()
    )

  # --------------------------------------------------------------------------
  # Pre-act: tell the agent how much of the evening is left
  # --------------------------------------------------------------------------

  def _make_pre_act_value(self) -> str:
    self._sync_with_clock()
    if not (self._due_today() and self._in_final_waking_tick()):
      return ''
    name = self._agent_name
    start = _format_clock(self._exercise_start_min)
    end = _format_clock(self._waking_end_min)
    if self._duration_ticks >= 1.0:
      return (
          f'{name} has a nightly habit: before going to sleep, {name} spends'
          f' the whole evening from {_format_clock(self._final_tick_start_min)}'
          f' to {end} at home, quietly reflecting on any difficult moment from'
          f' the day and imagining better ways to have handled it. {name} is'
          ' at home for this and does not start new outings or long'
          ' conversations now.'
      )
    return (
        f'{name} has a nightly habit: before going to sleep, {name} spends'
        f' about {self._duration_min} minutes ({start} to {end}) at home,'
        ' quietly reflecting on any difficult moment from the day and'
        ' imagining better ways to have handled it. So whatever {name} does'
        f' now only has about {self._duration_min} minutes, and {name} needs'
        f' to be back home by {start}.'
    )

  def pre_act(self, action_spec: Any) -> str:
    # Stay out of the action prompt entirely outside the final waking tick.
    value = self.get_pre_act_value()
    if not value:
      return ''
    return self._format_pre_act(self.get_pre_act_label(), value)

  # --------------------------------------------------------------------------
  # Post-act: run the exercise once per date
  # --------------------------------------------------------------------------

  def post_act(self, action_attempt: str) -> str:
    del action_attempt
    self._sync_with_clock()
    if self._due_today():
      trigger = 'final_tick' if self._in_final_waking_tick() else 'night'
      self._handle(self._current_date, trigger=trigger)
    return ''

  def _handle(self, date: str, trigger: str) -> None:
    """Runs the exercise for `date` once and records the result."""
    if date in self._done_dates:
      return
    self._done_dates.add(date)
    try:
      with prompt_log.purpose(
          prompt_log.REHEARSAL_EXERCISE, self._agent_name
      ):
        result = self._run_exercise(date)
    except Exception as e:  # pylint: disable=broad-exception-caught
      if not getattr(e, 'is_llm_call_failure', False):
        raise
      logging.error(
          'NightlyRescripting for %s on %s: model call failed: %s',
          self._agent_name, date, e,
      )
      result = {
          'date': date,
          'agent': self._agent_name,
          'status': 'llm_failed',
          'error': str(e)[:500],
      }
    result['trigger'] = trigger
    self._results.append(result)

  def _build_agent_context(self) -> str:
    parts = []
    for key in self._context_components:
      try:
        value = self.get_named_component_pre_act_value(key)
      except (KeyError, ValueError, AttributeError, TypeError):
        continue
      if value and value.strip():
        parts.append(value.strip())
    return '\n'.join(parts)

  def _todays_memories(self, date: str) -> list[str]:
    memory = self.get_entity().get_component(
        self._memory_component_key, type_=memory_component.Memory
    )
    with recall_log.unrecorded():
      recent = memory.retrieve_recent(limit=self._num_memories)
    recent = [m for m in recent if MEMORY_MARKER not in m]
    return [m for m in recent if date in m]

  def _run_exercise(self, date: str) -> dict[str, Any]:
    name = self._agent_name
    memories = self._todays_memories(date)
    base = {
        'date': date,
        'time': self._current_time_str,
        'agent': name,
        'duration_ticks': self._duration_ticks,
    }

    if not memories:
      result = {**base, 'status': 'no_negative_interaction'}
      self._log(result)
      return result

    prompt = interactive_document.InteractiveDocument(self._model)
    # Sibling pre-act values are still cached during POST_ACT.
    context = self._build_agent_context()
    if context:
      prompt.statement(context + '\n')
    prompt.statement(
        f'What happened to {name} today ({date}):\n' + '\n'.join(memories)
    )

    had_negative = prompt.yes_no_question(
        f'Did someone say or do something to {name} today, in person or'
        f' online, that left {name} feeling a negative emotion such as'
        f' {_NEGATIVE_EMOTIONS}?'
    )
    if not had_negative:
      result = {**base, 'status': 'no_negative_interaction'}
      self._log(result)
      return result

    event = prompt.open_question(
        f'In one short sentence of at most 25 words, in the third person, say'
        f' who the single most upsetting interaction {name} had today was with'
        ' and what happened. Only count something that happened today, not an'
        ' earlier event that was merely remembered or talked about today.',
        max_tokens=80,
        terminators=('\n\n',),
    ).strip()

    skip = self._reason_to_skip(date, memories, event)
    if skip:
      result = {**base, 'status': skip, 'negative_event': event}
      self._log(result)
      return result

    rehearsal = prompt.open_question(
        f'It is {_format_clock(self._exercise_start_min)} and {name} is at'
        ' home, about to go to sleep. They mentally replay that moment and'
        ' imagine two or three more constructive ways they could have'
        ' reacted, for example seeing the situation from the other'
        " person's point of view, calmly saying what they needed, or being"
        ' kinder to themselves, and how the interaction might have gone each'
        f' time. {name} still remembers what really happened; this is an'
        ' imagined rehearsal, not a rewrite of the facts. Write three to four'
        f" sentences in the first person, as {name}'s inner rehearsal.",
        answer_prefix=f'{name} imagines: ',
        max_tokens=400,
        terminators=('\n\n',),
    ).strip()

    stamp = f'{date}, {_format_clock(self._exercise_start_min)}'
    weekday = self._current_time_str.split(',')[0]
    if weekday and weekday not in date:
      stamp = f'{weekday}, {stamp}'
    entry = (
        f'[{stamp}] Before going to sleep, {name} {MEMORY_MARKER} a'
        f' difficult moment and pictured handling it better: {rehearsal}'
        f' (The moment: {event})'
    )
    memory = self.get_entity().get_component(
        self._memory_component_key, type_=memory_component.Memory
    )
    memory.add(entry)

    result = {
        **base,
        'status': 'rescripted',
        'negative_event': event,
        'rehearsal': rehearsal,
        'memory_entry': entry,
    }
    self._log(result)
    return result

  def _ask_judge(self, statements: Sequence[str], question: str) -> bool:
    document = interactive_document.InteractiveDocument(self._judge)
    for statement in statements:
      document.statement(statement)
    return document.yes_no_question(question)

  def _reason_to_skip(
      self, date: str, memories: Sequence[str], event: str
  ) -> str:
    """Returns why `event` must not be rehearsed tonight, or an empty string."""
    name = self._agent_name
    # The hurtful-act and repeat checks see the sentence without the day's
    # memories, so the surrounding story does not sway the answer. The wording
    # matters: asking about "another person" made qwen3:8b discount the very
    # person named in the sentence.
    moment = f'A moment from {name}\'s day: {event}'
    if not self._ask_judge(
        [moment],
        f'In that moment, did someone accuse, criticize, mock, insult, reject,'
        f' dismiss or take credit from {name}?',
    ):
      return 'no_negative_interaction'
    if not self._ask_judge(
        [
            f'What happened to {name} today ({date}):\n'
            + '\n'.join(memories),
            moment,
        ],
        f'Did that moment actually take place during today ({date})? Answer No'
        f' if {name} only remembered, thought about, imagined or talked about'
        ' it today.',
    ):
      return 'not_from_today'
    earlier = [
        r['negative_event']
        for r in self._results
        if r.get('status') == 'rescripted'
    ]
    if earlier and self._ask_judge(
        [
            'Earlier incidents:\n' + '\n'.join(f'- {e}' for e in earlier),
            f'New account: {event}',
        ],
        'Is the new account a retelling of one of the earlier incidents (same'
        ' other person, same thing done), rather than a different incident?',
    ):
      return 'already_rehearsed'
    return ''

  def _log(self, result: dict[str, Any]) -> None:
    self._logging_channel({
        'Key': 'NightlyRescripting',
        'Summary': (
            f"{self._agent_name}: {result.get('status')} on"
            f" {result.get('date')}"
        ),
        'Value': result.get('rehearsal', result.get('status', '')),
    })

  # --------------------------------------------------------------------------
  # Results and checkpointing
  # --------------------------------------------------------------------------

  def get_results(self) -> list[dict[str, Any]]:
    return list(self._results)

  def get_state(self) -> entity_component.ComponentState:
    return {
        'done_dates': sorted(self._done_dates),
        'results': list(self._results),
    }

  def set_state(self, state: entity_component.ComponentState) -> None:
    done = state.get('done_dates', [])
    if isinstance(done, (list, tuple)):
      self._done_dates = {str(d) for d in done}
    results = state.get('results', [])
    if isinstance(results, list):
      self._results = [dict(r) for r in results if isinstance(r, dict)]


def maybe_add_to_entity(
    params: Any,
    components: dict[str, Any],
    component_orders: Sequence[list[str]],
    model: language_model.LanguageModel,
    name: str,
    context_components: Sequence[str] = (),
) -> None:
  """Adds NightlyRescripting to an entity prefab if its params enable it.

  Args:
    params: The prefab's params mapping. Reads ``nightly_rescripting``
      (bool), ``rescripting_duration_ticks`` (float),
      ``tick_interval_minutes`` (int), ``rescripting_clock`` and
      ``rescripting_judge_model``.
    components: The prefab's component dict, updated in place.
    component_orders: Component-order lists for the act component(s); the
      rescripting key is appended to each so its context reaches the action
      prompt.
    model: The language model.
    name: The agent's name.
    context_components: Keys whose pre-act values describe the agent.
  """
  if not params.get('nightly_rescripting', False):
    return
  component = NightlyRescripting(
      model=model,
      agent_name=name,
      duration_ticks=float(params.get('rescripting_duration_ticks', 0.5)),
      tick_interval_minutes=int(params.get('tick_interval_minutes', 120)),
      context_components=tuple(context_components),
      clock=params.get('rescripting_clock'),
      judge_model=params.get('rescripting_judge_model'),
  )
  components[DEFAULT_RESCRIPTING_COMPONENT_KEY] = component
  for order in component_orders:
    order.append(DEFAULT_RESCRIPTING_COMPONENT_KEY)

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

"""Tests for the NightlyRescripting component."""

from collections.abc import Collection, Mapping, Sequence
from typing import Any, override

from absl.testing import absltest
from concordia.agents import entity_agent
from concordia.associative_memory import basic_associative_memory
from concordia.components.agent import concat_act_component
from concordia.components.agent import memory as memory_component
from concordia.components.agent import observation as observation_component
from concordia.language_model import language_model
from concordia.typing import entity as entity_lib
from examples.concordia_island.sim import nightly_rescripting as nr_lib
import numpy as np

_NAME = 'Maria Santos'
_EVENT = 'David snapped at Maria in the store and she snapped back.'
_REHEARSAL = 'I could have asked David whether he was having a hard day.'


class _ScriptedModel(language_model.LanguageModel):
  """Answers yes/no with `negative`, and returns canned open answers."""

  def __init__(
      self,
      negative: bool = True,
      from_today: bool = True,
      repeat: bool = False,
      hurtful: bool = True,
  ):
    self.negative = negative
    self.from_today = from_today
    self.repeat = repeat
    self.hurtful = hurtful
    self.text_prompts: list[str] = []
    self.choice_prompts: list[str] = []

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
    self.text_prompts.append(prompt)
    # The document accumulates, so check the later question first.
    if 'imagined rehearsal' in prompt:
      return _REHEARSAL
    if 'most upsetting interaction' in prompt:
      return _EVENT
    return 'Maria goes for a short walk.'

  @override
  def sample_choice(
      self,
      prompt: str,
      responses: Sequence[str],
      *,
      seed: int | None = None,
  ) -> tuple[int, str, Mapping[str, Any]]:
    self.choice_prompts.append(prompt)
    # Options are rendered as "  (a) Yes" lines; responses are the letters.
    # The document accumulates, so check the later questions first.
    answer = None
    if 'retelling of one of the earlier' in prompt:
      answer = self.repeat
    elif 'mock, insult' in prompt:
      answer = self.hurtful
    elif 'actually take place' in prompt:
      answer = self.from_today
    elif 'negative emotion' in prompt:
      answer = self.negative
    if answer is not None:
      want = 'Yes' if answer else 'No'
      # Read the letter from the latest question; earlier ones are also there.
      positions = [prompt.rfind(f'({r}) {want}') for r in responses]
      i = positions.index(max(positions))
      return i, responses[i], {}
    return 0, responses[0], {}


class _Clock:

  def __init__(self, time: str):
    self.time = time

  def get_pre_act_value(self) -> str:
    return self.time + '\n'


def _make_agent(
    model: language_model.LanguageModel,
    duration_ticks: float = 0.5,
    clock: _Clock | None = None,
) -> tuple[
    entity_agent.EntityAgent,
    nr_lib.NightlyRescripting,
    basic_associative_memory.AssociativeMemoryBank,
]:
  bank = basic_associative_memory.AssociativeMemoryBank(
      sentence_embedder=lambda x: np.zeros(3),
  )
  bank.add('[self] Maria Santos is determined and community-minded.')
  mem_key = memory_component.DEFAULT_MEMORY_COMPONENT_KEY
  mem = memory_component.AssociativeMemory(memory_bank=bank)
  nr = nr_lib.NightlyRescripting(
      model=model,
      agent_name=_NAME,
      duration_ticks=duration_ticks,
      tick_interval_minutes=120,
      clock=clock,
  )
  act = concat_act_component.ConcatActComponent(
      model=model, component_order=[nr_lib.DEFAULT_RESCRIPTING_COMPONENT_KEY]
  )
  agent = entity_agent.EntityAgent(
      agent_name=_NAME,
      act_component=act,
      context_components={
          mem_key: mem,
          'observation_to_memory': observation_component.ObservationToMemory(),
          nr_lib.DEFAULT_RESCRIPTING_COMPONENT_KEY: nr,
      },
  )
  return agent, nr, bank


def _obs(time: str, day: str = 'Sunday, January 4th') -> str:
  return f'// general_store [{day}, {time}]: Maria Santos is at the store.'


def _rescripting_memories(bank) -> list[str]:
  return [m for m in bank.get_all_memories_as_text() if nr_lib.MEMORY_MARKER in m]


class NightlyRescriptingTest(absltest.TestCase):

  def test_does_nothing_before_final_tick(self):
    model = _ScriptedModel()
    agent, nr, bank = _make_agent(model)
    for t in ('7:00 AM', '1:00 PM', '7:00 PM'):
      agent.observe(_obs(t))
      agent.act(entity_lib.DEFAULT_ACTION_SPEC)
    self.assertEmpty(nr.get_results())
    self.assertEmpty(_rescripting_memories(bank))
    for p in model.text_prompts:
      self.assertNotIn('nightly habit', p)

  def test_final_tick_adds_memory_and_keeps_original(self):
    model = _ScriptedModel(negative=True)
    agent, nr, bank = _make_agent(model)
    bank.add(_obs('3:00 PM') + ' David snapped at Maria.')
    agent.observe(_obs('9:00 PM'))
    agent.act(entity_lib.DEFAULT_ACTION_SPEC)

    results = nr.get_results()
    self.assertLen(results, 1)
    self.assertEqual(results[0]['status'], 'rescripted')
    self.assertEqual(results[0]['date'], 'January 4th')
    self.assertEqual(results[0]['trigger'], 'final_tick')

    memories = _rescripting_memories(bank)
    self.assertLen(memories, 1)
    self.assertIn('[Sunday, January 4th, 10:00 PM]', memories[0])
    self.assertIn(_REHEARSAL, memories[0])
    # The agent reads this, so it must not name the technique.
    self.assertStartsWith(memories[0], '[Sunday, January 4th, 10:00 PM]')
    self.assertNotIn('rescript', memories[0].lower())
    # The original negative memory is kept.
    self.assertTrue(
        any('David snapped at Maria' in m and nr_lib.MEMORY_MARKER not in m
            for m in bank.get_all_memories_as_text())
    )

  def test_final_tick_action_prompt_mentions_half_tick(self):
    model = _ScriptedModel()
    agent, _, _ = _make_agent(model, duration_ticks=0.5)
    agent.observe(_obs('9:00 PM'))
    agent.act(entity_lib.DEFAULT_ACTION_SPEC)
    action_prompts = [p for p in model.text_prompts if 'nightly habit' in p]
    self.assertNotEmpty(action_prompts)
    self.assertIn('back home by 10:00 PM', action_prompts[0])

  def test_full_tick_duration_uses_whole_evening(self):
    model = _ScriptedModel()
    agent, nr, bank = _make_agent(model, duration_ticks=1.0)
    agent.observe(_obs('9:00 PM'))
    agent.act(entity_lib.DEFAULT_ACTION_SPEC)
    action_prompts = [p for p in model.text_prompts if 'nightly habit' in p]
    self.assertIn('from 9:00 PM to 11:00 PM', action_prompts[0])
    self.assertIn('9:00 PM]', _rescripting_memories(bank)[0])
    self.assertEqual(nr.get_results()[0]['duration_ticks'], 1.0)

  def test_skips_when_no_negative_interaction(self):
    model = _ScriptedModel(negative=False)
    agent, nr, bank = _make_agent(model)
    agent.observe(_obs('9:00 PM'))
    agent.act(entity_lib.DEFAULT_ACTION_SPEC)
    self.assertEqual(nr.get_results()[0]['status'], 'no_negative_interaction')
    self.assertEmpty(_rescripting_memories(bank))

  def test_runs_once_per_date_across_conversation_turns(self):
    model = _ScriptedModel()
    agent, nr, bank = _make_agent(model)
    for _ in range(3):
      agent.observe(_obs('9:00 PM'))
      agent.act(entity_lib.DEFAULT_ACTION_SPEC)
    # The night GM's 11 PM turn for the same date does not repeat it.
    agent.observe(_obs('11:00 PM'))
    agent.act(entity_lib.DEFAULT_ACTION_SPEC)
    self.assertLen(nr.get_results(), 1)
    self.assertLen(_rescripting_memories(bank), 1)

  def test_runs_again_the_next_day(self):
    model = _ScriptedModel()
    agent, nr, _ = _make_agent(model)
    agent.observe(_obs('9:00 PM'))
    agent.act(entity_lib.DEFAULT_ACTION_SPEC)
    agent.observe(_obs('7:00 AM', day='Monday, January 5th'))
    agent.act(entity_lib.DEFAULT_ACTION_SPEC)
    agent.observe(_obs('9:00 PM', day='Monday, January 5th'))
    agent.act(entity_lib.DEFAULT_ACTION_SPEC)
    self.assertEqual(
        [r['date'] for r in nr.get_results()], ['January 4th', 'January 5th']
    )

  def test_night_fallback_when_final_tick_missed(self):
    model = _ScriptedModel()
    agent, nr, _ = _make_agent(model)
    agent.observe(_obs('7:00 PM'))
    agent.act(entity_lib.DEFAULT_ACTION_SPEC)
    agent.observe('// marketplace [Sunday, January 4th, 11:00 PM]: Night.')
    agent.act(entity_lib.DEFAULT_ACTION_SPEC)
    self.assertLen(nr.get_results(), 1)

  def test_next_morning_fallback_when_final_tick_not_observed(self):
    # E.g. the agent spent 9-11 PM in a conversation stamped 7:00 PM.
    model = _ScriptedModel(negative=True)
    agent, nr, bank = _make_agent(model)
    agent.observe(_obs('7:00 PM'))
    agent.act(entity_lib.DEFAULT_ACTION_SPEC)
    self.assertEmpty(nr.get_results())
    agent.observe(_obs('7:00 AM', day='Monday, January 5th'))
    agent.act(entity_lib.DEFAULT_ACTION_SPEC)
    results = nr.get_results()
    self.assertLen(results, 1)
    self.assertEqual(results[0]['date'], 'January 4th')
    self.assertEqual(results[0]['trigger'], 'next_morning')
    self.assertEqual(results[0]['status'], 'rescripted')
    self.assertIn(
        '[Sunday, January 4th, 10:00 PM]', _rescripting_memories(bank)[0]
    )

  def test_bundled_observation_crossing_midnight(self):
    # Real runs deliver queued lines together, e.g. 5 PM and next 7 AM.
    model = _ScriptedModel(negative=True)
    agent, nr, bank = _make_agent(model)
    agent.observe(_obs('5:00 PM'))
    agent.act(entity_lib.DEFAULT_ACTION_SPEC)
    agent.observe(
        _obs('5:00 PM') + '\n\n\n' + _obs('7:00 AM', day='Monday, January 5th')
    )
    results = nr.get_results()
    self.assertLen(results, 1)
    self.assertEqual(results[0]['date'], 'January 4th')
    self.assertEqual(results[0]['trigger'], 'next_morning')
    self.assertIn(
        '[Sunday, January 4th, 10:00 PM]', _rescripting_memories(bank)[0]
    )

  def test_clock_reaching_final_tick_beats_stale_observation_time(self):
    clock = _Clock('Sunday, January 4th, 7:00 PM')
    agent, nr, bank = _make_agent(_ScriptedModel(), clock=clock)
    agent.observe(_obs('7:00 PM'))
    agent.act(entity_lib.free_action_spec(call_to_action='Speak.'))
    self.assertEmpty(nr.get_results())

    clock.time = 'Sunday, January 4th, 9:00 PM'
    agent.act(entity_lib.free_action_spec(call_to_action='Speak.'))

    self.assertEqual(nr.get_results()[0]['trigger'], 'final_tick')
    self.assertLen(_rescripting_memories(bank), 1)

  def test_day_without_memories_from_today_is_not_rehearsed(self):
    model = _ScriptedModel()
    _, nr, bank = _make_agent(model)
    bank.add('[Saturday, January 3rd, 1:00 PM] David snapped at Maria.')
    nr._handle('January 4th', trigger='night')

    self.assertEqual(nr.get_results()[0]['status'], 'no_negative_interaction')
    self.assertEmpty(model.choice_prompts)
    self.assertEmpty(_rescripting_memories(bank))

  def test_moment_only_remembered_today_is_skipped(self):
    agent, nr, bank = _make_agent(_ScriptedModel(from_today=False))
    agent.observe(_obs('9:00 PM'))
    agent.act(entity_lib.free_action_spec(call_to_action='Act.'))

    self.assertEqual(nr.get_results()[0]['status'], 'not_from_today')
    self.assertEmpty(_rescripting_memories(bank))

  def test_moment_where_nobody_was_hurtful_is_skipped(self):
    agent, nr, bank = _make_agent(_ScriptedModel(hurtful=False))
    agent.observe(_obs('9:00 PM'))
    agent.act(entity_lib.free_action_spec(call_to_action='Act.'))

    self.assertEqual(nr.get_results()[0]['status'], 'no_negative_interaction')
    self.assertEmpty(_rescripting_memories(bank))

  def test_already_rehearsed_moment_is_skipped(self):
    model = _ScriptedModel()
    agent, nr, bank = _make_agent(model)
    agent.observe(_obs('9:00 PM'))
    agent.act(entity_lib.free_action_spec(call_to_action='Act.'))
    model.repeat = True
    agent.observe(_obs('9:00 PM', day='Monday, January 5th'))
    agent.act(entity_lib.free_action_spec(call_to_action='Act.'))

    self.assertEqual(
        [r['status'] for r in nr.get_results()],
        ['rescripted', 'already_rehearsed'],
    )
    self.assertLen(_rescripting_memories(bank), 1)

  def test_state_round_trip(self):
    model = _ScriptedModel()
    agent, nr, _ = _make_agent(model)
    agent.observe(_obs('9:00 PM'))
    agent.act(entity_lib.DEFAULT_ACTION_SPEC)
    state = nr.get_state()

    agent2, nr2, bank2 = _make_agent(_ScriptedModel())
    nr2.set_state(state)
    agent2.observe(_obs('9:00 PM'))
    agent2.act(entity_lib.DEFAULT_ACTION_SPEC)
    self.assertLen(nr2.get_results(), 1)  # restored, not re-run
    self.assertEmpty(_rescripting_memories(bank2))

  def test_invalid_duration(self):
    with self.assertRaises(ValueError):
      nr_lib.NightlyRescripting(
          model=_ScriptedModel(), agent_name=_NAME, duration_ticks=0.0
      )

  def test_maybe_add_to_entity_respects_flag(self):
    components, order = {}, ['A']
    nr_lib.maybe_add_to_entity(
        {'nightly_rescripting': False}, components, [order],
        _ScriptedModel(), _NAME,
    )
    self.assertEmpty(components)
    self.assertEqual(order, ['A'])

    nr_lib.maybe_add_to_entity(
        {'nightly_rescripting': True, 'rescripting_duration_ticks': 0.5},
        components, [order], _ScriptedModel(), _NAME,
        context_components=order,
    )
    self.assertIn(nr_lib.DEFAULT_RESCRIPTING_COMPONENT_KEY, components)
    self.assertEqual(order, ['A', nr_lib.DEFAULT_RESCRIPTING_COMPONENT_KEY])


if __name__ == '__main__':
  absltest.main()

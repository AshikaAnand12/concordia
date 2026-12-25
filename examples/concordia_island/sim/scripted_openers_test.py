"""Tests for scripted conversation openers."""

import datetime
import os

from absl.testing import absltest
from examples.concordia_island.sim import conversation as conversation_lib
from examples.concordia_island.sim import scripted_openers


class _Locations:

  def __init__(self):
    self.state = {'entity_locations': {'Sarah': 'home_a', 'Alex': 'home_b'}}

  def get_state(self):
    return self.state

  def set_state(self, state):
    self.state = state


class _GameMaster:

  def __init__(self):
    self.conversations = conversation_lib.AsyncConversationState(
        ['Alex', 'Sarah']
    )
    self.locations = _Locations()

  def get_all_context_components(self):
    return {'c': self.conversations}

  def get_component(self, name):
    del name
    return self.locations


def _at(day, hour):
  return datetime.datetime(2026, 1, day, hour)


class ScriptedOpenersTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    self.gm = _GameMaster()
    self.openers = scripted_openers.ScriptedOpeners(
        'Sarah',
        ['Sarah', 'Alex'],
        [self.gm],
        os.path.join(self.create_tempdir().full_path, 'o.jsonl'),
    )
    self.state = self.gm.conversations

  def test_only_the_script_starts_talks_with_the_target(self):
    self.assertEqual(
        self.state.create_conversation(('Alex', 'Sarah'), 'cafe'), -1
    )
    self.assertFalse(self.state.is_in_conversation('Sarah'))

  def test_opener_is_heard_once_before_it_can_be_answered(self):
    self.openers.check_and_deliver(_at(1, 8))
    self.assertFalse(self.state.is_in_conversation('Sarah'))
    self.openers.check_and_deliver(_at(1, 9))
    self.assertTrue(self.state.is_my_turn('Sarah'))
    self.assertFalse(self.state.add_utterance('Sarah', 'unrelated action'))
    self.assertIn(
        scripted_openers.opener(0)[2], self.state.get_dialogue_context('Sarah')
    )
    self.assertEqual(self.state.get_dialogue_context('Sarah'), '')
    self.assertTrue(self.state.add_utterance('Sarah', 'Why?'))

  def test_each_day_has_exactly_one_hurtful_opener(self):
    per_day = len(scripted_openers.HOURS)
    for day in range(30):
      kinds = [
          scripted_openers.opener(day * per_day + slot)[1]
          for slot in range(per_day)
      ]
      self.assertEqual(kinds.count('hurtful'), 1)
      self.assertEqual(kinds.count('friendly'), per_day - 1)
    self.assertLen(set(scripted_openers.HURTFUL_LINES), 30)

  def test_delivers_in_order_without_cutting_off_an_unheard_opener(self):
    self.openers.check_and_deliver(_at(1, 9))
    first = self.state.get_conversation_for('Sarah')
    self.openers.check_and_deliver(_at(1, 11))
    self.assertIs(self.state.get_conversation_for('Sarah'), first)
    self.state.get_dialogue_context('Sarah')
    self.openers.check_and_deliver(_at(1, 11))
    second = self.state.get_conversation_for('Sarah')
    self.assertEqual(
        second.utterances, [('Alex', scripted_openers.opener(1)[2])]
    )


if __name__ == '__main__':
  absltest.main()

"""Tests for prompt logging."""

import json
import os

from absl.testing import absltest
from examples.concordia_island.sim import prompt_log

_REHEARSAL = '[Jan 1, 10:00 PM] Before going to sleep, Sarah MARK a moment'


class _Model:

  def sample_text(self, prompt, **kwargs):
    del prompt, kwargs
    return 'reply'

  def sample_choice(self, prompt, responses, *, seed=None):
    del prompt, seed
    return 0, responses[0], {}


class _Act:

  def __init__(self, model):
    self.model = model

  def get_action_attempt(self, prompt):
    return self.model.sample_text(prompt)


class PromptLogTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    self.path = os.path.join(self.create_tempdir().full_path, 'p.jsonl')
    self.log = prompt_log.PromptLog(self.path, 'MARK')
    self.model = self.log.wrap(_Model())

  def _entries(self):
    with open(self.path) as f:
      return [json.loads(line) for line in f]

  def test_counts_action_decisions_with_and_without_rehearsal(self):
    act = _Act(self.model)
    self.log.watch('Sarah', act)
    act.get_action_attempt(f'memories:\n{_REHEARSAL}\nWhat next?')
    act.get_action_attempt('What next?')
    self.assertEqual(
        self.log.summary()['Sarah'],
        {'action_decisions': 2, 'action_decisions_with_rehearsal': 1},
    )
    self.assertLen(self._entries(), 2)

  def test_another_agents_rehearsal_is_not_own_recall(self):
    act = _Act(self.model)
    self.log.watch('Alex', act)
    act.get_action_attempt(_REHEARSAL)
    self.assertEqual(self.log.summary()['Alex'], {'action_decisions': 1})

  def test_other_calls_are_logged_only_with_a_rehearsal(self):
    self.model.sample_text('nothing here')
    self.model.sample_choice(_REHEARSAL, ['Yes', 'No'])
    with prompt_log.purpose(prompt_log.REHEARSAL_EXERCISE, 'Sarah'):
      self.model.sample_text(_REHEARSAL)
    self.assertEqual(
        self.log.summary()['Sarah'],
        {
            'other_calls_with_rehearsal': 1,
            'rehearsal_exercise_calls_with_rehearsal': 1,
        },
    )
    self.assertEqual(
        [e['response'] for e in self._entries()], ['Yes', 'reply']
    )


if __name__ == '__main__':
  absltest.main()

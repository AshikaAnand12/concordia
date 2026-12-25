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

"""Tests for the recurring negative-interaction event config."""

from absl.testing import absltest
from examples.concordia_island.configs import recurring_argument_events as cfg


class RecurringArgumentEventsTest(absltest.TestCase):

  def test_every_other_day_for_thirty_days(self):
    events = cfg.get_events(['Sarah Graham'], [])
    dates = [e.deliver_date for e in events]
    self.assertLen(events, 15)
    self.assertEqual(dates[0], '2026-01-01')
    self.assertEqual(dates[1], '2026-01-03')
    self.assertEqual(dates[-1], '2026-01-29')

  def test_events_target_only_the_named_agent(self):
    events = cfg.get_events(['Sarah Graham'], [])
    for event in events:
      self.assertEqual(event.target_agents, ['Sarah Graham'])
      self.assertFalse(event.apply_layoff)
      self.assertIn('Sarah Graham', event.text)
      self.assertNotIn('{name}', event.text)
      self.assertEqual(event.deliver_time, '1:00 PM')

  def test_scenarios_are_distinct_and_deterministic(self):
    first = [e.text for e in cfg.get_events(['A'], [])]
    second = [e.text for e in cfg.get_events(['A'], [])]
    self.assertEqual(first, second)
    self.assertLen(set(first), len(first))

  def test_events_do_not_script_the_reaction(self):
    for scenario in cfg.SCENARIOS:
      for scripted in ('is left feeling', 'snapped', 'hung up', 'stayed quiet'):
        self.assertNotIn(scripted, scenario)

  def test_no_targets_means_no_events(self):
    self.assertEmpty(cfg.get_events([], []))


if __name__ == '__main__':
  absltest.main()

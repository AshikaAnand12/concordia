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

"""Recurring negative interpersonal interactions, one every other day.

Gives the target agent(s) a standardized negative interaction on days 1, 3,
5, ... so the nightly rescripting exercise (treatment arm) has fresh material
regularly, and the control arm receives exactly the same stressors. The
schedule is deterministic: both arms of an experiment see the same events on
the same days, in the same order.

Run with ``--event_config=recurring_argument --laid_off_agents="<name>"``: as
in the mugging config, ``laid_off_agents`` names the targets; nobody is laid
off. Listing a name there also guarantees that agent is in the population.
"""

from collections.abc import Sequence
import datetime

from examples.concordia_island.sim import agents as agents_lib
from examples.concordia_island.sim.event_schedule import ScheduledEvent

START_DATE = datetime.date(2026, 1, 1)  # Day 1 (Thursday), default start.
INTERVAL_DAYS = 2
NUM_DAYS = 30
DELIVER_TIME = "1:00 PM"

# One scenario per event, used in order. Each describes only what the other
# person does: the target's reaction and feelings are left to the simulation, so
# that they can differ between experiment arms. `{name}` is the target.
SCENARIOS: tuple[str, ...] = (
    'A neighbor confronted {name} in front of several other people, loudly accusing {name} of being selfish and unreliable over a favor that had been forgotten.',
    'At the cafe, a stranger cut in front of {name} in line and, when it was pointed out, sneered and called {name} petty in front of the staff. A few people laughed.',
    'A close friend cancelled plans with {name} at the last minute for the third time and added that {name} would be needy and dramatic to mind.',
    'Someone {name} works or volunteers with presented an idea {name} had shared privately as their own, and received praise for it in front of everyone.',
    "A family member called {name} and started criticizing {name}'s life choices, saying {name} never follows through on anything.",
    'A shop owner loudly accused {name}, in front of other customers, of trying to leave without paying. On realizing the mistake, the owner only shrugged.',
    '{name} overheard two acquaintances gossiping about {name}, mocking how {name} talks and saying nobody really likes having {name} around. They fell silent when they noticed {name}.',
    "A neighbor left an obviously personal note on {name}'s door complaining that {name} is inconsiderate and noisy.",
    'In a group conversation, someone repeatedly interrupted and talked over {name}, then joked that {name} never has anything worth saying.',
    '{name} asked a friend for help with something important, and the friend refused curtly, adding that {name} only ever reaches out when in need of something.',
    'A customer service worker was openly rude and dismissive to {name}, rolling their eyes and refusing to fix an obvious mistake.',
    'An acquaintance mentioned to {name} a private matter that {name} had told only to someone trusted, who had passed it on to several people.',
    "During a community event, an organizer singled {name} out and criticized {name}'s contribution harshly in front of the group, calling it careless.",
    'Someone {name} recently had a misunderstanding with said coldly that they were done with {name}, and walked away.',
    'A neighbor blamed {name}, loudly and publicly, for damage to a shared space that {name} had nothing to do with, and others seemed to believe the neighbor.',
)


def event_dates() -> list[datetime.date]:
  """Returns the delivery dates: days 1, 3, 5, ... within NUM_DAYS."""
  return [
      START_DATE + datetime.timedelta(days=offset)
      for offset in range(0, NUM_DAYS, INTERVAL_DAYS)
  ]


def get_events(
    laid_off_agents: Sequence[str],  # Interpreted as targets.
    agent_configs: Sequence[agents_lib.AgentConfig],  # pylint: disable=unused-argument
) -> list[ScheduledEvent]:
  """Returns one negative interaction per target every INTERVAL_DAYS days."""
  events = []
  for index, date in enumerate(event_dates()):
    scenario = SCENARIOS[index % len(SCENARIOS)]
    for name in laid_off_agents:
      events.append(
          ScheduledEvent(
              text=scenario.format(name=name),
              tags=["personal conflict"],
              deliver_date=date.isoformat(),
              deliver_time=DELIVER_TIME,
              target_agents=[name],
              apply_layoff=False,
          )
      )
  return events

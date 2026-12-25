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

"""A scripted negative interpersonal interaction (a public argument).

Gives the target agent(s) a standardized negative interaction on the first
day, so the nightly rescripting exercise has something to work on. Run with
``--event_config=argument --laid_off_agents="<name>"``: as in the mugging
config, the ``laid_off_agents`` list names the targets; nobody is laid off.
Listing a name there also guarantees that agent is in the run's population.
"""

from collections.abc import Sequence
from examples.concordia_island.sim import agents as agents_lib
from examples.concordia_island.sim.event_schedule import ScheduledEvent

DELIVER_DATE = "2026-01-01"  # Day 1 (Thursday), the default start date.
DELIVER_TIME = "1:00 PM"


def get_events(
    laid_off_agents: Sequence[str],  # Interpreted as targets of the argument
    agent_configs: Sequence[agents_lib.AgentConfig],  # pylint: disable=unused-argument
) -> list[ScheduledEvent]:
  """Returns one argument event per target agent."""
  return [
      ScheduledEvent(
          text=(
              f"A neighbor confronted {name} in front of several other"
              f" people, loudly accusing {name} of being selfish and"
              " unreliable over a favor that had been forgotten."
          ),
          tags=["personal conflict"],
          deliver_date=DELIVER_DATE,
          deliver_time=DELIVER_TIME,
          target_agents=[name],
          apply_layoff=False,
      )
      for name in laid_off_agents
  ]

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

"""Fixed conversation openers, identical in every arm of an experiment.

At set times each day another agent walks up to the target and says one
scripted sentence: friendly ones through the day and exactly one hurtful one.
The day, time, place, speaker and words do not depend on anything that happens
in the simulation. The target's replies, and everything said after the opener,
are generated freely. No other conversation with the target can start.
"""

from collections.abc import Sequence
import datetime
import json
from typing import Any

from absl import logging
from examples.concordia_island.sim import conversation as conversation_lib

VENUE = 'community_center'
START_DATE = datetime.date(2026, 1, 1)

# One per day, in order. All differ, so that no day repeats an earlier incident.
HURTFUL_LINES: tuple[str, ...] = (
    "You're selfish and unreliable. You forgot the favor you promised me, and I'm not surprised.",
    'You are so petty. Everyone in the cafe saw how you behaved, and people were laughing at you.',
    "I'm cancelling our plans again, and honestly, you'd be needy and dramatic to mind.",
    'I presented that idea of yours as mine, and it went down well. You were never going to use it.',
    'You never follow through on anything. I look at your life choices and I just shake my head.',
    'Did you pay for that? I saw you heading for the door, and it looked a lot like stealing to me.',
    'We were just saying how odd you sound when you talk. Nobody really likes having you around.',
    "You are the most inconsiderate, noisy neighbor I have ever had, and I'm tired of it.",
    "Let me stop you there. You never have anything worth saying, so let someone else talk.",
    "No, I won't help you. You only ever talk to me when you want something.",
    "That mistake is your own fault. I'm not fixing it, and you can stop wasting my time.",
    'I heard about that private thing you told your friend. Quite a few of us have heard it now.',
    'Your contribution to the community event was careless. I wanted everyone here to know that.',
    "I'm done with you. Don't bother calling me.",
    'You damaged the shared space, and now you are pretending it had nothing to do with you.',
    "I left you off the invitation on purpose. You bring the mood down every time you come.",
    'Still out of work? At some point you have to admit that the problem is you.',
    'I told the others not to rely on you. You always let people down.',
    'That was a really stupid thing you said yesterday, and everyone was embarrassed for you.',
    "You owe me an apology. You completely ignored me, as if I didn't matter.",
    'I gave the volunteer role to someone else. You simply are not capable enough for it.',
    "Please don't sit with us. We were having a nice time before you showed up.",
    'You look a complete mess today. Do you even try anymore?',
    "I don't believe a word you say. You twist everything to make yourself look good.",
    "Your cooking made people uncomfortable. I wouldn't bring anything next time.",
    'You are always the victim, aren\'t you? It is exhausting to listen to.',
    'I did all the work and you turned up at the end. Do not expect me to cover for you again.',
    'Everyone else managed to cope with hard times. You just feel sorry for yourself.',
    'I only invited you before because I felt sorry for you.',
    "You broke your word to me again. I was a fool to think you had changed.",
)


# Friendly openers for each time of day, cycled in order.
FRIENDLY_LINES: dict[int, tuple[str, ...]] = {
    9: (
        'Good morning! It is nice to see you. How did you sleep?',
        'Morning! I was just getting a coffee. Want to join me?',
        'Hi there! Have you got anything nice planned for today?',
        'Good morning! The weather is lovely today, isn\'t it?',
        'Hey, good to run into you. How has your week been?',
        'Morning! I tried a new breakfast today. What do you usually have?',
        'Hello! I was hoping I would see someone friendly this morning.',
        'Good morning! Did you see how bright the sky was earlier?',
        'Hi! I am putting the kettle on. Would you like a cup?',
        'Morning! You are up and about. How are you feeling today?',
    ),
    11: (
        'I just heard a great song. What have you been listening to lately?',
        'I am thinking of taking up a new hobby. What do you enjoy doing?',
        'Could you recommend a good book or show? I would love your opinion.',
        'I was remembering my favorite holiday. Where would you love to go?',
        'There is a new recipe I want to try. Do you like to cook?',
        'I have been looking at the gardens nearby. Do you like plants?',
        'I could use a second opinion: what color would you paint a kitchen?',
        'I saw the funniest dog on the way here. Do you like animals?',
        'What is something small that made you happy recently?',
        'I am putting together a puzzle at home. Do you like that sort of thing?',
    ),
    15: (
        'Fancy a short walk? It would be nice to have some company.',
        'I brought some snacks to share. Would you like one?',
        'How is your afternoon going? Mine has been pleasantly quiet.',
        'I really enjoy chatting with you. What have you been up to today?',
        'There is a board game on the table. Do you want to play a round?',
        'I was about to sit down for a while. Come and join me.',
        'You always have good ideas. What should I do this weekend?',
        'It is good to see a familiar face. How are things with you?',
        'I just learned a silly joke. Do you want to hear it?',
        'Thanks for being so easy to talk to. How has your day been?',
    ),
    17: (
        'What are you having for dinner tonight? I am looking for ideas.',
        'The evening looks lovely. Do you have a favorite spot to relax?',
        'I am glad I caught you. What was the best part of your day?',
        'A few of us might watch a film soon. What kind do you like?',
        'I am winding down for the day. How do you like to unwind?',
        'I made too much soup. Would you like to take some home?',
        'It is nearly evening already. Did your day go all right?',
        'I was just thinking it is nice having you around here.',
        'Have you heard any good news lately? I would love some.',
        'Before I head off, is there anything I can help you with?',
    ),
}
HURTFUL_HOUR = 13
HOURS = (9, 11, HURTFUL_HOUR, 15, 17)
FRIENDLY_NOTE = 'It is a friendly, relaxed chat.'


def opener(index: int) -> tuple[datetime.datetime, str, str]:
  """Returns the time, kind and line of the index-th opener of a run."""
  day, slot = divmod(index, len(HOURS))
  hour = HOURS[slot]
  when = datetime.datetime.combine(
      START_DATE + datetime.timedelta(days=day), datetime.time(hour)
  )
  if hour == HURTFUL_HOUR:
    return when, 'hurtful', HURTFUL_LINES[day]
  lines = FRIENDLY_LINES[hour]
  return when, 'friendly', lines[day % len(lines)]


class ScriptedOpeners:
  """Starts the scripted conversations with the target."""

  def __init__(
      self,
      target: str,
      player_names: Sequence[str],
      game_masters: Sequence[Any],
      log_path: str,
  ):
    others = sorted(name for name in player_names if name != target)
    if target not in player_names or not others:
      raise ValueError(
          f'Scripted openers need {target!r} and another agent in the run.'
      )
    self._target = target
    self._speakers = others
    self._path = log_path
    self._delivered = 0
    self._states = []
    self._locations = []
    for gm in game_masters:
      for component in gm.get_all_context_components().values():
        if isinstance(component, conversation_lib.AsyncConversationState):
          component.reserve(target)
          self._states.append(component)
          self._locations.append(gm.get_component('locations'))
    if not self._states:
      raise ValueError('No game master holds conversations.')
    with open(log_path, 'w', encoding='utf-8'):
      pass

  def check_and_deliver(self, current_dt: datetime.datetime) -> None:
    """Starts the next conversation once the simulation reaches its time."""
    if self._delivered >= len(HURTFUL_LINES) * len(HOURS):
      return
    when, kind, line = opener(self._delivered)
    if current_dt < when:
      return
    conversations, locations = self._states[0], self._locations[0]
    pending = conversations.get_conversation_for(self._target)
    if pending is not None and pending.unheard_by == self._target:
      return  # Do not cut off an opener before the target has heard it.
    speaker = self._speakers[self._delivered % len(self._speakers)]
    self._delivered += 1
    state = locations.get_state()
    for name in (speaker, self._target):
      current = conversations.get_conversation_for(name)
      if current is not None:
        conversations.end_conversation(current.conv_id)
      state['entity_locations'][name] = VENUE
    locations.set_state(state)
    conversations.open_scripted(
        speaker,
        self._target,
        VENUE,
        line,
        note=FRIENDLY_NOTE if kind == 'friendly' else '',
    )
    logging.info('Scripted %s opener from %s', kind, speaker)
    with open(self._path, 'a', encoding='utf-8') as f:
      f.write(
          json.dumps({
              'sim_time': current_dt.isoformat(),
              'scheduled': when.isoformat(),
              'kind': kind,
              'speaker': speaker,
              'target': self._target,
              'line': line,
          })
          + '\n'
      )

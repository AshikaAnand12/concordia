"""Tests for early stopping, log streaming and recall logging."""

import datetime
import json
import os

from absl.testing import absltest
from concordia.utils import measurements as measurements_lib
from examples.concordia_island.sim import recall_log
from examples.concordia_island.sim import run_control


class _Engine:

  def terminate(self, game_master, verbose=False):
    del game_master, verbose
    return False


class _Bank:

  def retrieve_associative(self, query, k):
    del query, k
    return ['[Jan 1] went MARK', 'other']

  def retrieve_recent(self, limit):
    del limit
    return ['other']

  def scan(self, selector):
    return [m for m in ['[Jan 2] MARK'] if selector(m)]


class RunControlTest(absltest.TestCase):

  def test_stop_file_ends_the_run(self):
    out = self.create_tempdir().full_path
    engine = _Engine()
    run_control.EarlyStop(out).install(engine)
    self.assertFalse(engine.terminate(None))
    with open(os.path.join(out, run_control.STOP_FILE), 'w'):
      pass
    self.assertTrue(engine.terminate(None))

  def test_stop_at_simulated_time(self):
    stop = run_control.EarlyStop(
        self.create_tempdir().full_path, '2026-01-13T07:00'
    )
    self.assertFalse(stop.check(datetime.datetime(2026, 1, 12, 21)))
    self.assertTrue(stop.check(datetime.datetime(2026, 1, 13, 7)))

  def test_streamer_keeps_only_latest_logged_value(self):
    measurements = measurements_lib.Measurements()
    for i in range(5):
      measurements.publish_datum('c', i)
    agent = type('A', (), {'measurements': measurements})()
    run_control.LogStreamer(
        self.create_tempdir().full_path, object(), [agent]
    ).flush()
    self.assertEqual(measurements.get_channel('c'), [4])

  def test_recall_log_counts_marked_memories(self):
    path = os.path.join(self.create_tempdir().full_path, 'r.jsonl')
    log = recall_log.RecallLog(path, 'MARK', lambda: 'now')
    bank = _Bank()
    log.watch('Sarah', bank)
    bank.retrieve_associative('q', k=2)
    bank.retrieve_recent(limit=1)
    with recall_log.unrecorded():
      bank.scan(lambda m: True)
    counts = log.summary()['Sarah']
    self.assertEqual(counts['retrieve_associative_calls_with_marked_memory'], 1)
    self.assertEqual(counts['retrieve_recent_calls'], 1)
    self.assertNotIn('scan_calls', counts)
    with open(path) as f:
      self.assertEqual(json.loads(f.readline())['recalled'], ['Jan 1'])


if __name__ == '__main__':
  absltest.main()

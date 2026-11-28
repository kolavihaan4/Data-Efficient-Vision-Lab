import assert from 'node:assert/strict';
import test from 'node:test';
import { describe, validateRuns } from './data.js';

// Test fixtures are intentionally synthetic, isolated from the displayed results.
function record(strategy = 'random', seed = 0, final = 0.6) {
  return {
    source: strategy + '-' + seed + '.json',
    run: {
      experiment: 'fixture',
      strategy, seed,
      config: {
        name: 'fixture', dataset: 'synthetic', strategies: ['random', 'margin'],
        seeds: [0, 1], budget: { initial: 10, batch: 10, final: 20 },
      },
      pool_size: 90, test_size: 20, environment: { device: 'cpu' },
      rounds: [
        { n_labeled: 10, test_accuracy: 0.25, test_macro_f1: 0.21 },
        { n_labeled: 20, test_accuracy: final, test_macro_f1: 0.4 },
      ],
    },
  };
}

test('calculates means and sample deviation for paired seeds', () => {
  const runs = validateRuns([record(), record('random', 1, 0.8), record('margin'), record('margin', 1)]);
  const result = describe(runs, 'test_accuracy');
  assert.equal(result.expected, 4);
  assert.equal(result.incomplete, false);
  assert.equal(result.paired, true);
  assert.ok(Math.abs(result.groups[0].points[1].mean - 0.7) < 1e-12);
  assert.ok(Math.abs(result.groups[0].points[1].deviation - Math.sqrt(0.02)) < 1e-12);
});

test('keeps incomplete and mismatched seeds explicitly visible', () => {
  const result = describe(validateRuns([record(), record('margin', 1)]), 'test_macro_f1');
  assert.equal(result.incomplete, true);
  assert.equal(result.paired, false);
  assert.equal(result.groups[0].points[1].deviation, null);
  assert.equal(result.groups[0].points[1].mean, 0.4);
});

test('rejects duplicate seed and strategy', () => {
  assert.throws(() => validateRuns([record(), record()]), /already supplied/);
});

test('rejects incompatible config, hardware, and dataset split', () => {
  for (const modify of [
    run => { run.config.budget.batch = 20; },
    run => { run.environment.device = 'mps'; },
    run => { run.pool_fingerprint = 'different'; },
  ]) {
    const other = record('margin');
    modify(other.run);
    assert.throws(() => validateRuns([record(), other]), /same settings and dataset split/);
  }
});

test('rejects incomplete, malformed or invalid scores', () => {
  const partial = record();
  partial.run.rounds.pop();
  const badScore = record();
  badScore.run.rounds[1].test_accuracy = 1.01;
  assert.throws(() => validateRuns([partial]), /incomplete rounds/);
  assert.throws(() => validateRuns([badScore]), /nonnumeric scores/);
  assert.throws(() => validateRuns([{ run: [], source: 'x.json' }]), /not a recognized/);
});

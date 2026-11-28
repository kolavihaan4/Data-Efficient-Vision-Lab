export const METRICS = {
  test_accuracy: 'Test accuracy',
  test_macro_f1: 'Macro F1',
};

export const STRATEGIES = {
  random: { name: 'Random', color: '#c6d0d5', marker: '●', dash: '7 5' },
  least_confidence: { name: 'Least confidence', color: '#ffb767', marker: '■', dash: '2 5' },
  margin: { name: 'Margin', color: '#90c3ff', marker: '▲', dash: '' },
  entropy: { name: 'Entropy', color: '#f2aeed', marker: '◆', dash: '9 4 2 4' },
  kcenter: { name: 'K-center', color: '#a5f3cc', marker: '⬟', dash: '5 3' },
};

const plain = (value) => value !== null && typeof value === 'object' && !Array.isArray(value);
const text = (value) => typeof value === 'string' && value.trim().length > 0 && value.length <= 100;
const integer = (value) => Number.isSafeInteger(value) && value >= 0;
const unit = (value) => typeof value === 'number' && Number.isFinite(value) && value >= 0 && value <= 1;
const arrayOf = (value, test) => Array.isArray(value) && value.length && value.every(test);
const validStrategy = (value) => typeof value === 'string' && Object.hasOwn(STRATEGIES, value);

function canonical(value) {
  if (Array.isArray(value)) return '[' + value.map(canonical).join(',') + ']';
  if (!plain(value)) return JSON.stringify(value);
  return '{' + Object.keys(value).sort().map(k => JSON.stringify(k) + ':' + canonical(value[k])).join(',') + '}';
}

export function validateRuns(records) {
  if (!Array.isArray(records) || !records.length) throw Error('Select at least one run JSON file.');
  if (records.length > 150) throw Error('Load at most 150 run files at once.');
  let reference;
  const pairs = new Set();
  for (let i = 0; i < records.length; i++) {
    const { run, source } = records[i];
    const fail = (reason) => { throw Error(source + ': ' + reason); };
    if (!plain(run) || !text(run.experiment) || !validStrategy(run.strategy) ||
        !integer(run.seed) || !plain(run.config) || !text(run.config.dataset) ||
        !integer(run.pool_size) || run.pool_size === 0 ||
        !integer(run.test_size) || run.test_size === 0 || !arrayOf(run.rounds, plain)) {
      fail('not a recognized Vision Lab run.');
    }
    const { config, rounds } = run;
    if (!['eurosat', 'synthetic'].includes(config.dataset) ||
        !arrayOf(config.strategies, validStrategy) || !arrayOf(config.seeds, integer) ||
        !config.strategies.includes(run.strategy) || !config.seeds.includes(run.seed) ||
        config.name !== run.experiment) fail('run and experiment configuration do not match.');
    if (!plain(config.budget) || !['initial', 'batch', 'final'].every(key =>
      integer(config.budget[key]) && config.budget[key] > 0
    ) || config.budget.final < config.budget.initial) fail('invalid configured label budget.');
    const budgets = rounds.map(round => round.n_labeled);
    const final = Math.min(config.budget.final, run.pool_size);
    const initial = Math.min(config.budget.initial, final);
    if (budgets[0] !== initial || budgets.at(-1) !== final ||
        budgets.some((budget, index) => !integer(budget) || (index &&
          (budget <= budgets[index - 1] || budget !== Math.min(final, budgets[index - 1] + config.budget.batch)))) ||
        rounds.some(round => !Object.keys(METRICS).every(metric => unit(round[metric])))) {
      fail('incomplete rounds, inconsistent label budgets, or nonnumeric scores.');
    }
    const key = run.strategy + ':' + run.seed;
    if (pairs.has(key)) fail('a run with this strategy and seed was already supplied.');
    pairs.add(key);
    const { experiment, pool_size, test_size, class_names, environment, protocol, protocol_id, pool_fingerprint } = run;
    const trialIdentity = canonical([
      experiment, config, budgets, pool_size, test_size, class_names ?? null,
      environment?.device ?? null, protocol ?? null, protocol_id ?? null, pool_fingerprint ?? null,
    ]);
    if (i === 0) reference = trialIdentity;
    if (trialIdentity !== reference) fail('choose runs from one experiment with the same settings and dataset split.');
  }
  return records.map(record => record.run);
}

export function describe(runs, metric) {
  if (!Object.hasOwn(METRICS, metric)) throw Error('Unknown metric.');
  const first = runs[0];
  const budgets = first.rounds.map(round => round.n_labeled);
  const byStrategy = new Map();
  for (const run of runs) {
    if (!byStrategy.has(run.strategy)) byStrategy.set(run.strategy, []);
    byStrategy.get(run.strategy).push(run);
  }
  const groups = first.config.strategies.filter((name, index, names) =>
    byStrategy.has(name) && names.indexOf(name) === index
  ).map(name => {
    const selected = byStrategy.get(name);
    const seeds = selected.map(run => run.seed).sort((a, b) => a - b);
    const points = budgets.map((budget, i) => {
      const values = selected.map(run => run.rounds[i][metric]);
      const mean = values.reduce((sum, value) => sum + value, 0) / values.length;
      const deviation = values.length === 1 ? null :
        Math.sqrt(values.reduce((sum, value) => sum + (value - mean) ** 2, 0) / (values.length - 1));
      return { budget, mean, deviation };
    });
    return { name, seeds, points };
  });
  const expected = new Set(first.config.strategies.flatMap(name =>
    first.config.seeds.map(seed => name + ':' + seed)
  )).size;
  return {
    first, groups, budgets,
    incomplete: runs.length !== expected,
    expected,
    paired: groups.every(group => group.seeds.join(',') === groups[0].seeds.join(',')),
  };
}

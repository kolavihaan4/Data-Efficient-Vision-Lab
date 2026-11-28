/**
 * Build the static published bundle from one completed EuroSAT experiment.
 * Run locally after checking the raw runs and the generated scientific report.
 */
import { readFile, readdir, rename, writeFile } from 'node:fs/promises';
import { resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { describe, validateRuns } from './data.js';

const [, , input] = process.argv;
if (!input || process.argv.length !== 3) {
  console.error('Usage: node site/package-runs.mjs results/<experiment>');
  process.exit(2);
}

try {
  const dir = resolve(input);
  const records = [];
  for (const strategy of (await readdir(dir, { withFileTypes: true })).sort((a, b) => a.name.localeCompare(b.name))) {
    if (!strategy.isDirectory()) continue;
    const folder = resolve(dir, strategy.name);
    for (const file of (await readdir(folder, { withFileTypes: true })).sort((a, b) => a.name.localeCompare(b.name))) {
      if (!file.isFile() || !/^seed\d+\.json$/.test(file.name)) continue;
      const path = resolve(folder, file.name);
      const raw = JSON.parse(await readFile(path, 'utf8'));
      // Ship only fields needed by the public chart. Keep local paths, environment
      // metadata beyond device class, and optional new debug fields out of the bundle.
      const { experiment, strategy, seed, config, pool_size, test_size, class_names,
        protocol, protocol_id, pool_fingerprint, environment } = raw;
      const rounds = raw.rounds?.map(({ n_labeled, test_accuracy, test_macro_f1 }) =>
        ({ n_labeled, test_accuracy, test_macro_f1 }));
      const publicConfig = config && Object.fromEntries(
        ['name', 'dataset', 'strategies', 'seeds', 'budget', 'pool', 'train'].map(key => [key, config[key]])
      );
      const publicProtocol = protocol && Object.fromEntries(
        ['version', 'source_sha256', 'pool_sha256', 'test_sha256', 'class_names', 'label_counts']
          .map(key => [key, protocol[key]])
      );
      records.push({
        source: file.name,
        run: { experiment, strategy, seed, config: publicConfig, pool_size, test_size,
          class_names, protocol: publicProtocol, protocol_id, pool_fingerprint, environment: { device: environment?.device }, rounds },
      });
    }
  }
  const runs = validateRuns(records);
  if (runs[0].config.dataset !== 'eurosat') throw Error('Only completed EuroSAT runs may be bundled.');
  const summary = describe(runs, 'test_accuracy');
  if (summary.incomplete || !summary.paired) throw Error('Bundle one complete set of configured runs.');
  const target = fileURLToPath(new URL('./published-runs.json', import.meta.url));
  await writeFile(target + '.tmp', JSON.stringify({ runs }, null, 2) + '\n');
  await rename(target + '.tmp', target);
  console.log('Bundled ' + runs.length + ' completed EuroSAT runs from ' + runs[0].experiment + '.');
} catch (error) {
  console.error(error.message);
  process.exitCode = 1;
}

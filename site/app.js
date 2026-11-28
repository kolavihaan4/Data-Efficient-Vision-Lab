import { describe, METRICS, STRATEGIES, validateRuns } from './data.js';

const el = id => document.getElementById(id);
const view = {
  files: el('files'), folder: el('folder'), status: el('status'), chart: el('chart'), strategies: el('strategies'),
  metric: el('metric'), caution: el('caution'), results: el('results'), empty: el('empty'),
};
const percent = value => (value * 100).toFixed(1) + '%';
const int = new Intl.NumberFormat('en-US');
const number = value => int.format(value);
let current;
let visible = new Set();
let generation = 0;

function status(message) {
  view.status.textContent = message;
  view.status.hidden = !message;
}

function node(tag, text) {
  const element = document.createElement(tag);
  if (text !== undefined) element.textContent = text;
  return element;
}

function svg(tag, attrs, text) {
  const n = document.createElementNS('http://www.w3.org/2000/svg', tag);
  for (const [name, value] of Object.entries(attrs)) n.setAttribute(name, value);
  if (text !== undefined) n.textContent = text;
  view.chart.append(n);
  return n;
}

function selectRuns(inputs, sourceKind) {
  current = validateRuns(inputs);
  visible = new Set(current.map(run => run.strategy));
  const details = describe(current, view.metric.value);
  view.empty.hidden = true;
  view.results.hidden = false;
  el('experiment').textContent = details.first.experiment;
  const dataset = details.first.config.dataset === 'eurosat' ? 'EuroSAT' : 'Synthetic diagnostic';
  el('context').textContent = [
    dataset, sourceKind, current.length + ' finished run' + (current.length === 1 ? '' : 's'),
    number(details.first.test_size) + ' held-out images',
  ].join(' · ');
  const findings = [];
  if (details.first.config.dataset === 'synthetic')
    findings.push('Synthetic data checks the software only. These scores are not evidence about EuroSAT.');
  if (details.incomplete)
    findings.push('Partial results: ' + current.length + ' of ' + details.expected + ' configured runs loaded.');
  if (!details.paired)
    findings.push('The strategies have different seeds in this selection. Treat differences as descriptive, not a paired comparison.');
  if (details.groups.some(group => group.seeds.length === 1))
    findings.push('A single seed cannot show how results vary across runs.');
  view.caution.textContent = findings.join(' ');
  view.caution.hidden = !findings.length;

  view.strategies.replaceChildren(...details.groups.map(group => {
    const info = STRATEGIES[group.name];
    const label = node('label');
    const toggle = node('input');
    toggle.type = 'checkbox';
    toggle.checked = true;
    toggle.addEventListener('change', () => {
      if (toggle.checked) visible.add(group.name);
      else visible.delete(group.name);
      draw();
    });
    const mark = node('b', info.marker);
    mark.setAttribute('aria-hidden', 'true');
    mark.style.setProperty('--series', info.color);
    label.append(toggle, mark, node('span', info.name + ' (n=' + group.seeds.length + ')'));
    return label;
  }));
  draw();
}

function draw() {
  if (!current) return;
  const metric = view.metric.value;
  const { groups, budgets } = describe(current, metric);
  const showing = groups.filter(group => visible.has(group.name));
  const chart = view.chart;
  chart.replaceChildren();
  const caption = el('caption');
  const table = view.results.querySelector('table');
  const head = table.querySelector('thead');
  const body = table.querySelector('tbody');
  head.replaceChildren();
  body.replaceChildren();
  table.hidden = !showing.length;
  if (!showing.length) {
    svg('text', { x: 400, y: 185, class: 'svg-axis', 'text-anchor': 'middle' }, 'Select at least one strategy.');
    caption.textContent = 'No strategies selected.';
    return;
  }

  const left = 86, right = 747, top = 31, bottom = 294;
  const x = b => budgets.length === 1 ? (left + right) / 2 :
    left + (b - budgets[0]) / (budgets.at(-1) - budgets[0]) * (right - left);
  const y = value => bottom - value * (bottom - top);
  for (let i = 0; i <= 4; i++) {
    const p = i / 4;
    svg('line', { x1: left, x2: right, y1: y(p), y2: y(p), class: 'svg-grid' });
    svg('text', { x: left - 10, y: y(p) + 4, class: 'svg-text', 'text-anchor': 'end' }, i * 25 + '%');
  }
  const ticks = new Set([0, budgets.length - 1]);
  if (budgets.length <= 7) budgets.forEach((_, index) => ticks.add(index));
  else for (let i = 1; i < 6; i++) ticks.add(Math.round(i * (budgets.length - 1) / 6));
  for (const index of ticks) {
    const budget = budgets[index];
    svg('line', { x1: x(budget), x2: x(budget), y1: top, y2: bottom, class: 'svg-grid' });
    svg('text', { x: x(budget), y: bottom + 22, class: 'svg-text', 'text-anchor': 'middle' }, number(budget));
  }
  svg('text', { x: 416, y: 350, class: 'svg-axis', 'text-anchor': 'middle' }, 'Labeled images');
  svg('text', { x: 0, y: 0, class: 'svg-axis', 'text-anchor': 'middle', transform: 'translate(23 165) rotate(-90)' }, METRICS[metric]);

  for (const group of showing) {
    const info = STRATEGIES[group.name];
    if (group.seeds.length > 1 && group.points.length > 1) {
      const upper = group.points.map(p => x(p.budget) + ',' + y(Math.min(1, p.mean + p.deviation)));
      const lower = group.points.map(p => x(p.budget) + ',' + y(Math.max(0, p.mean - p.deviation))).reverse();
      svg('polygon', { points: upper.concat(lower).join(' '), fill: info.color, opacity: 0.12 });
    }
    svg('polyline', {
      points: group.points.map(p => x(p.budget) + ',' + y(p.mean)).join(' '),
      fill: 'none', stroke: info.color, 'stroke-width': 2.5, 'stroke-dasharray': info.dash,
    });
    for (const p of group.points)
      svg('text', { x: x(p.budget), y: y(p.mean) + 4, fill: info.color, 'font-size': 13,
        'text-anchor': 'middle', 'aria-hidden': 'true' }, info.marker);
  }

  caption.textContent = showing.some(group => group.seeds.length > 1)
    ? 'Lines show the mean across loaded seeds. Shading shows ±1 sample standard deviation, not a confidence interval.'
    : 'One measured value per point. No uncertainty band is shown for single-seed runs.';
  el('table-caption').textContent = METRICS[metric] + ' by labeled images. Mean with sample standard deviation when available.';
  const header = node('tr');
  for (const label of ['Labeled images', ...showing.map(g => STRATEGIES[g.name].name)]) {
    const th = node('th', label);
    th.scope = 'col';
    header.append(th);
  }
  head.append(header);
  budgets.forEach((budget, i) => {
    const tr = node('tr');
    const label = node('th', number(budget));
    label.scope = 'row';
    tr.append(label);
    for (const group of showing) {
      const p = group.points[i];
      tr.append(node('td', percent(p.mean) + (p.deviation === null ? '' : ' ± ' + (100 * p.deviation).toFixed(1) + ' pp')));
    }
    body.append(tr);
  });
}

view.metric.addEventListener('change', draw);
async function importRuns(input, folderMode) {
  let files = [...input.files];
  input.value = '';
  if (!files.length) return;
  const task = ++generation;
  try {
    if (folderMode) {
      files = files.filter(file => /\/[^/]+\/seed\d+\.json$/.test(file.webkitRelativePath));
      if (!files.length) throw Error('This folder contains no strategy/seed*.json runs.');
    }
    if (files.length > 150) throw Error('Load at most 150 run files at once.');
    const records = await Promise.all(files.map(async (file) => {
      if (file.size > 1_000_000) throw Error(file.name + ': this file exceeds the 1 MB run-file limit.');
      try { return { run: JSON.parse(await file.text()), source: file.name }; }
      catch { throw Error(file.name + ': could not read valid JSON.'); }
    }));
    if (task === generation) {
      selectRuns(records, 'Local files');
      status('');
    }
  } catch (error) {
    if (task === generation) status(error.message + (current ? ' The previous view is unchanged.' : ''));
  }
}
view.files.addEventListener('change', () => importRuns(view.files, false));
view.folder.addEventListener('change', () => importRuns(view.folder, true));

async function loadPublished() {
  try {
    const response = await fetch('./published-runs.json');
    if (!response.ok) return;
    const bundle = await response.json();
    if (generation !== 0 || !Array.isArray(bundle.runs) || !bundle.runs.length) return;
    selectRuns(bundle.runs.map((run, i) => ({ run, source: 'Published run ' + (i + 1) })), 'Bundled runs');
  } catch (error) {
    if (generation === 0) status('Bundled results could not be loaded. You can still load your own run JSON.');
  }
}
loadPublished();

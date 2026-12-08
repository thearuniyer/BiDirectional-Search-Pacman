/**
 * UI, canvas rendering, playback, sandbox drawing, benchmark table, and theme toggle.
 */

const $ = selector => document.querySelector(selector);
const cssVar = name => getComputedStyle(document.documentElement).getPropertyValue(name).trim();

let problem = null;
let activeTool = 'wall';
const panels = [];

let animFrameId = null;
let stepBudget = 0;
let lastFrameTime = 0;
let paintMode = null;

function loadProblem() {
  const key = $('#lay').value;
  problem = key === 'sandbox' ? createSandboxProblem() : parseLayout(LAYOUTS[key]);
  $('#tools').hidden = key !== 'sandbox';
  recompute();
}

function createPanel(index) {
  const el = document.createElement('div');
  el.className = 'panel';
  el.innerHTML = `
    <header>
      <h3></h3>
      <span class="note"></span>
    </header>
    <div class="canvas-wrap"><canvas></canvas></div>
    <div class="stats">
      <div><span>Nodes searched</span><b data-k="n">0</b></div>
      <div><span>Path cost</span><b data-k="c">-</b></div>
      <div><span>Status</span><b data-k="s">Ready</b></div>
    </div>
  `;
  $('#panels').appendChild(el);
  return {
    el,
    canvas: el.querySelector('canvas'),
    index,
    alg: '',
    result: null,
    step: 0,
    cellState: null,
    currentCell: -1,
    meetCell: -1,
    done: false,
    cellSize: 16,
    dpr: 1,
    dragging: false,
  };
}

function recompute() {
  const panelCount = $('#cmp').checked ? 2 : 1;
  $('#algBwrap').hidden = panelCount === 1;

  while (panels.length < panelCount) panels.push(createPanel(panels.length));
  while (panels.length > panelCount) panels.pop().el.remove();

  panels.forEach((panel, idx) => {
    const algKey = idx === 0 ? $('#algA').value : $('#algB').value;
    panel.alg = algKey;
    panel.result = ALGOS[algKey].run(problem);
    panel.el.querySelector('h3').textContent = ALGOS[algKey].label;
    panel.el.querySelector('header .note').textContent =
      algKey === 'mm0' || algKey === 'mm' ? 'Two frontiers' : 'One frontier';
  });

  resetPlayback();
}

function resetPlayback() {
  stop();
  for (const panel of panels) {
    panel.step = 0;
    panel.cellState = new Uint8Array(problem.w * problem.h);
    panel.currentCell = -1;
    panel.meetCell = -1;
    panel.done = false;
    sizeCanvas(panel);
  }
  draw();
  updateStats();
}

function sizeCanvas(panel) {
  const available = Math.max(240, panel.el.clientWidth - 24);
  const cellSize = Math.max(6, Math.min(26, Math.floor(available / problem.w)));
  const dpr = window.devicePixelRatio || 1;

  panel.cellSize = cellSize;
  panel.dpr = dpr;
  panel.canvas.width = problem.w * cellSize * dpr;
  panel.canvas.height = problem.h * cellSize * dpr;
  panel.canvas.style.width = `${problem.w * cellSize}px`;
  panel.canvas.style.height = `${problem.h * cellSize}px`;
}

function advance(panel, count) {
  const trace = panel.result.trace;
  for (let i = 0; i < count && panel.step < trace.length; i++) {
    const event = trace[panel.step++];
    // cellState: 1 = queued forward, 2 = searched forward, 3 = queued backward, 4 = searched backward
    panel.cellState[event.cell] = event.dir ? 4 : 2;
    for (const c of event.fresh) {
      if (!panel.cellState[c]) {
        panel.cellState[c] = event.dir ? 3 : 1;
      }
    }
    panel.currentCell = event.cell;
    if (event.meet >= 0) panel.meetCell = event.meet;
  }
  if (panel.step >= trace.length) panel.done = true;
}

function draw() {
  const colors = {
    wall: cssVar('--wall'),
    wallFill: cssVar('--wall-fill'),
    fwd: cssVar('--fwd'),
    bwd: cssVar('--bwd'),
    path: cssVar('--path'),
    canvas: cssVar('--canvas'),
    fg: cssVar('--fg'),
  };

  for (const panel of panels) {
    const ctx = panel.canvas.getContext('2d');
    const s = panel.cellSize * panel.dpr;
    const { w, h } = problem;

    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.fillStyle = colors.canvas;
    ctx.fillRect(0, 0, panel.canvas.width, panel.canvas.height);

    const toX = cell => (cell % w) * s;
    const toY = cell => (h - 1 - ((cell / w) | 0)) * s;

    for (let c = 0; c < w * h; c++) {
      const x = toX(c);
      const y = toY(c);

      if (problem.wall[c]) {
        ctx.fillStyle = colors.wallFill;
        ctx.fillRect(x, y, s, s);
        ctx.strokeStyle = colors.wall;
        ctx.lineWidth = Math.max(1, s * 0.12);
        ctx.strokeRect(x + s * 0.12, y + s * 0.12, s * 0.76, s * 0.76);
        continue;
      }

      const st = panel.cellState[c];
      if (!st) continue;

      ctx.globalAlpha = st % 2 === 1 ? 0.28 : 0.82;
      ctx.fillStyle = st <= 2 ? colors.fwd : colors.bwd;
      ctx.fillRect(x + 1, y + 1, s - 2, s - 2);
      ctx.globalAlpha = 1;
    }

    if (panel.done && panel.result.found) {
      ctx.strokeStyle = colors.path;
      ctx.lineWidth = Math.max(2, s * 0.38);
      ctx.lineCap = 'round';
      ctx.lineJoin = 'round';
      ctx.beginPath();
      panel.result.path.forEach((cell, i) => {
        const px = toX(cell) + s / 2;
        const py = toY(cell) + s / 2;
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      });
      ctx.stroke();
    } else if (panel.currentCell >= 0 && !panel.done) {
      ctx.strokeStyle = colors.fg;
      ctx.lineWidth = Math.max(1.5, s * 0.1);
      ctx.strokeRect(toX(panel.currentCell) + 1, toY(panel.currentCell) + 1, s - 2, s - 2);
    }

    if (panel.meetCell >= 0) {
      ctx.strokeStyle = colors.fg;
      ctx.lineWidth = Math.max(2, s * 0.14);
      ctx.beginPath();
      ctx.arc(toX(panel.meetCell) + s / 2, toY(panel.meetCell) + s / 2, s * 0.42, 0, Math.PI * 2);
      ctx.stroke();
    }

    // Food dot
    ctx.fillStyle = colors.bwd;
    ctx.beginPath();
    ctx.arc(toX(problem.goal) + s / 2, toY(problem.goal) + s / 2, s * 0.22, 0, Math.PI * 2);
    ctx.fill();

    // Pac-Man
    const sx = toX(problem.start) + s / 2;
    const sy = toY(problem.start) + s / 2;
    ctx.fillStyle = colors.path;
    ctx.beginPath();
    ctx.moveTo(sx, sy);
    ctx.arc(sx, sy, s * 0.44, 0.25 * Math.PI, 1.75 * Math.PI);
    ctx.closePath();
    ctx.fill();
  }
}

function updateStats() {
  for (const panel of panels) {
    const field = key => panel.el.querySelector(`[data-k="${key}"]`);
    field('n').textContent = panel.done ? panel.result.expanded : panel.step;
    field('c').textContent = panel.done && panel.result.found ? panel.result.cost : '-';
    field('s').textContent = !panel.step
      ? 'Ready'
      : panel.done
        ? (panel.result.found ? 'Path found' : 'No path')
        : 'Searching';
  }
}

function nodesPerSecond() {
  return Math.round(2 + Math.pow($('#spd').value / 100, 2.2) * 400);
}

function tick(timestamp) {
  stepBudget += ((timestamp - lastFrameTime) / 1000) * nodesPerSecond();
  lastFrameTime = timestamp;

  const steps = Math.floor(stepBudget);
  stepBudget -= steps;
  if (steps > 0) {
    panels.forEach(panel => advance(panel, steps));
  }

  draw();
  updateStats();

  if (panels.every(panel => panel.done)) {
    stop();
    return;
  }
  animFrameId = requestAnimationFrame(tick);
}

function play() {
  if (panels.every(panel => panel.done)) resetPlayback();
  stepBudget = 0;
  lastFrameTime = performance.now();
  $('#play').textContent = 'Pause';
  animFrameId = requestAnimationFrame(tick);
}

function stop() {
  if (animFrameId !== null) cancelAnimationFrame(animFrameId);
  animFrameId = null;
  $('#play').textContent = 'Play';
}

/* Sandbox editing */
function cellFromPointer(event, panel) {
  const rect = panel.canvas.getBoundingClientRect();
  const x = Math.floor((event.clientX - rect.left) / panel.cellSize);
  const y = problem.h - 1 - Math.floor((event.clientY - rect.top) / panel.cellSize);
  if (x < 0 || y < 0 || x >= problem.w || y >= problem.h) return -1;
  return x + y * problem.w;
}

function paintCell(event, panel) {
  if ($('#lay').value !== 'sandbox') return;
  const cell = cellFromPointer(event, panel);
  if (cell < 0) return;

  const isBorder =
    cell % problem.w === 0 ||
    cell % problem.w === problem.w - 1 ||
    cell < problem.w ||
    cell >= problem.w * (problem.h - 1);

  if (activeTool === 'wall') {
    if (cell === problem.start || cell === problem.goal || isBorder) return;
    if (paintMode === null) paintMode = problem.wall[cell] ? 0 : 1;
    problem.wall[cell] = paintMode;
  } else if (!problem.wall[cell]) {
    if (activeTool === 'start' && cell !== problem.goal) problem.start = cell;
    if (activeTool === 'goal' && cell !== problem.start) problem.goal = cell;
  }

  recompute();
}

/* Benchmark table */
function buildBenchmarkTable() {
  const algoKeys = Object.keys(ALGOS);
  const mazeKeys = Object.keys(LAYOUTS);

  let html =
    '<thead><tr><th>Maze</th><th>Shortest</th>' +
    algoKeys.map(k => `<th>${ALGOS[k].label}</th>`).join('') +
    '</tr></thead><tbody>';

  let mm0Wins = 0;
  let mm0Ties = 0;
  let totalMazes = 0;
  const bestCounts = {};

  for (const name of mazeKeys) {
    const parsed = parseLayout(LAYOUTS[name]);
    const runs = algoKeys.map(k => ALGOS[k].run(parsed));
    const optimalCost = Math.min(...runs.map(r => r.cost));
    const fewestExpanded = Math.min(...runs.filter(r => r.cost === optimalCost).map(r => r.expanded));
    const maxExpanded = Math.max(...runs.map(r => r.expanded));

    runs.forEach((run, idx) => {
      if (run.cost === optimalCost && run.expanded === fewestExpanded) {
        const key = algoKeys[idx];
        bestCounts[key] = (bestCounts[key] || 0) + 1;
      }
    });

    const bfsExpanded = runs[0].expanded;
    const mm0Expanded = runs[4].expanded;
    totalMazes++;
    if (mm0Expanded < bfsExpanded) mm0Wins++;
    else if (mm0Expanded === bfsExpanded) mm0Ties++;

    html +=
      `<tr><td>${MAZE_LABELS[name]}<span class="note"> ${parsed.w}×${parsed.h}</span></td>` +
      `<td class="opt">${optimalCost}</td>` +
      runs
        .map(run => {
          const isWin = run.cost === optimalCost && run.expanded === fewestExpanded;
          const isSuboptimal = run.cost > optimalCost;
          const barWidth = maxExpanded > 0 ? Math.max(3, (run.expanded / maxExpanded) * 100) : 0;
          const cellClass = `num${isWin ? ' win' : ''}${isSuboptimal ? ' suboptimal' : ''}`;
          const costNote = isSuboptimal ? `<span class="cost suboptimal">cost ${run.cost}</span>` : '';
          return (
            `<td class="${cellClass}">` +
              `<div class="cell-top"><span class="nodes">${run.expanded}</span>${costNote}</div>` +
              `<div class="bar-track"><span class="bar-fill" style="width:${barWidth}%"></span></div>` +
            `</td>`
          );
        })
        .join('') +
      '</tr>';
  }

  $('#tbl').innerHTML = html + '</tbody>';
  $('#sum').textContent =
    `Bidirectional search without a heuristic (MM0) expanded fewer nodes than BFS on ${mm0Wins} of ${totalMazes} mazes and tied on ${mm0Ties}. ` +
    `Among the algorithms that find a shortest path, bidirectional search with the Manhattan heuristic has the lowest count (or ties for it) on ${bestCounts.mm || 0} of ${totalMazes} mazes, ` +
    `and A* with the Manhattan heuristic on ${bestCounts.astarH || 0}.`;
}

/* Theme toggle: Light or Retro (dark arcade palette) */
function currentTheme() {
  const attr = document.documentElement.getAttribute('data-theme');
  if (attr === 'dark' || attr === 'light') return attr;
  return matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light';
}

function syncThemeButtons() {
  const active = currentTheme();
  document.querySelectorAll('[data-theme-set]').forEach(btn => {
    btn.setAttribute('aria-pressed', String(btn.dataset.themeSet === active));
  });
}

function setTheme(name) {
  document.documentElement.setAttribute('data-theme', name);
  try {
    localStorage.setItem('pacman-bds-theme', name);
  } catch (e) {
    // Ignore storage errors in restricted contexts
  }
  syncThemeButtons();
  draw();
}

function initTheme() {
  try {
    const saved = localStorage.getItem('pacman-bds-theme');
    if (saved === 'light' || saved === 'dark') {
      document.documentElement.setAttribute('data-theme', saved);
    }
  } catch (e) {
    // Ignore storage errors in restricted contexts
  }
  document.querySelectorAll('[data-theme-set]').forEach(btn => {
    btn.onclick = () => setTheme(btn.dataset.themeSet);
  });
  syncThemeButtons();
}

/* Initialization & event wiring */
function init() {
  const layoutSelect = $('#lay');
  Object.keys(MAZE_LABELS).forEach(k => layoutSelect.add(new Option(MAZE_LABELS[k], k)));
  layoutSelect.value = 'mediumMaze';

  for (const id of ['#algA', '#algB']) {
    Object.keys(ALGOS).forEach(k => $(id).add(new Option(ALGOS[k].label, k)));
  }
  $('#algA').value = 'bfs';
  $('#algB').value = 'mm0';

  layoutSelect.onchange = loadProblem;
  ['#algA', '#algB', '#cmp'].forEach(sel => {
    $(sel).onchange = recompute;
  });

  $('#play').onclick = () => (animFrameId !== null ? stop() : play());
  $('#step').onclick = () => {
    stop();
    panels.forEach(panel => advance(panel, 1));
    draw();
    updateStats();
  };
  $('#reset').onclick = resetPlayback;

  document.querySelectorAll('[data-t]').forEach(btn => {
    btn.onclick = () => {
      activeTool = btn.dataset.t;
      document.querySelectorAll('[data-t]').forEach(other => {
        other.setAttribute('aria-pressed', String(other === btn));
      });
    };
  });

  $('#panels').addEventListener('pointerdown', event => {
    const panel = panels.find(p => p.canvas === event.target);
    if (!panel) return;
    paintMode = null;
    panel.canvas.setPointerCapture(event.pointerId);
    panel.dragging = true;
    paintCell(event, panel);
  });

  $('#panels').addEventListener('pointermove', event => {
    const panel = panels.find(p => p.canvas === event.target);
    if (panel && panel.dragging && activeTool === 'wall') {
      paintCell(event, panel);
    }
  });

  addEventListener('pointerup', () => panels.forEach(p => { p.dragging = false; }));
  addEventListener('resize', () => {
    panels.forEach(sizeCanvas);
    draw();
  });

  matchMedia('(prefers-color-scheme: dark)').addEventListener('change', () => {
    syncThemeButtons();
    draw();
  });

  new MutationObserver(draw).observe(document.documentElement, {
    attributes: true,
    attributeFilter: ['data-theme'],
  });

  initTheme();
  buildBenchmarkTable();
  loadProblem();
}

init();

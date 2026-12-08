/**
 * Search engine: BFS, DFS, A*, and Holte et al.'s Meet in the Middle (MM).
 */

const DX = [0, 0, 1, -1]; // North, South, East, West (matches the Python repo)
const DY = [1, -1, 0, 0];
const INF = Infinity;

class MinHeap {
  constructor() {
    this.items = [];
    this.seq = 0;
  }

  get size() {
    return this.items.length;
  }

  less(i, j) {
    const a = this.items[i];
    const b = this.items[j];
    return a.key < b.key || (a.key === b.key && a.seq < b.seq);
  }

  push(key, value) {
    const items = this.items;
    items.push({ key, seq: this.seq++, value });
    let i = items.length - 1;
    while (i > 0) {
      const parent = (i - 1) >> 1;
      if (!this.less(i, parent)) break;
      [items[i], items[parent]] = [items[parent], items[i]];
      i = parent;
    }
  }

  peek() {
    return this.items[0];
  }

  pop() {
    const items = this.items;
    const top = items[0];
    const last = items.pop();
    if (items.length > 0) {
      items[0] = last;
      let i = 0;
      for (;;) {
        const left = 2 * i + 1;
        const right = left + 1;
        let smallest = i;
        if (left < items.length && this.less(left, smallest)) smallest = left;
        if (right < items.length && this.less(right, smallest)) smallest = right;
        if (smallest === i) break;
        [items[i], items[smallest]] = [items[smallest], items[i]];
        i = smallest;
      }
    }
    return top;
  }
}

function getNeighbors(problem, cell) {
  const x = cell % problem.w;
  const y = (cell / problem.w) | 0;
  const out = [];

  for (let dir = 0; dir < 4; dir++) {
    const nx = x + DX[dir];
    const ny = y + DY[dir];
    if (nx < 0 || ny < 0 || nx >= problem.w || ny >= problem.h) continue;
    const next = nx + ny * problem.w;
    if (!problem.wall[next]) out.push(next);
  }
  return out;
}

function manhattanDistance(problem, a, b) {
  const ax = a % problem.w;
  const ay = (a / problem.w) | 0;
  const bx = b % problem.w;
  const by = (b / problem.w) | 0;
  return Math.abs(ax - bx) + Math.abs(ay - by);
}

function reconstructChain(node) {
  const path = [];
  for (let cur = node; cur; cur = cur.parent) {
    path.push(cur.cell);
  }
  return path.reverse();
}

/**
 * Unidirectional graph search shared by BFS, DFS, and A*.
 * Goal test and closed-set marking happen on pop, matching the Python repo.
 */
function graphSearch(problem, kind, useHeuristic) {
  const total = problem.w * problem.h;
  const trace = [];
  const seen = new Uint8Array(total);
  const closed = new Uint8Array(total);
  const bestG = new Float64Array(total).fill(INF);

  const heuristic = cell => (useHeuristic ? manhattanDistance(problem, cell, problem.goal) : 0);
  const root = { cell: problem.start, parent: null, g: 0 };

  const queue = [];
  let head = 0;
  let heap = null;

  if (kind === 'astar') {
    heap = new MinHeap();
    heap.push(heuristic(problem.start), root);
    bestG[problem.start] = 0;
  } else {
    queue.push(root);
  }

  seen[problem.start] = 1;
  let expanded = 0;

  for (;;) {
    let node;
    if (heap) {
      if (!heap.size) break;
      node = heap.pop().value;
      if (node.g > bestG[node.cell]) continue;
    } else {
      if (kind === 'bfs' ? head >= queue.length : !queue.length) break;
      node = kind === 'bfs' ? queue[head++] : queue.pop();
    }

    if (closed[node.cell]) continue;
    closed[node.cell] = 1;

    if (node.cell === problem.goal) {
      const path = reconstructChain(node);
      return { trace, path, cost: path.length - 1, expanded, found: true };
    }

    expanded++;
    const newlySeen = [];

    for (const next of getNeighbors(problem, node.cell)) {
      if (kind === 'astar') {
        const g = node.g + 1;
        if (g >= bestG[next]) continue;
        bestG[next] = g;
        heap.push(g + heuristic(next), { cell: next, parent: node, g });
      } else if (!closed[next]) {
        queue.push({ cell: next, parent: node, g: node.g + 1 });
      } else {
        continue;
      }

      if (!seen[next]) {
        seen[next] = 1;
        newlySeen.push(next);
      }
    }

    trace.push({ dir: 0, cell: node.cell, fresh: newlySeen, meet: -1 });
  }

  return { trace, path: [], cost: INF, expanded, found: false };
}

/**
 * Meet in the Middle (Holte, Felner, Sharon, Sturtevant, Chen 2016).
 * Unit edge costs (epsilon = 1), priority pr = max(f, 2g), lazy-deletion heaps.
 */
function meetInTheMiddle(problem, useHeuristic) {
  const total = problem.w * problem.h;
  const { start, goal } = problem;
  if (start === goal) {
    return { trace: [], path: [start], cost: 0, expanded: 0, found: true };
  }

  const createSide = target => ({
    g: new Float64Array(total).fill(INF),
    parent: new Int32Array(total).fill(-1),
    state: new Uint8Array(total), // 0 = unseen, 1 = open, 2 = closed
    openPr: new MinHeap(),
    openG: new MinHeap(),
    openF: new MinHeap(),
    heuristic: cell => (useHeuristic ? manhattanDistance(problem, cell, target) : 0),
  });

  // sides[0] = forward (start -> goal), sides[1] = backward (goal -> start)
  const sides = [createSide(goal), createSide(start)];

  const pushOpen = (dir, cell, g, parent) => {
    const side = sides[dir];
    const f = g + side.heuristic(cell);
    const pr = Math.max(f, 2 * g);
    const entry = { cell, g, pr, f };

    side.g[cell] = g;
    side.parent[cell] = parent;
    side.state[cell] = 1;

    side.openPr.push(pr * 100000 + g, entry);
    side.openG.push(g, entry);
    side.openF.push(f, entry);
  };

  const peekValid = (dir, heap) => {
    const side = sides[dir];
    while (heap.size > 0) {
      const top = heap.peek().value;
      if (side.state[top.cell] === 1 && side.g[top.cell] === top.g) break;
      heap.pop();
    }
    return heap.size > 0 ? heap.peek().value : null;
  };

  pushOpen(0, start, 0, -1);
  pushOpen(1, goal, 0, -1);

  const trace = [];
  let bestCost = INF;
  let meetingCell = -1;
  let expanded = 0;

  for (;;) {
    const topF = peekValid(0, sides[0].openPr);
    const topB = peekValid(1, sides[1].openPr);
    if (!topF || !topB) break;

    const minPr = Math.min(topF.pr, topB.pr);
    const minFf = peekValid(0, sides[0].openF).f;
    const minFb = peekValid(1, sides[1].openF).f;
    const minGf = peekValid(0, sides[0].openG).g;
    const minGb = peekValid(1, sides[1].openG).g;

    if (bestCost <= Math.max(minPr, minFf, minFb, minGf + minGb + 1)) break;

    const dir = minPr === topF.pr ? 0 : 1;
    const active = sides[dir];
    const opposite = sides[1 - dir];

    const current = active.openPr.pop().value.cell;
    active.state[current] = 2;
    expanded++;

    const newlySeen = [];
    let stepMeet = -1;

    for (const next of getNeighbors(problem, current)) {
      const nextG = active.g[current] + 1;
      if (active.state[next] !== 0 && active.g[next] <= nextG) continue;
      if (active.state[next] === 0) newlySeen.push(next);

      pushOpen(dir, next, nextG, current);

      if (opposite.state[next] === 1 && nextG + opposite.g[next] < bestCost) {
        bestCost = nextG + opposite.g[next];
        meetingCell = next;
        stepMeet = next;
      }
    }

    trace.push({ dir, cell: current, fresh: newlySeen, meet: stepMeet });
  }

  if (meetingCell < 0) {
    return { trace, path: [], cost: INF, expanded, found: false };
  }

  const traceBack = (side, cell) => {
    const half = [];
    for (let cur = cell; cur !== -1; cur = side.parent[cur]) {
      half.push(cur);
    }
    return half;
  };

  const forwardHalf = traceBack(sides[0], meetingCell).reverse();
  const backwardHalf = traceBack(sides[1], meetingCell).slice(1);
  const path = forwardHalf.concat(backwardHalf);

  return { trace, path, cost: path.length - 1, expanded, found: true };
}

const ALGOS = {
  bfs:    { label: 'BFS',                            run: p => graphSearch(p, 'bfs', false) },
  dfs:    { label: 'DFS',                            run: p => graphSearch(p, 'dfs', false) },
  astar0: { label: 'A* (h = 0)',                     run: p => graphSearch(p, 'astar', false) },
  astarH: { label: 'A* + Manhattan',                 run: p => graphSearch(p, 'astar', true) },
  mm0:    { label: 'Bidirectional (MM0)',            run: p => meetInTheMiddle(p, false) },
  mm:     { label: 'Bidirectional + Manhattan (MM)', run: p => meetInTheMiddle(p, true) },
};

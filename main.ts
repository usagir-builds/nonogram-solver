// Nonogram solver: exact line deduction by automaton DP + propagation + probing + DFS.
//
// Design (written from scratch for this competition):
//   * Every row/column clue is compiled into a tiny automaton whose states are laid out on a
//     line: gap_0, block0 cells, gap_1, block1 cells, ..., gap_m. A filled cell always
//     advances exactly one state, and an empty cell either stays in a gap or steps from a
//     finished block into the next gap, so the automaton's transition sets are BigInt bit
//     masks and one step is a mask + shift. A forward pass and a backward pass over a line
//     then give, for every cell, whether some complete placement through that cell paints it
//     filled and whether some placement leaves it empty -- the exact deduction for that line.
//   * Deductions propagate across rows and columns through a work queue until a fixed point.
//   * The drawn puzzles are chosen so that this alone cannot finish them, so the solver
//     searches. Before branching it probes the unknown cells of the most constrained line:
//     assume a value, propagate, and a contradiction proves the opposite value (failed
//     literal probing). Branching then picks the most biased unknown cell of that line --
//     the one a counting pass over the same automaton (placements counted in floating
//     point, forward times backward) rates closest to decided -- and tries its likelier
//     value first. Wrong branches backtrack on contradiction.
//   * Determinism: the program never reads the clock or any randomness. Search effort is
//     bounded by budgets counted in search nodes and probes, never by time, so two runs on
//     the same input write byte-identical output.
//
// Input:  /input/<id>/puzzle.txt  ("<width> <height>", then height row clues, then width
//         column clues; a clue line is "0" for an empty line, else block lengths).
// Output: /output/<id>/solution.txt, height lines of width cells, '#' filled, '.' empty.
// The MAKEFUN_INPUT_DIR / MAKEFUN_OUTPUT_DIR environment variables override the two roots,
// exactly as the kit's starter does, so the practice set can be run locally.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// ---------------------------------------------------------------------------
// Line automaton
// ---------------------------------------------------------------------------

interface LineInfo {
  len: number;
  clue: number[];
  states: number; // number of automaton states
  filledMask: bigint; // states that may consume a filled cell
  gapMask: bigint; // gap states (empty cell loops in place)
  endMask: bigint; // states "last cell of a block" (empty cell steps to the next gap)
  accept: bigint; // states the line may end in
  fwd: bigint[]; // scratch: forward reachable sets, len + 1 entries
  bwd: bigint[]; // scratch: backward can-finish sets, len + 1 entries
  cells: Int8Array; // scratch: the line's current cell values
  fwdCount: Float64Array; // scratch for the counting pass, (len + 1) * states
  bwdCount: Float64Array; // scratch for the counting pass, (len + 1) * states
  filledFrom: boolean[]; // per state: may consume a filled cell
  gapAt: boolean[]; // per state: is a gap state
  endAt: boolean[]; // per state: is a block's last cell
}

function buildLine(len: number, clue: number[]): LineInfo {
  const m = clue.length;
  // State layout: index 0 is gap_0; then for each block j its cells (j,1..b_j) followed by
  // gap_{j+1}. A filled step always moves index -> index + 1; an empty step either stays
  // (inside a gap) or moves index -> index + 1 from a block's last cell into the next gap.
  let states = 1;
  for (const b of clue) states += b + 1;
  let filledMask = 0n;
  let gapMask = 0n;
  let endMask = 0n;
  let idx = 0;
  gapMask |= 1n << BigInt(idx); // gap_0
  for (let j = 0; j < m; j++) {
    filledMask |= 1n << BigInt(idx); // gap_j may start block j with a filled cell
    idx++;
    for (let t = 1; t <= clue[j]!; t++) {
      if (t < clue[j]!) filledMask |= 1n << BigInt(idx);
      else endMask |= 1n << BigInt(idx);
      idx++;
    }
    gapMask |= 1n << BigInt(idx); // gap_{j+1}
  }
  let accept: bigint;
  if (m === 0) {
    accept = 1n;
  } else {
    // End either in the final gap (idx points at gap_m), or exactly on the last block's
    // last cell.
    let lastBlockEnd = 0;
    let s = 1;
    for (let j = 0; j < m; j++) {
      s += clue[j]! - 1;
      lastBlockEnd = s;
      s += 2;
    }
    accept = (1n << BigInt(idx)) | (1n << BigInt(lastBlockEnd));
  }
  const filledFrom = new Array<boolean>(states).fill(false);
  const gapAt = new Array<boolean>(states).fill(false);
  const endAt = new Array<boolean>(states).fill(false);
  for (let s = 0; s < states; s++) {
    const bit = 1n << BigInt(s);
    filledFrom[s] = (filledMask & bit) !== 0n;
    gapAt[s] = (gapMask & bit) !== 0n;
    endAt[s] = (endMask & bit) !== 0n;
  }
  return {
    len,
    clue,
    states,
    filledMask,
    gapMask,
    endMask,
    accept,
    fwd: new Array<bigint>(len + 1).fill(0n),
    bwd: new Array<bigint>(len + 1).fill(0n),
    cells: new Int8Array(len),
    fwdCount: new Float64Array((len + 1) * states),
    bwdCount: new Float64Array((len + 1) * states),
    filledFrom,
    gapAt,
    endAt,
  };
}

function nextFilled(info: LineInfo, set: bigint): bigint {
  return (set & info.filledMask) << 1n;
}
function nextEmpty(info: LineInfo, set: bigint): bigint {
  return (set & info.gapMask) | ((set & info.endMask) << 1n);
}
function predFilled(info: LineInfo, set: bigint): bigint {
  return (set >> 1n) & info.filledMask;
}
function predEmpty(info: LineInfo, set: bigint): bigint {
  return (set & info.gapMask) | ((set >> 1n) & info.endMask);
}

// Exact deduction for one line. `info.cells` holds the line's current values on entry.
// Returns false on contradiction; otherwise writes every forced cell into info.cells
// (unknown cells stay UNKNOWN) and returns true.
function deduceLine(info: LineInfo): boolean {
  const n = info.len;
  const cells = info.cells;
  const fwd = info.fwd;
  const bwd = info.bwd;
  fwd[0] = 1n;
  for (let i = 0; i < n; i++) {
    const s = fwd[i]!;
    let next = 0n;
    const v = cells[i]!;
    if (v !== EMPTY) next |= nextFilled(info, s);
    if (v !== FILLED) next |= nextEmpty(info, s);
    if (next === 0n) return false;
    fwd[i + 1] = next;
  }
  if ((fwd[n]! & info.accept) === 0n) return false;
  bwd[n] = info.accept;
  for (let i = n - 1; i >= 0; i--) {
    const s = bwd[i + 1]!;
    let prev = 0n;
    const v = cells[i]!;
    if (v !== EMPTY) prev |= predFilled(info, s);
    if (v !== FILLED) prev |= predEmpty(info, s);
    bwd[i] = prev;
  }
  for (let i = 0; i < n; i++) {
    if (cells[i] !== UNKNOWN) continue;
    const canFill = (nextFilled(info, fwd[i]!) & bwd[i + 1]!) !== 0n;
    const canEmpty = (nextEmpty(info, fwd[i]!) & bwd[i + 1]!) !== 0n;
    if (!canFill && !canEmpty) return false;
    if (canFill && !canEmpty) cells[i] = FILLED;
    else if (canEmpty && !canFill) cells[i] = EMPTY;
  }
  return true;
}

// Counting pass over the same automaton: for each cell, the fraction of the line's
// placements (consistent with info.cells) that paint the cell filled. Used only as a
// search heuristic. Returns null when the line has no consistent placement.
function lineFillProbs(info: LineInfo): Float64Array | null {
  const n = info.len;
  const S = info.states;
  const cells = info.cells;
  const fc = info.fwdCount;
  const bc = info.bwdCount;
  fc.fill(0);
  bc.fill(0);
  fc[0] = 1;
  // A filled step from state s lands in s + 1 and needs s in filledFrom; an empty step
  // stays in a gap state or steps from a block-end state into the next gap.
  const filledFrom = (s: number): boolean => info.filledFrom[s]!;
  const gapAt = (s: number): boolean => info.gapAt[s]!;
  const endAt = (s: number): boolean => info.endAt[s]!;
  for (let i = 0; i < n; i++) {
    const v = cells[i]!;
    const src = i * S;
    const dst = (i + 1) * S;
    for (let s = 0; s < S; s++) {
      const w = fc[src + s]!;
      if (w === 0) continue;
      if (v !== EMPTY && filledFrom(s)) fc[dst + s + 1]! += w;
      if (v !== FILLED) {
        if (gapAt(s)) fc[dst + s]! += w;
        if (endAt(s)) fc[dst + s + 1]! += w;
      }
    }
  }
  let total = 0;
  for (let s = 0; s < S; s++) {
    if (((info.accept >> BigInt(s)) & 1n) === 1n) {
      bc[n * S + s] = 1;
      total += fc[n * S + s]!;
    }
  }
  if (total === 0) return null;
  for (let i = n - 1; i >= 0; i--) {
    const v = cells[i]!;
    const cur = i * S;
    const nxt = (i + 1) * S;
    for (let s = 0; s < S; s++) {
      let w = 0;
      if (v !== EMPTY && filledFrom(s)) w += bc[nxt + s + 1]!;
      if (v !== FILLED) {
        if (gapAt(s)) w += bc[nxt + s]!;
        if (endAt(s)) w += bc[nxt + s + 1]!;
      }
      bc[cur + s] = w;
    }
  }
  const probs = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    const src = i * S;
    const dst = (i + 1) * S;
    let fill = 0;
    for (let s = 0; s < S; s++) {
      const w = fc[src + s]!;
      if (w !== 0 && filledFrom(s)) fill += w * bc[dst + s + 1]!;
    }
    probs[i] = fill / total;
  }
  return probs;
}

// ---------------------------------------------------------------------------
// Puzzle solver: propagation + probing + DFS
// ---------------------------------------------------------------------------

interface Puzzle {
  width: number;
  height: number;
  rows: LineInfo[];
  cols: LineInfo[];
}

// Propagate line deductions over `grid` to a fixed point. `seedRows`/`seedCols` say which
// lines may have changed since the last fixed point (all of them for a fresh grid).
// Returns false on contradiction.
function propagate(p: Puzzle, grid: Int8Array, seedRows: boolean[], seedCols: boolean[]): boolean {
  const W = p.width;
  const H = p.height;
  const rowQueue: number[] = [];
  const colQueue: number[] = [];
  const rowIn = new Uint8Array(H);
  const colIn = new Uint8Array(W);
  for (let r = 0; r < H; r++)
    if (seedRows[r]) {
      rowQueue.push(r);
      rowIn[r] = 1;
    }
  for (let c = 0; c < W; c++)
    if (seedCols[c]) {
      colQueue.push(c);
      colIn[c] = 1;
    }
  let qi = 0;
  let qj = 0;
  while (qi < rowQueue.length || qj < colQueue.length) {
    while (qi < rowQueue.length) {
      const r = rowQueue[qi++]!;
      rowIn[r] = 0;
      const info = p.rows[r]!;
      const cells = info.cells;
      for (let c = 0; c < W; c++) cells[c] = grid[r * W + c]!;
      if (!deduceLine(info)) return false;
      for (let c = 0; c < W; c++) {
        const v = cells[c]!;
        if (v !== UNKNOWN && grid[r * W + c] === UNKNOWN) {
          grid[r * W + c] = v;
          if (!colIn[c]) {
            colQueue.push(c);
            colIn[c] = 1;
          }
        }
      }
    }
    while (qj < colQueue.length) {
      const c = colQueue[qj++]!;
      colIn[c] = 0;
      const info = p.cols[c]!;
      const cells = info.cells;
      for (let r = 0; r < H; r++) cells[r] = grid[r * W + c]!;
      if (!deduceLine(info)) return false;
      for (let r = 0; r < H; r++) {
        const v = cells[r]!;
        if (v !== UNKNOWN && grid[r * W + c] === UNKNOWN) {
          grid[r * W + c] = v;
          if (!rowIn[r]) {
            rowQueue.push(r);
            rowIn[r] = 1;
          }
        }
      }
    }
  }
  return true;
}

function unknownsInRow(p: Puzzle, grid: Int8Array, r: number): number {
  const W = p.width;
  let n = 0;
  for (let c = 0; c < W; c++) if (grid[r * W + c] === UNKNOWN) n++;
  return n;
}
function unknownsInCol(p: Puzzle, grid: Int8Array, c: number): number {
  const W = p.width;
  let n = 0;
  for (let r = 0; r < p.height; r++) if (grid[r * W + c] === UNKNOWN) n++;
  return n;
}

// The most constrained unfinished line: fewest unknown cells. Returns a row index, or
// height + column index, or -1 when the grid is complete.
function mostConstrainedLine(p: Puzzle, grid: Int8Array): { line: number; unknowns: number } {
  let bestLine = -1;
  let bestCount = Infinity;
  for (let r = 0; r < p.height; r++) {
    const n = unknownsInRow(p, grid, r);
    if (n > 0 && n < bestCount) {
      bestCount = n;
      bestLine = r;
    }
  }
  for (let c = 0; c < p.width; c++) {
    const n = unknownsInCol(p, grid, c);
    if (n > 0 && n < bestCount) {
      bestCount = n;
      bestLine = p.height + c;
    }
  }
  return { line: bestLine, unknowns: bestLine < 0 ? 0 : bestCount };
}

// Load a line's current values from the grid into its scratch cells.
function loadLine(p: Puzzle, grid: Int8Array, line: number): LineInfo {
  if (line < p.height) {
    const info = p.rows[line]!;
    for (let c = 0; c < p.width; c++) info.cells[c] = grid[line * p.width + c]!;
    return info;
  }
  const c = line - p.height;
  const info = p.cols[c]!;
  for (let r = 0; r < p.height; r++) info.cells[r] = grid[r * p.width + c]!;
  return info;
}

// Cell index (in grid order) of the k-th cell of a line.
function lineCellIndex(p: Puzzle, line: number, k: number): number {
  if (line < p.height) return line * p.width + k;
  return k * p.width + (line - p.height);
}

// Verify a complete grid against every clue (cheap final safety net).
function verify(p: Puzzle, grid: Int8Array): boolean {
  const W = p.width;
  const H = p.height;
  const check = (clue: number[], get: (i: number) => number, n: number): boolean => {
    let bi = 0;
    let run = 0;
    for (let i = 0; i < n; i++) {
      if (get(i) === FILLED) {
        run++;
      } else if (run > 0) {
        if (clue[bi] !== run) return false;
        bi++;
        run = 0;
      }
    }
    if (run > 0) {
      if (clue[bi] !== run) return false;
      bi++;
    }
    return bi === clue.length;
  };
  for (let r = 0; r < H; r++) if (!check(p.rows[r]!.clue, (i) => grid[r * W + i]!, W)) return false;
  for (let c = 0; c < W; c++) if (!check(p.cols[c]!.clue, (i) => grid[i * W + c]!, H)) return false;
  return true;
}

interface SearchState {
  nodes: number;
  nodeBudget: number;
  probes: number;
  probeBudget: number;
  exhausted: boolean;
}

// Try assigning `value` to `cell` on a copy of the grid and propagate. True when that
// assumption contradicts itself (so the cell must hold the other value).
function assumptionFails(p: Puzzle, grid: Int8Array, cell: number, value: number): boolean {
  const trial = new Int8Array(grid);
  trial[cell] = value;
  const seedRows = new Array<boolean>(p.height).fill(false);
  const seedCols = new Array<boolean>(p.width).fill(false);
  seedRows[Math.floor(cell / p.width)] = true;
  seedCols[cell % p.width] = true;
  return !propagate(p, trial, seedRows, seedCols);
}

// Failed-literal probing over the unknown cells of one line: any cell whose assumed value
// contradicts itself is fixed to the other value in `grid` (with propagation). Returns
// false when the grid itself is contradictory. `grid` must already be at a fixed point.
function probeLine(p: Puzzle, grid: Int8Array, line: number, state: SearchState): boolean {
  const info = loadLine(p, grid, line);
  const cells: number[] = [];
  for (let k = 0; k < info.len; k++) {
    if (info.cells[k] === UNKNOWN) cells.push(lineCellIndex(p, line, k));
  }
  for (const cell of cells) {
    if (grid[cell] !== UNKNOWN) continue; // fixed by an earlier probe in this round
    for (const value of [FILLED, EMPTY]) {
      if (state.probes >= state.probeBudget) return true; // out of probe budget: stop probing
      state.probes++;
      if (assumptionFails(p, grid, cell, value)) {
        const forced = value === FILLED ? EMPTY : FILLED;
        grid[cell] = forced;
        const seedRows = new Array<boolean>(p.height).fill(false);
        const seedCols = new Array<boolean>(p.width).fill(false);
        seedRows[Math.floor(cell / p.width)] = true;
        seedCols[cell % p.width] = true;
        if (!propagate(p, grid, seedRows, seedCols)) return false;
        break; // cell decided; move to the next one
      }
    }
  }
  return true;
}

// Depth-first search. `grid` is owned by this call (already propagated to a fixed point and
// contradiction-free). Returns a solved grid, or null when this subtree holds no solution
// (or a budget ran out, flagged in state.exhausted).
function search(p: Puzzle, grid: Int8Array, state: SearchState, depth: number): Int8Array | null {
  const { line } = mostConstrainedLine(p, grid);
  if (line < 0) return verify(p, grid) ? grid : null; // no unknowns left

  // Probe the most constrained line near the root, where one forced cell prunes the most.
  if (depth <= 10) {
    if (!probeLine(p, grid, line, state)) return null;
    const again = mostConstrainedLine(p, grid);
    if (again.line < 0) return verify(p, grid) ? grid : null;
    return searchBranch(p, grid, state, depth, again.line);
  }
  return searchBranch(p, grid, state, depth, line);
}

function searchBranch(p: Puzzle, grid: Int8Array, state: SearchState, depth: number, line: number): Int8Array | null {
  const info = loadLine(p, grid, line);
  const probs = lineFillProbs(info);
  // Branch on the line's most biased unknown cell; try its likelier value first.
  let branchK = -1;
  let branchBias = -1;
  let branchProb = 0.5;
  for (let k = 0; k < info.len; k++) {
    if (info.cells[k] !== UNKNOWN) continue;
    const pr = probs ? probs[k]! : 0.5;
    const bias = Math.abs(pr - 0.5);
    if (bias > branchBias) {
      branchBias = bias;
      branchK = k;
      branchProb = pr;
    }
  }
  if (branchK < 0) return verify(p, grid) ? grid : null;
  const cell = lineCellIndex(p, line, branchK);
  const first = branchProb >= 0.5 ? FILLED : EMPTY;
  const second = first === FILLED ? EMPTY : FILLED;

  for (const value of [first, second]) {
    if (state.nodes >= state.nodeBudget) {
      state.exhausted = true;
      return null;
    }
    state.nodes++;
    const child = new Int8Array(grid);
    child[cell] = value;
    const seedRows = new Array<boolean>(p.height).fill(false);
    const seedCols = new Array<boolean>(p.width).fill(false);
    seedRows[Math.floor(cell / p.width)] = true;
    seedCols[cell % p.width] = true;
    if (!propagate(p, child, seedRows, seedCols)) continue;
    const solved = search(p, child, state, depth + 1);
    if (solved) return solved;
    if (state.exhausted) return null;
  }
  return null;
}

// Solve one puzzle. Always returns a grid in a writable state (the exact solution when the
// search found one; otherwise the propagated partial grid, so the answer file is still in
// format). Budgets bound the search deterministically.
function solvePuzzle(
  p: Puzzle,
  nodeBudget: number,
  probeBudget: number,
): { grid: Int8Array; solved: boolean; nodes: number; probes: number } {
  const grid = new Int8Array(p.width * p.height);
  const allRows = new Array<boolean>(p.height).fill(true);
  const allCols = new Array<boolean>(p.width).fill(true);
  if (!propagate(p, grid, allRows, allCols)) {
    // A drawn puzzle always has a solution, so this cannot happen; answer in format anyway.
    return { grid: new Int8Array(p.width * p.height).fill(EMPTY), solved: false, nodes: 0, probes: 0 };
  }
  let unknowns = 0;
  for (const v of grid) if (v === UNKNOWN) unknowns++;
  if (unknowns === 0) {
    return { grid, solved: verify(p, grid), nodes: 0, probes: 0 };
  }
  const state: SearchState = { nodes: 0, nodeBudget, probes: 0, probeBudget, exhausted: false };
  const solved = search(p, grid, state, 0);
  if (solved) return { grid: solved, solved: true, nodes: state.nodes, probes: state.probes };
  return { grid, solved: false, nodes: state.nodes, probes: state.probes };
}

// ---------------------------------------------------------------------------
// Driver
// ---------------------------------------------------------------------------

function parsePuzzle(text: string): Puzzle {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0]!.trim().split(' ').map(Number) as [number, number];
  const clue = (l: string): number[] => (l.trim() === '0' ? [] : l.trim().split(' ').map(Number));
  const rows: LineInfo[] = [];
  const cols: LineInfo[] = [];
  for (let r = 0; r < height; r++) rows.push(buildLine(width, clue(lines[1 + r]!)));
  for (let c = 0; c < width; c++) cols.push(buildLine(height, clue(lines[1 + height + c]!)));
  return { width, height, rows, cols };
}

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// Deterministic work budgets for the whole set. Instances are answered in order; the
// small ones finish on propagation alone, so in practice nearly all of the budget lands
// on the large instances that need it. A shared global budget is the backstop that keeps
// a harder drawn set inside the wall: once it is spent, later instances are answered
// from propagation alone (still in format). All budgets count search work, never time.
const PER_INSTANCE_NODE_BUDGET = 8000;
const PER_INSTANCE_PROBE_BUDGET = 10000;
const GLOBAL_NODE_BUDGET = 45000;

let globalNodesLeft = GLOBAL_NODE_BUDGET;
for (const id of readdirSync(INPUT_DIR).sort()) {
  const text = readFileSync(join(INPUT_DIR, id, 'puzzle.txt'), 'utf8');
  const puzzle = parsePuzzle(text);
  const budget = Math.max(0, Math.min(PER_INSTANCE_NODE_BUDGET, globalNodesLeft));
  const res = solvePuzzle(puzzle, budget, PER_INSTANCE_PROBE_BUDGET);
  globalNodesLeft -= res.nodes;
  const { grid } = res;
  const out: string[] = [];
  for (let r = 0; r < puzzle.height; r++) {
    let line = '';
    for (let c = 0; c < puzzle.width; c++) line += grid[r * puzzle.width + c] === FILLED ? '#' : '.';
    out.push(line);
  }
  mkdirSync(join(OUTPUT_DIR, id), { recursive: true });
  writeFileSync(join(OUTPUT_DIR, id, 'solution.txt'), out.join('\n') + '\n');
}

// Nonogram solver: exact line deduction by automaton DP + propagation, then a
// conflict-driven SAT search (CDCL) over a chain encoding of the same automata.
//
// Design (written from scratch for this competition):
//   * Every row/column clue is compiled into a tiny automaton whose states are laid out
//     on a line: gap_0, block0 cells, gap_1, block1 cells, ..., gap_m. A filled cell
//     always advances exactly one state, and an empty cell either stays in a gap or
//     steps from a finished block into the next gap, so the automaton's transition sets
//     are BigInt bit masks and one step is a mask + shift. A forward pass and a backward
//     pass over a line then give, for every cell, whether some complete placement
//     through that cell paints it filled and whether some placement leaves it empty --
//     the exact deduction for that line. Deductions propagate across rows and columns
//     to a fixed point; easy instances finish here.
//   * The drawn large puzzles are dense (about half of the cells filled), where line
//     deduction alone fixes almost nothing and cell-by-cell DFS thrashes: wrong guesses
//     stay locally consistent for hundreds of cells. So the remaining search is handed
//     to a small CDCL SAT solver written for this entry (watched literals, VSIDS,
//     1-UIP clause learning, Luby restarts, periodic clause-database reduction).
//     Each line is encoded with chain variables A[j][s] <=> "block j starts at or
//     after column s", ordering clauses between consecutive blocks, and coverage
//     variables linking blocks to the cells they paint, so a cell is filled iff some
//     block covers it. Only grid cells are branching variables; everything else is
//     forced by unit propagation. A one-shot counting pass over the automata (the
//     fraction of each line's placements painting a cell, combined across the two
//     orientations by log-odds) seeds the branching phase of every cell.
//   * Determinism: the program never reads the clock or any randomness. Search effort
//     is bounded by budgets counted in CDCL conflicts, never by time, so two runs on
//     the same input write byte-identical output. Instances are answered cheapest
//     first from one shared conflict pool, so a harder drawn set degrades gracefully:
//     whatever the pool cannot finish is answered from the propagated partial grid
//     (still in format), and every grid handed to the SAT solver is verified against
//     all clues before it is written out.
//
// Input:  /input/<id>/puzzle.txt  ("<width> <height>", then height row clues, then width
//         column clues; a clue line is "0" for an empty line, else block lengths).
// Output: /output/<id>/solution.txt, height lines of width cells, '#' filled, '.' empty.
// The MAKEFUN_INPUT_DIR / MAKEFUN_OUTPUT_DIR environment variables override the two
// roots, exactly as the kit's starter does, so the practice set can be run locally.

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


// ---------------------------------------------------------------------------
// Puzzle: propagation fixed point (the SAT path works from the same clues)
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


// ---------------------------------------------------------------------------
// CDCL SAT solver
// ---------------------------------------------------------------------------

class Sat {
  nVars = 0;
  private initClauses: number[][] = [];
  private assigns = new Int8Array(0);
  private level = new Int32Array(0);
  private reason = new Int32Array(0);
  private polarity = new Uint8Array(0);
  private activity = new Float64Array(0);
  private varInc = 1;
  private trail: number[] = [];
  private trailLim: number[] = [];
  private qhead = 0;
  private pool: number[] = [];
  private cStart: number[] = [];
  private cSize: number[] = [];
  private cLearnt: number[] = [];
  private watches: number[][] = [];
  private heap: number[] = [];
  private heapPos = new Int32Array(0);
  conflicts = 0;
  propagations = 0;
  private seenStamp = new Int32Array(0);
  private seenCur = 0;
  onProgress: ((conflicts: number, props: number) => void) | null = null;
  branchOnly: Set<number> | null = null;
  phasePref: Int8Array | null = null;

  newVar(): number { return this.nVars++; }
  addClause(lits: number[]): void { this.initClauses.push(lits); }

  private valueLit(l: number): number {
    const a = this.assigns[l >> 1]!;
    if (a < 0) return -1;
    return (a === 1) === ((l & 1) === 0) ? 1 : 0;
  }

  private heapInsert(v: number): void {
    if (this.heapPos[v]! >= 0) return;
    this.heapPos[v] = this.heap.length;
    this.heap.push(v);
    this.heapUp(this.heap.length - 1);
  }
  private heapUp(i: number): void {
    const v = this.heap[i]!;
    while (i > 0) {
      const parent = (i - 1) >> 1;
      if (this.activity[this.heap[parent]!]! >= this.activity[v]!) break;
      this.heap[i] = this.heap[parent]!;
      this.heapPos[this.heap[i]!] = i;
      i = parent;
    }
    this.heap[i] = v;
    this.heapPos[v] = i;
  }
  private heapPopMax(): number {
    const top = this.heap[0]!;
    const last = this.heap.pop()!;
    this.heapPos[top] = -1;
    if (this.heap.length > 0) {
      this.heap[0] = last;
      this.heapPos[last] = 0;
      let i = 0;
      for (;;) {
        const l = 2 * i + 1, r = l + 1;
        let m = i;
        if (l < this.heap.length && this.activity[this.heap[l]!]! > this.activity[this.heap[m]!]!) m = l;
        if (r < this.heap.length && this.activity[this.heap[r]!]! > this.activity[this.heap[m]!]!) m = r;
        if (m === i) break;
        const t = this.heap[i]!; this.heap[i] = this.heap[m]!; this.heap[m] = t;
        this.heapPos[this.heap[i]!] = i;
        this.heapPos[this.heap[m]!] = m;
        i = m;
      }
    }
    return top;
  }

  private bumpVar(v: number): void {
    this.activity[v]! += this.varInc;
    if (this.activity[v]! > 1e100) {
      for (let i = 0; i < this.nVars; i++) this.activity[i]! *= 1e-100;
      this.varInc *= 1e-100;
    }
    const pos = this.heapPos[v]!;
    if (pos >= 0) this.heapUp(pos);
  }

  private addToStore(lits: number[], learnt: boolean): number {
    const id = this.cStart.length;
    this.cStart.push(this.pool.length);
    this.cSize.push(lits.length);
    for (const l of lits) this.pool.push(l);
    this.cLearnt.push(learnt ? 1 : 0);
    if (lits.length >= 2) {
      this.watches[lits[0]! ^ 1]!.push(id);
      this.watches[lits[1]! ^ 1]!.push(id);
    }
    return id;
  }

  private enqueue(l: number, reason: number): boolean {
    const v = l >> 1;
    const want = (l & 1) === 0 ? 1 : 0;
    const cur = this.assigns[v]!;
    if (cur >= 0) return cur === want;
    this.assigns[v] = want;
    this.polarity[v] = want;
    this.level[v] = this.trailLim.length;
    this.reason[v] = reason;
    this.trail.push(l);
    return true;
  }

  private propagate(): number {
    let confl = -1;
    while (this.qhead < this.trail.length) {
      const p = this.trail[this.qhead++]!;
      this.propagations++;
      const list = this.watches[p]!;
      let i = 0, j = 0;
      while (i < list.length) {
        const cid = list[i++]!;
        const start = this.cStart[cid]!;
        const size = this.cSize[cid]!;
        if (this.pool[start + 1] !== (p ^ 1)) {
          const t = this.pool[start]!; this.pool[start] = this.pool[start + 1]!; this.pool[start + 1] = t;
        }
        const first = this.pool[start]!;
        const firstVal = this.valueLit(first);
        if (firstVal === 1) { list[j++] = cid; continue; }
        let found = false;
        for (let k = 2; k < size; k++) {
          if (this.valueLit(this.pool[start + k]!) !== 0) {
            const t = this.pool[start + 1]!; this.pool[start + 1] = this.pool[start + k]!; this.pool[start + k] = t;
            this.watches[this.pool[start + 1]! ^ 1]!.push(cid);
            found = true;
            break;
          }
        }
        if (found) continue;
        list[j++] = cid;
        if (firstVal === 0) { confl = cid; break; }
        if (!this.enqueue(first, cid)) { confl = cid; break; }
      }
      while (i < list.length) list[j++] = list[i++]!;
      list.length = j;
      if (confl >= 0) return confl;
    }
    return confl;
  }

  private cancelUntil(lvl: number): void {
    if (this.trailLim.length <= lvl) return;
    const target = this.trailLim[lvl]!;
    for (let i = this.trail.length - 1; i >= target; i--) {
      const v = this.trail[i]! >> 1;
      this.assigns[v] = -1;
      this.reason[v] = -1;
      if (!this.branchOnly || this.branchOnly.has(v)) this.heapInsert(v);
    }
    this.trail.length = target;
    this.trailLim.length = lvl;
    if (this.qhead > target) this.qhead = target;
  }

  private analyze(confl: number): { learnt: number[]; backtrack: number } {
    const learnt: number[] = [0];
    this.seenCur++;
    const stamp = this.seenCur;
    let pathC = 0;
    let p = -1;
    let cid = confl;
    let backtrack = 0;
    let idx = this.trail.length - 1;
    const curLevel = this.trailLim.length;
    do {
      const start = this.cStart[cid]!;
      const size = this.cSize[cid]!;
      for (let j = p === -1 ? 0 : 1; j < size; j++) {
        const l = this.pool[start + j]!;
        const v = l >> 1;
        if (this.seenStamp[v] !== stamp && this.level[v]! > 0) {
          this.seenStamp[v] = stamp;
          this.bumpVar(v);
          if (this.level[v]! >= curLevel) pathC++;
          else {
            learnt.push(l);
            if (this.level[v]! > backtrack) backtrack = this.level[v]!;
          }
        }
      }
      while (this.seenStamp[this.trail[idx]! >> 1] !== stamp) idx--;
      p = this.trail[idx--]!;
      this.seenStamp[p >> 1] = 0;
      pathC--;
      if (pathC > 0) cid = this.reason[p >> 1]!;
    } while (pathC > 0);
    learnt[0] = p ^ 1;
    return { learnt, backtrack };
  }

  solve(conflictBudget: number): { status: 'sat' | 'unsat' | 'budget'; model: Int8Array | null } {
    const n = this.nVars;
    this.assigns = new Int8Array(n).fill(-1);
    this.level = new Int32Array(n);
    this.reason = new Int32Array(n).fill(-1);
    this.polarity = new Uint8Array(n);
    if (this.phasePref) for (let v = 0; v < n; v++) if (this.phasePref[v]! >= 0) this.polarity[v] = this.phasePref[v]!;
    this.activity = new Float64Array(n);
    this.watches = Array.from({ length: 2 * n }, () => []);
    this.heapPos = new Int32Array(n).fill(-1);
    this.seenStamp = new Int32Array(n);
    this.seenCur = 0;
    this.heap = [];
    if (this.branchOnly) { for (const v of this.branchOnly) this.heapInsert(v); }
    else for (let v = n - 1; v >= 0; v--) this.heapInsert(v);
    for (const c of this.initClauses) {
      if (c.length === 1) {
        if (!this.enqueue(c[0]!, -1)) return { status: 'unsat', model: null };
      } else if (c.length >= 2) this.addToStore(c.slice(), false);
      else return { status: 'unsat', model: null };
    }
    if (this.propagate() >= 0) return { status: 'unsat', model: null };
    let lubyIdx = 0;
    let conflictsAtRestart = 0;
    let learntLimit = 4000;
    for (;;) {
      const confl = this.propagate();
      if (confl >= 0) {
        this.conflicts++;
        if (this.onProgress && this.conflicts % 50000 === 0) this.onProgress(this.conflicts, this.propagations);
        if (this.conflicts >= conflictBudget) return { status: 'budget', model: null };
        if (this.trailLim.length === 0) return { status: 'unsat', model: null };
        const { learnt, backtrack } = this.analyze(confl);
        this.cancelUntil(backtrack);
        if (learnt.length === 1) {
          if (!this.enqueue(learnt[0]!, -1)) return { status: 'unsat', model: null };
        } else {
          const id = this.addToStore(learnt, true);
          this.enqueue(learnt[0]!, id);
        }
        this.varInc *= 1 / 0.95;
        if (this.conflicts - conflictsAtRestart >= 100 * luby(lubyIdx)) {
          this.cancelUntil(0);
          conflictsAtRestart = this.conflicts;
          lubyIdx++;
          if (this.cStart.length > learntLimit) {
            this.reduceDB();
            learntLimit = Math.floor(learntLimit * 1.12);
          }
        }
      } else {
        let best = -1;
        while (this.heap.length > 0) {
          const v = this.heapPopMax();
          if (this.assigns[v]! < 0) { best = v; break; }
        }
        if (best < 0) return { status: 'sat', model: Int8Array.from(this.assigns) };
        this.trailLim.push(this.trail.length);
        const lit = best * 2 + (this.polarity[best]! === 1 ? 0 : 1);
        this.enqueue(lit, -1);
      }
    }
  }

  private reduceDB(): void {
    const ids: number[] = [];
    for (let i = 0; i < this.cStart.length; i++) if (this.cLearnt[i]) ids.push(i);
    if (ids.length < 100) return;
    ids.sort((a, b) => this.cSize[b]! - this.cSize[a]!);
    const remove = new Set(ids.slice(0, Math.floor(ids.length / 2)));
    for (let i = 0; i < this.trail.length; i++) {
      const r = this.reason[this.trail[i]! >> 1]!;
      if (r >= 0) remove.delete(r);
    }
    if (remove.size === 0) return;
    const oldStart = this.cStart, oldSize = this.cSize, oldPool = this.pool, oldLearnt = this.cLearnt;
    this.cStart = []; this.cSize = []; this.pool = [];
    const remap = new Int32Array(oldStart.length).fill(-1);
    for (let i = 0; i < oldStart.length; i++) {
      if (remove.has(i)) continue;
      remap[i] = this.cStart.length;
      this.cStart.push(this.pool.length);
      this.cSize.push(oldSize[i]!);
      for (let k = 0; k < oldSize[i]!; k++) this.pool.push(oldPool[oldStart[i]! + k]!);
    }
    this.cLearnt = new Array<number>(this.cStart.length).fill(0);
    for (let i = 0; i < oldStart.length; i++) if (remap[i]! >= 0) this.cLearnt[remap[i]!] = oldLearnt[i]!;
    this.watches = Array.from({ length: 2 * this.nVars }, () => []);
    for (let i = 0; i < this.cStart.length; i++) {
      if (this.cSize[i]! >= 2) {
        const s = this.cStart[i]!;
        this.watches[this.pool[s]! ^ 1]!.push(i);
        this.watches[this.pool[s + 1]! ^ 1]!.push(i);
      }
    }
    for (let v = 0; v < this.nVars; v++) {
      if (this.reason[v]! >= 0) this.reason[v] = remap[this.reason[v]!]!;
    }
  }
}

function luby(i: number): number {
  let k = 1;
  while ((1 << k) - 1 <= i) k++;
  if (i === (1 << k) - 2) return 1 << (k - 1);
  return luby(i - (1 << (k - 1)) + 1);
}

const TRUE = -1, FALSE = -2;
type Lit = number;
function neg(l: Lit): Lit { return l >= 0 ? l ^ 1 : l === TRUE ? FALSE : TRUE; }
function pos(v: number): Lit { return 2 * v; }
function negv(v: number): Lit { return 2 * v + 1; }

class ClauseBuilder {
  private sat: Sat;
  constructor(sat: Sat) { this.sat = sat; }
  add(lits: Lit[]): void {
    const out: number[] = [];
    for (const l of lits) {
      if (l === TRUE) return;
      if (l === FALSE) continue;
      out.push(l);
    }
    this.sat.addClause(out);
  }
}

// Encode one line: cells (SAT vars in order), clue blocks.
// Chain encoding: A[j][s] <=> block j starts at position >= s.
function encodeLine(cb: ClauseBuilder, sat: Sat, cells: number[], clue: number[]): void {
  const n = cells.length;
  if (clue.length === 0) {
    for (const c of cells) cb.add([negv(c)]);
    return;
  }
  const m = clue.length;
  const lo = new Array<number>(m);
  const hi = new Array<number>(m);
  let suffix = 0;
  for (let j = m - 1; j >= 0; j--) {
    hi[j] = n - (suffix + clue[j]! + (m - 1 - j));
    suffix += clue[j]!;
  }
  let prefix = 0;
  for (let j = 0; j < m; j++) {
    lo[j] = prefix + j;
    prefix += clue[j]!;
  }
  const A: Map<number, number>[] = clue.map((_, j) => {
    const map = new Map<number, number>();
    for (let s = lo[j]! + 1; s <= hi[j]!; s++) map.set(s, sat.newVar());
    return map;
  });
  const litA = (j: number, s: number): Lit => {
    if (s <= lo[j]!) return TRUE;
    if (s > hi[j]!) return FALSE;
    return pos(A[j]!.get(s)!);
  };
  for (let j = 0; j < m; j++) {
    for (let s = lo[j]! + 2; s <= hi[j]!; s++) {
      cb.add([neg(pos(A[j]!.get(s)!)), pos(A[j]!.get(s - 1)!)]);
    }
  }
  for (let j = 0; j + 1 < m; j++) {
    for (let s = lo[j]! + 1; s <= hi[j]!; s++) {
      const cons = litA(j + 1, s + clue[j]! + 1);
      if (cons === TRUE) continue;
      if (cons === FALSE) { cb.add([neg(pos(A[j]!.get(s)!))]); continue; }
      cb.add([neg(pos(A[j]!.get(s)!)), cons]);
    }
  }
  const cover: number[][] = cells.map(() => []);
  const always = new Array<boolean>(n).fill(false);
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < m; j++) {
      const b = clue[j]!;
      const sLo = i - b + 1;
      const sHi = i;
      const LA = litA(j, sLo);
      const LB = litA(j, sHi + 1);
      if (LA === FALSE || LB === TRUE) continue;
      if (LA === TRUE && LB === FALSE) { cb.add([pos(cells[i]!)]); always[i] = true; continue; }
      const w = sat.newVar();
      if (LA >= 0) cb.add([negv(w), LA]);
      if (LB >= 0) cb.add([negv(w), neg(LB)]);
      const third: Lit[] = [pos(w)];
      if (LA >= 0) third.push(neg(LA));
      if (LB >= 0) third.push(LB);
      cb.add(third);
      cover[i]!.push(w);
    }
  }
  for (let i = 0; i < n; i++) {
    if (always[i]) continue;
    const ws = cover[i]!;
    if (ws.length === 0) { cb.add([negv(cells[i]!)]); continue; }
    cb.add([negv(cells[i]!), ...ws.map((w) => pos(w))]);
    for (const w of ws) cb.add([negv(w), pos(cells[i]!)]);
  }
}

interface PuzzleData { width: number; height: number; rows: number[][]; cols: number[][] }

function buildSat(p: PuzzleData): { sat: Sat; cellVar: Int32Array } {
  const sat = new Sat();
  const cellVar = new Int32Array(p.width * p.height);
  for (let i = 0; i < cellVar.length; i++) cellVar[i] = sat.newVar();
  const cb = new ClauseBuilder(sat);
  for (let r = 0; r < p.height; r++) {
    const cells: number[] = [];
    for (let c = 0; c < p.width; c++) cells.push(cellVar[r * p.width + c]!);
    encodeLine(cb, sat, cells, p.rows[r]!);
  }
  for (let c = 0; c < p.width; c++) {
    const cells: number[] = [];
    for (let r = 0; r < p.height; r++) cells.push(cellVar[r * p.width + c]!);
    encodeLine(cb, sat, cells, p.cols[c]!);
  }
  return { sat, cellVar };
}

// One-shot counting marginals: per line, count placements (automaton DP,
// doubles with per-slice normalization) -> per-cell P(filled). Combine row
// and column estimates by log-odds addition.

interface Auto {
  states: number;
  filledFrom: boolean[];
  gapAt: boolean[];
  endAt: boolean[];
  accept: boolean[];
}
function buildAuto(clue: number[]): Auto {
  const m = clue.length;
  let states = 1;
  for (const b of clue) states += b + 1;
  const filledFrom = new Array<boolean>(states).fill(false);
  const gapAt = new Array<boolean>(states).fill(false);
  const endAt = new Array<boolean>(states).fill(false);
  const accept = new Array<boolean>(states).fill(false);
  let idx = 0;
  gapAt[idx] = true;
  for (let j = 0; j < m; j++) {
    filledFrom[idx] = true;
    idx++;
    for (let t = 1; t <= clue[j]!; t++) {
      if (t < clue[j]!) filledFrom[idx] = true; else endAt[idx] = true;
      idx++;
    }
    gapAt[idx] = true;
  }
  if (m === 0) accept[0] = true;
  else {
    accept[idx] = true;
    let s = 1; let lastEnd = 0;
    for (let j = 0; j < m; j++) { s += clue[j]! - 1; lastEnd = s; s += 2; }
    accept[lastEnd] = true;
  }
  return { states, filledFrom, gapAt, endAt, accept };
}

function lineMarginals(clue: number[], n: number): Float64Array {
  const A = buildAuto(clue);
  const S = A.states;
  const out = new Float64Array(n);
  if (clue.length === 0) return out;
  const F = new Float64Array((n + 1) * S);
  const B = new Float64Array((n + 1) * S);
  F[0] = 1;
  for (let i = 0; i < n; i++) {
    const src = i * S, dst = (i + 1) * S;
    let mx = 0;
    for (let s = 0; s < S; s++) {
      const w = F[src + s]!;
      if (w === 0) continue;
      if (A.filledFrom[s]) F[dst + s + 1]! += w;
      if (A.gapAt[s]) F[dst + s]! += w;
      if (A.endAt[s]) F[dst + s + 1]! += w;
    }
    for (let s = 0; s < S; s++) if (F[dst + s]! > mx) mx = F[dst + s]!;
    if (mx > 0) for (let s = 0; s < S; s++) F[dst + s]! /= mx;
  }
  for (let s = 0; s < S; s++) B[n * S + s] = A.accept[s] ? 1 : 0;
  for (let i = n - 1; i >= 0; i--) {
    const src = (i + 1) * S, dst = i * S;
    let mx = 0;
    for (let s = 0; s < S; s++) {
      let t = 0;
      if (A.filledFrom[s]) t += B[src + s + 1]!;
      if (A.gapAt[s]) t += B[src + s]!;
      if (A.endAt[s]) t += B[src + s + 1]!;
      B[dst + s] = t;
    }
    for (let s = 0; s < S; s++) if (B[dst + s]! > mx) mx = B[dst + s]!;
    if (mx > 0) for (let s = 0; s < S; s++) B[dst + s]! /= mx;
  }
  let total = 0;
  for (let s = 0; s < S; s++) if (A.accept[s]) total += F[n * S + s]!;
  for (let i = 0; i < n; i++) {
    let filled = 0;
    for (let s = 0; s < S; s++) {
      if (!A.filledFrom[s]) continue;
      filled += F[i * S + s]! * B[(i + 1) * S + s + 1]!;
    }
    out[i] = total > 0 ? filled / total : 0;
  }
  return out;
}

function computePhases(p: PuzzleData): { phase: Int8Array; bias: Float64Array } {
  const W = p.width, H = p.height;
  const logit = new Float64Array(W * H);
  const clamp = (x: number): number => Math.min(0.999, Math.max(0.001, x));
  for (let r = 0; r < H; r++) {
    const m = lineMarginals(p.rows[r]!, W);
    for (let c = 0; c < W; c++) {
      const q = clamp(m[c]!);
      logit[r * W + c]! += Math.log(q / (1 - q));
    }
  }
  for (let c = 0; c < W; c++) {
    const m = lineMarginals(p.cols[c]!, H);
    for (let r = 0; r < H; r++) {
      const q = clamp(m[r]!);
      logit[r * W + c]! += Math.log(q / (1 - q));
    }
  }
  const phase = new Int8Array(W * H);
  const bias = new Float64Array(W * H);
  for (let i = 0; i < logit.length; i++) {
    phase[i] = logit[i]! >= 0 ? 1 : 0;
    bias[i] = Math.abs(logit[i]!);
  }
  return { phase, bias };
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

// Solve one instance with the SAT solver. Returns a verified complete grid, or null
// when the conflict budget ran out (or, defensively, on UNSAT, which a drawn puzzle
// never is). Deterministic: the only budget is the conflict count.
function solveWithSat(p: Puzzle, conflictBudget: number): { grid: Int8Array | null; conflicts: number } {
  const data: PuzzleData = {
    width: p.width,
    height: p.height,
    rows: p.rows.map((l) => l.clue),
    cols: p.cols.map((l) => l.clue),
  };
  const { sat, cellVar } = buildSat(data);
  sat.branchOnly = new Set(Array.from(cellVar));
  sat.phasePref = new Int8Array(sat.nVars).fill(-1);
  const { phase } = computePhases(data);
  for (let i = 0; i < phase.length; i++) sat.phasePref[cellVar[i]!] = phase[i]!;
  const res = sat.solve(conflictBudget);
  if (res.status !== 'sat') return { grid: null, conflicts: sat.conflicts };
  const grid = new Int8Array(p.width * p.height);
  for (let i = 0; i < grid.length; i++) grid[i] = res.model![cellVar[i]!]! === 1 ? FILLED : EMPTY;
  return { grid: verify(p, grid) ? grid : null, conflicts: sat.conflicts };
}

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// Deterministic work budgets for the whole set, counted in CDCL conflicts (never in
// time). Propagation finishes the small instances for free; the rest are attempted
// cheapest-first from one shared pool, each capped by size, and unused budget rolls
// forward. The pool is the backstop that keeps a harder drawn set bounded: once it is
// spent, later instances are answered from propagation alone (still in format).
// v3-safe calibration: the grader's run budget is 60 s of wall clock total on one
// core, and a timeout scores the whole set 0, so this variant trades peak score
// for a guaranteed finish. The pool and caps are sized so the full practice set
// completes well inside the budget even at this development machine's throttled
// ~1,700 conflicts/s: medium instances keep generous headroom (the practice
// mediums need only ~5k conflicts between them), while the large dense
// instances get a bounded shot each instead of v2's open-ended 120k.
const GLOBAL_CONFLICT_BUDGET = 68000;
function conflictCap(cells: number): number {
  if (cells <= 700) return 20000;
  if (cells <= 2600) return 25000;
  return 16000;
}

interface Job {
  id: string;
  puzzle: Puzzle;
  partial: Int8Array; // propagated grid (may still hold UNKNOWNs)
  solved: Int8Array | null;
}

function writeSolution(job: Job): void {
  const grid = job.solved ?? job.partial;
  const out: string[] = [];
  for (let r = 0; r < job.puzzle.height; r++) {
    let line = '';
    for (let c = 0; c < job.puzzle.width; c++) line += grid[r * job.puzzle.width + c] === FILLED ? '#' : '.';
    out.push(line);
  }
  mkdirSync(join(OUTPUT_DIR, job.id), { recursive: true });
  writeFileSync(join(OUTPUT_DIR, job.id, 'solution.txt'), out.join('\n') + '\n');
}

const jobs: Job[] = [];
for (const id of readdirSync(INPUT_DIR).sort()) {
  const text = readFileSync(join(INPUT_DIR, id, 'puzzle.txt'), 'utf8');
  const puzzle = parsePuzzle(text);
  const grid = new Int8Array(puzzle.width * puzzle.height);
  const allRows = new Array<boolean>(puzzle.height).fill(true);
  const allCols = new Array<boolean>(puzzle.width).fill(true);
  let solved: Int8Array | null = null;
  if (propagate(puzzle, grid, allRows, allCols)) {
    let unknowns = 0;
    for (const v of grid) if (v === UNKNOWN) unknowns++;
    if (unknowns === 0 && verify(puzzle, grid)) solved = grid;
  } else {
    grid.fill(EMPTY); // cannot happen for a drawn puzzle; stay in format
  }
  const job: Job = { id, puzzle, partial: grid, solved };
  jobs.push(job);
  // Write immediately: if the set's wall clock runs out mid-search, every instance
  // still has an in-format answer on disk, and solved ones are already final.
  writeSolution(job);
}

// Cheapest (fewest cells) first; solved instances are already done. Each grant is
// capped by what the instances after it plausibly need (their reserve), so a single
// outlier-hard instance burns its own cap but cannot starve the rest of the set.
const pending = jobs.filter((j) => !j.solved).sort((a, b) => a.puzzle.width * a.puzzle.height - b.puzzle.width * b.puzzle.height);
function reserveNeed(cells: number): number {
  if (cells <= 700) return 3000;
  if (cells <= 2600) return 6000;
  return 9000;
}
let pool = GLOBAL_CONFLICT_BUDGET;
for (let i = 0; i < pending.length; i++) {
  const job = pending[i]!;
  const cells = job.puzzle.width * job.puzzle.height;
  let reserve = 0;
  for (let j = i + 1; j < pending.length; j++) {
    const pj = pending[j]!;
    reserve += reserveNeed(pj.puzzle.width * pj.puzzle.height);
  }
  const grant = Math.max(0, Math.min(conflictCap(cells), pool - reserve));
  if (grant <= 0) break;
  const { grid, conflicts } = solveWithSat(job.puzzle, grant);
  pool -= conflicts;
  if (grid) {
    job.solved = grid;
    writeSolution(job);
  }
}

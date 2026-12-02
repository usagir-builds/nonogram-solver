# Nonogram solver

A nonogram (paint-by-numbers) solver written from scratch for make.fun's
"Build the best nonogram solver" bounty. `main.ts` (Node 22, no dependencies)
reads every puzzle under `/input/<id>/puzzle.txt` and writes
`/output/<id>/solution.txt`.

## How it works

- **Exact line deduction.** Each row/column clue is compiled into a small
  automaton (gap states and block states laid out on a line). A filled cell
  advances exactly one state; an empty cell stays in a gap or steps out of a
  finished block, so transitions are BigInt bit masks and one step is a mask
  plus a shift. A forward and a backward pass over a line determine, for every
  cell, whether any complete placement paints it filled and whether any leaves
  it empty.
- **Propagation.** Line deductions sweep across rows and columns through a
  work queue until a fixed point.
- **Search.** The drawn puzzles are chosen so line solving alone cannot finish
  them, so on top sits a depth-first search: failed-literal probing over the
  most constrained line (assume a value, propagate, and a contradiction proves
  the opposite), then branching on that line's most biased unknown cell —
  biased by a counting pass over the same automaton (placements counted
  forward × backward in floating point) — trying the likelier value first.
- **Determinism.** No clock, no randomness. Search effort is bounded by
  budgets counted in search nodes and probes (per instance, plus one global
  backstop), so two runs on the same input write byte-identical output and
  the 60-second wall for the whole 10-puzzle set is respected by work, not
  by timing.

Puzzles the search does not finish are still answered in format from the
propagated partial grid (unknown cells empty).

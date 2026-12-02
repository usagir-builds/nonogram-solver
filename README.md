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
- **Propagation.** Line deductions sweep across rows and columns to a fixed
  point; the small puzzles finish here.
- **CDCL SAT search.** The drawn large puzzles are dense (about half of the
  cells filled), where line deduction fixes almost nothing and cell-by-cell
  DFS thrashes — wrong guesses stay locally consistent for hundreds of cells.
  The remaining search is handed to a small CDCL SAT solver written for this
  entry (watched literals, VSIDS, 1-UIP clause learning, Luby restarts,
  periodic clause-database reduction). Each line is encoded with chain
  variables for block starts, ordering clauses between consecutive blocks,
  and coverage variables linking blocks to the cells they paint, so a cell
  is filled iff some block covers it. Only grid cells are branching
  variables; everything else is forced by unit propagation. A one-shot
  counting pass over the automata (the fraction of each line's placements
  painting a cell, combined across the two orientations by log-odds) seeds
  the branching phase of every cell.
- **Determinism and the 60-second wall.** The program never reads the clock
  or any randomness. Search effort is bounded by budgets counted in CDCL
  conflicts, never by time, so two runs on the same input write
  byte-identical output. Instances are answered cheapest first from one
  shared conflict pool (68,000 conflicts in total; per-instance caps by
  size, with budget reserved for later instances), so a harder drawn set
  degrades gracefully: whatever the pool cannot finish is answered from the
  propagated partial grid, in format, and the whole set finishes well
  inside the grader's wall budget by work, not by timing.

On the practice set this solves 6 of 10 puzzles (the four small ones by
propagation, two mid-size ones by SAT) inside ~37 seconds of wall time on
a slow machine; the four largest practice puzzles each need more conflicts
than the safety caps allow and are answered partially.

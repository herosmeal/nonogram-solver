# Nonogram Solver

An exact nonogram (paint-by-numbers) solver written from scratch in TypeScript
(Node 22, type stripping; only Node built-ins, no network, no clock).

## What it does

Reads each `/input/<id>/puzzle.txt` (width, height, then one line of block
lengths per row and per column) and writes `/output/<id>/solution.txt`: one
line per row of `#` / `.`, exactly the puzzle's width. Every instance always
gets a valid-format grid, even if unsolved (unknowns become `.`).

## How to run

```sh
MAKEFUN_INPUT_DIR=practice/input MAKEFUN_OUTPUT_DIR=out node main.ts
```

## Algorithm

1. **Exact line solving.** For each row/column, a dynamic program over the
   block placements computes forward/backward feasibility tables; a cell is
   forced filled/empty when every consistent placement agrees on it.
   Forced cells propagate through rows and columns to a fixed point.
2. **Deterministic DFS.** When propagation stalls, the solver branches on the
   shortest unfinished line's placements (or, if there are too many, on a
   single cell), with full propagation at every node.
3. **Deterministic work budget.** The search is capped at a fixed number of
   DFS nodes across the whole set, counted in nodes and never in wall-clock
   time, so repeated runs produce byte-identical output.

On the kit's practice set this scores 400,000/1,000,000 (instances i001–i004
solved exactly; the 40+ random puzzles resist propagation-based search — see
the report for what was tried).

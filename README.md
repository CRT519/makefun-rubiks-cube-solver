# Rubik's Cube solver — make.fun bounty entry

`main.ts` (Node 22, no dependencies) solves a set of ten scrambled 3x3x3
cubes: it reads `/input/<id>/cube.txt` and writes `/output/<id>/solution.txt`.

## Approach

A Kociemba-style two-phase search (phase 1 into the subgroup
<U, D, R2, F2, L2, B2>, phase 2 inside it) over cubie coordinates —
twist, flip, slice and partial permutation coordinates — with BFS pruning
tables generated at start-up, so the repository carries no table files.

The first solution is only an upper bound. The solver then spends a fixed
deterministic budget (counted in search nodes, never wall-clock time) on
shortening it:

- an improving two-phase search on the cube and on its inverse position,
- exact-length attempts (target = best − 1, then best − 2) on several
  whole-cube rotations of the position, since the two-phase subgroup is
  tied to the U/D axis and a different axis choice admits different splits.

Every candidate produced through a rotation or inversion is verified
against the original cube before it is accepted, and the final answer is
verified again before writing. Two runs on the same set produce
byte-identical output.

On the kit's practice set this scores 702,366 / 1,000,000 against the
house two-phase baseline's 585,405, in about 12 seconds for all ten cubes.

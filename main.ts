// Rubik's Cube solver — two-phase search with symmetry and inversion variants.
//
// Approach (written for this bounty):
//   Every scramble here is short (16-18 moves), so a plain first-solution
//   two-phase solve (~20-22 moves) leaves a lot of points on the table. This
//   program therefore treats the first solution only as an upper bound and
//   then spends a fixed, deterministic work budget (counted in search nodes,
//   never in wall-clock time) on making it shorter:
//
//   1. A Kociemba-style two-phase search (phase 1 into the subgroup
//      <U, D, R2, F2, L2, B2>, phase 2 inside it) over the usual cubie
//      coordinates — twist, flip, slice and the partial permutation
//      coordinates — with BFS pruning tables for both phases. Tables are
//      generated at start-up from the move definitions, so the repository
//      itself stays small.
//   2. An improving search that keeps the best solution seen while the node
//      budget lasts, run on the cube and on its inverse (the inverse of a
//      cube often splits into phases very differently).
//   3. Exact-length attempts: for L = best-1, best-2, ... the search looks
//      for a two-phase solution of exactly L moves on several whole-cube
//      rotations of the position (the two-phase subgroup is tied to the
//      U/D axis, so re-aiming that axis at a different pair of faces finds
//      splits the original orientation cannot). Rotations are applied on
//      the facelet string through a 3D model of the cube net, and the
//      moves found are mapped back through the inverse rotation.
//
//   Everything is deterministic: budgets are node counts, variant order is
//   fixed, and no clock, randomness or environment state influences the
//   output, so two runs on the same set produce byte-identical files.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

// ---------------------------------------------------------------------------
// Cubie model
//
// Corners are numbered URF UFL ULB UBR DFR DLF DBL DRB (0..7) and edges
// UR UF UL UB DR DF DL DB FR FL BL BR (0..11). A state is the permutation
// and orientation of both sets relative to the solved cube.
// ---------------------------------------------------------------------------

const FACE_NAMES = 'URFDLB';

// The six clockwise quarter turns as cubie permutations / orientation deltas.
// Applying a turn replaces each position's cubie with the one named here.
const TURN_CP = [
  [3, 0, 1, 2, 4, 5, 6, 7], // U
  [4, 1, 2, 0, 7, 5, 6, 3], // R
  [1, 5, 2, 3, 0, 4, 6, 7], // F
  [0, 1, 2, 3, 5, 6, 7, 4], // D
  [0, 2, 6, 3, 4, 1, 5, 7], // L
  [0, 1, 3, 7, 4, 5, 2, 6], // B
];
const TURN_CO = [
  [0, 0, 0, 0, 0, 0, 0, 0],
  [2, 0, 0, 1, 1, 0, 0, 2],
  [1, 2, 0, 0, 2, 1, 0, 0],
  [0, 0, 0, 0, 0, 0, 0, 0],
  [0, 1, 2, 0, 0, 2, 1, 0],
  [0, 0, 1, 2, 0, 0, 2, 1],
];
const TURN_EP = [
  [3, 0, 1, 2, 4, 5, 6, 7, 8, 9, 10, 11], // U
  [8, 1, 2, 3, 11, 5, 6, 7, 4, 9, 10, 0], // R
  [0, 9, 2, 3, 4, 8, 6, 7, 1, 5, 10, 11], // F
  [0, 1, 2, 3, 5, 6, 7, 4, 8, 9, 10, 11], // D
  [0, 1, 10, 3, 4, 5, 9, 7, 8, 2, 6, 11], // L
  [0, 1, 2, 11, 4, 5, 6, 10, 8, 9, 3, 7], // B
];
const TURN_EO = [
  [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
  [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
  [0, 1, 0, 0, 0, 1, 0, 0, 1, 1, 0, 0],
  [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
  [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
  [0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 1],
];

interface Cubie {
  cp: number[];
  co: number[];
  ep: number[];
  eo: number[];
}

function solvedCubie(): Cubie {
  return {
    cp: [0, 1, 2, 3, 4, 5, 6, 7],
    co: [0, 0, 0, 0, 0, 0, 0, 0],
    ep: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11],
    eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
  };
}

/** Multiply corners of `c` by the turn of face `f` (in place). */
function cornersTimes(c: Cubie, f: number): void {
  const cp = new Array<number>(8);
  const co = new Array<number>(8);
  for (let i = 0; i < 8; i++) {
    const from = TURN_CP[f][i];
    cp[i] = c.cp[from];
    co[i] = (c.co[from] + TURN_CO[f][i]) % 3;
  }
  c.cp = cp;
  c.co = co;
}

/** Multiply edges of `c` by the turn of face `f` (in place). */
function edgesTimes(c: Cubie, f: number): void {
  const ep = new Array<number>(12);
  const eo = new Array<number>(12);
  for (let i = 0; i < 12; i++) {
    const from = TURN_EP[f][i];
    ep[i] = c.ep[from];
    eo[i] = (c.eo[from] + TURN_EO[f][i]) % 2;
  }
  c.ep = ep;
  c.eo = eo;
}

/** Apply move `m` (face * 3 + power, power 0/1/2 = quarter/half/counter). */
function applyMove(c: Cubie, m: number): void {
  const f = (m / 3) | 0;
  const times = (m % 3) + 1;
  for (let k = 0; k < times; k++) {
    cornersTimes(c, f);
    edgesTimes(c, f);
  }
}

function isSolved(c: Cubie): boolean {
  for (let i = 0; i < 8; i++) if (c.cp[i] !== i || c.co[i] !== 0) return false;
  for (let i = 0; i < 12; i++) if (c.ep[i] !== i || c.eo[i] !== 0) return false;
  return true;
}

/** The inverse position: solving it and inverting the answer solves `c`. */
function invertCubie(c: Cubie): Cubie {
  const inv = solvedCubie();
  for (let i = 0; i < 8; i++) {
    inv.cp[c.cp[i]] = i;
    inv.co[c.cp[i]] = (3 - c.co[i]) % 3;
  }
  for (let i = 0; i < 12; i++) {
    inv.ep[c.ep[i]] = i;
    inv.eo[c.ep[i]] = c.eo[i];
  }
  return inv;
}

function invertMoveList(moves: number[]): number[] {
  const out = new Array<number>(moves.length);
  for (let i = 0; i < moves.length; i++) {
    const m = moves[moves.length - 1 - i];
    out[i] = ((m / 3) | 0) * 3 + [2, 1, 0][m % 3];
  }
  return out;
}

// ---------------------------------------------------------------------------
// Facelet strings
//
// cube.txt uses the standard net order U1..U9 R1..R9 F1..F9 D1..D9 L1..L9
// B1..B9. The tables below name, for every corner/edge position, which
// facelets belong to it (in the order of the cubie's own colours).
// ---------------------------------------------------------------------------

function fl(face: string, n: number): number {
  return 9 * FACE_NAMES.indexOf(face) + n - 1;
}
const CORNER_FACELETS = [
  [fl('U', 9), fl('R', 1), fl('F', 3)],
  [fl('U', 7), fl('F', 1), fl('L', 3)],
  [fl('U', 1), fl('L', 1), fl('B', 3)],
  [fl('U', 3), fl('B', 1), fl('R', 3)],
  [fl('D', 3), fl('F', 9), fl('R', 7)],
  [fl('D', 1), fl('L', 9), fl('F', 7)],
  [fl('D', 7), fl('B', 9), fl('L', 7)],
  [fl('D', 9), fl('R', 9), fl('B', 7)],
];
const EDGE_FACELETS = [
  [fl('U', 6), fl('R', 2)],
  [fl('U', 8), fl('F', 2)],
  [fl('U', 4), fl('L', 2)],
  [fl('U', 2), fl('B', 2)],
  [fl('D', 6), fl('R', 8)],
  [fl('D', 2), fl('F', 8)],
  [fl('D', 4), fl('L', 8)],
  [fl('D', 8), fl('B', 8)],
  [fl('F', 6), fl('R', 4)],
  [fl('F', 4), fl('L', 6)],
  [fl('B', 6), fl('L', 4)],
  [fl('B', 4), fl('R', 6)],
];
const CORNER_COLOURS = ['URF', 'UFL', 'ULB', 'UBR', 'DFR', 'DLF', 'DBL', 'DRB'];
const EDGE_COLOURS = ['UR', 'UF', 'UL', 'UB', 'DR', 'DF', 'DL', 'DB', 'FR', 'FL', 'BL', 'BR'];

/** Parse a 54-letter facelet string into cubie form, or null if invalid. */
function parseFacelets(s: string): Cubie | null {
  if (!/^[URFDLB]{54}$/.test(s)) return null;
  for (let i = 0; i < 6; i++) if (s[9 * i + 4] !== FACE_NAMES[i]) return null;
  const c = solvedCubie();
  const seenC = new Set<number>();
  for (let i = 0; i < 8; i++) {
    let ori = 0;
    while (ori < 3 && s[CORNER_FACELETS[i][ori]] !== 'U' && s[CORNER_FACELETS[i][ori]] !== 'D') ori++;
    if (ori === 3) return null;
    const a = s[CORNER_FACELETS[i][(ori + 1) % 3]];
    const b = s[CORNER_FACELETS[i][(ori + 2) % 3]];
    const j = CORNER_COLOURS.findIndex((cc) => cc[0] === s[CORNER_FACELETS[i][ori]] && cc[1] === a && cc[2] === b);
    if (j < 0 || seenC.has(j)) return null;
    seenC.add(j);
    c.cp[i] = j;
    c.co[i] = ori;
  }
  const seenE = new Set<number>();
  for (let i = 0; i < 12; i++) {
    const a = s[EDGE_FACELETS[i][0]];
    const b = s[EDGE_FACELETS[i][1]];
    let j = EDGE_COLOURS.findIndex((ec) => ec[0] === a && ec[1] === b);
    let o = 0;
    if (j < 0) {
      j = EDGE_COLOURS.findIndex((ec) => ec[0] === b && ec[1] === a);
      o = 1;
    }
    if (j < 0 || seenE.has(j)) return null;
    seenE.add(j);
    c.ep[i] = j;
    c.eo[i] = o;
  }
  return c;
}

// ---------------------------------------------------------------------------
// Whole-cube rotations of a facelet string
//
// Each facelet is modelled in 3D by the cubie position it sits on and its
// outward normal, using the net layout (U seen with F at the bottom, D with
// F at the top, B seen from behind). A rotation of the physical cube moves
// every sticker; to keep the centres in their standard places the colours
// are renamed by the same rotation. The result is the conjugate position,
// whose solutions are the conjugates of the original's solutions.
// ---------------------------------------------------------------------------

type Vec = [number, number, number];

function faceletGeometry(idx: number): { p: Vec; n: Vec } {
  const face = FACE_NAMES[(idx / 9) | 0];
  const cell = idx % 9;
  const r = (cell / 3) | 0;
  const col = cell % 3;
  switch (face) {
    case 'U': return { p: [col - 1, 1, r - 1], n: [0, 1, 0] };
    case 'D': return { p: [col - 1, -1, 1 - r], n: [0, -1, 0] };
    case 'F': return { p: [col - 1, 1 - r, 1], n: [0, 0, 1] };
    case 'B': return { p: [1 - col, 1 - r, -1], n: [0, 0, -1] };
    case 'R': return { p: [1, 1 - r, 1 - col], n: [1, 0, 0] };
    default: return { p: [-1, 1 - r, col - 1], n: [-1, 0, 0] };
  }
}

function geometryIndex(p: Vec, n: Vec): number {
  let face = 'L';
  if (n[1] === 1) face = 'U';
  else if (n[1] === -1) face = 'D';
  else if (n[2] === 1) face = 'F';
  else if (n[2] === -1) face = 'B';
  else if (n[0] === 1) face = 'R';
  let r = 0;
  let col = 0;
  switch (face) {
    case 'U': r = p[2] + 1; col = p[0] + 1; break;
    case 'D': r = 1 - p[2]; col = p[0] + 1; break;
    case 'F': r = 1 - p[1]; col = p[0] + 1; break;
    case 'B': r = 1 - p[1]; col = 1 - p[0]; break;
    case 'R': r = 1 - p[1]; col = 1 - p[2]; break;
    default: r = 1 - p[1]; col = p[2] + 1; break;
  }
  return FACE_NAMES.indexOf(face) * 9 + r * 3 + col;
}

interface Rotation {
  perm: number[]; // perm[i] = where the sticker at i lands
  colour: string[]; // colour[f] = face letter a colour moves to
  back: number[]; // back[move] = the move in the original frame for a move made in the rotated frame
}

function buildRotations(): Rotation[] {
  const normals: Record<string, Vec> = {
    U: [0, 1, 0], D: [0, -1, 0], F: [0, 0, 1], B: [0, 0, -1], R: [1, 0, 0], L: [-1, 0, 0],
  };
  const faceOf = (v: Vec): string =>
    v[1] === 1 ? 'U' : v[1] === -1 ? 'D' : v[2] === 1 ? 'F' : v[2] === -1 ? 'B' : v[0] === 1 ? 'R' : 'L';
  const axisPerms = [
    [0, 1, 2], [0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0],
  ];
  const rotations: Rotation[] = [];
  for (const axes of axisPerms) {
    // sign of the permutation
    let inversions = 0;
    for (let i = 0; i < 3; i++) for (let j = i + 1; j < 3; j++) if (axes[i] > axes[j]) inversions++;
    const permSign = inversions % 2 === 0 ? 1 : -1;
    for (let mask = 0; mask < 8; mask++) {
      const signs = [mask & 1 ? -1 : 1, mask & 2 ? -1 : 1, mask & 4 ? -1 : 1];
      if (permSign * signs[0] * signs[1] * signs[2] !== 1) continue; // proper rotations only
      const apply = (v: Vec): Vec => [
        signs[0] * v[axes[0]],
        signs[1] * v[axes[1]],
        signs[2] * v[axes[2]],
      ];
      const perm = new Array<number>(54);
      for (let i = 0; i < 54; i++) {
        const g = faceletGeometry(i);
        perm[i] = geometryIndex(apply(g.p), apply(g.n));
      }
      const colour = new Array<string>(6);
      for (let f = 0; f < 6; f++) colour[f] = faceOf(apply(normals[FACE_NAMES[f]]));
      // A move in the rotated frame turns the face whose rotated normal is
      // its letter; in the original frame that is the face the rotation
      // pulls back from. Compute the inverse rotation on face letters.
      const back = new Array<number>(18);
      for (let m = 0; m < 18; m++) {
        const letter = FACE_NAMES[(m / 3) | 0];
        // original face f with colour[f] == letter
        const f = colour.indexOf(letter);
        back[m] = f * 3 + (m % 3);
      }
      rotations.push({ perm, colour, back });
    }
  }
  return rotations;
}

const ROTATIONS = buildRotations();

function rotateFacelets(s: string, rot: Rotation): string {
  const out = new Array<string>(54);
  for (let i = 0; i < 54; i++) {
    out[rot.perm[i]] = rot.colour[FACE_NAMES.indexOf(s[i])];
  }
  return out.join('');
}

// ---------------------------------------------------------------------------
// Coordinates
//
// twist: corner orientation, base 3 over the first 7 corners (0..2186).
// flip: edge orientation, base 2 over the first 11 edges (0..2047).
// Partial permutation coordinates rank (combination, permutation) pairs:
// choose which positions hold a chosen set of cubies, then rank their
// order factorially. slice coordinate = the combination part of the four
// middle-slice edges (0..494); slicePerm = their order part (0..23).
// ---------------------------------------------------------------------------

function choose(n: number, k: number): number {
  if (k < 0 || k > n) return 0;
  if (k > n - k) k = n - k;
  let r = 1;
  for (let i = 0; i < k; i++) {
    r = (r * (n - i)) / (i + 1);
  }
  return r;
}

function factorial(n: number): number {
  let r = 1;
  for (let i = 2; i <= n; i++) r *= i;
  return r;
}

function getTwist(c: Cubie): number {
  let v = 0;
  for (let i = 0; i < 7; i++) v = 3 * v + c.co[i];
  return v;
}
function setTwist(c: Cubie, v: number): void {
  let sum = 0;
  for (let i = 6; i >= 0; i--) {
    c.co[i] = v % 3;
    sum += c.co[i];
    v = (v / 3) | 0;
  }
  c.co[7] = (3 - (sum % 3)) % 3;
}
function getFlip(c: Cubie): number {
  let v = 0;
  for (let i = 0; i < 11; i++) v = 2 * v + c.eo[i];
  return v;
}
function setFlip(c: Cubie, v: number): void {
  let sum = 0;
  for (let i = 10; i >= 0; i--) {
    c.eo[i] = v % 2;
    sum += c.eo[i];
    v = (v / 2) | 0;
  }
  c.eo[11] = (2 - (sum % 2)) % 2;
}

/**
 * Rank/unrank the positions of cubies `lo..hi` inside the full permutation
 * array of size `total` (8 corners or 12 edges). With `fromEnd` the
 * combination is counted from the far end (used for the slice edges so
 * that the solved combination ranks 0).
 */
function permCoordGet(perm: number[], lo: number, hi: number, total: number, fromEnd: boolean): number {
  const count = hi - lo + 1;
  const picked: number[] = [];
  let comb = 0;
  if (fromEnd) {
    let x = 0;
    for (let j = total - 1; j >= 0; j--) {
      if (perm[j] >= lo && perm[j] <= hi) {
        comb += choose(total - 1 - j, x + 1);
        picked[count - 1 - x] = perm[j];
        x++;
      }
    }
  } else {
    let x = 0;
    for (let j = 0; j < total; j++) {
      if (perm[j] >= lo && perm[j] <= hi) {
        comb += choose(j, x + 1);
        picked[x] = perm[j];
        x++;
      }
    }
  }
  // factorial rank of `picked` relative to the sorted order lo..hi
  const work = picked.slice();
  let rank = 0;
  for (let j = count - 1; j >= 0; j--) {
    let spins = 0;
    while (work[j] !== lo + j) {
      // rotate work[0..j] left by one
      const t = work[0];
      for (let i = 0; i < j; i++) work[i] = work[i + 1];
      work[j] = t;
      spins++;
    }
    rank = (j + 1) * rank + spins;
  }
  return comb * factorial(count) + rank;
}

function permCoordSet(perm: number[], lo: number, hi: number, total: number, fromEnd: boolean, value: number): void {
  const count = hi - lo + 1;
  const order = new Array<number>(count);
  for (let i = 0; i < count; i++) order[i] = lo + i;
  let rank = value % factorial(count);
  let comb = (value / factorial(count)) | 0;
  for (let j = 1; j < count; j++) {
    let spins = rank % (j + 1);
    rank = (rank / (j + 1)) | 0;
    while (spins > 0) {
      // rotate order[0..j] right by one
      const t = order[j];
      for (let i = j; i > 0; i--) order[i] = order[i - 1];
      order[0] = t;
      spins--;
    }
  }
  for (let i = 0; i < total; i++) perm[i] = -1;
  let x = count - 1;
  if (fromEnd) {
    for (let j = 0; j < total; j++) {
      const c = choose(total - 1 - j, x + 1);
      if (comb - c >= 0) {
        perm[j] = order[count - 1 - x];
        comb -= c;
        x--;
      }
    }
  } else {
    for (let j = total - 1; j >= 0; j--) {
      const c = choose(j, x + 1);
      if (comb - c >= 0) {
        perm[j] = order[x];
        comb -= c;
        x--;
      }
    }
  }
}

// Coordinate ids
const CO_TWIST = 0;
const CO_FLIP = 1;
const CO_SLICE_EDGES = 2; // FRtoBR: slice edges among all edge positions
const CO_CORNERS_6 = 3; // URFtoDLF
const CO_EDGES_UL = 4; // URtoUL
const CO_EDGES_DF = 5; // UBtoDF
const CO_EDGES_6 = 6; // URtoDF
const CO_SIZES = [2187, 2048, 11880, 20160, 1320, 1320, 20160];

function coordGet(kind: number, c: Cubie): number {
  switch (kind) {
    case CO_TWIST: return getTwist(c);
    case CO_FLIP: return getFlip(c);
    case CO_SLICE_EDGES: return permCoordGet(c.ep, 8, 11, 12, true);
    case CO_CORNERS_6: return permCoordGet(c.cp, 0, 5, 8, false);
    case CO_EDGES_UL: return permCoordGet(c.ep, 0, 2, 12, false);
    case CO_EDGES_DF: return permCoordGet(c.ep, 3, 5, 12, false);
    default: return permCoordGet(c.ep, 0, 5, 12, false);
  }
}

function coordSet(kind: number, c: Cubie, value: number): void {
  switch (kind) {
    case CO_TWIST: setTwist(c, value); break;
    case CO_FLIP: setFlip(c, value); break;
    case CO_SLICE_EDGES: permCoordSet(c.ep, 8, 11, 12, true, value); break;
    case CO_CORNERS_6: permCoordSet(c.cp, 0, 5, 8, false, value); break;
    case CO_EDGES_UL: permCoordSet(c.ep, 0, 2, 12, false, value); break;
    case CO_EDGES_DF: permCoordSet(c.ep, 3, 5, 12, false, value); break;
    default: permCoordSet(c.ep, 0, 5, 12, false, value); break;
  }
}

function cornerParity(c: Cubie): number {
  let s = 0;
  for (let i = 7; i >= 1; i--) for (let j = i - 1; j >= 0; j--) if (c.cp[j] > c.cp[i]) s++;
  return s % 2;
}

// ---------------------------------------------------------------------------
// Tables: one move table per coordinate, BFS pruning tables per phase, and
// the merge table that joins the two 3-edge coordinates into URtoDF once a
// position is inside the phase-2 subgroup.
// ---------------------------------------------------------------------------

const N_SLICE = 495; // combinations of the slice edges
const N_SLICE_PERM = 24;
const PHASE2_MOVES = [0, 1, 2, 4, 7, 9, 10, 11, 13, 16]; // U U2 U' R2 F2 D D2 D' L2 B2
const IS_PHASE2 = new Uint8Array(18);
for (const m of PHASE2_MOVES) IS_PHASE2[m] = 1;
// Moves that may follow a move on face `last` (6 = start): never the same
// face twice, and opposite faces only in a fixed order to avoid duplicates.
const NEXT1: Int8Array[] = [];
const NEXT2: Int8Array[] = [];
for (let last = 0; last <= 6; last++) {
  const a: number[] = [];
  const b: number[] = [];
  for (let m = 0; m < 18; m++) {
    const f = (m / 3) | 0;
    if (last === 6 || (f !== last && f !== last - 3)) a.push(m);
    if (IS_PHASE2[m] && (last === 6 || (f !== last && f !== last - 3))) b.push(m);
  }
  NEXT1.push(Int8Array.from(a));
  NEXT2.push(Int8Array.from(b));
}
// How a move flips the permutation parity.
const PARITY_AFTER = [
  [1, 0, 1, 1, 0, 1, 1, 0, 1, 1, 0, 1, 1, 0, 1, 1, 0, 1],
  [0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0],
];

interface Tables {
  move: Int32Array[]; // per coordinate: [coord * 18 + move]
  merge: Int32Array;
  pruneTwistSlice: Uint8Array; // twist * 495 + slice
  pruneFlipSlice: Uint8Array; // flip * 495 + slice
  pruneCorners: Uint8Array; // ((corners6 * 24) + slicePerm) * 2 + parity, phase-2 moves
  pruneEdges: Uint8Array; // ((edges6 * 24) + slicePerm) * 2 + parity, phase-2 moves
}

function buildMoveTable(kind: number): Int32Array {
  const size = CO_SIZES[kind];
  const table = new Int32Array(size * 18);
  const c = solvedCubie();
  const corners = kind === CO_TWIST || kind === CO_CORNERS_6;
  for (let v = 0; v < size; v++) {
    // reset the relevant half to the coordinate's canonical state
    if (corners) {
      c.cp = [0, 1, 2, 3, 4, 5, 6, 7];
      c.co = [0, 0, 0, 0, 0, 0, 0, 0];
    } else {
      c.ep = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];
      c.eo = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
    }
    coordSet(kind, c, v);
    for (let f = 0; f < 6; f++) {
      for (let k = 0; k < 3; k++) {
        if (corners) cornersTimes(c, f); else edgesTimes(c, f);
        table[v * 18 + f * 3 + k] = coordGet(kind, c);
      }
      if (corners) cornersTimes(c, f); else edgesTimes(c, f);
    }
  }
  return table;
}

/** Breadth-first distances from state 0 over `size` states. */
function buildPruning(size: number, moves: number[], step: (state: number, move: number) => number): Uint8Array {
  const dist = new Uint8Array(size).fill(255);
  dist[0] = 0;
  const queue = new Int32Array(size);
  let head = 0;
  let tail = 0;
  queue[tail++] = 0;
  while (head < tail) {
    const state = queue[head++];
    const d = dist[state] + 1;
    for (const m of moves) {
      const next = step(state, m);
      if (dist[next] === 255) {
        dist[next] = d;
        queue[tail++] = next;
      }
    }
  }
  return dist;
}

function buildTables(): Tables {
  const move: Int32Array[] = [];
  for (let kind = 0; kind < CO_SIZES.length; kind++) move.push(buildMoveTable(kind));

  // Merge the two 3-edge coordinates of a subgroup position into URtoDF.
  // Inside the subgroup the three chosen edges sit in the eight U/D
  // positions, so only 336 of the 1320 ranks occur for each half.
  const merge = new Int32Array(336 * 336).fill(-1);
  const a = solvedCubie();
  const b = solvedCubie();
  for (let x = 0; x < 336; x++) {
    for (let y = 0; y < 336; y++) {
      coordSet(CO_EDGES_UL, a, x);
      coordSet(CO_EDGES_DF, b, y);
      let clash = false;
      for (let i = 0; i < 8; i++) {
        if (a.ep[i] !== -1) {
          if (b.ep[i] !== -1) {
            clash = true;
            break;
          }
          b.ep[i] = a.ep[i];
        }
      }
      merge[x * 336 + y] = clash ? -1 : coordGet(CO_EDGES_6, b);
    }
  }

  const allMoves = Array.from({ length: 18 }, (_, m) => m);
  const sliceOf = (frtobr: number) => (frtobr / N_SLICE_PERM) | 0;
  const pruneTwistSlice = buildPruning(N_SLICE * 2187, allMoves, (state, m) => {
    const twist = (state / N_SLICE) | 0;
    const slice = state % N_SLICE;
    return move[CO_TWIST][twist * 18 + m] * N_SLICE + sliceOf(move[CO_SLICE_EDGES][slice * N_SLICE_PERM * 18 + m]);
  });
  const pruneFlipSlice = buildPruning(N_SLICE * 2048, allMoves, (state, m) => {
    const flip = (state / N_SLICE) | 0;
    const slice = state % N_SLICE;
    return move[CO_FLIP][flip * 18 + m] * N_SLICE + sliceOf(move[CO_SLICE_EDGES][slice * N_SLICE_PERM * 18 + m]);
  });
  const prunePhase2 = (kind: number) =>
    buildPruning(N_SLICE_PERM * CO_SIZES[kind] * 2, PHASE2_MOVES, (state, m) => {
      const parity = state % 2;
      const rest = (state / 2) | 0;
      const slicePerm = rest % N_SLICE_PERM;
      const coord = (rest / N_SLICE_PERM) | 0;
      const nextCoord = move[kind][coord * 18 + m];
      const nextSlice = move[CO_SLICE_EDGES][slicePerm * 18 + m];
      return (nextCoord * N_SLICE_PERM + nextSlice) * 2 + PARITY_AFTER[parity][m];
    });

  return {
    move,
    merge,
    pruneTwistSlice,
    pruneFlipSlice,
    pruneCorners: prunePhase2(CO_CORNERS_6),
    pruneEdges: prunePhase2(CO_EDGES_6),
  };
}

// ---------------------------------------------------------------------------
// The two-phase search
//
// A position is summarised by the seven coordinates. Phase 1 is an
// iterative-deepening DFS that drives (twist, flip, slice) to the solved
// values; each time it gets there, phase 2 finishes the cube inside the
// subgroup with its own iterative-deepening DFS. Distances come from the
// pruning tables, so both phases only walk branches that can still fit.
// ---------------------------------------------------------------------------

interface Coords {
  twist: number;
  flip: number;
  sliceEdges: number;
  corners6: number;
  edgesUL: number;
  edgesDF: number;
  parity: number;
}

function coordsOf(c: Cubie): Coords {
  return {
    twist: coordGet(CO_TWIST, c),
    flip: coordGet(CO_FLIP, c),
    sliceEdges: coordGet(CO_SLICE_EDGES, c),
    corners6: coordGet(CO_CORNERS_6, c),
    edgesUL: coordGet(CO_EDGES_UL, c),
    edgesDF: coordGet(CO_EDGES_DF, c),
    parity: cornerParity(c),
  };
}

class TwoPhase {
  private t: Tables;
  private path = new Int8Array(64);
  private spent = 0;
  private budget = 0;
  private stopped = false;
  private best: number[] | null = null;
  private bestLen = 0;
  private wantFirst = false;

  constructor(t: Tables) {
    this.t = t;
  }

  private dist1(flip: number, twist: number, slice: number): number {
    const a = this.t.pruneFlipSlice[flip * N_SLICE + slice];
    const b = this.t.pruneTwistSlice[twist * N_SLICE + slice];
    return a > b ? a : b;
  }

  private dist2(edges6: number, corners6: number, slicePerm: number, parity: number): number {
    const a = this.t.pruneEdges[(edges6 * N_SLICE_PERM + slicePerm) * 2 + parity];
    const b = this.t.pruneCorners[(corners6 * N_SLICE_PERM + slicePerm) * 2 + parity];
    return a > b ? a : b;
  }

  /** Coordinates of the phase-1 prefix currently in `path`, folded forward. */
  private phase2From(start: Coords, depth: number): { edges6: number; corners6: number; slicePerm: number; parity: number } | null {
    const mv = this.t.move;
    let corners6 = start.corners6;
    let sliceEdges = start.sliceEdges;
    let parity = start.parity;
    let edgesUL = start.edgesUL;
    let edgesDF = start.edgesDF;
    for (let i = 0; i < depth; i++) {
      const m = this.path[i];
      corners6 = mv[CO_CORNERS_6][corners6 * 18 + m];
      sliceEdges = mv[CO_SLICE_EDGES][sliceEdges * 18 + m];
      parity = PARITY_AFTER[parity][m];
      edgesUL = mv[CO_EDGES_UL][edgesUL * 18 + m];
      edgesDF = mv[CO_EDGES_DF][edgesDF * 18 + m];
    }
    const edges6 = this.t.merge[edgesUL * 336 + edgesDF];
    if (edges6 < 0) return null;
    return { edges6, corners6, slicePerm: sliceEdges % N_SLICE_PERM, parity };
  }

  private phase2Search(
    start: Coords, depth: number, room: number,
    edges6: number, corners6: number, slicePerm: number, parity: number, last: number,
  ): boolean {
    if (++this.spent > this.budget) {
      this.stopped = true;
      return false;
    }
    if (room === 0) return this.dist2(edges6, corners6, slicePerm, parity) === 0;
    if (this.dist2(edges6, corners6, slicePerm, parity) > room) return false;
    const mv = this.t.move;
    const next = NEXT2[last];
    for (let k = 0; k < next.length; k++) {
      const m = next[k];
      this.path[depth] = m;
      const done = this.phase2Search(
        start, depth + 1, room - 1,
        mv[CO_EDGES_6][edges6 * 18 + m],
        mv[CO_CORNERS_6][corners6 * 18 + m],
        mv[CO_SLICE_EDGES][slicePerm * 18 + m],
        PARITY_AFTER[parity][m],
        (m / 3) | 0,
      );
      if (done) return true;
      if (this.stopped) return false;
    }
    return false;
  }

  /** Try every phase-2 completion of the current phase-1 prefix shorter than the incumbent. */
  private completePhase1(start: Coords, depth: number): void {
    const folded = this.phase2From(start, depth);
    if (folded === null) return;
    const last = depth === 0 ? 6 : (this.path[depth - 1] / 3) | 0;
    const minRoom = this.dist2(folded.edges6, folded.corners6, folded.slicePerm, folded.parity);
    for (let room = minRoom; depth + room < this.bestLen; room++) {
      const done = this.phase2Search(start, depth, room, folded.edges6, folded.corners6, folded.slicePerm, folded.parity, last);
      if (done) {
        this.best = Array.from(this.path.subarray(0, depth + room));
        this.bestLen = depth + room;
        if (this.wantFirst) this.stopped = true;
        return;
      }
      if (this.stopped) return;
    }
  }

  private phase1Search(start: Coords, depth: number, room: number, flip: number, twist: number, slice: number, last: number): void {
    if (++this.spent > this.budget) {
      this.stopped = true;
      return;
    }
    if (room === 0) {
      if (this.dist1(flip, twist, slice) === 0 && (depth === 0 || IS_PHASE2[this.path[depth - 1]] === 0)) {
        this.completePhase1(start, depth);
      }
      return;
    }
    if (this.dist1(flip, twist, slice) > room) return;
    const mv = this.t.move;
    const next = NEXT1[last];
    for (let k = 0; k < next.length; k++) {
      const m = next[k];
      this.path[depth] = m;
      this.phase1Search(
        start, depth + 1, room - 1,
        mv[CO_FLIP][flip * 18 + m],
        mv[CO_TWIST][twist * 18 + m],
        (mv[CO_SLICE_EDGES][slice * N_SLICE_PERM * 18 + m] / N_SLICE_PERM) | 0,
        (m / 3) | 0,
      );
      if (this.stopped) return;
    }
  }

  /**
   * Search `cube` for a solution of at most `maxLen` moves, spending at most
   * `budget` nodes. With `first`, stop at the first solution; otherwise keep
   * the shortest found within the budget. Returns the moves or null.
   */
  run(c: Cubie, maxLen: number, budget: number, first: boolean): number[] | null {
    const start = coordsOf(c);
    this.spent = 0;
    this.budget = budget;
    this.stopped = false;
    this.best = null;
    this.bestLen = maxLen + 1;
    this.wantFirst = first;
    const slice = (start.sliceEdges / N_SLICE_PERM) | 0;
    for (let d = 0; d < this.bestLen && !this.stopped; d++) {
      this.phase1Search(start, 0, d, start.flip, start.twist, slice, 6);
      if (first && this.best !== null) break;
    }
    return this.best;
  }

  /**
   * Look for a solution of exactly `total` moves whose phase-1 part leaves
   * at most 10 moves to phase 2 (the splits where short solutions live).
   */
  runExact(c: Cubie, total: number, budget: number): number[] | null {
    const start = coordsOf(c);
    this.spent = 0;
    this.budget = budget;
    this.stopped = false;
    this.best = null;
    this.bestLen = total + 1;
    this.wantFirst = true;
    const slice = (start.sliceEdges / N_SLICE_PERM) | 0;
    const dMin = Math.max(this.dist1(start.flip, start.twist, slice), total - 10);
    // exact-length phase 2: reuse the machinery by capping bestLen at total
    // and only accepting completions of exactly the remaining room.
    for (let d = dMin; d <= total && !this.stopped; d++) {
      this.exactPhase1(start, 0, d, total, start.flip, start.twist, slice, 6);
    }
    return this.best;
  }

  private exactPhase1(start: Coords, depth: number, room: number, total: number, flip: number, twist: number, slice: number, last: number): void {
    if (++this.spent > this.budget) {
      this.stopped = true;
      return;
    }
    if (room === 0) {
      if (this.dist1(flip, twist, slice) === 0 && (depth === 0 || IS_PHASE2[this.path[depth - 1]] === 0)) {
        const folded = this.phase2From(start, depth);
        if (folded !== null) {
          const lastFace = depth === 0 ? 6 : (this.path[depth - 1] / 3) | 0;
          const need = total - depth;
          if (this.dist2(folded.edges6, folded.corners6, folded.slicePerm, folded.parity) <= need) {
            if (this.phase2Search(start, depth, need, folded.edges6, folded.corners6, folded.slicePerm, folded.parity, lastFace)) {
              this.best = Array.from(this.path.subarray(0, total));
              this.stopped = true;
            }
          }
        }
      }
      return;
    }
    if (this.dist1(flip, twist, slice) > room) return;
    const mv = this.t.move;
    const next = NEXT1[last];
    for (let k = 0; k < next.length; k++) {
      const m = next[k];
      this.path[depth] = m;
      this.exactPhase1(
        start, depth + 1, room - 1, total,
        mv[CO_FLIP][flip * 18 + m],
        mv[CO_TWIST][twist * 18 + m],
        (mv[CO_SLICE_EDGES][slice * N_SLICE_PERM * 18 + m] / N_SLICE_PERM) | 0,
        (m / 3) | 0,
      );
      if (this.stopped) return;
    }
  }
}

// ---------------------------------------------------------------------------
// Per-cube solving schedule (all budgets are node counts, fixed in advance)
// ---------------------------------------------------------------------------

const NODE_FIRST = 4_000_000; // safety cap for the first-solution search
const NODE_IMPROVE = 12_000_000; // improving search on the cube itself
const NODE_IMPROVE_INV = 6_000_000; // improving search on the inverse
const NODE_EXACT_EACH = 1_600_000; // per exact-length attempt on a rotation
const NODE_EXACT_TOTAL = 7_000_000; // cap for all exact-length attempts

function moveName(m: number): string {
  return FACE_NAMES[(m / 3) | 0] + ['', '2', "'"][m % 3];
}

function solveCube(facelets: string, solver: TwoPhase): string {
  const cube = parseFacelets(facelets);
  if (cube === null) return '';
  if (isSolved(cube)) return '';

  let best = solver.run(cube, 24, NODE_FIRST, true);
  if (best === null) best = solver.run(cube, 26, 20_000_000, true);
  if (best === null) return '';
  if (best.length <= 16) return best.map(moveName).join(' ');

  // Improving search on the cube itself.
  const improved = solver.run(cube, best.length - 1, NODE_IMPROVE, false);
  if (improved !== null && improved.length < best.length) best = improved;
  if (best.length <= 16) return best.map(moveName).join(' ');

  // Improving search on the inverse position.
  const inv = invertCubie(cube);
  const improvedInv = solver.run(inv, best.length - 1, NODE_IMPROVE_INV, false);
  if (improvedInv !== null && improvedInv.length < best.length) {
    best = invertMoveList(improvedInv);
  }
  if (best.length <= 16) return best.map(moveName).join(' ');

  // Exact-length attempts on rotated views of the position, chasing
  // best-1, then best-2, while the exact-search budget lasts.
  const variantOrder = [8, 4, 1, 2, 16, 12, 20, 5];
  let exactSpent = 0;
  let target = best.length - 1;
  while (target >= 16 && exactSpent < NODE_EXACT_TOTAL) {
    let foundThisRound = false;
    for (const ri of variantOrder) {
      if (exactSpent >= NODE_EXACT_TOTAL) break;
      const rot = ROTATIONS[ri];
      const view = parseFacelets(rotateFacelets(facelets, rot));
      if (view === null) continue;
      for (const useInv of [false, true]) {
        if (exactSpent >= NODE_EXACT_TOTAL) break;
        const subject = useInv ? invertCubie(view) : view;
        const hit = solver.runExact(subject, target, NODE_EXACT_EACH);
        exactSpent += NODE_EXACT_EACH;
        if (hit !== null && hit.length === target) {
          let sol = useInv ? invertMoveList(hit) : hit.slice();
          sol = sol.map((m) => rot.back[m]);
          // Verify before trusting the mapping: a wrong answer scores 0.
          const check = parseFacelets(facelets);
          if (check !== null) {
            for (const m of sol) applyMove(check, m);
            if (isSolved(check)) {
              best = sol;
              foundThisRound = true;
            }
          }
          if (foundThisRound) break;
        }
      }
      if (foundThisRound) break;
    }
    if (!foundThisRound) break;
    target = best.length - 1;
  }

  // Final safety: the answer we ship must actually solve the cube.
  const check = parseFacelets(facelets);
  if (check !== null) {
    for (const m of best) applyMove(check, m);
    if (!isSolved(check)) {
      const fallback = solver.run(cube, 24, NODE_FIRST, true);
      if (fallback !== null) best = fallback;
    }
  }
  return best.map(moveName).join(' ');
}

// ---------------------------------------------------------------------------
// Entry point: solve every instance of the set in one run.
// ---------------------------------------------------------------------------

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

const tables = buildTables();
const solver = new TwoPhase(tables);

for (const id of readdirSync(INPUT_DIR).sort()) {
  const facelets = readFileSync(join(INPUT_DIR, id, 'cube.txt'), 'utf8').trim();
  const answer = solveCube(facelets, solver);
  mkdirSync(join(OUTPUT_DIR, id), { recursive: true });
  writeFileSync(join(OUTPUT_DIR, id, 'solution.txt'), answer === '' ? '\n' : answer + '\n');
}

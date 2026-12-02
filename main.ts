// Memo Nogood Search — nonogram solver, written from scratch.
// Final entry: variant B (smallest-domain cell DFS + nogood memo + line-solve
// memo), tuned after a 7-variant duel (A/B/C/D/E/F/G) on the practice set.
// Exact line solving (DP over block placements, scratch buffers, zero alloc
// per call) + cell DFS (smallest-domain ordering) with a dead-state memo
// (nogood cache keyed by a 64-bit grid hash): a grid state that provably
// fails is never re-explored. Deterministic: no clock, no unseeded randomness.
// Work budget is counted in line-solve calls (deterministic, not wall clock).
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const INPUT = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

interface Puzzle {
  id: string;
  w: number;
  h: number;
  rows: number[][];
  cols: number[][];
}

function parsePuzzle(id: string, text: string): Puzzle {
  const lines = text.trim().split('\n');
  const [w, h] = lines[0].split(' ').map(Number);
  const clue = (l: string): number[] => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  return {
    id,
    w,
    h,
    rows: lines.slice(1, 1 + h).map(clue),
    cols: lines.slice(1 + h, 1 + h + w).map(clue),
  };
}

// Scratch DP tables, reused across all line solves (max line 70, max blocks ~35).
const MAXN = 72;
const MAXK = 36;
const CAN = new Uint8Array((MAXN + 1) * (MAXK + 1));
const SUF = new Uint8Array((MAXN + 2) * (MAXK + 1));

// Exact line solver (DP, first principles). known: -1/0/1. Returns null on
// contradiction, else forced values (-1/0/1, echoing known cells).
function solveLine(known: Int8Array, clues: number[]): Int8Array | null {
  const n = known.length;
  const k = clues.length;
  const W = k + 1;
  const can = (i: number, j: number): number => CAN[i * W + j];
  const setCan = (i: number, j: number, v: number): void => { CAN[i * W + j] = v; };
  for (let i = 0; i <= n; i++) for (let j = 0; j <= k; j++) setCan(i, j, 0);
  setCan(0, 0, 1);
  for (let i = 1; i <= n; i++) setCan(i, 0, (can(i - 1, 0) && known[i - 1] !== 1) ? 1 : 0);
  for (let j = 1; j <= k; j++) {
    const L = clues[j - 1];
    for (let i = 1; i <= n; i++) {
      let ok = 0;
      if (known[i - 1] !== 1 && can(i - 1, j)) ok = 1;
      if (!ok && i >= L) {
        let cellsOk = true;
        for (let t = i - L; t < i; t++) if (known[t] === 0) { cellsOk = false; break; }
        if (cellsOk) {
          if (i - L === 0) ok = can(0, j - 1);
          else ok = (known[i - L - 1] !== 1 && can(i - L - 1, j - 1)) ? 1 : 0;
        }
      }
      setCan(i, j, ok);
    }
  }
  if (!can(n, k)) return null;
  const suf = (i: number, j: number): number => SUF[i * W + j];
  const setSuf = (i: number, j: number, v: number): void => { SUF[i * W + j] = v; };
  for (let i = 0; i <= n + 1; i++) for (let j = 0; j <= k; j++) setSuf(i, j, 0);
  setSuf(n, 0, 1);
  for (let i = n - 1; i >= 0; i--) setSuf(i, 0, (known[i] !== 1 && suf(i + 1, 0)) ? 1 : 0);
  for (let j = 1; j <= k; j++) {
    const L = clues[k - j];
    for (let i = n - 1; i >= 0; i--) {
      let ok = 0;
      if (known[i] !== 1 && suf(i + 1, j)) ok = 1;
      if (!ok && i + L <= n) {
        let cellsOk = true;
        for (let t = i; t < i + L; t++) if (known[t] === 0) { cellsOk = false; break; }
        if (cellsOk) {
          if (i + L >= n) ok = suf(n, j - 1);
          else ok = (known[i + L] !== 1 && suf(i + L + 1, j - 1)) ? 1 : 0;
        }
      }
      setSuf(i, j, ok);
    }
  }
  const out = new Int8Array(n).fill(-1);
  for (let p = 0; p < n; p++) {
    if (known[p] !== -1) { out[p] = known[p]; continue; }
    let possEmpty = false;
    for (let j = 0; j <= k; j++) {
      if (can(p, j) && suf(p + 1, k - j)) { possEmpty = true; break; }
    }
    let possFilled = false;
    for (let b = 0; b < k && !possFilled; b++) {
      const L = clues[b];
      const sMin = Math.max(0, p - L + 1);
      const sMax = Math.min(p, n - L);
      for (let s = sMin; s <= sMax; s++) {
        let cellsOk = true;
        for (let t = s; t < s + L; t++) if (known[t] === 0) { cellsOk = false; break; }
        if (!cellsOk) continue;
        const pre = s === 0 ? b === 0 : (known[s - 1] !== 1 && can(s - 1, b));
        if (!pre) continue;
        const post = s + L >= n ? (k - b - 1 === 0) : (known[s + L] !== 1 && suf(s + L + 1, k - b - 1));
        if (post) { possFilled = true; break; }
      }
    }
    if (possFilled && !possEmpty) out[p] = 1;
    else if (possEmpty && !possFilled) out[p] = 0;
    else if (!possFilled && !possEmpty) return null;
  }
  return out;
}

// 64-bit-ish hash of a grid (two FNV-1a 32-bit hashes combined into one number).
function gridHash(g: Int8Array): number {
  let h1 = 0x811c9dc5;
  let h2 = 0x01000193;
  for (let i = 0; i < g.length; i++) {
    const v = g[i] + 2;
    h1 = Math.imul(h1 ^ v, 0x01000193) >>> 0;
    h2 = Math.imul(h2 ^ (v * 31 + i), 0x85ebca6b) >>> 0;
  }
  return h1 * 4294967296 + h2;
}

class Solver {
  p: Puzzle;
  nodes = 0;
  work = 0;
  workBudget: number;
  nodeBudget = 500000;
  dead = new Set<number>(); // nogood memo: hashes of failed grid states
  lineMemo = new Map<string, Int8Array | null>();
  best: Int8Array;
  bestDecided = -1;
  aborted = false;

  constructor(p: Puzzle) {
    this.p = p;
    const cells = p.w * p.h;
    this.workBudget = cells <= 1000 ? 50000 : cells <= 2600 ? 200000 : 400000;
    this.best = new Int8Array(cells).fill(-1);
  }

  private lineKey(known: Int8Array, clues: number[]): string {
    let s = clues.join(',') + '|';
    for (let i = 0; i < known.length; i++) s += known[i] === -1 ? '?' : known[i] === 1 ? '#' : '.';
    return s;
  }

  private solveLineCached(cells: Int8Array, clues: number[]): Int8Array | null {
    this.work++;
    const key = this.lineKey(cells, clues);
    const hit = this.lineMemo.get(key);
    if (hit !== undefined) return hit;
    const r = solveLine(cells, clues);
    if (this.lineMemo.size < 60000) this.lineMemo.set(key, r);
    return r;
  }

  private propagate(g: Int8Array, dirtyR: Uint8Array, dirtyC: Uint8Array): boolean {
    const { w, h, rows, cols } = this.p;
    const rowQ: number[] = [];
    const colQ: number[] = [];
    const inRQ = new Uint8Array(h);
    const inCQ = new Uint8Array(w);
    for (let y = 0; y < h; y++) if (dirtyR[y]) { rowQ.push(y); inRQ[y] = 1; }
    for (let x = 0; x < w; x++) if (dirtyC[x]) { colQ.push(x); inCQ[x] = 1; }
    const rowBuf = new Int8Array(w);
    const colBuf = new Int8Array(h);
    let guard = 0;
    while (rowQ.length > 0 || colQ.length > 0) {
      if (++guard > 200000) return false;
      while (rowQ.length > 0) {
        const y = rowQ.pop()!;
        inRQ[y] = 0;
        for (let x = 0; x < w; x++) rowBuf[x] = g[y * w + x];
        const forced = this.solveLineCached(rowBuf, rows[y]);
        if (forced === null) return false;
        for (let x = 0; x < w; x++) {
          if (forced[x] !== -1 && g[y * w + x] === -1) {
            g[y * w + x] = forced[x];
            if (!inCQ[x]) { colQ.push(x); inCQ[x] = 1; }
          }
        }
      }
      while (colQ.length > 0) {
        const x = colQ.pop()!;
        inCQ[x] = 0;
        for (let y = 0; y < h; y++) colBuf[y] = g[y * w + x];
        const forced = this.solveLineCached(colBuf, cols[x]);
        if (forced === null) return false;
        for (let y = 0; y < h; y++) {
          if (forced[y] !== -1 && g[y * w + x] === -1) {
            g[y * w + x] = forced[y];
            if (!inRQ[y]) { rowQ.push(y); inRQ[y] = 1; }
          }
        }
      }
    }
    return true;
  }

  private decided(g: Int8Array): number {
    let d = 0;
    for (let i = 0; i < g.length; i++) if (g[i] !== -1) d++;
    return d;
  }

  // Smallest-domain cell: unknown cell whose row+col have fewest unknowns.
  private pickCell(g: Int8Array): number {
    const { w, h } = this.p;
    const rowU = new Int16Array(h);
    const colU = new Int16Array(w);
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
      if (g[y * w + x] === -1) { rowU[y]++; colU[x]++; }
    }
    let bestIdx = -1;
    let bestScore = 1e9;
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
      if (g[y * w + x] === -1) {
        const s = rowU[y] + colU[x];
        if (s < bestScore) { bestScore = s; bestIdx = y * w + x; }
      }
    }
    return bestIdx;
  }

  private dfs(g: Int8Array): Int8Array | null {
    if (this.aborted) return null;
    if (++this.nodes > this.nodeBudget || this.work > this.workBudget) { this.aborted = true; return null; }
    const h = gridHash(g);
    if (this.dead.has(h)) return null;
    const d = this.decided(g);
    if (d > this.bestDecided) { this.bestDecided = d; this.best.set(g); }
    const cell = this.pickCell(g);
    if (cell === -1) return g;
    for (const v of [1, 0]) {
      const child = g.slice();
      child[cell] = v;
      const dr = new Uint8Array(this.p.h);
      const dc = new Uint8Array(this.p.w);
      dr[Math.floor(cell / this.p.w)] = 1;
      dc[cell % this.p.w] = 1;
      if (!this.propagate(child, dr, dc)) continue;
      const r = this.dfs(child);
      if (r !== null) return r;
      if (this.aborted) return null;
    }
    if (this.dead.size < 100000) this.dead.add(h);
    return null;
  }

  run(): Int8Array {
    const g = new Int8Array(this.p.w * this.p.h).fill(-1);
    const dr = new Uint8Array(this.p.h).fill(1);
    const dc = new Uint8Array(this.p.w).fill(1);
    if (!this.propagate(g, dr, dc)) return this.best;
    const solved = this.dfs(g);
    return solved ?? this.best;
  }
}

function gridToText(g: Int8Array, w: number, h: number): string {
  const lines: string[] = [];
  for (let y = 0; y < h; y++) {
    let s = '';
    for (let x = 0; x < w; x++) s += g[y * w + x] === 1 ? '#' : '.';
    lines.push(s);
  }
  return lines.join('\n') + '\n';
}

const ids = readdirSync(INPUT).sort();
for (const id of ids) {
  const p = parsePuzzle(id, readFileSync(join(INPUT, id, 'puzzle.txt'), 'utf8'));
  const s = new Solver(p);
  const g = s.run();
  mkdirSync(join(OUTPUT, id), { recursive: true });
  writeFileSync(join(OUTPUT, id, 'solution.txt'), gridToText(g, p.w, p.h));
}

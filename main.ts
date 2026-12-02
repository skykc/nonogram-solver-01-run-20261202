// Nonogram solver — written from scratch for make.fun nonogram-solver-01-run-20261202.
// One program answers 10 puzzles in a single run. Deterministic: every budget is
// counted in work (line solves / search nodes), never in wall-clock time, so two
// executions write identical bytes. Plain JavaScript (erasable TS), Node 22, no deps.
//
// Method: exact DP line solving (forward/backward feasibility) propagated to a
// fixed point with dirty-line worklists, root probing (try each unknown cell both
// ways, keep common deductions), then iterative DFS. Branching picks the most
// constrained line: when a row/column has few consistent placements it branches
// over whole placements; otherwise it branches on one cell of the line with the
// fewest unknowns (MRV), filled first.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const U = 0; // unknown
const F = 1; // filled
const E = 2; // empty

const INPUT = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// ---------------------------------------------------------------------------
// Puzzle parsing
// ---------------------------------------------------------------------------
function parsePuzzle(text) {
  const lines = text.split('\n');
  const [w, h] = lines[0].trim().split(/\s+/).map(Number);
  const clue = (s) => {
    const t = (s ?? '').trim();
    if (t === '' || t === '0') return [];
    return t.split(/\s+/).map(Number);
  };
  const rows = [];
  const cols = [];
  for (let y = 0; y < h; y++) rows.push(clue(lines[1 + y]));
  for (let x = 0; x < w; x++) cols.push(clue(lines[1 + h + x]));
  return { W: w, H: h, rows, cols };
}

function lineClue(cells) {
  const out = [];
  let run = 0;
  for (const c of cells) {
    if (c === F) run++;
    else if (run > 0) { out.push(run); run = 0; }
  }
  if (run > 0) out.push(run);
  return out;
}

// ---------------------------------------------------------------------------
// Solver: one puzzle instance, with reusable scratch buffers.
// ---------------------------------------------------------------------------
class Solver {
  constructor(p) {
    this.p = p;
    this.W = p.W;
    this.H = p.H;
    this.work = 0; // line solves spent
    this.nodes = 0; // search nodes visited
    const L = Math.max(p.W, p.H);
    const K = Math.max(
      ...p.rows.map((c) => c.length),
      ...p.cols.map((c) => c.length),
    );
    this.L = L;
    this.K = K;
    this.fwd = new Uint8Array((K + 1) * (L + 1));
    this.bwd = new Uint8Array((K + 1) * (L + 2));
    this.cnt = new Uint32Array((K + 1) * (L + 1));
    this.preE = new Int32Array(L + 1);
    this.preF = new Int32Array(L + 1);
    this.canE = new Uint8Array(L);
    this.diff = new Int32Array(L + 1);
    this.line = new Int8Array(L);
    this.out = new Int8Array(L);
    this.place = new Int8Array(L);
  }

  // Fill fwd/bwd feasibility tables for `line` against `clue`.
  // fwd[j][i]: blocks 0..j-1 fit in [0,i). bwd[j][i]: blocks j..k-1 fit in [i,L).
  // Returns false when no placement fits.
  computeDP(line, clue) {
    const L = line.length;
    const k = clue.length;
    const W1 = L + 1;
    const W2 = L + 2;
    const { fwd, bwd, preE, preF } = this;
    // Clear the tables: entries the DP never writes (fwd[j][0], bwd[j][L])
    // must read as 0, never as leftovers from a previous line.
    fwd.fill(0);
    bwd.fill(0);
    preE[0] = 0;
    preF[0] = 0;
    for (let i = 0; i < L; i++) {
      preE[i + 1] = preE[i] + (line[i] === E ? 1 : 0);
      preF[i + 1] = preF[i] + (line[i] === F ? 1 : 0);
    }
    const noE = (a, b) => preE[b] - preE[a] === 0;
    const noF = (a, b) => preF[b] - preF[a] === 0;
    for (let i = 0; i <= L; i++) fwd[i] = noF(0, i) ? 1 : 0;
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1];
      const base = j * W1;
      const prev = (j - 1) * W1;
      for (let i = 1; i <= L; i++) {
        let ok = fwd[base + i - 1] === 1 && line[i - 1] !== F;
        if (!ok) {
          const s = i - len;
          if (s >= 0 && noE(s, i)) {
            if (j === 1) ok = fwd[s] === 1;
            else ok = s >= 1 && line[s - 1] !== F && fwd[prev + s - 1] === 1;
          }
        }
        fwd[base + i] = ok ? 1 : 0;
      }
    }
    if (fwd[k * W1 + L] !== 1) return false;
    for (let i = 0; i <= L; i++) bwd[k * W2 + i] = noF(i, L) ? 1 : 0;
    for (let j = k - 1; j >= 0; j--) {
      const len = clue[j];
      const base = j * W2;
      const next = (j + 1) * W2;
      for (let i = L - 1; i >= 0; i--) {
        let ok = line[i] !== F && bwd[base + i + 1] === 1;
        if (!ok) {
          const e = i + len;
          if (e <= L && noE(i, e)) {
            if (j === k - 1) ok = bwd[k * W2 + e] === 1;
            else ok = e < L && line[e] !== F && bwd[next + e + 1] === 1;
          }
        }
        bwd[base + i] = ok ? 1 : 0;
      }
    }
    return true;
  }

  // Exact line solve: writes every cell all consistent placements agree on into
  // `out` (U/F/E). Returns false on contradiction.
  solveLine(line, clue, out) {
    const L = line.length;
    const k = clue.length;
    if (!this.computeDP(line, clue)) return false;
    const W1 = L + 1;
    const W2 = L + 2;
    const { fwd, bwd, canE, diff } = this;
    for (let c = 0; c < L; c++) {
      let e = 0;
      for (let j = 0; j <= k; j++) {
        if (fwd[j * W1 + c] === 1 && bwd[j * W2 + c + 1] === 1) { e = 1; break; }
      }
      canE[c] = e;
    }
    diff.fill(0, 0, L + 1);
    for (let j = 0; j < k; j++) {
      const len = clue[j];
      for (let s = 0; s + len <= L; s++) {
        if (this.preE[s + len] - this.preE[s] !== 0) continue;
        const left = j === 0
          ? fwd[s] === 1
          : s >= 1 && line[s - 1] !== F && fwd[j * W1 + s - 1] === 1;
        if (!left) continue;
        const e = s + len;
        const right = j === k - 1
          ? bwd[k * W2 + e] === 1
          : e < L && line[e] !== F && bwd[(j + 1) * W2 + e + 1] === 1;
        if (!right) continue;
        diff[s] += 1;
        diff[e] -= 1;
      }
    }
    let run = 0;
    for (let c = 0; c < L; c++) {
      run += diff[c];
      const canFill = run > 0;
      const canEmpty = canE[c] === 1;
      if (!canFill && !canEmpty) return false;
      if (line[c] === F) {
        if (!canFill) return false;
        out[c] = F;
      } else if (line[c] === E) {
        if (!canEmpty) return false;
        out[c] = E;
      } else {
        out[c] = canFill && canEmpty ? U : canFill ? F : E;
      }
    }
    return true;
  }

  // Number of placements of `clue` consistent with `line`, capped at cap+1.
  countPlacements(line, clue, cap) {
    const L = line.length;
    const k = clue.length;
    const W1 = L + 1;
    const { cnt, preE, preF } = this;
    cnt.fill(0);
    preE[0] = 0;
    preF[0] = 0;
    for (let i = 0; i < L; i++) {
      preE[i + 1] = preE[i] + (line[i] === E ? 1 : 0);
      preF[i + 1] = preF[i] + (line[i] === F ? 1 : 0);
    }
    const noE = (a, b) => preE[b] - preE[a] === 0;
    const noF = (a, b) => preF[b] - preF[a] === 0;
    for (let i = 0; i <= L; i++) cnt[i] = noF(0, i) ? 1 : 0;
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1];
      const base = j * W1;
      const prev = (j - 1) * W1;
      for (let i = 1; i <= L; i++) {
        let n = cnt[base + i - 1] && line[i - 1] !== F ? cnt[base + i - 1] : 0;
        const s = i - len;
        if (s >= 0 && noE(s, i)) {
          if (j === 1) n += cnt[s];
          else if (s >= 1 && line[s - 1] !== F) n += cnt[prev + s - 1];
        }
        cnt[base + i] = n > cap ? cap + 1 : n;
      }
    }
    return cnt[k * W1 + L];
  }

  // Enumerate every placement of `clue` consistent with `line` (assumes the
  // DP tables from computeDP are current for this line/clue). Calls emit(place)
  // with a fresh Int8Array of F/E values per placement; stops when emit returns
  // false. Returns the number of placements emitted.
  enumPlacements(line, clue, emit) {
    const L = line.length;
    const k = clue.length;
    const W1 = L + 1;
    const W2 = L + 2;
    const { fwd, bwd, place } = this;
    let emitted = 0;
    const rec = (j, pos) => {
      if (j === k) {
        for (let i = pos; i < L; i++) {
          if (line[i] === F) return true; // trailing filled cell not covered
          place[i] = E;
        }
        emitted++;
        return emit(place.slice(0, L));
      }
      const len = clue[j];
      for (let s = pos; s + len <= L; s++) {
        if (this.preE[s + len] - this.preE[s] !== 0) continue;
        if (line[s - 1] === F && s > pos) break;
        const left = j === 0
          ? fwd[s] === 1
          : s >= 1 && line[s - 1] !== F && fwd[j * W1 + s - 1] === 1;
        if (!left) continue;
        const e = s + len;
        const right = j === k - 1
          ? bwd[k * W2 + e] === 1
          : e < L && line[e] !== F && bwd[(j + 1) * W2 + e + 1] === 1;
        if (!right) continue;
        for (let i = pos; i < s; i++) place[i] = E;
        for (let i = s; i < e; i++) place[i] = F;
        if (j === k - 1) {
          for (let i = e; i < L; i++) {
            if (line[i] === F) return true;
            place[i] = E;
          }
          emitted++;
          if (emit(place.slice(0, L)) === false) return false;
        } else {
          place[e] = E; // separator cell between this block and the next
          if (rec(j + 1, e + 1) === false) return false;
        }
        if (line[s] === F) break; // a filled cell must be covered by this block
      }
      return true;
    };
    rec(0, 0);
    return emitted;
  }

  // Propagate to a fixed point on `grid` (in place). dirtyRows/dirtyCols are
  // Uint8Array flags (all dirty when null). Returns 'solved' | 'stuck' |
  // 'contradiction' | 'budget' (work budget exceeded).
  propagate(grid, budget, dirtyRows, dirtyCols) {
    const { W, H, p } = this;
    const rD = dirtyRows ?? new Uint8Array(H).fill(1);
    const cD = dirtyCols ?? new Uint8Array(W).fill(1);
    const { line, out } = this;
    for (;;) {
      let moved = false;
      for (let y = 0; y < H; y++) {
        if (!rD[y]) continue;
        rD[y] = 0;
        let unk = 0;
        for (let x = 0; x < W; x++) {
          line[x] = grid[y * W + x];
          if (line[x] === U) unk++;
        }
        if (unk === 0) continue;
        if (++this.work > budget) return 'budget';
        if (!this.solveLine(line.subarray(0, W), p.rows[y], out)) return 'contradiction';
        for (let x = 0; x < W; x++) {
          if (out[x] !== line[x]) {
            grid[y * W + x] = out[x];
            cD[x] = 1;
            moved = true;
          }
        }
      }
      for (let x = 0; x < W; x++) {
        if (!cD[x]) continue;
        cD[x] = 0;
        let unk = 0;
        for (let y = 0; y < H; y++) {
          line[y] = grid[y * W + x];
          if (line[y] === U) unk++;
        }
        if (unk === 0) continue;
        if (++this.work > budget) return 'budget';
        if (!this.solveLine(line.subarray(0, H), p.cols[x], out)) return 'contradiction';
        for (let y = 0; y < H; y++) {
          if (out[y] !== line[y]) {
            grid[y * W + x] = out[y];
            rD[y] = 1;
            moved = true;
          }
        }
      }
      if (!moved) break;
    }
    for (let i = 0; i < grid.length; i++) if (grid[i] === U) return 'stuck';
    return this.verify(grid) ? 'solved' : 'contradiction';
  }

  verify(grid) {
    const { W, H, p } = this;
    const same = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);
    for (let y = 0; y < H; y++) {
      if (!same(lineClue(grid.subarray(y * W, (y + 1) * W)), p.rows[y])) return false;
    }
    for (let x = 0; x < W; x++) {
      const col = new Array(H);
      for (let y = 0; y < H; y++) col[y] = grid[y * W + x];
      if (!same(lineClue(col), p.cols[x])) return false;
    }
    return true;
  }

  // Read one line's cells out of the grid into this.line (row) or a fresh array.
  readRow(grid, y) {
    const { W } = this;
    for (let x = 0; x < W; x++) this.line[x] = grid[y * W + x];
    return this.line.subarray(0, W);
  }

  readCol(grid, x, buf) {
    const { W, H } = this;
    for (let y = 0; y < H; y++) buf[y] = grid[y * W + x];
    return buf.subarray(0, H);
  }

  // Branch options for a stuck grid: take the row/column with the fewest
  // unknowns; count only ITS placements. When that line has few placements,
  // branch over whole placements (each fixes many cells at once); otherwise
  // branch on one cell of that line (MRV), filled first.
  branchOptions(grid) {
    const { W, H, p } = this;
    const colBuf = new Int8Array(H);
    let bestIsRow = true;
    let bestIdx = -1;
    let bestN = Infinity;
    let bestCell = -1;
    for (let y = 0; y < H; y++) {
      let n = 0;
      let first = -1;
      for (let x = 0; x < W; x++) {
        if (grid[y * W + x] === U) { n++; if (first < 0) first = y * W + x; }
      }
      if (n > 0 && n < bestN) { bestN = n; bestIsRow = true; bestIdx = y; bestCell = first; }
    }
    for (let x = 0; x < W; x++) {
      let n = 0;
      let first = -1;
      for (let y = 0; y < H; y++) {
        if (grid[y * W + x] === U) { n++; if (first < 0) first = y * W + x; }
      }
      if (n > 0 && n < bestN) { bestN = n; bestIsRow = false; bestIdx = x; bestCell = first; }
    }
    if (bestIdx < 0) return null;
    const ln = bestIsRow
      ? this.readRow(grid, bestIdx)
      : this.readCol(grid, bestIdx, colBuf);
    const clue = bestIsRow ? p.rows[bestIdx] : p.cols[bestIdx];
    const count = this.countPlacements(ln, clue, 96);
    if (count > 1 && count <= 96) {
      if (!this.computeDP(ln, clue)) return null;
      const options = [];
      this.enumPlacements(ln, clue, (place) => {
        const cells = [];
        const values = new Int8Array(place.length);
        for (let i = 0; i < place.length; i++) {
          if (ln[i] === U) {
            cells.push(bestIsRow ? bestIdx * W + i : i * W + bestIdx);
            values[cells.length - 1] = place[i];
          }
        }
        options.push({ cells, values });
        return true;
      });
      if (options.length > 1 && options.length <= 96) {
        return { kind: 'line', options, row: bestIsRow ? bestIdx : -1, col: bestIsRow ? -1 : bestIdx };
      }
    }
    return cellOptions(grid, bestCell);
  }

  // Probing: try every unknown cell both ways; a value that contradicts is
  // ruled out, cells both trials agree on are kept. In place. When
  // `skipInitial` the grid is already at a propagation fixed point.
  // Returns 'solved' | 'stuck' | 'contradiction' | 'budget'.
  probe(grid, budget, skipInitial = false) {
    let st = skipInitial ? 'stuck' : this.propagate(grid, budget);
    if (st !== 'stuck') return st;
    const { W, H } = this;
    // Targeted probing when many cells are unknown: only probe cells in a
    // row/column with few unknowns left (the informative ones). A full probe
    // costs 2 trials per unknown cell, each a propagation — unaffordable at
    // U in the thousands, where one pass alone would eat the whole budget.
    let unk = 0;
    for (let i = 0; i < grid.length; i++) if (grid[i] === U) unk++;
    const targeted = unk > 2500;
    const rowUnk = new Int32Array(H);
    const colUnk = new Int32Array(W);
    for (let pass = 0; pass < 2; pass++) {
      let moved = false;
      if (targeted) {
        rowUnk.fill(0);
        colUnk.fill(0);
        for (let y = 0; y < H; y++) {
          for (let x = 0; x < W; x++) {
            if (grid[y * W + x] === U) { rowUnk[y]++; colUnk[x]++; }
          }
        }
      }
      for (let cell = 0; cell < grid.length; cell++) {
        if (grid[cell] !== U) continue;
        if (targeted) {
          const y = (cell / W) | 0;
          const x = cell % W;
          if (rowUnk[y] > 10 && colUnk[x] > 10) continue;
        }
        if (this.work > budget) return 'budget';
        const y = (cell / W) | 0;
        const x = cell % W;
        let solvedGrid = null;
        let contraF = false;
        let contraE = false;
        let trialF = null;
        let trialE = null;
        for (const [val, slot] of [[F, 0], [E, 1]]) {
          const g = grid.slice();
          g[cell] = val;
          const dr = new Uint8Array(H);
          const dc = new Uint8Array(W);
          dr[y] = 1;
          dc[x] = 1;
          const s = this.propagate(g, budget, dr, dc);
          if (s === 'budget') return 'budget';
          if (s === 'solved') { solvedGrid = g; break; }
          if (s === 'contradiction') {
            if (slot === 0) contraF = true; else contraE = true;
          } else if (slot === 0) trialF = g; else trialE = g;
        }
        if (solvedGrid) {
          grid.set(solvedGrid);
          return 'solved';
        }
        if (contraF && contraE) return 'contradiction';
        if (contraF || contraE) {
          grid[cell] = contraF ? E : F;
          const dr = new Uint8Array(H);
          const dc = new Uint8Array(W);
          dr[y] = 1; dc[x] = 1;
          st = this.propagate(grid, budget, dr, dc);
          if (st !== 'stuck') return st;
          moved = true;
        } else if (trialF && trialE) {
          let any = false;
          for (let i = 0; i < grid.length; i++) {
            if (grid[i] === U && trialF[i] !== U && trialF[i] === trialE[i]) {
              grid[i] = trialF[i];
              any = true;
            }
          }
          if (any) {
            st = this.propagate(grid, budget);
            if (st !== 'stuck') return st;
            moved = true;
          }
        }
      }
      if (!moved) break;
    }
    return 'stuck';
  }

  // Iterative DFS with propagation AND probing at every node (probing is what
  // cracks the mid-size puzzles: it rules out values and harvests the cells
  // both trials agree on before any branching). Returns solved grid or null.
  search(budget) {
    const { W, H } = this;
    const root = new Int8Array(W * H);
    // Stack frames: {grid, dr, dc, options, next} — dr/dc dirty flags for the
    // first propagation of this frame; options computed after it.
    const stack = [{ grid: root, dr: null, dc: null, options: null, next: 0 }];
    while (stack.length > 0) {
      const fr = stack[stack.length - 1];
      if (fr.options === null) {
        this.nodes++;
        let st = this.propagate(fr.grid, budget, fr.dr, fr.dc);
        if (st === 'solved') return fr.grid;
        if (st === 'contradiction' || st === 'budget') { stack.pop(); continue; }
        st = this.probe(fr.grid, budget, true);
        if (st === 'solved') return fr.grid;
        if (st === 'contradiction' || st === 'budget') { stack.pop(); continue; }
        const bo = this.branchOptions(fr.grid);
        if (!bo) { stack.pop(); continue; }
        fr.options = bo.options;
        fr.row = bo.row;
        fr.col = bo.col;
        fr.next = 0;
      }
      if (fr.next >= fr.options.length) { stack.pop(); continue; }
      const opt = fr.options[fr.next++];
      const g = fr.grid.slice();
      for (let i = 0; i < opt.cells.length; i++) g[opt.cells[i]] = opt.values[i];
      const dr = new Uint8Array(H);
      const dc = new Uint8Array(W);
      if (fr.row >= 0) {
        // Whole-row option: re-solve the row and every column it crosses.
        dr[fr.row] = 1;
        dc.fill(1);
      } else if (fr.col >= 0) {
        dc[fr.col] = 1;
        dr.fill(1);
      } else {
        const cell = opt.cells[0];
        dr[(cell / W) | 0] = 1;
        dc[cell % W] = 1;
      }
      stack.push({ grid: g, dr, dc, options: null, next: 0 });
    }
    return null;
  }
}

function cellOptions(grid, cell) {
  if (cell < 0) return null;
  return {
    kind: 'cell',
    options: [
      { cells: [cell], values: new Int8Array([F]) },
      { cells: [cell], values: new Int8Array([E]) },
    ],
    row: -1,
    col: -1,
  };
}

// ---------------------------------------------------------------------------
// Driver: one run over all instances in /input, writing /output/<id>/solution.txt
// ---------------------------------------------------------------------------
function solveOne(p, budget) {
  const s = new Solver(p);
  const gS = s.search(budget);
  if (gS) return { grid: gS, work: s.work, nodes: s.nodes, solved: true };
  // Fallback: best-effort grid in the right format (unknowns left empty).
  const g = new Int8Array(p.W * p.H);
  const s2 = new Solver(p);
  s2.propagate(g, budget);
  for (let i = 0; i < g.length; i++) if (g[i] === U) g[i] = E;
  return { grid: g, work: s.work + s2.work, nodes: s.nodes, solved: false };
}

function main() {
  const ids = readdirSync(INPUT).sort();
  const puzzles = [];
  for (const id of ids) {
    puzzles.push({ id, p: parsePuzzle(readFileSync(join(INPUT, id, 'puzzle.txt'), 'utf8')) });
  }
  // Per-puzzle work budgets by tier (calibrated on the practice set):
  // small puzzles settle in <4k line solves; the 40-50 tier needs up to
  // ~77k (i005, full probing); the 60-70 tier is not cracked by this
  // approach even at 1M, so it gets a bounded lottery ticket, not the farm.
  const budgetFor = (p) => {
    const side = Math.max(p.W, p.H);
    if (side <= 30) return 20000;
    if (side <= 50) return 150000;
    return 60000;
  };
  for (const { id, p } of puzzles) {
    const budget = budgetFor(p);
    const { grid } = solveOne(p, budget);
    const rows = [];
    for (let y = 0; y < p.H; y++) {
      let line = '';
      for (let x = 0; x < p.W; x++) line += grid[y * p.W + x] === F ? '#' : '.';
      rows.push(line);
    }
    mkdirSync(join(OUTPUT, id), { recursive: true });
    writeFileSync(join(OUTPUT, id, 'solution.txt'), rows.join('\n') + '\n');
  }
}

main();

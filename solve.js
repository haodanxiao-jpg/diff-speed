// Faster drop-in for makefun-diff 1.0.0: returns exactly the same patch string for every input,
// by the same rule (see the task): tokenize on "\n" (line equality includes the newline, or its
// absence on a bare last line), strip the common prefix then the common suffix of what is left,
// then Myers's greedy furthest-x search between them with the deletion winning ties, no edge
// pruning, maximal snakes; the patch is the header line plus hunks with 3 lines of context,
// deletions before insertions in each change run, "%" after a line written without its newline.
//
// Speed vs the reference: lines are interned to integer ids once (one Map over split parts), the
// search runs on Int32Arrays (two frontier rows only), and the winning path is recovered from two
// triangular arrays written during the forward pass — a Uint8 decision and an Int32 predecessor-x
// per (d, k) — instead of a linked list of path objects per diagonal. No state is kept between
// calls: every run() allocates what it needs and caches nothing from one case to the next.

const KEEP = 0;
const DELETE = 1;
const INSERT = 2;

/** Intern a text's lines to ids; also returns the line strings (each with its "\n", except a bare last line). */
function tokenizeIds(text, map) {
  const len = text.length;
  let count = 0;
  for (let i = 0; i < len; i++) if (text.charCodeAt(i) === 10) count++;
  if (len > 0 && text.charCodeAt(len - 1) !== 10) count++; // a bare last line
  const ids = new Int32Array(count);
  const lines = new Array(count);
  let pos = 0;
  let li = 0;
  while (pos < len) {
    const nl = text.indexOf('\n', pos);
    const end = nl < 0 ? len : nl + 1;
    const line = text.slice(pos, end); // a slice of the text itself: the line, "\n" included when it has one
    lines[li] = line;
    let id = map.get(line);
    if (id === undefined) {
      id = map.size;
      map.set(line, id);
    }
    ids[li++] = id;
    pos = end;
  }
  return { ids, lines };
}

// Triangular storage for the forward pass: entry (d, k), k = -d..d step 2, lives at
// d*(d+1)/2 + (k+d)/2. Grows by doubling the covered d.
let decCap = 0;
let decArr = null;
let predArr = null;
function ensureTri(d) {
  if (d <= decCap) return;
  let cap = decCap > 0 ? decCap : 256;
  while (cap < d) cap *= 2;
  const size = ((cap + 1) * (cap + 2)) / 2 + 1; // entries for (d, k) reach base(d) + d = base(d + 1) - 1
  const nd = new Uint8Array(size);
  const np = new Int32Array(size);
  if (decArr !== null) {
    nd.set(decArr);
    np.set(predArr);
  }
  decArr = nd;
  predArr = np;
  decCap = cap;
}

/**
 * The edit runs of a[0..n) into b[0..m) under the reference search: an array of [kind, count]
 * in order, kinds KEEP/DELETE/INSERT, consecutive same-kind runs merged (as the reference's
 * path components are). Fills revKinds/revCounts scratch via the backtrack and returns runs
 * as two parallel arrays in forward order.
 */
function editRuns(a, n, b, m) {
  // Degenerate middles (the reference's search handles these too, but directly is identical:
  // with one side empty the only script is all insertions / all deletions, in order).
  if (n === 0) return m === 0 ? [[], []] : [[INSERT], [m]];
  if (m === 0) return [[DELETE], [n]];

  const maxEdit = n + m;
  const offset = maxEdit + 1;
  const width = 2 * maxEdit + 3;
  let prev = new Int32Array(width).fill(-2);
  let cur = new Int32Array(width).fill(-2);

  // Rolling hashes of the two id sequences (two independent 32-bit bases), so a long snake can be
  // measured by binary search instead of a line-by-line walk; short snakes are walked directly.
  const HB1 = 131;
  const HB2 = 137;
  const maxLen = Math.max(n, m);
  const pow1 = new Uint32Array(maxLen + 1);
  const pow2 = new Uint32Array(maxLen + 1);
  pow1[0] = 1;
  pow2[0] = 1;
  for (let i = 1; i <= maxLen; i++) {
    pow1[i] = Math.imul(pow1[i - 1], HB1);
    pow2[i] = Math.imul(pow2[i - 1], HB2);
  }
  const ha1 = new Uint32Array(n + 1);
  const ha2 = new Uint32Array(n + 1);
  for (let i = 0; i < n; i++) {
    const v = a[i] + 1;
    ha1[i + 1] = (Math.imul(ha1[i], HB1) + v) >>> 0;
    ha2[i + 1] = (Math.imul(ha2[i], HB2) + v) >>> 0;
  }
  const hb1 = new Uint32Array(m + 1);
  const hb2 = new Uint32Array(m + 1);
  for (let i = 0; i < m; i++) {
    const v = b[i] + 1;
    hb1[i + 1] = (Math.imul(hb1[i], HB1) + v) >>> 0;
    hb2[i + 1] = (Math.imul(hb2[i], HB2) + v) >>> 0;
  }
  const snakeLen = (sx, sy) => {
    // Longest L with a[sx..sx+L) == b[sy..sy+L), also bounded by the ends of both texts.
    const room = Math.min(n - sx, m - sy);
    let s = 0;
    while (s < room && s < 24 && a[sx + s] === b[sy + s]) s++;
    if (s < room && s === 24) {
      let lo = s;
      let hi = room;
      while (lo < hi) {
        const mid = (lo + hi + 1) >> 1;
        const eq =
          (ha1[sx + mid] - Math.imul(ha1[sx], pow1[mid])) >>> 0 === (hb1[sy + mid] - Math.imul(hb1[sy], pow1[mid])) >>> 0 &&
          (ha2[sx + mid] - Math.imul(ha2[sx], pow2[mid])) >>> 0 === (hb2[sy + mid] - Math.imul(hb2[sy], pow2[mid])) >>> 0;
        if (eq) lo = mid;
        else hi = mid - 1;
      }
      s = lo;
    }
    return s;
  };

  // d = 0: the initial snake from (-1, -1) on diagonal 0.
  let x = snakeLen(0, 0) - 1;
  let y = x;
  prev[offset] = x;
  if (x + 1 >= n && y + 1 >= m) return x >= 0 ? [[KEEP], [x + 1]] : [[], []];

  let foundD = -1;
  let foundK = 0;
  outer: for (let d = 1; d <= maxEdit; d++) {
    ensureTri(d);
    const decs = decArr;
    const preds = predArr;
    let ti = (d * (d + 1)) / 2; // (k + d) / 2 steps by 1 as k steps by 2
    let idx = offset - d;
    for (let k = -d; k <= d; k += 2, ti++, idx += 2) {
      const rp = prev[idx - 1];
      const ap = prev[idx + 1];
      const canRemove = rp !== -2 && rp + 1 < n;
      const canAdd = ap !== -2 && ap - k < m;
      if (!canRemove && !canAdd) {
        cur[idx] = -2;
        continue;
      }
      let px;
      if (canRemove ? (canAdd ? rp + 1 >= ap : true) : false) {
        px = rp;
        decs[ti] = DELETE;
        x = rp + 1;
      } else {
        px = ap;
        decs[ti] = INSERT;
        x = ap;
      }
      preds[ti] = px;
      y = x - k;
      const s = snakeLen(x + 1, y + 1);
      x += s;
      y += s;
      cur[idx] = x;
      if (x + 1 >= n && y + 1 >= m) {
        foundD = d;
        foundK = k;
        break outer;
      }
    }
    const tmp = prev;
    prev = cur;
    cur = tmp;
  }
  if (foundD < 0) throw new Error('makefun-diff: the search ended without reaching both ends');

  // Backtrack the winning path: at each (d, k) the stored decision and predecessor-x give the
  // pre-move point; the snake before it is the run of equal lines ending at the current point
  // whose start the predecessor determines (never guessed by walking equal lines backwards,
  // which repeated lines would make ambiguous).
  const revKinds = [];
  const revCounts = [];
  let cx = n - 1;
  let cy = m - 1;
  let d = foundD;
  let k = foundK;
  while (d > 0) {
    const ti = (d * (d + 1)) / 2 + (k + d) / 2;
    const dec = decArr[ti];
    const px = predArr[ti];
    let xs; // oldPos just after the move (the snake's starting point)
    let pk;
    if (dec === DELETE) {
      xs = px + 1;
      pk = k - 1;
    } else {
      xs = px;
      pk = k + 1;
    }
    const snake = cx - xs;
    if (snake > 0) {
      revKinds.push(KEEP);
      revCounts.push(snake);
    }
    revKinds.push(dec);
    revCounts.push(1);
    cx = px;
    cy = px - pk;
    k = pk;
    d--;
  }
  // The d = 0 snake: equal lines from the start up to (cx, cy).
  if (cx >= 0) {
    revKinds.push(KEEP);
    revCounts.push(cx + 1);
  }
  // Reverse into forward order, merging adjacent same-kind runs.
  const kinds = [];
  const counts = [];
  for (let i = revKinds.length - 1; i >= 0; i--) {
    const kind = revKinds[i];
    const c = revCounts[i];
    if (kinds.length > 0 && kinds[kinds.length - 1] === kind) counts[counts.length - 1] += c;
    else {
      kinds.push(kind);
      counts.push(c);
    }
  }
  return [kinds, counts];
}

/** makefun-diff 1.0.0's patch of input.old into input.new, byte for byte. */
export function run(input) {
  if (input === null || typeof input !== 'object' || typeof input.old !== 'string' || typeof input.new !== 'string') {
    throw new TypeError('makefun-diff: the input is { old, new }, two strings');
  }
  const map = new Map();
  const ta = tokenizeIds(input.old, map);
  const tb = tokenizeIds(input.new, map);
  const a = ta.ids;
  const b = tb.ids;
  const n = a.length;
  const m = b.length;

  let prefix = 0;
  while (prefix < n && prefix < m && a[prefix] === b[prefix]) prefix++;
  let suffix = 0;
  while (suffix < n - prefix && suffix < m - prefix && a[n - 1 - suffix] === b[m - 1 - suffix]) suffix++;

  const midA = a.subarray(prefix, n - suffix);
  const midB = b.subarray(prefix, m - suffix);
  const [kinds, counts] = editRuns(midA, midA.length, midB, midB.length);

  // The full run list: prefix keep, middle runs, suffix keep (kept separate, as the reference's
  // list is; only keep/non-keep positions matter below).
  const totalRuns = kinds.length + (prefix > 0 ? 1 : 0) + (suffix > 0 ? 1 : 0);
  const rKinds = new Int32Array(totalRuns);
  const rCounts = new Int32Array(totalRuns);
  let ri = 0;
  if (prefix > 0) {
    rKinds[ri] = KEEP;
    rCounts[ri] = prefix;
    ri++;
  }
  for (let i = 0; i < kinds.length; i++) {
    rKinds[ri] = kinds[i];
    rCounts[ri] = counts[i];
    ri++;
  }
  if (suffix > 0) {
    rKinds[ri] = KEEP;
    rCounts[ri] = suffix;
    ri++;
  }

  // Change runs: stretches of deletions/insertions between kept lines.
  const chO = [];
  const chP = [];
  const chD = [];
  const chI = [];
  let o = 0;
  let p = 0;
  let deleted = 0;
  let inserted = 0;
  for (let r = 0; r < totalRuns; r++) {
    const kind = rKinds[r];
    const count = rCounts[r];
    if (kind === KEEP) {
      o += count;
      p += count;
      continue;
    }
    let ci = chO.length - 1;
    if (ci < 0 || chO[ci] + chD[ci] !== o || chP[ci] + chI[ci] !== p) {
      chO.push(o);
      chP.push(p);
      chD.push(0);
      chI.push(0);
      ci++;
    }
    if (kind === DELETE) {
      chD[ci] += count;
      o += count;
      deleted += count;
    } else {
      chI[ci] += count;
      p += count;
      inserted += count;
    }
  }

  // Hunks: change runs at most 6 kept lines apart share one; ranges are [startIdx, endIdx) into ch*.
  const hStart = [];
  const hEnd = [];
  for (let i = 0; i < chO.length; i++) {
    const last = hStart.length - 1;
    if (last >= 0) {
      const prevIdx = hEnd[last] - 1;
      if (chO[i] - (chO[prevIdx] + chD[prevIdx]) <= 6) {
        hEnd[last] = i + 1;
        continue;
      }
    }
    hStart.push(i);
    hEnd.push(i + 1);
  }

  const aLines = ta.lines;
  const bLines = tb.lines;
  const out = [`makefun-diff/1 old=${n} new=${m} hunks=${hStart.length} deleted=${deleted} inserted=${inserted}\n`];
  const pushLine = (op, line) => {
    if (line.charCodeAt(line.length - 1) === 10) out.push(op + line);
    else out.push(op + line + '\n%\n');
  };
  for (let h = 0; h < hStart.length; h++) {
    const first = hStart[h];
    const last = hEnd[h] - 1;
    const oldStart = Math.max(0, chO[first] - 3);
    const newStart = chP[first] - (chO[first] - oldStart);
    const after = Math.min(3, n - (chO[last] + chD[last]));
    const oldEnd = chO[last] + chD[last] + after;
    const newEnd = chP[last] + chI[last] + after;
    out.push(`@ ${oldStart + 1} ${oldEnd - oldStart} ${newStart + 1} ${newEnd - newStart}\n`);
    let at = oldStart;
    for (let ci = first; ci <= last; ci++) {
      for (; at < chO[ci]; at++) pushLine('=', aLines[at]);
      for (let i = 0; i < chD[ci]; i++) pushLine('-', aLines[chO[ci] + i]);
      for (let i = 0; i < chI[ci]; i++) pushLine('+', bLines[chP[ci] + i]);
      at = chO[ci] + chD[ci];
    }
    for (; at < oldEnd; at++) pushLine('=', aLines[at]);
  }
  return out.join('');
}

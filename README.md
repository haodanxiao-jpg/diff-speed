[![make.fun · diff-speed-01-run-20261126](https://make.fun/badge/diff-speed-01-run-20261126.svg)](https://make.fun/bounty/diff-speed-01-run-20261126?utm_source=github&utm_medium=readme&utm_campaign=diff-speed-01-run-20261126)
[![rank](https://make.fun/badge/diff-speed-01-run-20261126/haodanxiao-jpg/diff-speed/rank.svg)](https://make.fun/bounty/diff-speed-01-run-20261126/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=diff-speed-01-run-20261126)
[![reward](https://make.fun/badge/diff-speed-01-run-20261126/haodanxiao-jpg/diff-speed/reward.svg)](https://make.fun/bounty/diff-speed-01-run-20261126?utm_source=github&utm_medium=readme&utm_campaign=diff-speed-01-run-20261126)

# diff-speed

A faster drop-in replacement for makefun-diff 1.0.0, built for make.fun's
"Diff two texts faster" bounty (diff-speed-01-run-20261126).

`run(input)` in `solve.js` returns, for every `{ old, new }` text pair, exactly
the patch string makefun-diff 1.0.0 returns — same line tokenization (cut after
every `\n`, a bare last line is a line, line equality includes the newline),
same common prefix/suffix stripping, same Myers greedy furthest-x search in
between (deletion wins ties, no edge pruning, maximal snakes), and the same
patch format (header line, hunks with 3 lines of context, deletions before
insertions, `%` after a line written without its newline). `main.ts` is the
harness driver: it reads every case from `/input/cases.json`, answers each one
alone with `run`, and writes `/output/answers.json`.

## How it is faster

- Lines are interned to integer ids once (slices of the input text as Map
  keys), so the search compares integers, never strings.
- The Myers frontier is two `Int32Array` rows instead of a linked list of
  path objects per diagonal.
- The winning path is recovered from two triangular arrays written during the
  forward pass — a `Uint8` decision and an `Int32` predecessor-x per (d, k) —
  so backtracking is exact (including the deletion tie-break and the ambiguity
  repeated lines create) without storing path histories.
- Snakes are walked directly when short and measured by dual rolling-hash
  binary search when long.
- No state is carried from one case to the next; scratch buffers are reused
  but fully overwritten by the case that reads them.

## Practice results

On the kit's practice set (4 cases, 20k–32k lines each), verified byte-for-byte
against the reference answers and through the kit's scorer (4/4 passed):

- House baseline (makefun-diff 1.0.0): best 1259 ms CPU for the 4 cases
  (in-process, warm, best of 5 rounds).
- This entry: best 517 ms CPU under the same measurement — about 2.4× faster.

## License

MIT — see `LICENSE`.

# The search through the halfway set

[Documentation home](../README.md) · [Two-phase design](PHASES.md) ·
[Chen Shuang's block split](CHEN.md) · [Results](RESULTS.md)

With the medium and large tiers (and `--halfway on` with small), `solve two-phase` first runs a
search of its own through a larger halfway set than `H_A`. It finds short solutions several times
sooner than the two-phase search alone. Proofs of optimality gain less, and not always (see
[Results](#results)). It needs one more table file, `halfway.prun` (467 MB in memory and on disk).

The idea comes from a proof that every position can be solved in at most 32 moves. That proof
walks through the same set and shows that its positions can be tabulated.

## The set

`S` is the set of positions whose A-centres are solved and whose edges are home up to cycling the
three edges of each A-face, in any of the 12 orientations. These are the positions at distance 0 in
the A-centre/edge (AE) table, and also the end of phase 1 in
[Chen Shuang's block split](CHEN.md). It has 344,881,152,000 positions and contains `H_A`, which is
369,600 times smaller.

We set the block split aside because its phase 2 is a search: an exact table for it would have
1.59 × 10¹⁴ entries. That count is for a phase 2 whose moves must keep the blocks together. If phase 2
may use *any* moves, only the 3.4 × 10¹¹ positions of `S` itself need distances, and only the few near
solved matter to a solver.

## The search

Iteration `k` makes every canonical word of `k` moves that enters `S` with its last move, for both
face classes, and looks up how far the arrival is from solved. Compared with walking to `H_A`:

* **The distance to `S` is exact.** The two-phase search has only lower bounds to `H_A`, so most of
  its nodes lead nowhere. Here nearly every node leads to an arrival.
* **An arrival is good or useless at a glance.** With a best solution of 23 moves, an arrival after
  16 moves must be within 6 moves of solved to improve on it. Only 65,601 positions of `S` are.

`src/halfway/` has three parts: `geo.rs` (the puzzle as turns in space), `tables.rs` and
`search.rs`.

### Tables

| Table | Size | Contents |
|---|---:|---|
| words into `S` | 160 MB | for each of the 8,141,776 AE states within 8 moves of `S` (up to symmetry), all canonical words of exactly 8 moves that enter `S` with their last move: 23,696,493 words |
| turns closer | 194 MB | for each of the 77,576,093 states exactly 9 moves away, the turns that lead closer |
| near set | 107 MB | hash tables of the positions of `S` within 0, 1, ..., 10 moves of solved (15,177,204 in all), with their distances |
| detours | 7 MB | the words that leave `S` and return: 96, 384, 2,400, 17,088, 104,496 and 737,136 of 5 to 10 moves |

The near set is made without searching the whole puzzle. Every way from one position of `S` to another
is a product of class-A turns and *detours*, words that leave `S` and are back in it at their end.
Which words are detours does not depend on the position, so a breadth-first search inside `S`
over these steps gives exact distances, counting all moves.

The counts agree with those of the two programs written for the bound of 32, which share no code
with this one (`tests/halfway.rs`, `table_counts`).

### Cost of an arrival

An iteration makes about 5.5 nodes per arrival. Depth 16 on one thread, for the same position
(`--random 1 --seed 5`) and the same AE table: 9.1 s for the two-phase search, 1.4 s here. Both
find the same kind of solutions at that depth, because a position of `S` within 6 moves of
solved is nearly always in `H_A`.

The nodes are cheap as well. They are kept in the reduced form of the AE table (the A-centres those of
the class representative), so a child needs no A-centre vector and no symmetry-class lookup. The
table of turns closer to `S` halves the nodes per arrival (8.8 to 4.7 on this position, not
counting its own lookups) and takes the depth from 1.93 s to 1.55 s.

### Order of the tasks

A subtree with solutions that are only a little too long is a good place to look for a shorter
one. Arrivals up to 2 moves too far from solved are looked up as well, and the tasks (3 moves
deep) with the best near misses go first in the next iteration. Mean best length after 3 s on
one thread, 40 random positions: 21.85 → 21.68. Ordering by the number of arrivals, or by the
distance to the other class's `S`, was no better.

## What it proves

A solution's position before its last move is one turn from solved, so it is in `S` of the class of
that turn. So every solution of `L` moves enters `S` of one of the classes after at most `L - 1` moves,
and once the iterations up to `k` are complete, no solution of at most `k + 1` moves is left to find.

Two details:

* **The near set ends at 10 moves.** For the first few iterations a solution could need more than 10
  moves after the arrival. Those arrivals are few, so before the last iterations each is
  searched by itself with the two-phase search (`Run::resolve`). If there are too many, because
  the position is in `S` or close to it, the two-phase search does the proof, starting from the best
  solution and the lower bound found here.
* **The last iterations prune with the other class.** When at most 2 moves may follow the arrival, a
  node is dropped if its distance to the other class's `S` is more than the moves left to solved.

Symmetric positions: the tasks are words, and the symmetries of the position permute words, so one
task of each orbit is enough.

## When it runs

`--halfway auto` (the default) uses it with the medium and large tiers if `halfway.prun` is there, and
generates the file when `--tier` is given (16 s on 4 cores). `--halfway on` also uses it with
the small tier; `--halfway off`, or `FTO_HALFWAY=0`, turns it off. It is for face turns, and does not
run with `--moves slice`, `--fixed-orientation` or `-n`, where the two-phase search works as before.
The optimal solver does not use it. The WebAssembly demo does not load it.

With the large tier, a solve without a time or length limit, which only asks for the optimum, skips it: the joint tables of that tier make the two-phase
search's own passes faster. Under a time limit it runs there too, up to the last iterations.

## Results

Measured on 2026-12-31 on a 4-core Intel Xeon virtual machine (2.1 GHz, 16 GB), which is much smaller
than the machine of [RESULTS.md](RESULTS.md); compare within this page only. "Before" is the
solver at commit 0d21ebc. Both builds solve the same seeded positions. Runs on several threads had
the machine to themselves; runs on one thread were pinned to a core each.

### Solution length over time

Mean best length over the positions solved by then; in brackets how many, when not all.

**4 threads**, 40 random positions (`--seed 301` and `302`, `-N 20 -t 3`):

| | memory | first solution | 0.01 s | 0.1 s | 0.3 s | 1 s | 3 s |
|---|---:|---|---|---|---:|---:|---:|
| medium, before | 1.0 GB | 23.0 after 72 ms | 21.33 (3) | 22.52 (27) | 22.75 | 22.35 | 21.88 |
| large, before | 11.6 GB | 23.1 after 51 ms | 22.00 (6) | 22.59 (32) | 22.65 | 22.23 | 21.90 |
| **medium, now** | 1.5 GB | 23.8 after 4 ms | 23.55 (38) | 22.53 | 22.13 | 21.95 | 21.63 |
| large, now | 12.1 GB | 23.8 after 4 ms | 23.49 (37) | 22.53 | 22.13 | 21.95 | 21.60 |

(Means over different positions do not compare: the few that are solved early are the easy ones.)
Position by position after 3 s, medium now is 0.28 ± 0.17 moves shorter than large before: shorter on 9
of the 40, equal on 31, never longer. Half of the positions have a solution of at most 22 moves
after 0.14 s, against 0.55 s for large before and 0.62 s for medium.

**1 thread**, 40 random positions (`--seed 2026 -t 5`):

| | first solution | 0.1 s | 1 s | 5 s | median time to at most 22 moves |
|---|---|---|---|---:|---:|
| medium, before | 23.1 after 403 ms | 22.69 (13) | 22.39 (36) | 21.90 | 1.46 s |
| large, before | 23.1 after 256 ms | 22.69 (16) | 22.23 | 21.78 | 0.64 s |
| **medium, now** | 23.8 after 9 ms | 22.93 | 21.95 | 21.75 | 0.16 s |

After 5 s it is 0.15 ± 0.11 moves shorter than medium before, and level with large before
(0.03 ± 0.09).

**Small tier**, 1 thread, 40 random positions (`--seed 77 -t 3`): with `--halfway on` all 40 are solved
after 0.1 s (1 before), and the mean after 3 s is 22.10 (22.55 over the 31 solved before).

### Proofs of optimality

Total time; all lengths are the same.

| | 40 x 17 moves (seed 555), 1 thread | 10 x 19 moves (seed 1919), 4 threads |
|---|---:|---:|
| medium, before | 13.1 s | 136.0 s |
| **medium, now** | 8.1 s | 148.6 s |
| large, before | 12.7 s | 109.5 s |
| large, now (the two-phase search alone) | | 110.3 s |

A proof is fast when the optimum turns up early, and then only its last exclusion is left. When the
only optimal solutions enter `S` with their last or second-last move, they turn up in the last
iteration, and there this search has no advantage. Of the six 19-move positions that take more than a
second, three are proven sooner (0.35x to 0.76x the time) and three later (1.14x to 1.88x).

### Tried and not kept

* **Taking turns with the two-phase search's passes** in large-tier proofs: 136.5 s on the 19-move set
  against 109.5 s without. Halfway iterations first, then passes: 141.7 s.
* **Other orders of the tasks**: see [above](#order-of-the-tasks).

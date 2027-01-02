# The search through the halfway set

[Documentation home](../README.md) · [Two-phase design](PHASES.md) ·
[Chen Shuang's block split](CHEN.md) · [Results](RESULTS.md)

With the medium and large tiers (and `--halfway on` with small), `solve two-phase` first runs a
search of its own through a larger halfway set than `H_A`. It finds short solutions several times
sooner than the two-phase search alone, and proves them optimal sooner (see [Results](#results)).
It needs two more table files, `halfway.prun` (467 MB) and, with medium and large, `halfway10.prun`
(704 MB on disk, 769 MB in memory).

The ideas come from two proofs: that every position can be solved in at most 32 moves, and later in at most
31. They walk through the same set. The first shows that its positions can be tabulated; the table of
moves from 10 moves away and the test of an arrival by its corners and centres come from the programs
for the second.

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
| turns closer, one move further (`halfway10.prun`) | 769 MB | the same for the 703,614,668 states exactly 10 moves away, a byte each |
| near set | 107 MB | hash tables of the positions of `S` within 0, 1, ..., 10 moves of solved (15,177,204 in all), with their distances |
| detours | 7 MB | the words that leave `S` and return: 96, 384, 2,400, 17,088, 104,496 and 737,136 of 5 to 10 moves |

The states 10 moves away are too many to list with their indices. But the AE table holds every
distance mod 3, so it already marks them (with the few at distance 1, 4, 7 and 13). Their entries are
in the order of these marks, and an entry is found by counting the marks before it, from a count per
cache line. A byte numbers the 255 most frequent sets of turns; the 5% of the states with a rarer
set are searched as before. The small tier's table has no chirality and does not mark them, so it
does without.

The near set is made without searching the whole puzzle. Every way from one position of `S` to another
is a product of class-A turns and *detours*, words that leave `S` and are back in it at their end.
Which words are detours does not depend on the position, so a breadth-first search inside `S`
over these steps gives exact distances, counting all moves.

The counts agree with those of the two programs written for the bound of 32, which share no code
with this one (`tests/halfway.rs`, `table_counts`).

### Cost of an arrival

An iteration makes about 3 nodes per arrival. Depth 16 on one thread, for the same position
(`--random 1 --seed 5`) and the same AE table: 9.3 s for the two-phase search, 1.1 s here. Both
find the same kind of solutions at that depth, because a position of `S` within 6 moves of
solved is nearly always in `H_A`.

The nodes are cheap as well. They are kept in the reduced form of the AE table (the A-centres those of
the class representative), so a child needs no A-centre vector and no symmetry-class lookup. The
table of turns closer to `S` halves the nodes per arrival (8.8 to 4.7 on this position, not
counting its own lookups) and takes the depth from 1.93 s to 1.55 s. The one for 10 moves away
saves another 45% of the nodes and takes it from 1.39 s to 1.02 s.

Most arrivals are dropped by their corners and B-centres alone. In `H_A` each of the 12 B-centres has
the colour of the corner sticker next to it, and near positions outside `H_A` miss it in few ways. So
the pattern of matches is looked up in the set of those that occur in the near set (1.61 s to 1.48 s),
and only the others need their edges and a hash.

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
* **The last iteration prunes with the other class.** When one move may follow the arrival, a node is
  dropped if its distance to the other class's `S` is more than the moves left to solved. That halves
  the time of an iteration. (With 2 moves it saves nothing.)

For a proof alone (no time or length limit) the lengths are excluded one by one: for length `t`,
iteration `t - 2` in full and iteration `t - 1` for arrivals one move from solved. Going through the
iterations in full instead, as under a time limit, took 118 s instead of 83 s on the ten 19-move
positions below.

Symmetric positions: the tasks are words, and the symmetries of the position permute words, so one
task of each orbit is enough.

## When it runs

`--halfway auto` (the default) uses it with the medium and large tiers if `halfway.prun` is there, and
generates it and `halfway10.prun` when `--tier` is given (35 s on 4 cores). Without
`halfway10.prun` (`FTO_HALFWAY10=0`, or no room for it) it works the same, about 1.4 times slower. `--halfway on` also uses it with
the small tier; `--halfway off`, or `FTO_HALFWAY=0`, turns it off. It is for face turns, and does not
run with `--moves slice`, `--fixed-orientation` or `-n`, where the two-phase search works as before.
The optimal solver does not use it. The WebAssembly demo does not load it.

## Results

Measured on 2027-01-01 on a 4-core Intel Xeon virtual machine (2.1 GHz, 16 GB), which is much smaller
than the machine of [RESULTS.md](RESULTS.md); compare within this page only. "Before" is the
solver at commit 0d21ebc, and "first version" is 3d9193d, without `halfway10.prun`, the test by
corners and centres, and the search for proofs length by length. All builds solve the same seeded
positions. Runs on several threads had the machine to themselves; runs on one thread were pinned to a
core each.

### Solution length over time

Mean best length over the positions solved by then; in brackets how many, when not all. (Means over
different positions do not compare: the few that are solved early are the easy ones.)

**4 threads**, 40 random positions (`--seed 301` and `302`, `-N 20 -t 3`):

| | memory | first solution | 0.01 s | 0.1 s | 0.3 s | 1 s | 3 s | median time to at most 22 moves |
|---|---:|---|---|---|---:|---:|---:|---:|
| large, before | 11.6 GB | 23.1 after 56 ms | 22.00 (6) | 22.55 (31) | 22.68 | 22.25 | 21.90 | 0.59 s |
| medium, first version | 1.5 GB | 23.8 after 6 ms | 23.60 (37) | 22.60 | 22.18 | 21.98 | 21.73 | 0.15 s |
| **medium, now** | 2.3 GB | 23.8 after 4 ms | 23.53 | 22.43 | 21.98 | 21.85 | 21.43 | 0.11 s |

Position by position after 3 s, medium now is 0.48 ± 0.22 moves shorter than large before (shorter on 14
of the 40, never longer) and 0.30 ± 0.19 shorter than the first version (9, never longer).

**1 thread**, 40 random positions (`--seed 2026 -t 5`):

| | first solution | 0.1 s | 1 s | 5 s | median time to at most 22 moves |
|---|---|---|---|---:|---:|
| medium, before | 23.1 after 427 ms | 22.75 (12) | 22.34 (35) | 22.05 | 1.57 s |
| large, before | 23.1 after 292 ms | 22.67 (15) | 22.33 | 21.83 | 0.74 s |
| medium, first version | 23.8 after 10 ms | 22.95 | 22.00 | 21.75 | 0.17 s |
| **medium, now** | 23.8 after 8 ms | 22.80 | 21.85 | 21.70 | 0.13 s |

After 5 s it is 0.35 ± 0.21 moves shorter than medium before and 0.13 ± 0.10 than large before (shorter on
11 and 5 of the 40, never longer).

**Small tier**, 1 thread, 40 random positions (`--seed 77 -t 3`, first version): with `--halfway on` all
40 are solved after 0.1 s (1 before), and the mean after 3 s is 22.10 (22.55 over the 31 solved before).

### Proofs of optimality

Total time; all lengths are the same.

| | 40 x 17 moves (seed 555), 1 thread | 10 x 19 moves (seed 1919), 4 threads | random position, seed 3 (20 moves), 4 threads |
|---|---:|---:|---:|
| medium, before | 14.6 s | 151.1 s | |
| large, before | | 121.7 s | 87.8 s |
| medium, first version | 9.1 s | 162.6 s | |
| **medium, now** | 6.2 s | 85.5 s | 34.7 s (the solution after 4.8 s) |

On 280 more scrambles of 14 to 18 moves (seeds 777 to 780) the proven lengths equal those before, in
128 s instead of 335 s on one thread.

A position in `S`, such as the corner 6-flip of `bench/hard.tsv`, is solved as before.

### Tried and not kept

* **Taking turns with the two-phase search's passes** in proofs with the large tier, in the first
  version: no faster than the passes alone.
* **Other orders of the tasks**: see [above](#order-of-the-tasks).
* **The other class's bound with 2 moves left** after the arrival: as slow as without it.

//! The tables of the search through `S`, in one file (`halfway.prun`, 467 MB): the words into `S`, the turns that lead closer to it one move before those,
//! and the near set.

use super::geo::*;
use super::{JMAX, TL};
use crate::coord::*;
use crate::cube::Cube;
use crate::fast::*;
use crate::geometry::B_FACES;
use crate::mem::HugeBuf;
use crate::prune::{decode, load_file, save_file, Table2};
use crate::sym::*;
use crate::tables::*;
use rayon::prelude::*;
use std::io::Read;
use std::path::Path;

/// File name.
pub const FILE: &str = "halfway.prun";
/// Words of 8 bytes in the file: the same for every build of this layout.
pub const WORDS: u64 = 58_334_838;
const MAGIC: [u8; 8] = *b"FTOHALF2";

/// Consecutive indices of the A-centre/edge table that share a bucket, as a power of two.
const BUCKET: u32 = 9;
const LOW: u32 = (1 << BUCKET) - 1;

/// Slots of a bucket of the near set's hash tables.
const WAYS: usize = 8;

/// The arrays of the file, in order. The near sets of `0..=JMAX` moves follow.
const TAIL_START: usize = 0;
const TAIL_ITEMS: usize = 1;
const CLOSER_START: usize = 2;
const CLOSER_ITEMS: usize = 3;
const CLOSER_CODES: usize = 4;
const HALVES: usize = 5;
const DETOURS: usize = 6;
const PAIRS: usize = 7;
const NEAR: usize = 8;
const SECTIONS: usize = NEAR + JMAX + 1;
/// Header numbers before the section lengths: `TL`, `JMAX`.
const HEAD: usize = 2;

/// All tables.
pub struct Halfway {
    data: HugeBuf<u64>,
    /// first word and number of words of each array
    parts: [(usize, usize); SECTIONS],
    /// header as saved: `TL`, `JMAX`, words of each section, detours of each length, positions
    /// of `S` at each distance
    head: Vec<u64>,
    /// gathers of each half word (`TL / 2` turns)
    pub(super) half: Vec<Bce>,
    pub(super) steps: Steps,
    /// indices (with chirality) of `S` itself in the A-centre/edge table
    pub(super) targets: Vec<u32>,
}

/// A-centre/edge states are held in reduced form: the A-centres are those of their class
/// representative, so that a state is its class, its edge labels and its chirality. The class
/// of a child and the symmetry pair that reduces it depend on the parent's class and the turn alone.
/// So a child needs neither its A-centres nor the symmetry-class table, and the turn and the
/// reposition are a single gather of its edges.
pub(super) struct Steps {
    /// per class and turn: the child's class, relabelling `g` and reposition `t`
    class: Vec<[(u16, u8, u8); N_TURNS]>,
    /// gather of the edges by turn `m` and then reposition `t`
    edge: Box<[[V; 32]; N_TURNS]>,
    /// chirality, per class (220 each): bit `m` of the entry of a triple's position rank = turn
    /// `m` and the reposition that follows it from this class flip the triple
    flip: Vec<u16>,
}

/// Sets of three positions.
const TRIPLES: usize = 220;

/// A state in reduced form.
#[derive(Clone, Copy, Debug)]
pub(super) struct State {
    /// edge labels
    pub e: V,
    /// index with chirality
    pub i: u32,
    pub class: u16,
    pub bits: u8,
    /// the reposition it was reached through
    pub t: u8,
}

impl Steps {
    fn new(q: &Geo, ix: &AeSym) -> Steps {
        let f = fast();
        let ms = mset();
        let class = ix
            .cls
            .rep
            .iter()
            .map(|&r| {
                let mut a = [0u8; 16];
                a[..12].copy_from_slice(&ms.unrank(r));
                std::array::from_fn(|m| {
                    let v = *ix.class_entry(f.rank(&masks(&shuffle(&a, &q.a[m]))));
                    ((v & 0xffff) as u16, (v >> 16) as u8, (v >> 24) as u8)
                })
            })
            .collect::<Vec<[(u16, u8, u8); N_TURNS]>>();
        let mut edge = Box::new([[[0x80u8; 16]; 32]; N_TURNS]);
        let mut by_turn = vec![[[0u8; TRIPLES]; N_GEO]; N_TURNS];
        for m in 0..N_TURNS {
            for t in 0..N_GEO {
                let g = shuffle(&q.r[m].e, &q.repos[t].e);
                edge[m][t][..12].copy_from_slice(&g[..12]);
                for (mask, &x) in triple_flips(&g).iter().enumerate() {
                    if mask.count_ones() == 3 {
                        by_turn[m][t][f.c12[mask] as usize] = x;
                    }
                }
            }
        }
        let mut flip = vec![0u16; class.len() * TRIPLES];
        for (row, steps) in flip.chunks_mut(TRIPLES).zip(&class) {
            for (m, &(_, _, t)) in steps.iter().enumerate() {
                for (w, &x) in row.iter_mut().zip(&by_turn[m][t as usize]) {
                    *w |= u16::from(x) << m;
                }
            }
        }
        Steps { class, edge, flip }
    }

    /// `x` in reduced form.
    pub fn reduce(q: &Geo, ix: &AeSym, x: &Fc) -> State {
        let f = fast();
        let v = *ix.class_entry(f.a_rank(x));
        let (class, g, t) = ((v & 0xffff) as u16, (v >> 16 & 0xff) as usize, v >> 24);
        let (e, bits) = f.sym_e(x, &masks(&x.e), g, t as usize);
        State {
            e: shuffle(
                &shuffle(&f.relab_map[g & 31], &x.e),
                &q.repos[t as usize & 31].e,
            ),
            i: index(class, e, bits),
            class,
            bits,
            t: t as u8,
        }
    }

    /// The state with chiral index `i`.
    fn state(i: u32) -> State {
        let (class, r) = (i as usize / N_ECOSET, i as usize % N_ECOSET);
        State {
            e: mset_labels()[r / 8],
            i,
            class: class as u16,
            bits: full_bits(r),
            t: 0,
        }
    }

    /// Chirality flips of the four triples of a state under every turn: bit `16 k + m` = turn
    /// `m` flips triple `k`.
    #[inline(always)]
    pub fn flips(&self, f: &FastTables, e: &V, class: u16) -> u64 {
        let row = &self.flip[class as usize * TRIPLES..][..TRIPLES];
        let w = masks(e).map(|m| u64::from(row[f.c12[m as usize & 0xfff] as usize]));
        w[0] | w[1] << 16 | w[2] << 32 | w[3] << 48
    }

    /// The state after turn `m` (as the state is seen) of `x`, whose [`Self::flips`] are `fl`.
    #[inline(always)]
    pub fn child(&self, f: &FastTables, x: (&V, u16, u8), fl: u64, m: usize) -> State {
        let (e, class, bits) = x;
        let m = m & 15;
        let (class, g, t) = self.class[class as usize][m];
        let (g, t) = (g as usize & 31, t as usize & 31);
        let e = shuffle(&shuffle(&f.relab_map[g], e), &self.edge[m][t]);
        // (bit `m` of each 16-bit lane gathered into bits 48..52, as `FastTables::apply_w`)
        let b = (fl >> m) & 0x0001_0001_0001_0001;
        let flip = (b.wrapping_mul(1 << 48 | 1 << 33 | 1 << 18 | 1 << 3) >> 48) as u8 & 15;
        let bits = f.relab(g, bits ^ flip);
        State {
            e,
            i: index(class, f.rank(&masks(&e)), bits),
            class,
            bits,
            t: t as u8,
        }
    }

    /// The neighbours of the state with chiral index `i` whose indices can lie in `range`, with
    /// the turn that leads to each.
    fn neighbours(
        &self,
        i: u32,
        range: std::ops::Range<usize>,
    ) -> impl Iterator<Item = (usize, State)> + '_ {
        let f = fast();
        let x = Self::state(i);
        let fl = self.flips(f, &x.e, x.class);
        // (the indices of a class are consecutive, so most others need not be made)
        (0..N_TURNS)
            .filter(move |&m| {
                let first = usize::from(self.class[usize::from(x.class)][m].0) * N_ECOSET;
                first < range.end && first + N_ECOSET > range.start
            })
            .map(move |m| (m, self.child(f, (&x.e, x.class, x.bits), fl, m)))
    }
}

/// Index with chirality ([`AeSym`] with `chiral`) of a class, edge rank and chirality.
#[inline(always)]
fn index(class: u16, e: u32, bits: u8) -> u32 {
    (class as usize * N_ECOSET + e as usize * 8 + (bits & 7) as usize) as u32
}

/// The four chirality bits of the state with index `r` within its class.
fn full_bits(r: usize) -> u8 {
    let b3 = (r % 8) as u8;
    let bit3 = move_tables().eref[r / 8] ^ (b3 ^ b3 >> 1 ^ b3 >> 2) & 1;
    b3 | bit3 << 3
}

/// The slot of the A-centre/edge table `ix` that holds the state with chiral index `i`.
#[inline(always)]
pub(super) fn ae_slot(ix: &AeSym, i: u32) -> usize {
    if ix.chiral {
        i as usize
    } else {
        i as usize / 8
    }
}

/// The other indices of the state with chiral index `i` (its class representative has
/// symmetries), each with the reposition that leads to it.
fn equivalents(ix: &AeSym, i: u32) -> impl Iterator<Item = (u32, usize)> + '_ {
    let (c, r) = (i as usize / N_ECOSET, i as usize % N_ECOSET);
    ix.stab[c].iter().map(move |&(g, t)| {
        let (e, b) = edge_syms().apply_e(g as usize, t as usize, (r / 8) as u32, full_bits(r));
        (index(c as u16, e, b), t as usize)
    })
}

/// Sort and drop repeats.
fn sort_dedup<T: Ord + Send + Copy>(v: &mut Vec<T>) {
    v.par_sort_unstable();
    v.dedup();
}

/// `w` (turns of 4 bits, first turn lowest) seen through the reposition `t`.
fn map_word(q: &Geo, w: u32, t: usize) -> u32 {
    (0..TL).fold(0, |z, k| {
        z | u32::from(q.turn[t & 31][(w >> (4 * k) & 15) as usize]) << (4 * k)
    })
}

/// Bucket starts for items sorted by index: `start[b]` is the first item of bucket `b`.
struct Starts {
    start: Vec<u32>,
    next: usize,
}

impl Starts {
    fn new(ix: &AeSym) -> Starts {
        let buckets = (ix.cls.rep.len() * N_ECOSET).div_ceil(1 << BUCKET);
        Starts {
            start: vec![0; buckets + 1],
            next: 0,
        }
    }
    /// The item at `at` belongs to index `i` (called in order of `i`).
    fn at(&mut self, i: u32, at: usize) {
        while self.next <= (i >> BUCKET) as usize {
            self.start[self.next] = at as u32;
            self.next += 1;
        }
    }
    fn finish(mut self, len: usize) -> Vec<u32> {
        self.start[self.next..].fill(len as u32);
        self.start
    }
}

/// An array of integers in the file's words.
trait Section: Copy {
    fn pack(v: &[Self]) -> Vec<u64>;
}
impl Section for u64 {
    fn pack(v: &[u64]) -> Vec<u64> {
        v.to_vec()
    }
}
impl Section for u32 {
    fn pack(v: &[u32]) -> Vec<u64> {
        v.chunks(2)
            .map(|c| c.iter().rev().fold(0, |w, &x| w << 32 | u64::from(x)))
            .collect()
    }
}
impl Section for u16 {
    fn pack(v: &[u16]) -> Vec<u64> {
        // (a last word that is not full is filled from below: its upper items are 0)
        v.chunks(4)
            .map(|c| c.iter().rev().fold(0, |w, &x| w << 16 | u64::from(x)))
            .collect()
    }
}

impl Halfway {
    /// Make the tables. `ae` is the A-centre/edge table of `ix`, in the face-turn metric.
    pub fn build(ix: &AeSym, ae: &Table2, verbose: bool) -> Halfway {
        let t0 = std::time::Instant::now();
        let q = geo();
        let say = |s: String| {
            if verbose {
                eprintln!("  halfway: {s}, {:.1}s", t0.elapsed().as_secs_f64());
            }
        };
        let steps = Steps::new(q, ix);
        let targets = targets(q, ix);
        let mut parts = vec![];
        let (start, items, halves, words) = tails(q, ix, &targets);
        say(format!("{words} words of {TL} moves into S"));
        parts.extend([u32::pack(&start), u32::pack(&items)]);
        drop((start, items));
        let (start, items, codes, states) = closer(q, ix, ae, &steps, &targets);
        say(format!("turns closer from {states} states"));
        parts.extend([u32::pack(&start), u16::pack(&items), u16::pack(&codes)]);
        drop((start, items));
        parts.push(u16::pack(&halves));
        let detours = detours(q, ix, ae, &targets);
        let lens: Vec<u64> = detours.iter().map(|d| d.len() as u64).collect();
        say(format!("detours by length {lens:?}"));
        parts.push(detours.concat());
        let levels = near_levels(q, &detours);
        let counts: Vec<u64> = levels.iter().map(|l| l.len() as u64).collect();
        say(format!("positions of S by distance {counts:?}"));
        parts.push(u64::pack(&pair_patterns(q, &levels)));
        for j in 0..=JMAX {
            parts.push(u32::pack(&near_table(q, &levels[..=j])));
        }
        say("near set".into());
        let head: Vec<u64> = [TL as u64, JMAX as u64]
            .into_iter()
            .chain(parts.iter().map(|p| p.len() as u64))
            .chain(lens)
            .chain(counts)
            .collect();
        let mut data = HugeBuf::<u64>::zeroed(parts.iter().map(Vec::len).sum());
        let mut at = 0;
        for p in parts {
            data[at..at + p.len()].copy_from_slice(&p);
            at += p.len();
        }
        Self::assemble(q, steps, targets, data, head)
            .unwrap_or_else(|| Self::empty(Steps::new(q, ix)))
    }

    /// The tables over the file's words, or `None` if `head` is not this layout's.
    fn assemble(
        q: &Geo,
        steps: Steps,
        targets: Vec<u32>,
        data: HugeBuf<u64>,
        head: Vec<u64>,
    ) -> Option<Halfway> {
        let layout = head.len() == HEAD + SECTIONS + 2 * (JMAX + 1)
            && head[..HEAD] == [TL as u64, JMAX as u64];
        if !layout {
            return None;
        }
        let mut parts = [(0, 0); SECTIONS];
        let mut at = 0usize;
        for (p, &n) in parts.iter_mut().zip(&head[HEAD..]) {
            *p = (at, n as usize);
            at = at.checked_add(n as usize)?;
        }
        if at != data.len() {
            return None;
        }
        let mut h = Halfway {
            data,
            parts,
            head,
            half: vec![],
            steps,
            targets,
        };
        h.half = h
            .halves()
            .iter()
            .map(|&w| q.word((0..TL / 2).map(|k| (w >> (4 * k) & 15) as usize)))
            .collect();
        Some(h)
    }

    /// Tables that find nothing (never seen: `build` always assembles its own layout).
    fn empty(steps: Steps) -> Halfway {
        Halfway {
            data: HugeBuf::zeroed(0),
            parts: [(0, 0); SECTIONS],
            head: vec![],
            half: vec![],
            steps,
            targets: vec![],
        }
    }

    /// Whether `path` is a file of these tables from another version of them, which has to be made
    /// again.
    pub fn outdated(path: &Path) -> bool {
        let mut magic = [0u8; 8];
        std::fs::File::open(path)
            .and_then(|mut f| f.read_exact(&mut magic))
            .is_ok_and(|()| magic[..7] == MAGIC[..7] && magic != MAGIC)
    }

    /// Read the tables from `path`.
    ///
    /// # Errors
    ///
    /// If the file cannot be read, or has the wrong format, size or checksum.
    pub fn load(path: &Path, ix: &AeSym) -> std::io::Result<Halfway> {
        let bad = |m: &str| {
            std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!("{}: {m}; delete it to regenerate", path.display()),
            )
        };
        let mut head = [0u8; 16];
        std::fs::File::open(path)?.read_exact(&mut head)?;
        let n = u64::from_le_bytes(std::array::from_fn(|i| head[8 + i])) as usize;
        if n as u64 != WORDS {
            return Err(bad("made by a different version"));
        }
        let (data, head) = load_file(path, MAGIC, n, n)?;
        let q = geo();
        let steps = Steps::new(q, ix);
        let targets = targets(q, ix);
        Self::assemble(q, steps, targets, data, head)
            .ok_or_else(|| bad("not this version's layout"))
    }

    /// Write the tables to `path`.
    ///
    /// # Errors
    ///
    /// If the file cannot be written.
    pub fn save(&self, path: &Path) -> std::io::Result<()> {
        save_file(path, MAGIC, self.data.len(), &self.head, &self.data)
    }

    /// Words of the file.
    pub fn words_total(&self) -> usize {
        self.data.len()
    }

    pub fn bytes(&self) -> usize {
        self.data.len() * 8 + self.half.len() * std::mem::size_of::<Bce>()
    }

    /// The number of detours of each length (length 1: the A-turns, which stay in `S`).
    pub fn detour_counts(&self) -> &[u64] {
        self.head
            .get(HEAD + SECTIONS..HEAD + SECTIONS + JMAX + 1)
            .unwrap_or(&[])
    }

    /// The number of positions of `S` at each distance from solved, `0..=JMAX`.
    pub fn near_counts(&self) -> &[u64] {
        self.head.get(HEAD + SECTIONS + JMAX + 1..).unwrap_or(&[])
    }

    fn words(&self, s: usize) -> &[u64] {
        let (at, n) = self.parts[s];
        &self.data[at..at + n]
    }
    fn u32s(&self, s: usize) -> &[u32] {
        let w = self.words(s);
        // SAFETY: the same bytes; u32 has a smaller alignment than u64 and no invalid values
        // (table files hold little-endian words, as every target of this program)
        unsafe { std::slice::from_raw_parts(w.as_ptr().cast::<u32>(), w.len() * 2) }
    }
    fn u16s(&self, s: usize) -> &[u16] {
        let w = self.words(s);
        // SAFETY: as in `u32s`
        unsafe { std::slice::from_raw_parts(w.as_ptr().cast::<u16>(), w.len() * 4) }
    }

    /// The turns of each half word, 4 bits each, first turn lowest.
    pub(super) fn halves(&self) -> &[u16] {
        self.u16s(HALVES)
    }
    pub(super) fn tails(&self) -> Tails<'_> {
        Tails {
            start: self.u32s(TAIL_START),
            items: self.u32s(TAIL_ITEMS),
        }
    }
    pub(super) fn closer(&self) -> Closer<'_> {
        Closer {
            start: self.u32s(CLOSER_START),
            items: self.u16s(CLOSER_ITEMS),
            codes: self.u16s(CLOSER_CODES),
        }
    }
    pub(super) fn near(&self, j: usize) -> Near<'_> {
        let j = j.min(JMAX);
        Near {
            slots: self.u32s(NEAR + j),
            pairs: &self.words(PAIRS)[j * PATTERNS..(j + 1) * PATTERNS],
        }
    }

    /// The detours of length `l`, in lexicographic order (4 bits per turn, first turn highest).
    fn detours(&self, l: usize) -> &[u64] {
        let n = self.detour_counts();
        let from: u64 = n.iter().take(l).sum();
        let len = n.get(l).copied().unwrap_or(0);
        &self.words(DETOURS)[from as usize..(from + len) as usize]
    }

    /// Whether the A-centre/edge state with chiral index `i` is `S`.
    #[inline(always)]
    pub(super) fn in_s(&self, i: u32) -> bool {
        self.targets.contains(&i)
    }

    /// Append the turns of a solution of `j` moves of the position `x` of `S`, whose near-set
    /// distance is `j`. False if there is none (the near set's tags may collide).
    pub(super) fn finish(&self, x: &Bce, j: usize, out: &mut Vec<u8>) -> bool {
        if j == 0 {
            return true;
        }
        let q = geo();
        for l in 1..=j {
            let near = self.near(j - l);
            // `at[i]`: the position after the first `i` turns of the current detour
            let mut at = [*x; JMAX + 1];
            // (the words are sorted: only the turns after the first new one are made again)
            let mut last = None;
            for &w in self.detours(l) {
                let turn = |i: usize| (w >> (4 * (l - 1 - i)) & 15) as usize;
                let same = last.map_or(0, |v: u64| {
                    ((w ^ v) << (64 - 4 * l)).leading_zeros() as usize / 4
                });
                for i in same.min(l)..l {
                    at[i + 1] = at[i].gather(&q.r[turn(i)]);
                }
                last = Some(w);
                if near.get(q.hash(&at[l])) == Some(j - l) {
                    let n = out.len();
                    out.extend((0..l).map(|i| turn(i) as u8));
                    if self.finish(&at[l], j - l, out) {
                        return true;
                    }
                    out.truncate(n);
                }
            }
        }
        false
    }

    /// Distance to solved of a position of `S`, if it is at most `JMAX`.
    pub fn distance(&self, x: &Full) -> Option<usize> {
        self.near(JMAX).get(geo().hash(&x.r))
    }
}

/// The words of `TL` turns into `S`. The items of a state are a head (low bits of its index,
/// number of words) and its words, as the numbers of their two halves.
#[derive(Clone, Copy)]
pub(super) struct Tails<'a> {
    start: &'a [u32],
    items: &'a [u32],
}

impl Tails<'_> {
    #[inline(always)]
    pub fn prefetch_start(&self, i: u32) {
        prefetch_at(self.start, (i >> BUCKET) as usize);
    }
    #[inline(always)]
    pub fn prefetch_items(&self, i: u32) {
        prefetch_at(self.items, self.start[(i >> BUCKET) as usize] as usize);
    }
    /// The words from the state with chiral index `i`.
    #[inline(always)]
    pub fn words(&self, i: u32) -> &[u32] {
        let b = (i >> BUCKET) as usize;
        let (mut at, end) = (self.start[b] as usize, self.start[b + 1] as usize);
        while at < end {
            let head = self.items[at];
            let n = (head >> BUCKET) as usize;
            if head & LOW == i & LOW {
                return &self.items[at + 1..=at + n];
            }
            at += 1 + n;
        }
        &[]
    }
}

/// For every state exactly `TL + 1` moves from `S`, the turns that lead one move closer. All
/// other children of a node with that many moves left are too far, so they need not be made and
/// looked up. An item is the low bits of a state's index with the number of a set of turns
/// ([`CODE`] bits); the few states whose set has no number have several items.
#[derive(Clone, Copy)]
pub(super) struct Closer<'a> {
    start: &'a [u32],
    items: &'a [u16],
    /// the numbered sets of turns, as bit masks
    codes: &'a [u16],
}

/// Bits of the number of a set of turns.
const CODE: u32 = 16 - BUCKET;

impl Closer<'_> {
    #[inline(always)]
    pub fn prefetch_start(&self, i: u32) {
        prefetch_at(self.start, (i >> BUCKET) as usize);
    }
    #[inline(always)]
    pub fn prefetch_items(&self, i: u32) {
        prefetch_at(self.items, self.start[(i >> BUCKET) as usize] as usize);
    }
    /// The turns that lead closer from the state with chiral index `i`, as a bit mask (none if
    /// it is not `TL + 1` moves away).
    #[inline(always)]
    pub fn turns(&self, i: u32) -> u16 {
        let b = (i >> BUCKET) as usize;
        let low = ((i & LOW) << CODE) as u16;
        let items = &self.items[self.start[b] as usize..self.start[b + 1] as usize];
        // (the items are sorted: counting the smaller ones finds the state without a branch per
        // item, and compiles to SIMD comparisons)
        let at: u16 = items.iter().map(|&x| u16::from(x < low)).sum();
        let mut ms = 0;
        for &x in &items[at as usize..] {
            if (x ^ low) >> CODE != 0 {
                break;
            }
            ms |= self.codes[usize::from(x) & ((1 << CODE) - 1)];
        }
        ms
    }
}

/// For every state exactly `TL + 2` moves from `S`, the turns that lead one move closer, as the
/// number of a set of turns (0: no number, the children have to be made and looked up). There
/// are 7.0e8 such states, too many to list their indices as [`Closer`] does. But the
/// A-centre/edge table says which states they are, so the entries are in the order of the
/// states whose distance is 1 mod 3 there, and a state's entry is found by counting. This needs
/// the table with chirality (medium and large tiers).
pub struct Further {
    /// states counted before each block of `1 << BLOCK` indices
    before: HugeBuf<u32>,
    /// the entries, 8 to a word
    sets: HugeBuf<u64>,
    /// the numbered sets of turns, as bit masks
    codes: [u16; 256],
}

/// Indices whose entries one line of the A-centre/edge table holds, as a power of two.
const BLOCK: u32 = 8;

/// File of [`Further`], its size (about) and its magic.
pub const FURTHER_FILE: &str = "halfway10.prun";
pub const FURTHER_BYTES: u64 = 770_000_000;
const FURTHER_MAGIC: [u8; 8] = *b"FTOHALFT";

/// The entries of a word of the A-centre/edge table that are 1, a bit each (the lower of the two).
#[inline(always)]
fn ones(w: u64) -> u64 {
    w & !(w >> 1) & 0x5555_5555_5555_5555
}

impl Further {
    /// Count the states before each block.
    fn count(ae: &Table2) -> (HugeBuf<u32>, usize) {
        let words = 1 << (BLOCK - 5);
        let mut before = HugeBuf::<u32>::zeroed(ae.data.len().div_ceil(words) + 1);
        before[1..]
            .par_iter_mut()
            .zip(ae.data.par_chunks(words))
            .for_each(|(n, c)| *n = c.iter().map(|&w| ones(w).count_ones()).sum());
        let mut sum = 0;
        for n in before.iter_mut() {
            sum += *n;
            *n = sum;
        }
        (before, sum as usize)
    }

    #[inline(always)]
    fn place(before: &[u32], ae: &[u64], i: u32) -> usize {
        let (block, at) = ((i >> BLOCK) as usize, (i & ((1 << BLOCK) - 1)) as usize);
        let line = &ae[block << (BLOCK - 5)..][..=at / 32];
        let mut n = before[block];
        for &w in &line[..at / 32] {
            n += ones(w).count_ones();
        }
        n += (ones(line[at / 32]) & ((1 << (2 * (at % 32))) - 1)).count_ones();
        n as usize
    }

    /// Make the table from [`Closer`]'s states.
    pub fn build(h: &Halfway, ix: &AeSym, ae: &Table2, verbose: bool) -> Further {
        use std::sync::atomic::{AtomicU16, Ordering::Relaxed};
        let t0 = std::time::Instant::now();
        let q = geo();
        let (before, n) = Self::count(ae);
        // the sets of turns as bit masks, a range of states at a time (memory): every state
        // one move nearer marks the way back to it from its neighbours
        let near = h.closer();
        let blocks = before.len() - 1;
        let step = blocks.div_ceil(PARTS / 2);
        let mut sets = HugeBuf::<u64>::zeroed(n.div_ceil(8));
        let mut codes = [0u16; 256];
        let mut number = vec![0u8; 1 << 16];
        let mut at = 0;
        for lo in (0..blocks).step_by(step) {
            let hi = (lo + step).min(blocks);
            let (first, last) = (before[lo] as usize, before[hi] as usize);
            let range = lo << BLOCK..hi << BLOCK;
            let marks: Vec<AtomicU16> = (first..last)
                .into_par_iter()
                .map(|_| AtomicU16::new(0))
                .collect();
            // (not the length of `start`, which the file may pad)
            let buckets = (ix.cls.rep.len() * N_ECOSET).div_ceil(1 << BUCKET);
            (0..buckets.div_ceil(64)).into_par_iter().for_each(|b| {
                let mut kids: Vec<(u32, u8)> = vec![];
                for b in b * 64..((b + 1) * 64).min(buckets) {
                    let items = near.start[b] as usize..near.start[b + 1] as usize;
                    let mut prev = u32::MAX;
                    for &x in &near.items[items] {
                        let i = (b as u32) << BUCKET | u32::from(x) >> CODE;
                        if i == prev {
                            continue;
                        }
                        prev = i;
                        for (m, y) in h.steps.neighbours(i, range.clone()) {
                            let back = q.turn[y.t as usize & 31][m ^ 1];
                            let mut add = |i: u32, m: u8| {
                                if range.contains(&(i as usize)) {
                                    prefetch_at(&ae.data, i as usize >> 5);
                                    prefetch_at(&before, (i >> BLOCK) as usize);
                                    kids.push((i, m));
                                }
                            };
                            add(y.i, back);
                            for (j, t) in equivalents(ix, y.i) {
                                add(j, q.turn[t & 31][back as usize]);
                            }
                        }
                    }
                }
                for k in kids.chunks(64) {
                    let mut to = [(usize::MAX, 0u8); 64];
                    for (t, &(i, m)) in to.iter_mut().zip(k) {
                        if ae.get(i as usize) == 1 {
                            *t = (Self::place(&before, &ae.data, i) - first, m);
                            prefetch_at(&marks, t.0);
                        }
                    }
                    for &(i, m) in to.iter().filter(|t| t.0 != usize::MAX) {
                        marks[i].fetch_or(1 << m, Relaxed);
                    }
                }
            });
            if lo == 0 {
                // number the most frequent sets
                let mut count = vec![0u32; 1 << 16];
                for m in &marks {
                    count[m.load(Relaxed) as usize] += 1;
                }
                let mut by: Vec<u16> = (1..=u16::MAX)
                    .filter(|&s| count[usize::from(s)] > 0)
                    .collect();
                by.sort_by_key(|&s| (std::cmp::Reverse(count[usize::from(s)]), s));
                for (c, &s) in by.iter().take(255).enumerate() {
                    codes[c + 1] = s;
                    number[usize::from(s)] = (c + 1) as u8;
                }
            }
            for m in &marks {
                let c = number[usize::from(m.load(Relaxed))];
                sets[at / 8] |= u64::from(c) << (8 * (at % 8));
                at += 1;
            }
            if verbose {
                eprintln!(
                    "  halfway: turns closer from {} states {} moves from S, {:.1}s",
                    last - first,
                    TL + 2,
                    t0.elapsed().as_secs_f64()
                );
            }
        }
        Further {
            before,
            sets,
            codes,
        }
    }

    /// Read the table from `path`.
    ///
    /// # Errors
    ///
    /// If the file cannot be read, or has the wrong format, size or checksum.
    pub fn load(path: &Path, ae: &Table2) -> std::io::Result<Further> {
        let (before, n) = Self::count(ae);
        let (sets, head) = load_file(path, FURTHER_MAGIC, n, n.div_ceil(8))?;
        let mut codes = [0u16; 256];
        for (c, h) in codes.iter_mut().zip(head) {
            *c = h as u16;
        }
        Ok(Further {
            before,
            sets,
            codes,
        })
    }

    /// Write the table to `path`.
    ///
    /// # Errors
    ///
    /// If the file cannot be written.
    pub fn save(&self, path: &Path) -> std::io::Result<()> {
        let head: Vec<u64> = self.codes.iter().map(|&c| u64::from(c)).collect();
        let n = self.before.last().copied().unwrap_or(0) as usize;
        save_file(path, FURTHER_MAGIC, n, &head, &self.sets)
    }

    pub fn bytes(&self) -> usize {
        self.sets.len() * 8 + self.before.len() * 4
    }

    /// Check the entries of every `every`-th index against the A-centre/edge table: a state has
    /// an entry exactly if it is `TL + 2` moves from `S` (or its set of turns has no number),
    /// and the entry is the turns to the neighbours one move closer. Returns the numbers of states
    /// with an entry and without a number.
    ///
    /// # Errors
    ///
    /// The index of the first state whose entry is wrong.
    pub fn check(
        &self,
        h: &Halfway,
        ix: &AeSym,
        ae: &Table2,
        every: usize,
    ) -> Result<(u64, u64), u32> {
        // distances mod 3 do not tell 10 moves from 1, 4, 7 or 13: walk down
        let distance = |mut i: u32| {
            let mut d = 0;
            while !h.in_s(i) {
                let want = (ae.get(i as usize) + 2) % 3;
                let next = h.steps.neighbours(i, 0..usize::MAX).map(|(_, y)| y.i);
                i = next.fold(i, |k, j| if ae.get(j as usize) == want { j } else { k });
                d += 1;
            }
            d
        };
        let size = ix.cls.rep.len() * N_ECOSET;
        (0..size.div_ceil(every))
            .into_par_iter()
            .filter(|&n| ae.get(n * every) == 1)
            .map(|n| {
                let i = (n * every) as u32;
                let got = self.turns(self.find(ae, i));
                let want = if distance(i) == TL + 2 {
                    (h.steps.neighbours(i, 0..usize::MAX))
                        .filter(|(_, y)| ae.get(y.i as usize) == 0)
                        .fold(0u16, |s, (m, _)| s | 1 << m)
                } else {
                    0
                };
                match got {
                    0 if want == 0 || !self.codes.contains(&want) => Ok((0, u64::from(want != 0))),
                    g if g == want => Ok((1, 0)),
                    _ => Err(i),
                }
            })
            .try_reduce(|| (0, 0), |a, b| Ok((a.0 + b.0, a.1 + b.1)))
    }

    #[inline(always)]
    pub(super) fn prefetch_count(&self, ae: &Table2, i: u32) {
        prefetch_at(&self.before, (i >> BLOCK) as usize);
        prefetch_at(&ae.data, i as usize >> 5);
    }
    /// The place of the entry of the state with index `i`, prefetched.
    #[inline(always)]
    pub(super) fn find(&self, ae: &Table2, i: u32) -> usize {
        let at = Self::place(&self.before, &ae.data, i);
        prefetch_at(&self.sets, at / 8);
        at
    }
    /// The turns that lead closer, from a place of [`Self::find`] (0: not known).
    #[inline(always)]
    pub(super) fn turns(&self, at: usize) -> u16 {
        self.codes[(self.sets[at / 8] >> (8 * (at % 8))) as usize & 255]
    }
}

/// The positions of `S` within some distance of solved: a hash table of 28-bit tags with the
/// distance (plus 1) in the low bits, in buckets of [`WAYS`].
#[derive(Clone, Copy)]
pub(super) struct Near<'a> {
    slots: &'a [u32],
    /// the patterns of [`Geo::pairs`] of these positions, as a bit set
    pairs: &'a [u64],
}

/// Words of a set of patterns of 12 bits.
const PATTERNS: usize = 64;

/// The tag of hash `h`, and its bucket among `buckets` (from other bits).
#[inline(always)]
fn near_tag(h: u64) -> u32 {
    (h >> 32) as u32 & !15
}
#[inline(always)]
fn near_bucket(h: u64, buckets: usize) -> usize {
    (((h & 0xffff_ffff) * buckets as u64) >> 32) as usize
}

impl Near<'_> {
    /// Whether any of the positions has the pattern `m` of matching corners and centres. Nearly
    /// every other position of `S` fails this, before its edges are needed.
    #[inline(always)]
    pub fn has_pairs(&self, m: u16) -> bool {
        // (the indices are in bounds: 12 bits)
        let m = usize::from(m);
        self.pairs[(m >> 6) & (PATTERNS - 1)] >> (m & 63) & 1 != 0
    }

    #[inline(always)]
    pub fn prefetch(&self, h: u64) {
        prefetch_at(self.slots, near_bucket(h, self.slots.len() / WAYS) * WAYS);
    }

    /// Distance to solved of the position with hash `h`, if it is in the table. (Another
    /// position has the same tag with probability about 2^-25, so solutions are checked.)
    #[inline(always)]
    pub fn get(&self, h: u64) -> Option<usize> {
        let tag = near_tag(h);
        let mut at = near_bucket(h, self.slots.len() / WAYS) * WAYS;
        loop {
            let s = self.slots.get(at..at + WAYS)?;
            // (without branches, so that it compiles to one SIMD comparison; empty slots
            // hold 0, which adds nothing even where the tag is 0)
            let mut found = 0u32;
            for &x in s {
                found |= if x & !15 == tag { x & 15 } else { 0 };
            }
            if found != 0 {
                return Some(found as usize - 1);
            }
            if s[WAYS - 1] == 0 {
                return None;
            }
            // (full: the search goes on in the next bucket)
            at += WAYS;
        }
    }
}

/// For each distance `0..=JMAX`, the patterns of [`Geo::pairs`] of the positions up to it.
fn pair_patterns(q: &Geo, levels: &[Vec<u64>]) -> Vec<u64> {
    let mut set = vec![0u64; PATTERNS];
    let mut all = vec![];
    for l in levels {
        for &k in l {
            let x = q.unpack(k);
            let m = usize::from(q.pairs(&x.b, &x.c));
            set[m >> 6] |= 1 << (m & 63);
        }
        all.extend_from_slice(&set);
    }
    all
}

/// Buckets beyond the needed ones: a full bucket spills into the next, and these take the last
/// ones' spill.
const SPARE: usize = 64;

/// The hash table of the positions `levels[d]` at each distance `d`.
fn near_table(q: &Geo, levels: &[Vec<u64>]) -> Vec<u32> {
    let n: usize = levels.iter().map(Vec::len).sum();
    // small tables half full, for speed; large ones three quarters full, for size
    let slots = if n < 1 << 20 { n * 2 } else { n / 3 * 4 };
    let buckets = slots.div_ceil(WAYS).max(1);
    let mut t = vec![0u32; (buckets + SPARE) * WAYS];
    let len = t.len();
    for (d, l) in levels.iter().enumerate() {
        let hashes: Vec<u64> = l.par_iter().map(|&k| q.hash(&q.unpack(k))).collect();
        for h in hashes {
            let mut at = near_bucket(h, len / WAYS) * WAYS;
            while at < len && t[at] != 0 {
                at += 1;
            }
            if let Some(s) = t.get_mut(at) {
                *s = near_tag(h) | (d as u32 + 1);
            }
        }
    }
    t
}

/// The indices of `S`.
fn targets(q: &Geo, ix: &AeSym) -> Vec<u32> {
    let i = Steps::reduce(q, ix, &q.ae(&Geo::of_cube(&Cube::solved()))).i;
    let mut v: Vec<u32> = equivalents(ix, i).map(|x| x.0).chain([i]).collect();
    v.sort_unstable();
    v.dedup();
    v
}

/// The canonical words of `TL` turns that enter `S` with their last turn: starts, items, halves
/// and the number of words.
///
/// They are walked backwards from `S`. The inverse of a word starts with a class-B turn (an
/// A-turn stays in `S`), and as the symmetries that keep `S` take any class-B turn to any
/// other, one first turn gives the words of all classes of states.
fn tails(q: &Geo, ix: &AeSym, targets: &[u32]) -> (Vec<u32>, Vec<u32>, Vec<u16>, usize) {
    let f = fast();
    let chiral = |x: &Fc| {
        let v = *ix.class_entry(f.a_rank(x));
        let (e, b) = f.sym_e(
            x,
            &masks(&x.e),
            (v >> 16 & 0xff) as usize,
            (v >> 24) as usize,
        );
        (index((v & 0xffff) as u16, e, b), (v >> 24) as usize)
    };
    // (a word is canonical if its inverse, read backwards, keeps the order)
    let next = |x: &Fc, w: u32, last: usize| -> Vec<(Fc, u32, usize, u32, usize)> {
        (0..N_TURNS)
            .filter(|&m| turn_allowed(m, last))
            .filter_map(|m| {
                let y = q.apply_ae(x, m);
                let (i, t) = chiral(&y);
                (!targets.contains(&i)).then_some((y, w << 4 | (m ^ 1) as u32, m, i, t))
            })
            .collect()
    };
    let home = q.ae(&Geo::of_cube(&Cube::solved()));
    let first = 2 * B_FACES[0];
    let mut front = vec![(q.apply_ae(&home, first), (first ^ 1) as u32, first, 0, 0)];
    for _ in 1..TL / 2 {
        front = front.iter().flat_map(|x| next(&x.0, x.1, x.2)).collect();
    }
    let mut recs: Vec<u64> = front
        .into_par_iter()
        .flat_map_iter(|x| {
            let mut level = vec![x];
            for _ in TL / 2..TL {
                level = level.iter().flat_map(|x| next(&x.0, x.1, x.2)).collect();
            }
            let mut out: Vec<u64> = level
                .iter()
                .flat_map(|&(_, w, _, i, t)| {
                    // the word as the reduced state sees it, for each of the state's indices
                    let w = map_word(q, w, t);
                    equivalents(ix, i)
                        .map(move |(j, t)| (j, map_word(q, w, t)))
                        .chain([(i, w)])
                        .map(|(i, w)| u64::from(i) << 32 | u64::from(w))
                })
                .collect();
            out.sort_unstable();
            out.dedup();
            out
        })
        .collect();
    sort_dedup(&mut recs);
    // number the half words that occur
    let split = |r: u64| [r as usize & 0xffff, r as usize >> 16 & 0xffff];
    let mut id = vec![u16::MAX; 1 << 16];
    for &r in &recs {
        for h in split(r) {
            id[h] = 0;
        }
    }
    let mut halves = vec![];
    for (h, x) in id.iter_mut().enumerate() {
        if *x == 0 {
            *x = halves.len() as u16;
            halves.push(h as u16);
        }
    }
    let mut start = Starts::new(ix);
    let mut items = Vec::with_capacity(recs.len() * 3 / 2);
    for run in recs.chunk_by(|x, y| x >> 32 == y >> 32) {
        let i = (run[0] >> 32) as u32;
        start.at(i, items.len());
        items.push(i & LOW | (run.len() as u32) << BUCKET);
        items.extend(run.iter().map(|&r| {
            let [u, v] = split(r);
            u32::from(id[u]) | u32::from(id[v]) << 16
        }));
    }
    (start.finish(items.len()), items, halves, recs.len())
}

/// The states of one distance from `S`, by index.
struct Level {
    states: Vec<u32>,
    start: Vec<u32>,
}

impl Level {
    /// `states` in order.
    fn new(ix: &AeSym, states: Vec<u32>) -> Level {
        let mut start = Starts::new(ix);
        for (at, &i) in states.iter().enumerate() {
            start.at(i, at);
        }
        Level {
            start: start.finish(states.len()),
            states,
        }
    }
    fn holds(&self, i: u32) -> bool {
        let b = (i >> BUCKET) as usize;
        self.states[self.start[b] as usize..self.start[b + 1] as usize].contains(&i)
    }
}

/// Ranges of indices that [`closer`] handles one after the other: sorting its 1.1e8 items all at
/// once would take more memory than the tables.
const PARTS: usize = 8;

/// The table of [`Closer`]: starts, items, the sets of turns and the number of states.
fn closer(
    q: &Geo,
    ix: &AeSym,
    ae: &Table2,
    steps: &Steps,
    targets: &[u32],
) -> (Vec<u32>, Vec<u16>, Vec<u16>, usize) {
    // breadth-first search from `S` over the indices of the states
    let mut prev = Level::new(ix, vec![]);
    let mut cur = Level::new(ix, targets.to_vec());
    // whether the neighbour `j` of a state of the last level `d` lies on level `d + 1`: the
    // table's distance mod 3 tells, if it holds the chirality
    let further = |j: u32, d: usize, prev: &Level, cur: &Level| {
        if ix.chiral {
            ae.get(j as usize) as usize == (d + 1) % 3
        } else {
            !cur.holds(j) && !prev.holds(j)
        }
    };
    for d in 0..TL {
        let mut next: Vec<u32> = cur
            .states
            .par_iter()
            .flat_map_iter(|&i| {
                steps
                    .neighbours(i, 0..usize::MAX)
                    .map(|(_, y)| y.i)
                    .filter(|&j| further(j, d, &prev, &cur))
                    .flat_map(|j| equivalents(ix, j).map(|x| x.0).chain([j]))
            })
            .collect();
        sort_dedup(&mut next);
        prev = std::mem::replace(&mut cur, Level::new(ix, next));
    }
    // the way back from each state of the next level, a range of indices at a time
    let size = ix.cls.rep.len() * N_ECOSET;
    let step = size.div_ceil(PARTS).next_multiple_of(1 << BUCKET);
    let mut start = Starts::new(ix);
    let mut items: Vec<u16> = vec![];
    let mut states = 0;
    // the numbered sets: each turn alone, and then the most frequent sets of the first range
    let mut codes: Vec<u16> = (0..N_TURNS).map(|m| 1 << m).collect();
    let mut number = vec![u16::MAX; 1 << 16];
    for part in 0..PARTS {
        let range = part * step..(part + 1) * step;
        let mut back: Vec<u64> = cur
            .states
            .par_iter()
            .flat_map_iter(|&i| {
                let range = &range;
                let near = (&prev, &cur);
                steps
                    .neighbours(i, range.clone())
                    .filter(move |(_, y)| further(y.i, TL, near.0, near.1))
                    .flat_map(move |(m, y)| {
                        let m = q.turn[y.t as usize & 31][m ^ 1];
                        equivalents(ix, y.i)
                            .map(move |(j, t)| (j, q.turn[t & 31][m as usize]))
                            .chain([(y.i, m)])
                    })
                    .filter(move |(j, _)| range.contains(&(*j as usize)))
                    .map(|(j, m)| u64::from(j) << 4 | u64::from(m))
            })
            .collect();
        sort_dedup(&mut back);
        let runs = || back.chunk_by(|x, y| x >> 4 == y >> 4);
        let set = |run: &[u64]| run.iter().fold(0u16, |s, &x| s | 1 << (x & 15));
        if part == 0 {
            let mut count = vec![0u32; 1 << 16];
            for run in runs() {
                count[usize::from(set(run))] += 1;
            }
            let mut sets: Vec<u16> = (1..=u16::MAX)
                .filter(|&s| s.count_ones() > 1 && count[usize::from(s)] > 0)
                .collect();
            sets.sort_by_key(|&s| (std::cmp::Reverse(count[usize::from(s)]), s));
            codes.extend(sets.into_iter().take((1 << CODE) - N_TURNS));
            codes.resize(1 << CODE, 0);
            for (c, &s) in codes.iter().enumerate().filter(|x| *x.1 != 0) {
                number[usize::from(s)] = c as u16;
            }
        }
        for run in runs() {
            let i = (run[0] >> 4) as u32;
            start.at(i, items.len());
            states += 1;
            let low = ((i & LOW) << CODE) as u16;
            let c = number[usize::from(set(run))];
            if c == u16::MAX {
                // (turn `m` alone is set number `m`)
                items.extend(run.iter().map(|&x| low | (x & 15) as u16));
            } else {
                items.push(low | c);
            }
        }
    }
    (start.finish(items.len()), items, codes, states)
}

/// The words that leave `S` and are back in it for the first time at their end, by length up to
/// `JMAX` (4 bits per turn, first turn highest; sorted), and as length 1 the A-turns, which stay
/// in `S`.
fn detours(q: &Geo, ix: &AeSym, ae: &Table2, targets: &[u32]) -> Vec<Vec<u64>> {
    struct Walk<'a> {
        q: &'a Geo,
        ix: &'a AeSym,
        ae: &'a Table2,
        targets: &'a [u32],
    }
    impl Walk<'_> {
        /// The words `w` followed by `rem` turns, from the state `x` at distance `h`.
        fn go(&self, x: &Fc, h: u8, w: u64, last: usize, rem: usize, out: &mut Vec<u64>) {
            let f = fast();
            for m in (0..N_TURNS).filter(|&m| turn_allowed(last, m)) {
                let y = self.q.apply_ae(x, m);
                let v = *self.ix.class_entry(f.a_rank(&y));
                let (g, t) = ((v >> 16 & 0xff) as usize, (v >> 24) as usize);
                let (e, b) = f.sym_e(&y, &masks(&y.e), g, t);
                let i = index((v & 0xffff) as u16, e, b);
                let w = w << 4 | m as u64;
                if self.targets.contains(&i) {
                    if rem == 1 {
                        out.push(w);
                    }
                    continue;
                }
                let h = decode(h, self.ae.get(ae_slot(self.ix, i)));
                if usize::from(h) < rem {
                    self.go(&y, h, w, m, rem - 1, out);
                }
            }
        }
    }
    let home = q.ae(&Geo::of_cube(&Cube::solved()));
    let walk = Walk { q, ix, ae, targets };
    let mut all = vec![vec![]; JMAX + 1];
    all[1] = (0..N_TURNS as u64)
        .filter(|&m| is_a_turn(m as usize))
        .collect();
    for (len, v) in all.iter_mut().enumerate().skip(2) {
        *v = (0..N_TURNS)
            .into_par_iter()
            .filter(|&m| !is_a_turn(m))
            .flat_map_iter(|m| {
                let mut out = vec![];
                // (a class-B turn from S is one move away from it)
                walk.go(&q.apply_ae(&home, m), 1, m as u64, m, len - 1, &mut out);
                out
            })
            .collect();
    }
    all
}

/// The positions of `S` in normal form by their distance to solved, up to `JMAX`. A shortest
/// solution of a position of `S` starts with an A-turn or a detour of some length `l`, so the
/// positions at distance `j` are one such step from distance `j - l` (inverses of detours are
/// detours).
fn near_levels(q: &Geo, detours: &[Vec<u64>]) -> Vec<Vec<u64>> {
    let gathers: Vec<Vec<Bce>> = detours
        .iter()
        .enumerate()
        .map(|(l, d)| {
            d.par_iter()
                .map(|&w| q.word((0..l).rev().map(|i| (w >> (4 * i) & 15) as usize)))
                .collect()
        })
        .collect();
    let mut levels = vec![vec![q.pack(&Geo::of_cube(&Cube::solved()).r)]];
    for j in 1..=JMAX {
        let mut new: Vec<u64> = (1..=j)
            .into_par_iter()
            .flat_map(|l| {
                let steps = &gathers[l];
                levels[j - l].par_iter().flat_map_iter(move |&k| {
                    let x = q.unpack(k);
                    steps.iter().map(move |w| q.pack(&x.gather(w)))
                })
            })
            .collect();
        sort_dedup(&mut new);
        new.retain(|k| levels.iter().all(|l| l.binary_search(k).is_err()));
        levels.push(new);
    }
    levels
}

//! The search through `S`, and what it proves.
//!
//! Iteration `k` finds every solution shorter than the best one that is in `S` for the first
//! time after exactly `k` moves, for both face classes ("sides": `S` of class A, and of class B
//! through the position conjugated by `SWAP_AB`): it makes every canonical word of `k` moves
//! that enters `S` with its last move, and looks the arrival's distance to solved up.
//!
//! **Proofs.** Take a solution of `L` moves, in canonical order for its side. Its position before
//! the last move is one turn from solved, so in `S` for the class of that turn. So each solution
//! enters one of the two sets `S` after at most `L - 1` moves, and once the iterations up to `k` are
//! complete there is none of at most `k + 1` moves that has not been found.
//!
//! This needs the distance of every arrival up to `L - k`, and the near set ends at [`JMAX`]. If
//! solutions of up to `best - 1` moves would need more after the first few arrivals, these
//! arrivals are few, and each is searched by itself ([`Run::resolve`]). If they are not few (a
//! position close to `S`), the rest of the proof is left to the two-phase search, which starts
//! with the best solution and the lower bound found here.
//!
//! With one move left after the arrival, most nodes can be dropped: their distance to `S` of the
//! other class is a lower bound for the moves to solved ([`Node::twin`]). When only a proof is
//! asked for, lengths are excluded one by one ([`TwoPhase::passes`]), so that the last iteration
//! is always of this kind.

use super::geo::*;
use super::tables::*;
use super::{JMAX, TL};
use crate::cube::*;
use crate::fast::*;
use crate::geometry::*;
use crate::notation::{format_moves, solution_to_physical, Frame, PhysMove};
use crate::progress::{rate, tasks, with_heartbeat, Bound, Watch};
use crate::prune::{decode, Table2};
use crate::search::{Event, Limits, Report};
use crate::sym::*;
use crate::tables::*;
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::sync::{Mutex, PoisonError};
use std::time::{Duration, Instant};

/// Nodes expanded together, and nodes looked up together in the tables of words.
const CHUNK: usize = 16;
const BATCH: usize = 64;

/// The other side's distance is used with at most this many moves after the arrival. With 1 it
/// halves the time of an iteration; with 2 it would save nothing.
const TWIN_MAX: usize = 1;

/// Iterations below this one run on the calling thread (they take less than about a
/// millisecond).
const PARALLEL_FROM: usize = 13;

/// Solutions this much longer than would improve on the best one count for a task's promise from
/// iteration `NEAR_MISS_FROM` on (before, all that the near set holds). More would need the
/// larger near sets, which do not fit in the cache.
const NEAR_MISS: usize = 2;
const NEAR_MISS_FROM: usize = 15;

/// Passes ([`TwoPhase::passes`]) start when this many iterations are complete (the first ones
/// take no time).
const PASS_FROM: usize = 13;

/// Moves split off as tasks.
const SPLIT: usize = 3;

/// Early arrivals are searched one by one only up to this many, and only if that takes at most
/// this many moves each (a few milliseconds at most).
const RESOLVE_MAX: usize = 2000;
const RESOLVE_MOVES: usize = JMAX + 3;

/// A node: its A-centre/edge state in reduced form (as it looks through the reposition `t`), and
/// the other pieces as they lie in space.
#[derive(Clone, Copy)]
struct Node {
    r: Bce,
    /// edge labels in reduced form
    e: V,
    /// turns from the root in space, 4 bits each, first turn lowest
    path: u64,
    /// index of the state
    i: u32,
    class: u16,
    bits: u8,
    t: u8,
    len: u8,
    /// last turn as the reduced form sees it (16: none)
    last: u8,
    /// distance to `S` (a lower bound if the table has no chirality)
    h: u8,
    /// distance to the other side's `S`, and the state there in reduced form; kept up only while
    /// they are used
    twin: u8,
    other: Reduced,
}

/// An A-centre/edge state in reduced form, as it looks through the reposition `t`.
#[derive(Clone, Copy)]
struct Reduced {
    e: V,
    class: u16,
    bits: u8,
    t: u8,
}

/// An evaluated child, before it is known to be a node.
#[derive(Clone, Copy)]
struct Kid {
    s: State,
    parent: u8,
    m: u8,
}

/// Buffers of one worker.
struct Buf {
    /// the nodes of each level, by moves left
    level: Vec<Vec<Node>>,
    kids: Vec<Kid>,
    /// nodes with `TL + 1` moves left that are closer to `S`
    close: Vec<Node>,
    /// words to try (node, word), and those whose arrivals may be near, with their hashes
    words: Vec<(u32, u32)>,
    hashes: Vec<(u32, u32, u64)>,
    twins: Vec<u32>,
}

/// Work done.
#[derive(Default, Clone, Copy, Debug)]
pub struct Work {
    /// children evaluated, nodes stepped closer by table and tail lists read
    pub nodes: u64,
    /// arrivals checked
    pub arrivals: u64,
}

/// The tables as the inner loops use them.
#[derive(Clone, Copy)]
struct Engine<'a> {
    hw: &'a Halfway,
    ix: &'a AeSym,
    ae: &'a Table2,
    q: &'static Geo,
    f: &'static FastTables,
    s: &'static Syms,
    tails: Tails<'a>,
    closer: Closer<'a>,
    further: Option<&'a Further>,
    /// each turn as the other side sees it
    other_turn: [u8; N_TURNS],
}

/// What the inner loops ask for: arrivals after `k` moves, checked against `near` (`None`: all
/// of them are wanted).
#[derive(Clone, Copy)]
struct Goal<'a> {
    k: usize,
    /// the other side's distance may be at most the moves left to `S` plus this
    slack: usize,
    near: Option<Near<'a>>,
}

/// Distance of an arrival that is not in the near set.
const FAR: usize = usize::MAX;

impl<'a> Engine<'a> {
    fn new(
        hw: &'a Halfway,
        further: Option<&'a Further>,
        ix: &'a AeSym,
        ae: &'a Table2,
    ) -> Engine<'a> {
        Engine {
            hw,
            ix,
            ae,
            q: geo(),
            f: fast(),
            s: syms(),
            tails: hw.tails(),
            closer: hw.closer(),
            further,
            other_turn: turn_map(&SWAP_AB),
        }
    }

    fn root(&self, x: &Full, h: u8, twin: u8) -> Node {
        let s = Steps::reduce(self.q, self.ix, &self.q.ae(x));
        Node {
            r: x.r,
            e: s.e,
            path: 0,
            i: s.i,
            class: s.class,
            bits: s.bits,
            t: s.t,
            len: 0,
            last: 16,
            h,
            twin,
            other: {
                let s = Steps::reduce(self.q, self.ix, &self.q.twin_ae(&x.r));
                Reduced {
                    e: s.e,
                    class: s.class,
                    bits: s.bits,
                    t: s.t,
                }
            },
        }
    }

    /// The node of the child `k` of `p`, `h` moves from `S`.
    #[inline(always)]
    fn node(&self, p: &Node, k: &Kid, h: u8) -> Node {
        // the turn in space, and what the child is seen through
        let m = self.q.turn_inv[p.t as usize & 31][k.m as usize & 15];
        Node {
            r: p.r.gather(&self.q.r[m as usize & 15]),
            e: k.s.e,
            path: p.path | u64::from(m) << (4 * (p.len & 15)),
            i: k.s.i,
            class: k.s.class,
            bits: k.s.bits,
            t: self.s.mul[k.s.t as usize % N_GEO][p.t as usize % N_GEO],
            len: p.len + 1,
            last: self.q.turn[k.s.t as usize & 31][k.m as usize & 15],
            h,
            twin: p.twin,
            other: p.other,
        }
    }

    /// Append the children of the nodes `ps` that are at most `rem` moves from `S` and not in it
    /// (with `rem` 0: that are in it). At most [`CHUNK`] nodes.
    #[inline(always)]
    fn expand(&self, ps: &[Node], rem: usize, kids: &mut Vec<Kid>, out: &mut Vec<Node>) -> u64 {
        let (f, st) = (self.f, &self.hw.steps);
        kids.clear();
        for (j, p) in ps.iter().enumerate() {
            let fl = st.flips(f, &p.e, p.class);
            let mut ms = ALLOWED[p.last as usize & 31];
            while ms != 0 {
                let m = ms.trailing_zeros() as usize;
                ms &= ms - 1;
                let s = st.child(f, (&p.e, p.class, p.bits), fl, m);
                prefetch_at(&self.ae.data, ae_slot(self.ix, s.i) >> 5);
                kids.push(Kid {
                    s,
                    parent: j as u8,
                    m: m as u8,
                });
            }
        }
        for k in kids.iter() {
            let p = &ps[k.parent as usize];
            let h = decode(p.h, self.ae.get(ae_slot(self.ix, k.s.i)));
            if h as usize > rem || (h == 0 && self.hw.in_s(k.s.i)) != (rem == 0) {
                continue;
            }
            out.push(self.node(p, k, h));
        }
        kids.len() as u64
    }

    /// Append the children one move closer to `S` of nodes `TL + 1` moves from it. (Nodes
    /// further away, where the table has no chirality to tell, have none.)
    /// The nodes that are closer already are left to `close`.
    fn step_closer(&self, ps: &[Node], close: &mut Vec<Node>, out: &mut Vec<Node>) {
        let (f, st) = (self.f, &self.hw.steps);
        for p in ps {
            self.closer.prefetch_start(p.i);
        }
        for ps in ps.chunks(BATCH) {
            for p in ps {
                self.closer.prefetch_items(p.i);
            }
            for p in ps {
                if p.h as usize != TL + 1 {
                    close.push(*p);
                    continue;
                }
                let mut ms = self.closer.turns(p.i) & ALLOWED[p.last as usize & 31];
                if ms == 0 {
                    continue;
                }
                let fl = st.flips(f, &p.e, p.class);
                while ms != 0 {
                    let m = ms.trailing_zeros() as usize;
                    ms &= ms - 1;
                    let k = Kid {
                        s: st.child(f, (&p.e, p.class, p.bits), fl, m),
                        parent: 0,
                        m: m as u8,
                    };
                    out.push(self.node(p, &k, TL as u8));
                }
            }
        }
    }

    /// [`Self::step_closer`] for nodes `TL + 2` moves from `S`.
    fn step_further(&self, fu: &Further, ps: &[Node], close: &mut Vec<Node>, out: &mut Vec<Node>) {
        let (f, st) = (self.f, &self.hw.steps);
        for p in ps {
            fu.prefetch_count(self.ae, p.i);
        }
        let mut at = [0usize; BATCH];
        for ps in ps.chunks(BATCH) {
            for (a, p) in at.iter_mut().zip(ps) {
                if p.h as usize == TL + 2 {
                    *a = fu.find(self.ae, p.i);
                }
            }
            for (&a, p) in at.iter().zip(ps) {
                let ms = if p.h as usize == TL + 2 {
                    fu.turns(a)
                } else {
                    0
                };
                if ms == 0 {
                    close.push(*p);
                    continue;
                }
                let mut ms = ms & ALLOWED[p.last as usize & 31];
                if ms == 0 {
                    continue;
                }
                let fl = st.flips(f, &p.e, p.class);
                while ms != 0 {
                    let m = ms.trailing_zeros() as usize;
                    ms &= ms - 1;
                    let k = Kid {
                        s: st.child(f, (&p.e, p.class, p.bits), fl, m),
                        parent: 0,
                        m: m as u8,
                    };
                    out.push(self.node(p, &k, TL as u8 + 1));
                }
            }
        }
    }

    /// Update the other side's distances of the nodes `ns[from..]` from their parents', and drop
    /// the nodes where it is more than `lim`.
    fn twins(&self, ns: &mut Vec<Node>, from: usize, lim: usize, idx: &mut Vec<u32>) {
        let (f, st) = (self.f, &self.hw.steps);
        idx.clear();
        for n in &mut ns[from..] {
            // the last turn, as the other side's reduced form sees it
            let m = self.other_turn[(n.path >> (4 * (n.len.wrapping_sub(1) & 15))) as usize & 15];
            let o = n.other;
            let m = self.q.turn[o.t as usize & 31][m as usize & 15] as usize;
            let s = st.child(f, (&o.e, o.class, o.bits), st.flips(f, &o.e, o.class), m);
            n.other = Reduced {
                e: s.e,
                class: s.class,
                bits: s.bits,
                t: self.s.mul[s.t as usize % N_GEO][o.t as usize % N_GEO],
            };
            prefetch_at(&self.ae.data, ae_slot(self.ix, s.i) >> 5);
            idx.push(s.i);
        }
        let mut k = from;
        for (j, &i) in idx.iter().enumerate() {
            let mut n = ns[from + j];
            n.twin = decode(n.twin, self.ae.get(ae_slot(self.ix, i)));
            ns[k] = n;
            k += usize::from(n.twin as usize <= lim);
        }
        ns.truncate(k);
    }

    /// Follow all words into `S` from the nodes `ns`, `TL` moves before it, and report the
    /// arrivals: `hit(node, word, distance)`.
    #[inline(always)]
    fn arrive(
        &self,
        ns: &[Node],
        near: Option<Near>,
        buf: &mut Buf,
        w: &mut Work,
        hit: &mut impl FnMut(&Node, Option<u32>, usize),
    ) {
        let half = &self.hw.half[..];
        let halves = self.hw.halves();
        for n in ns {
            self.tails.prefetch_start(n.i);
        }
        let mut xs = [Bce::ZERO; BATCH];
        for ns in ns.chunks(BATCH) {
            for (x, n) in xs.iter_mut().zip(ns) {
                self.tails.prefetch_items(n.i);
                // the pieces as the reduced form sees them (relabelled too, by any symmetry of
                // the same kind: distances do not depend on it)
                *x = self.q.sym(&n.r, n.t as usize, n.t as usize);
            }
            buf.words.clear();
            for (i, n) in ns.iter().enumerate() {
                let ok = ALLOWED[n.last as usize & 31];
                let words = self.tails.words(n.i);
                // (whether a word may follow the last turn is a coin flip: no branch)
                let mut k = buf.words.len();
                buf.words.resize(k + words.len(), (0, 0));
                for &it in words {
                    let u = it as usize & 0xffff;
                    prefetch_at(half, u);
                    buf.words[k] = (i as u32, it);
                    k += usize::from(ok >> (halves[u] & 15) & 1);
                }
                buf.words.truncate(k);
            }
            w.nodes += ns.len() as u64;
            w.arrivals += buf.words.len() as u64;
            let Some(near) = &near else {
                for &(i, it) in &buf.words {
                    hit(&ns[i as usize], Some(it), FAR);
                }
                continue;
            };
            buf.hashes.clear();
            for &(i, it) in &buf.words {
                let x = &xs[i as usize % BATCH];
                let (u, v) = (&half[it as usize & 0xffff], &half[it as usize >> 16]);
                let b = shuffle(&shuffle(&x.b, &u.b), &v.b);
                let c = shuffle(&shuffle(&x.c, &u.c), &v.c);
                if near.has_pairs(self.q.pairs(&b, &c)) {
                    let e = shuffle(&shuffle(&x.e, &u.e), &v.e);
                    let h = self.q.hash(&Bce { b, c, e });
                    near.prefetch(h);
                    buf.hashes.push((i, it, h));
                }
            }
            for &(i, it, h) in &buf.hashes {
                if let Some(d) = near.get(h) {
                    hit(&ns[i as usize], Some(it), d);
                }
            }
        }
    }

    /// Search below the nodes `ns`, all of the same length, for the arrivals of `goal`, which is
    /// asked for again and again: `None` stops the search.
    fn wave<const TWIN: bool>(
        &self,
        ns: &[Node],
        goal: &impl Fn() -> Option<Goal<'a>>,
        buf: &mut Buf,
        w: &mut Work,
        hit: &mut impl FnMut(&Node, Option<u32>, usize),
    ) {
        let (Some(first), Some(g)) = (ns.first(), goal()) else {
            return;
        };
        let rem = g.k - first.len as usize;
        if rem == TL {
            self.arrive(ns, g.near, buf, w, hit);
            return;
        }
        if rem == 0 {
            w.arrivals += ns.len() as u64;
            for n in ns {
                let d = (g.near.as_ref()).map_or(Some(FAR), |t| t.get(self.q.hash(&n.r)));
                if let Some(d) = d {
                    hit(n, None, d);
                }
            }
            return;
        }
        let left = rem - 1;
        let further = self.further.filter(|_| rem == TL + 2);
        let by_table = rem == TL + 1 || further.is_some();
        // the next level is looked up many nodes at a time: collect as many
        let collect = left <= TL + 1 || (left == TL + 2 && self.further.is_some());
        let mut next = std::mem::take(&mut buf.level[rem]);
        next.clear();
        for ps in ns.chunks(if by_table { BATCH } else { CHUNK }) {
            let from = next.len();
            if by_table {
                let mut close = std::mem::take(&mut buf.close);
                close.clear();
                match further {
                    Some(fu) => self.step_further(fu, ps, &mut close, &mut next),
                    None => self.step_closer(ps, &mut close, &mut next),
                }
                w.nodes += (ps.len() - close.len()) as u64;
                for ps in close.chunks(CHUNK) {
                    w.nodes += self.expand(ps, left, &mut buf.kids, &mut next);
                }
                buf.close = close;
            } else {
                w.nodes += self.expand(ps, left, &mut buf.kids, &mut next);
            }
            if TWIN {
                self.twins(&mut next, from, left + g.slack, &mut buf.twins);
            }
            if !collect || next.len() >= BATCH {
                self.wave::<TWIN>(&next, goal, buf, w, hit);
                next.clear();
            }
        }
        self.wave::<TWIN>(&next, goal, buf, w, hit);
        buf.level[rem] = next;
    }

    /// The turns of a node and of a word that follows it.
    fn turns(&self, n: &Node, word: Option<u32>) -> Vec<u8> {
        let mut out: Vec<u8> = (0..n.len).map(|i| (n.path >> (4 * i) & 15) as u8).collect();
        if let Some(it) = word {
            let back = &self.q.turn_inv[n.t as usize & 31];
            for h in [it as usize & 0xffff, it as usize >> 16] {
                let w = self.hw.halves()[h];
                out.extend((0..TL / 2).map(|i| back[usize::from(w >> (4 * i) & 15)]));
            }
        }
        out
    }
}

impl Buf {
    fn new(k: usize) -> Buf {
        Buf {
            level: vec![vec![]; k + 1],
            kids: vec![],
            close: vec![],
            words: vec![],
            hashes: vec![],
            twins: vec![],
        }
    }
}

/// Weight of a solution of `len` moves in the promise of its task.
fn weight(len: usize) -> f32 {
    0.25f32.powi(i32::try_from(len).unwrap_or(i32::MAX).saturating_sub(20))
}

/// How the search ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum End {
    /// the best solution is proven optimal
    Optimal,
    /// a stopping rule ended the search
    Stopped,
    /// the two-phase search has to go on
    Open,
}

/// What the search found, for the caller or for the two-phase search to go on from.
#[derive(Clone, Debug)]
pub struct Found {
    pub end: End,
    pub solution: Option<Vec<PhysMove>>,
    pub events: Vec<Event>,
    pub nodes: u64,
    /// arrivals in `S` looked up
    pub arrivals: u64,
    /// solutions found (of any length)
    pub solutions: u64,
    /// no solution has fewer moves
    pub lower: usize,
}

/// One solve.
struct Run<'a, 'w> {
    en: Engine<'a>,
    roots: [Full; 2],
    /// turns of each side in the frame of side 0
    side_turns: [[u8; N_TURNS]; 2],
    frame: Frame,
    /// print wide turns (`--moves wide`)
    wide: bool,
    limits: &'w Limits,
    report: Report,
    watch: &'w Watch<'w>,
    start: Instant,
    stop: &'w AtomicBool,
    best: AtomicUsize,
    found: Mutex<(Option<Vec<PhysMove>>, Vec<Event>)>,
    solutions: AtomicU64,
    nodes: AtomicU64,
    arrivals: AtomicU64,
    /// a solution of at most this many moves is optimal
    proof_len: AtomicUsize,
    proven: AtomicBool,
}

impl Run<'_, '_> {
    /// Whether to stop (a stopping rule, or another search).
    fn stopped(&self) -> bool {
        if self.stop.load(Relaxed) {
            return true;
        }
        let up = |t: Option<Duration>| t.is_some_and(|t| self.start.elapsed() >= t);
        if up(self.limits.time) || up(self.limits.cancel_after) {
            self.stop.store(true, Relaxed);
            return true;
        }
        false
    }

    /// Keep a solution if it is the best so far.
    fn solution(&self, mut phys: Vec<PhysMove>) {
        let len = phys.len();
        let mut g = self.found.lock().unwrap_or_else(PoisonError::into_inner);
        if len >= self.best.load(Relaxed) {
            return;
        }
        if self.wide {
            // the same moves as wide turns of the back faces, as the two-phase search prints
            let mut fr = self.frame;
            let internal: Vec<usize> = phys
                .iter()
                .map(|&p| {
                    let (m, f) = fr.to_internal(p);
                    fr = f;
                    m
                })
                .collect();
            phys = solution_to_physical(self.frame, &internal, true);
        }
        let time = self.start.elapsed().as_secs_f64();
        if self.report == Report::Improvements {
            println!("{time:>9.3}s  {len:>2}  {}", format_moves(&phys));
        }
        self.watch.bound(Bound::Upper(&phys));
        self.watch.line(format_args!("best {len} moves"));
        g.0 = Some(phys);
        g.1.push(Event { time, length: len });
        self.best.store(len, Relaxed);
        if len <= self.proof_len.load(Relaxed) {
            self.proven.store(true, Relaxed);
            self.stop.store(true, Relaxed);
        }
        if self.limits.max_length.is_some_and(|l| len <= l) {
            self.stop.store(true, Relaxed);
        }
    }

    /// The turns of side `side` as physical moves.
    fn physical(&self, side: usize, turns: &[u8]) -> Vec<PhysMove> {
        turns
            .iter()
            .map(|&m| {
                let m = self.side_turns[side & 1][m as usize & 15] as usize;
                PhysMove::face(self.frame.physical_face(m >> 1), m & 1 == 0)
            })
            .collect()
    }

    /// An arrival of side `side` after `k` moves, `d` moves from solved by the near set.
    fn arrival(&self, side: usize, n: &Node, word: Option<u32>, k: usize, d: usize) {
        if k + d >= self.best.load(Relaxed) {
            return;
        }
        let root = &self.roots[side & 1];
        let mut turns = self.en.turns(n, word);
        let x = self.en.q.apply_all(root, &turns);
        // (a tag of the near set can belong to another position: then there is no such rest)
        if self.en.hw.finish(&x.r, d, &mut turns) && solves(root, &turns) {
            self.solutions.fetch_add(1, Relaxed);
            self.solution(self.physical(side, &turns));
        }
    }

    /// The tasks of iteration `k`: the nodes `split` moves from the roots.
    fn tasks(&self, roots: &[Node; 2], k: usize, split: usize) -> Vec<(usize, Node)> {
        let mut out = vec![];
        let (mut kids, mut twins) = (vec![], vec![]);
        for (side, n) in roots.iter().enumerate() {
            if n.h as usize > k {
                continue;
            }
            let mut front = vec![*n];
            for d in 1..=split {
                let mut next = vec![];
                for ps in front.chunks(CHUNK) {
                    let from = next.len();
                    let n = self.en.expand(ps, k - d, &mut kids, &mut next);
                    self.nodes.fetch_add(n, Relaxed);
                    self.en.twins(&mut next, from, usize::MAX, &mut twins);
                }
                front = next;
            }
            out.extend(front.into_iter().map(|n| (side, n)));
        }
        out
    }

    /// Iteration `k` over `tasks`, for arrivals at most `cap` moves from solved; `next` counts the
    /// tasks started. Returns how promising each
    /// task turned out: the weights of its arrivals within reach of the near set.
    fn iterate(
        &self,
        tasks: &[(usize, Node)],
        next: &AtomicUsize,
        k: usize,
        cap: usize,
        threads: usize,
    ) -> Vec<AtomicU32> {
        let promise: Vec<AtomicU32> = tasks.iter().map(|_| AtomicU32::new(0)).collect();
        let worker = || {
            let mut buf = Buf::new(k);
            loop {
                let i = next.fetch_add(1, Relaxed);
                let Some(&(side, n)) = tasks.get(i) else {
                    break;
                };
                let mut sum = 0f32;
                if self.stopped() {
                    break;
                }
                // arrivals somewhat too far from solved to beat the best solution are looked up
                // as well, for `promise`: all of them while that costs nothing
                let beyond = if k < NEAR_MISS_FROM { JMAX } else { NEAR_MISS };
                // moves that may remain after the arrival to beat the best solution
                let left = || self.best.load(Relaxed).saturating_sub(k + 1).min(cap);
                let slack = left();
                let goal = || {
                    if self.stopped() || left() == 0 {
                        return None;
                    }
                    Some(Goal {
                        k,
                        slack,
                        near: Some(self.en.hw.near(left().saturating_add(beyond))),
                    })
                };
                let mut w = Work::default();
                let mut hit = |n: &Node, word: Option<u32>, d: usize| {
                    sum += weight(k + d);
                    self.arrival(side, n, word, k, d);
                };
                let ns = std::slice::from_ref(&n);
                if slack <= TWIN_MAX {
                    self.en.wave::<true>(ns, &goal, &mut buf, &mut w, &mut hit);
                } else {
                    self.en.wave::<false>(ns, &goal, &mut buf, &mut w, &mut hit);
                }
                self.nodes.fetch_add(w.nodes, Relaxed);
                self.arrivals.fetch_add(w.arrivals, Relaxed);
                promise[i].store(sum.to_bits(), Relaxed);
            }
        };
        if threads == 1 || tasks.len() == 1 {
            worker();
        } else {
            rayon::scope(|s| {
                for _ in 0..threads.min(tasks.len()) {
                    s.spawn(|_| worker());
                }
            });
        }
        promise
    }

    /// The arrivals after `k` moves that are not in the near set, as words of side 0's turns: at
    /// most `max`, or `None` if there are more.
    fn far_arrivals(&self, roots: &[Node; 2], k: usize, max: usize) -> Option<Vec<Vec<u8>>> {
        let mut out: Vec<Vec<u8>> = vec![];
        let near = self.en.hw.near(JMAX);
        for (side, n) in roots.iter().enumerate() {
            if n.h as usize > k {
                continue;
            }
            let full = std::cell::Cell::new(false);
            let goal = || {
                (!full.get() && !self.stopped()).then_some(Goal {
                    k,
                    slack: usize::MAX / 2,
                    near: None,
                })
            };
            let mut hit = |n: &Node, word: Option<u32>, _| {
                let turns = self.en.turns(n, word);
                let x = self.en.q.apply_all(&self.roots[side], &turns);
                if near.get(self.en.q.hash(&x.r)).is_none() {
                    let map = &self.side_turns[side];
                    out.push(turns.iter().map(|&m| map[m as usize & 15]).collect());
                    full.set(out.len() > max);
                }
            };
            let mut w = Work::default();
            self.en.wave::<false>(
                std::slice::from_ref(n),
                &goal,
                &mut Buf::new(k),
                &mut w,
                &mut hit,
            );
            self.nodes.fetch_add(w.nodes, Relaxed);
            if full.get() {
                return None;
            }
        }
        Some(out)
    }

    /// Make sure that no solution of at most `upto` moves, if shorter than the best, goes through
    /// an arrival after `k` moves that is not in the near set, by searching from each of them
    /// (which may find one). `false` if there are too many or they need too long a search; nothing
    /// is claimed after a stop.
    fn resolve(&self, roots: &[Node; 2], k: usize, upto: usize, cube: &Cube, rest: &Rest) -> bool {
        let left = |best: usize| upto.min(best - 1).saturating_sub(k);
        if left(self.best.load(Relaxed)) > RESOLVE_MOVES {
            return false;
        }
        let Some(words) = self.far_arrivals(roots, k, RESOLVE_MAX) else {
            return false;
        };
        for w in words {
            let max = left(self.best.load(Relaxed));
            if max <= JMAX || self.stopped() {
                break;
            }
            let (mut c, mut fr) = (*cube, self.frame);
            let mut phys = self.physical(0, &w);
            for &p in &phys {
                let (m, f) = fr.to_internal(p);
                c = c.apply(m);
                fr = f;
            }
            if let Some(rest) = rest(c, fr, max) {
                if rest.len() <= max {
                    phys.extend(rest);
                    self.solutions.fetch_add(1, Relaxed);
                    self.solution(phys);
                }
            }
        }
        true
    }
}

/// The symmetries of a position, as maps of the turns: a word `w` leads from the position to
/// one that looks, recoloured, as the position after `map(w)` turned or mirrored, so both have
/// the same distance to solved. The flag tells whether the symmetry exchanges the face classes.
/// The identity comes first.
fn symmetries(cube: &Cube) -> Vec<([u8; N_TURNS], bool)> {
    let sm = &defs().sm;
    let st = cube.to_stickers();
    let mats = syms().mats.iter().copied();
    let all = mats.clone().chain(mats.map(|m| mat_mul(&SWAP_AB, &m)));
    all.enumerate()
        .filter_map(|(i, mat)| {
            // the stickers moved by the symmetry must be the position's, up to a renaming of
            // the colours
            let perm = sm.whole(&mat);
            let mut name = [u8::MAX; 8];
            let mut used = 0u8;
            for (s, &to) in perm.iter().enumerate() {
                let (from, to) = (st[s] as usize & 7, st[to]);
                if name[from] == u8::MAX && used >> to & 1 == 0 {
                    name[from] = to;
                    used |= 1 << to;
                } else if name[from] != to {
                    return None;
                }
            }
            Some((turn_map(&mat), i >= N_GEO))
        })
        .collect()
}

/// Keep one task of each class of tasks that the symmetries `sy` of the position map to each
/// other. Every symmetry maps canonical words to canonical words of the same length (of the
/// other side, if it exchanges the classes), and the nodes and arrivals below a word to those
/// below its image, at the same distances.
fn one_per_class(
    tasks: &mut Vec<(usize, Node)>,
    sy: &[([u8; N_TURNS], bool)],
    side_turns: &[[u8; N_TURNS]; 2],
) {
    let key = |side: usize, w: &[u8]| (w.iter()).fold(side as u64, |k, &m| k << 4 | u64::from(m));
    tasks.retain(|&(side, n)| {
        let w: Vec<u8> = (0..n.len)
            .map(|i| side_turns[side][(n.path >> (4 * i) & 15) as usize])
            .collect();
        let own = key(side, &w);
        sy.iter().all(|(map, swap)| {
            let w: Vec<u8> = w.iter().map(|&m| map[m as usize & 15]).collect();
            own <= key(side ^ usize::from(*swap), &w)
        })
    });
}

/// `rest(cube, frame, max)`: a solution of at most `max` moves of `cube` (in physical frame
/// `frame`), if there is one.
type Rest<'a> = dyn Fn(Cube, Frame, usize) -> Option<Vec<PhysMove>> + 'a;

/// The two-phase search, for what it does better or alone.
pub struct TwoPhase<'a> {
    pub rest: &'a Rest<'a>,
    /// only a proof is asked for: exclude one length after the other
    pub passes: bool,
}

/// Solve `cube` (in physical frame `frame`) through `S`, as `crate::search::solve_watched` with
/// face turns, any final orientation and no count of solutions. `h` holds the distances to `S`
/// of the two sides.
pub fn solve(
    hw: &Halfway,
    further: Option<&Further>,
    ix: &AeSym,
    ae: &Table2,
    cube: &Cube,
    h: [u8; 2],
    frame: Frame,
    wide: bool,
    limits: &Limits,
    report: Report,
    watch: &Watch,
    start: Instant,
    two_phase: &TwoPhase,
) -> Found {
    let own_stop = AtomicBool::new(false);
    let twin = cube.conjugate(&SWAP_AB).unwrap_or(*cube);
    let back = turn_map(&transpose(&SWAP_AB));
    let run = Run {
        en: Engine::new(hw, further, ix, ae),
        roots: [Geo::of_cube(cube), Geo::of_cube(&twin)],
        side_turns: [std::array::from_fn(|m| m as u8), back],
        frame,
        wide,
        limits,
        report,
        watch,
        start,
        stop: watch.stop.unwrap_or(&own_stop),
        best: AtomicUsize::new(usize::MAX),
        found: Mutex::new((None, vec![])),
        solutions: AtomicU64::new(0),
        nodes: AtomicU64::new(0),
        arrivals: AtomicU64::new(0),
        proof_len: AtomicUsize::new(0),
        proven: AtomicBool::new(false),
    };
    let (end, lower) = drive(&run, cube, h, two_phase);
    let best = run.best.load(Relaxed);
    let lower = if end == End::Optimal {
        best
    } else {
        lower.min(best)
    };
    let (solution, events) = run
        .found
        .into_inner()
        .unwrap_or_else(PoisonError::into_inner);
    Found {
        end,
        solution,
        events,
        nodes: run.nodes.into_inner(),
        arrivals: run.arrivals.into_inner(),
        solutions: run.solutions.into_inner(),
        lower,
    }
}

/// The iterations: how the search ended, and the lower bound proven.
fn drive(run: &Run, cube: &Cube, h: [u8; 2], two_phase: &TwoPhase) -> (End, usize) {
    let (watch, limits) = (run.watch, run.limits);
    let roots = [
        run.en.root(&run.roots[0], h[0], h[1]),
        run.en.root(&run.roots[1], h[1], h[0]),
    ];
    let debug = std::env::var_os("FTO_DEBUG").is_some();
    let first = usize::from(h[0].min(h[1]));
    let mut lower = first;
    let mut said = 0;
    let mut say = |lb: usize| {
        if lb > said {
            said = lb;
            watch.bound(Bound::Lower(lb));
        }
    };
    say(lower);
    // A position in S itself: a near one is solved at once (its distance is exact), and the
    // others are the two-phase search's (all words from it start in S, so no iteration here
    // would mean anything).
    if let Some(side) = (0..2).find(|&s| h[s] == 0 && run.en.hw.in_s(roots[s].i)) {
        if let Some(d) = run.en.hw.distance(&run.roots[side]) {
            run.arrival(side, &roots[side], None, 0, d);
        }
        if run.best.load(Relaxed) < usize::MAX {
            return (End::Optimal, lower);
        }
        return (End::Open, lower);
    }
    let threads = rayon::current_num_threads();
    let sy = symmetries(cube);
    // iterations with arrivals, and the length up to which solutions through them are found
    let mut open: Vec<(usize, usize)> = vec![];
    let mut prev_dt = None;
    // How promising each task (side, path) was in the iterations so far. A subtree with solutions
    // that are only a little too long is a good place to look for a shorter one: the mean best
    // length after 3 s on one thread fell from 21.85 to 21.68 moves (40 random positions).
    let mut promise: HashMap<(usize, u64), f32> = HashMap::new();
    // The iterations complete for all distances of the arrivals from solved, and for 1 alone: all
    // below these numbers.
    let (mut full, mut one) = (first, first);
    loop {
        // all solutions of at most this many moves are found (but for the open arrivals)
        let excluded = one.min(full + 1);
        let best = run.best.load(Relaxed);
        // The next iteration. Every one in full gives the best solutions early. For a proof
        // alone, the lengths are excluded one by one instead: for length `t`, iteration `t - 1`
        // needs only arrivals 1 move from solved, which takes half the time.
        let t = excluded + 1;
        let passes = two_phase.passes && full >= PASS_FROM;
        let (k, cap) = if !passes || full + 1 < t {
            (full, usize::MAX)
        } else {
            (one, 1)
        };
        // Before the iterations that are most of a proof: deal with the early arrivals that the
        // near set does not decide.
        let upto = if passes {
            t.min(best - 1)
        } else if best <= k + 1 + TWIN_MAX + 1 {
            best - 1
        } else {
            0
        };
        for (j, decided) in open.iter_mut().filter(|x| x.1 < upto) {
            if !run.resolve(&roots, *j, upto, cube, two_phase.rest) {
                return (End::Open, lower);
            }
            if run.stopped() {
                return (ended(run), lower);
            }
            *decided = upto;
        }
        let decided = open.iter().map(|x| x.1).min().unwrap_or(usize::MAX);
        lower = lower.max(excluded.min(decided) + 1);
        let best = run.best.load(Relaxed);
        say(lower.min(best));
        // no solution has fewer moves than these
        let known = limits
            .lower_bound
            .into_iter()
            .chain(watch.lower.map(|l| l.load(Relaxed)))
            .fold(lower, usize::max);
        if best <= known {
            return (End::Optimal, lower);
        }
        run.proof_len.store(known, Relaxed);
        let t0 = run.start.elapsed().as_secs_f64();
        let mut tasks_k = run.tasks(&roots, k, SPLIT.min(k.saturating_sub(TL + 1)));
        if sy.len() > 1 {
            one_per_class(&mut tasks_k, &sy, &run.side_turns);
        }
        let of = |x: &(usize, Node)| promise.get(&(x.0, x.1.path)).copied().unwrap_or(0.0);
        tasks_k.sort_by(|x, y| of(y).total_cmp(&of(x)));
        let next = AtomicUsize::new(0);
        let before = (run.nodes.load(Relaxed), run.arrivals.load(Relaxed));
        let beat = || {
            format!(
                "arrivals after {k} moves: {}/{} tasks started in {:.1} s",
                next.load(Relaxed).min(tasks_k.len()),
                tasks_k.len(),
                run.start.elapsed().as_secs_f64() - t0
            )
        };
        with_heartbeat(watch.progress, prev_dt, beat, || {
            let threads = if k < PARALLEL_FROM { 1 } else { threads };
            let p = run.iterate(&tasks_k, &next, k, cap, threads);
            for (t, p) in tasks_k.iter().zip(p) {
                let p = f32::from_bits(p.into_inner());
                if p > 0.0 {
                    *promise.entry((t.0, t.1.path)).or_insert(0.0) += p;
                }
            }
        });
        let dt = run.start.elapsed().as_secs_f64() - t0;
        prev_dt = Some(dt);
        let nodes = run.nodes.load(Relaxed) - before.0;
        let arrivals = run.arrivals.load(Relaxed) - before.1;
        let complete = !run.stop.load(Relaxed);
        if complete {
            one = one.max(k + 1);
            if cap > 1 {
                full = k + 1;
                if arrivals > 0 {
                    open.push((k, k + JMAX));
                }
            }
        }
        let best = run.best.load(Relaxed);
        let line = || {
            format!(
                "arrivals after {k} moves{} {} in {dt:.3} s: {:.3e} arrivals, {:.3e} nodes ({}, {}); \
                 best {}, lower bound {} before",
                if cap > 1 { "" } else { ", 1 from solved," },
                if complete { "done" } else { "stopped" },
                arrivals as f64,
                nodes as f64,
                rate(nodes, dt),
                tasks(tasks_k.len()),
                if best == usize::MAX {
                    "-".into()
                } else {
                    best.to_string()
                },
                lower.min(best),
            )
        };
        if watch.progress.is_some() {
            watch.line(line());
        }
        if debug {
            eprintln!("  {}", line());
        }
        if !complete || run.stopped() {
            return (ended(run), lower);
        }
    }
}

/// How a search ended that was told to stop.
fn ended(run: &Run) -> End {
    if run.proven.load(Relaxed) {
        End::Optimal
    } else {
        End::Stopped
    }
}

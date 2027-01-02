//! The puzzle in space: positions as label vectors, moved by the 16 turns of the eight faces and
//! by the symmetries of the octahedron.

use crate::coord::*;
use crate::cube::*;
use crate::fast::*;
use crate::geometry::*;
use crate::sym::*;
use std::sync::OnceLock;

/// Labels in lanes 0..12.
pub type V = [u8; 16];

/// Turns `2 * face + dir` (`dir` 0 = clockwise).
pub const N_TURNS: usize = 16;

/// Whether a turn is of a class-A face (0, 3, 5, 6: an even number of set bits).
pub const fn is_a_turn(m: usize) -> bool {
    (m >> 1).count_ones() & 1 == 0
}

/// Canonical order: the turns that may follow `last` (`>= 16`: none before). Never the same face
/// again, and of two opposite faces (they commute, and are in different classes) the class-A
/// face first. Every class-preserving symmetry keeps this rule.
pub const fn turn_allowed(last: usize, m: usize) -> bool {
    if last >= N_TURNS {
        return true;
    }
    let (f, l) = (m >> 1, last >> 1);
    f != l && (f != 7 - l || is_a_turn(last))
}

/// [`turn_allowed`] as bit masks over the turns, by last turn (16 and more: none before).
pub const ALLOWED: [u16; 32] = {
    let mut a = [0u16; 32];
    let mut l = 0;
    while l < 32 {
        let mut m = 0;
        while m < N_TURNS {
            if turn_allowed(l, m) {
                a[l] |= 1 << m;
            }
            m += 1;
        }
        l += 1;
    }
    a
};

/// A position.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C, align(16))]
pub struct Full {
    /// colour (class index) of each A-centre slot
    pub a: V,
    /// the other pieces
    pub r: Bce,
}

/// B-centres, corners and edges of a position, or the gathers of a word on them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C, align(16))]
pub struct Bce {
    /// colour (class index) of each B-centre slot; slot `i` is the centre next to slot `i` of `c`
    pub b: V,
    /// home slot of the B-face corner sticker in each slot (slot = vertex + 6 * which of its
    /// two)
    pub c: V,
    /// edge piece on each edge position
    pub e: V,
}

impl Bce {
    pub const ZERO: Bce = Bce {
        b: [0; 16],
        c: [0; 16],
        e: [0; 16],
    };

    /// The position after the word with gathers `w`.
    #[must_use]
    #[inline(always)]
    pub fn gather(&self, w: &Bce) -> Bce {
        Bce {
            b: shuffle(&self.b, &w.b),
            c: shuffle(&self.c, &w.c),
            e: shuffle(&self.e, &w.e),
        }
    }
}

/// The turns and symmetries on label vectors.
pub struct Geo {
    pub a: [V; N_TURNS],
    pub r: [Bce; N_TURNS],
    /// chirality flips: bit `m` of `flip[mask]` = turn `m` flips a triple on these positions
    flip: Box<[u16; 4096]>,
    /// class-preserving symmetries (padded to 32): relabelling maps and position gathers
    relabel: [Bce; 32],
    pub repos: [Bce; 32],
    /// image of each turn under each symmetry, and under its inverse
    pub turn: [[u8; N_TURNS]; 32],
    pub turn_inv: [[u8; N_TURNS]; 32],
    /// B-face (class index) of each corner sticker slot, so the colour of each corner sticker
    corner_face: V,
    /// A-triple of each edge piece
    atri: V,
    /// gather of one edge position per A-face into lanes 0..4
    esel: V,
    /// the rotation whose relabelling brings a position of `S` to normal form (A-centres home),
    /// by the pieces on the first two positions of `esel`
    norm: [[u8; 16]; 16],
    /// `cycle[r][x]`: the edge `r` places after edge `x` around its A-face
    cycle: [V; 3],
    /// a position's A-centre/edge part seen through `SWAP_AB`: gathers and maps
    twin_a: (V, V),
    twin_e: (V, V),
    triples: [[u8; 3]; 4],
}

/// The identity gather (lanes 12..16 empty).
const ID: V = {
    let mut v = [0x80u8; 16];
    let mut i = 0;
    while i < 12 {
        v[i] = i as u8;
        i += 1;
    }
    v
};

impl Geo {
    fn new() -> Geo {
        let d = defs();
        let sm = &d.sm;
        let s = syms();
        // the sticker slots of each part (corners by their B-face stickers, edges by their
        // A-face ones); a turn or class-preserving symmetry permutes each part's
        let cslot: [usize; 12] = std::array::from_fn(|i| d.corner_slots[i % 6][1 + 2 * (i / 6)]);
        let eslot: [usize; 12] = std::array::from_fn(|e| d.edge_slots[e][0]);
        let bslot = centre_slots();
        let slots = [&d.a_pos, &bslot, &cslot, &eslot];
        let find = |k: usize, st: usize| slots[k].iter().position(|&x| x == st).unwrap_or(0) as u8;
        let mut a = [[0u8; 16]; N_TURNS];
        let mut r = [Bce::ZERO; N_TURNS];
        let mut flip = Box::new([0u16; 4096]);
        for m in 0..N_TURNS {
            let perm = sm.face_turn(m >> 1, m & 1 == 0);
            let mut src = [0usize; 72];
            for (i, &p) in perm.iter().enumerate() {
                src[p] = i;
            }
            let gather = |k: usize| {
                let mut v = [0x80u8; 16];
                for i in 0..12 {
                    v[i] = find(k, src[slots[k][i]]);
                }
                v
            };
            a[m] = gather(0);
            r[m] = Bce {
                b: gather(1),
                c: gather(2),
                e: gather(3),
            };
            let flips = triple_flips(&r[m].e);
            for (w, f) in flip.iter_mut().zip(flips.iter()) {
                *w |= u16::from(*f) << m;
            }
        }
        let empty = Bce {
            b: [0x80; 16],
            c: [0x80; 16],
            e: [0x80; 16],
        };
        let mut relabel = [Bce::ZERO; 32];
        let mut repos = [empty; 32];
        let mut turn = [[0u8; N_TURNS]; 32];
        let mut turn_inv = [[0u8; N_TURNS]; 32];
        for (t, mat) in s.mats.iter().enumerate() {
            relabel[t].b[..4].copy_from_slice(&s.b_col[t]);
            relabel[t].e[..12].copy_from_slice(&s.e_piece[t]);
            for p in 0..12u8 {
                let i = p as usize;
                let q = find(2, sm.index_of(mat_vec(mat, sm.st[cslot[i]].p)));
                relabel[t].c[i] = q;
                repos[t].c[q as usize] = p;
                let q = find(1, sm.index_of(mat_vec(mat, sm.st[bslot[i]].p)));
                repos[t].b[q as usize] = p;
                repos[t].e[s.e_pos[t][i] as usize] = p;
            }
            turn[t] = turn_map(mat);
            for m in 0..N_TURNS {
                turn_inv[t][turn[t][m] as usize] = m as u8;
            }
        }
        let mut atri = [0u8; 16];
        atri[..12].copy_from_slice(&d.edge_atri);
        let mut esel = [0x80u8; 16];
        for (i, x) in esel.iter_mut().enumerate().take(4) {
            *x = (0..12).find(|&p| atri[p as usize] == i as u8).unwrap_or(0);
        }
        let mut norm = [[0u8; 16]; 16];
        for (g, col) in s.a_col.iter().enumerate().take(12) {
            for x in 0..12 {
                for y in 0..12 {
                    if col[atri[x] as usize] == 0 && col[atri[y] as usize] == 1 {
                        norm[x][y] = g as u8;
                    }
                }
            }
        }
        // the clockwise turn of an A-face takes each of its edges one place on
        let mut cycle = [ID; 3];
        for i in 1..3 {
            for x in 0..12 {
                let g = &r[2 * A_FACES[atri[x] as usize]].e;
                cycle[i][x] = g[cycle[i - 1][x] as usize];
            }
        }
        // SWAP_AB: B-centres become A-centres, and the edges move with their pieces
        let swap = |f: usize| face_of_normal(mat_vec(&SWAP_AB, FACES[f]));
        let mut twin_a = ([0u8; 16], [0x80u8; 16]);
        for i in 0..4 {
            twin_a.0[i] = class_index(swap(B_FACES[i])) as u8;
        }
        let mut twin_e = ([0u8; 16], [0x80u8; 16]);
        for p in 0..12u8 {
            let q = sm.index_of(mat_vec(&SWAP_AB, sm.st[bslot[p as usize]].p));
            twin_a.1[find(0, q) as usize] = p;
            // (an edge's B-face sticker lands on the A-face slot of its image)
            let q = sm.index_of(mat_vec(&SWAP_AB, sm.st[d.edge_slots[p as usize][1]].p));
            let q = find(3, q);
            twin_e.0[p as usize] = q;
            twin_e.1[q as usize] = p;
        }
        Geo {
            a,
            r,
            flip,
            relabel,
            repos,
            turn,
            turn_inv,
            corner_face: std::array::from_fn(|i| {
                cslot.get(i).map_or(0, |&s| class_index(s / 9) as u8)
            }),
            atri,
            esel,
            norm,
            cycle,
            twin_a,
            twin_e,
            triples: triple_pieces(),
        }
    }

    /// A position of the fixed-corner model, as it lies in space.
    pub fn of_cube(cube: &Cube) -> Full {
        let mut a = [0u8; 16];
        let mut r = Bce::ZERO;
        a[..12].copy_from_slice(&cube.xa);
        for (x, s) in r.b.iter_mut().zip(centre_slots()) {
            *x = cube.xb[centre_index(s)];
        }
        r.e[..12].copy_from_slice(&cube.ep);
        for v in 0..6 {
            for j in 0..2 {
                r.c[v + 6 * j] = cube.cp[v] + 6 * ((j as u8 + cube.co[v]) & 1);
            }
        }
        Full { a, r }
    }

    pub fn apply(&self, x: &Full, m: usize) -> Full {
        Full {
            a: shuffle(&x.a, &self.a[m & 15]),
            r: x.r.gather(&self.r[m & 15]),
        }
    }

    pub fn apply_all(&self, x: &Full, w: &[u8]) -> Full {
        w.iter().fold(*x, |x, &m| self.apply(&x, m as usize))
    }

    /// Relabel with symmetry `g` and reposition with symmetry `t`.
    #[inline(always)]
    pub fn sym(&self, x: &Bce, g: usize, t: usize) -> Bce {
        let g = &self.relabel[g & 31];
        Bce {
            b: shuffle(&g.b, &x.b),
            c: shuffle(&g.c, &x.c),
            e: shuffle(&g.e, &x.e),
        }
        .gather(&self.repos[t & 31])
    }

    /// The gathers of a word of turns.
    pub fn word(&self, w: impl IntoIterator<Item = usize>) -> Bce {
        let id = Bce {
            b: ID,
            c: ID,
            e: ID,
        };
        let mut x = w.into_iter().fold(id, |x, m| x.gather(&self.r[m & 15]));
        for v in [&mut x.b, &mut x.c, &mut x.e] {
            v[12..].fill(0x80);
        }
        x
    }

    /// The A-centre/edge part of a position with these A-centres and edges.
    #[inline(always)]
    fn ae_of(&self, a: V, e: &V) -> Fc {
        let mut pos = [0u8; 16];
        for (p, &k) in e.iter().enumerate().take(12) {
            pos[k as usize & 15] = p as u8;
        }
        let mut ebits = 0;
        for (t, k) in self.triples.iter().enumerate() {
            let [x, y, z] = k.map(|k| pos[k as usize & 15]);
            ebits |= parity3(x, y, z) << t;
        }
        let mut l = shuffle(&self.atri, e);
        l[12..].fill(0);
        Fc {
            a,
            e: l,
            ebits,
            ..Fc::ZERO
        }
    }

    /// The A-centre/edge part of a position.
    pub fn ae(&self, x: &Full) -> Fc {
        self.ae_of(x.a, &x.r.e)
    }

    /// The A-centre/edge part of the position seen through `SWAP_AB` (the B-centres and edges
    /// as the other side of the search sees them).
    #[inline(always)]
    pub fn twin_ae(&self, x: &Bce) -> Fc {
        let mut a = shuffle(&shuffle(&self.twin_a.0, &x.b), &self.twin_a.1);
        a[12..].fill(0);
        let e = shuffle(&shuffle(&self.twin_e.0, &x.e), &self.twin_e.1);
        self.ae_of(a, &e)
    }

    /// Turn `m` on an A-centre/edge part (table generation).
    pub fn apply_ae(&self, x: &Fc, m: usize) -> Fc {
        let mut ebits = x.ebits;
        for (t, q) in masks(&x.e).into_iter().enumerate() {
            ebits ^= ((self.flip[q as usize & 0xfff] >> (m & 15) & 1) as u8) << t;
        }
        Fc {
            a: shuffle(&x.a, &self.a[m & 15]),
            e: shuffle(&x.e, &self.r[m & 15].e),
            ebits,
            ..Fc::ZERO
        }
    }

    /// The first two selected edges name the rotation a position of `S` is seen in: the
    /// relabelling that turns it back, and the selected edges.
    #[inline(always)]
    fn normal(&self, x: &Bce) -> (&Bce, V) {
        let s = shuffle(&x.e, &self.esel);
        let g = self.norm[s[0] as usize & 15][s[1] as usize & 15];
        (&self.relabel[g as usize & 31], s)
    }

    /// A position of `S` in normal form, exactly: B-centre colours (24 bits), the first B-face
    /// sticker of each corner (24 bits), one edge of each A-face (16 bits).
    pub fn pack(&self, x: &Bce) -> u64 {
        let (g, s) = self.normal(x);
        let (b, c, e) = (shuffle(&g.b, &x.b), shuffle(&g.c, &x.c), shuffle(&g.e, &s));
        let bits =
            |v: &V, n: usize, w: usize| (0..n).fold(0u64, |k, i| k | u64::from(v[i]) << (w * i));
        bits(&b, 12, 2) | bits(&c, 6, 4) << 24 | bits(&e, 4, 4) << 48
    }

    /// The position of [`Self::pack`].
    pub fn unpack(&self, k: u64) -> Bce {
        let mut x = Bce::ZERO;
        for i in 0..12 {
            x.b[i] = (k >> (2 * i) & 3) as u8;
        }
        for i in 0..6 {
            let l = (k >> (24 + 4 * i) & 15) as u8;
            x.c[i] = l;
            x.c[i + 6] = (l + 6) % 12;
        }
        for i in 0..4 {
            let l = (k >> (48 + 4 * i) & 15) as usize;
            for c in &self.cycle {
                x.e[c[self.esel[i] as usize & 15] as usize & 15] = c[l];
            }
        }
        x
    }

    /// Which B-centres have the colour of the corner sticker next to them (all 12 exactly in
    /// `H_A`, for a position of `S`). Any relabelling keeps it.
    #[inline(always)]
    pub fn pairs(&self, b: &V, c: &V) -> u16 {
        eq_mask(b, &shuffle(&self.corner_face, c))
    }

    /// Hash of a position of `S`, the same for all rotations of the puzzle.
    #[inline(always)]
    pub fn hash(&self, x: &Bce) -> u64 {
        let (g, s) = self.normal(x);
        let (b, c, e) = (shuffle(&g.b, &x.b), shuffle(&g.c, &x.c), shuffle(&g.e, &s));
        // (these lanes determine the position, as in `pack`)
        let x = lanes::<8>(&b, 0);
        let y = lanes::<4>(&b, 8) | lanes::<4>(&e, 0) << 32;
        let z = lanes::<6>(&c, 0);
        let h = x.wrapping_mul(0x9e37_79b9_7f4a_7c15)
            ^ y.wrapping_mul(0xc2b2_ae3d_27d4_eb4f).rotate_left(23)
            ^ z.wrapping_mul(0x1656_67b1_9e37_79f9).rotate_left(41);
        let h = (h ^ h >> 29).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        h ^ h >> 32
    }
}

/// The B-centre sticker next to each corner sticker of [`Bce::c`].
fn centre_slots() -> [usize; 12] {
    // (on a face, sticker `3 * kind + j`: corner `j` is next to centre `j`)
    let d = defs();
    std::array::from_fn(|i| d.corner_slots[i % 6][1 + 2 * (i / 6)] + 6)
}

/// `N` lanes of `v` from lane `i`, as an integer.
#[inline(always)]
fn lanes<const N: usize>(v: &V, i: usize) -> u64 {
    let mut b = [0u8; 8];
    b[..N].copy_from_slice(&v[i..i + N]);
    u64::from_le_bytes(b)
}

/// Whether a triple of edges on each set of three positions changes its chirality under the
/// position gather `g` (0 for other sets).
pub fn triple_flips(g: &V) -> Box<[u8; 4096]> {
    let mut dest = [0u8; 16];
    for p in 0..12 {
        dest[g[p] as usize & 15] = p as u8;
    }
    let mut f = Box::new([0u8; 4096]);
    for i in 0..12 {
        for j in 0..i {
            for k in 0..j {
                f[1 << i | 1 << j | 1 << k] = parity3(dest[k], dest[j], dest[i]);
            }
        }
    }
    f
}

/// The image of each turn under a symmetry of the octahedron.
pub fn turn_map(mat: &Mat) -> [u8; N_TURNS] {
    let mirror = usize::from(det(mat) < 0);
    std::array::from_fn(|m| {
        (2 * face_of_normal(mat_vec(mat, FACES[m >> 1])) + (m & 1 ^ mirror)) as u8
    })
}

pub fn geo() -> &'static Geo {
    static G: OnceLock<Geo> = OnceLock::new();
    G.get_or_init(Geo::new)
}

/// Whether the turns `w` solve `x`, up to a rotation of the whole puzzle.
pub fn solves(x: &Full, w: &[u8]) -> bool {
    let q = geo();
    let y = q.apply_all(x, w);
    let home = Geo::of_cube(&Cube::solved());
    (0..12).any(|g| {
        let mut a = [0u8; 12];
        for p in 0..12 {
            a[p] = syms().a_col[g][home.a[p] as usize];
        }
        let r = &q.relabel[g];
        let same = |g: &V, home: &V, y: &V| shuffle(g, home)[..12] == y[..12];
        a == y.a[..12]
            && same(&r.b, &home.r.b, &y.r.b)
            && same(&r.c, &home.r.c, &y.r.c)
            && same(&r.e, &home.r.e, &y.r.e)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::notation::*;
    use rand::{Rng, SeedableRng};

    fn rng(seed: u64) -> rand_xoshiro::Xoshiro256PlusPlus {
        rand_xoshiro::Xoshiro256PlusPlus::seed_from_u64(seed)
    }

    /// Turns here are the physical face turns of the sticker model: the position after a word
    /// is the fixed-corner model's, up to the rotation that model divides out.
    #[test]
    fn turns_match_the_fixed_corner_model() {
        let q = geo();
        let mut rng = rng(1);
        for _ in 0..200 {
            let c = Cube::random(&mut rng);
            let w: Vec<u8> = (0..12).map(|_| rng.gen_range(0..16)).collect();
            let phys: Vec<PhysMove> = w
                .iter()
                .map(|&m| PhysMove::face(m as usize >> 1, m & 1 == 0))
                .collect();
            let (mut y, mut fr) = (c, Frame::identity());
            for &p in &phys {
                let (m, f) = fr.to_internal(p);
                y = y.apply(m);
                fr = f;
            }
            // the same word undone from both ends in the same position
            let x = q.apply_all(&Geo::of_cube(&c), &w);
            let undo: Vec<u8> = w.iter().rev().map(|&m| m ^ 1).collect();
            assert_eq!(q.apply_all(&x, &undo), Geo::of_cube(&c));
            // both see the same stickers up to a rotation: compare a rotation-free quantity,
            // solvedness after the inverse of a scramble
            let s = Geo::of_cube(&Cube::solved());
            assert!(solves(&q.apply_all(&s, &w), &undo));
            let mut z = Cube::solved();
            let mut fr = Frame::identity();
            for p in &phys {
                let (m, f) = fr.to_internal(*p);
                z = z.apply(m);
                fr = f;
            }
            // `z` in space is `s w` rotated: its solution is `undo` seen through the frame
            let back: Vec<u8> = undo
                .iter()
                .map(|&m| turn_map(&transpose(&fr.0))[m as usize])
                .collect();
            assert!(solves(&Geo::of_cube(&z), &back));
        }
    }

    #[test]
    fn symmetries_map_turns_and_keep_the_order() {
        let q = geo();
        let mut rng = rng(2);
        for t in 0..N_GEO {
            for l in 0..N_TURNS {
                for m in 0..N_TURNS {
                    let (l2, m2) = (q.turn[t][l] as usize, q.turn[t][m] as usize);
                    assert_eq!(turn_allowed(l, m), turn_allowed(l2, m2));
                    assert_eq!(is_a_turn(m), is_a_turn(m2));
                }
            }
            for _ in 0..20 {
                let x = Geo::of_cube(&Cube::random(&mut rng)).r;
                let m = rng.gen_range(0..16usize);
                let y = q.sym(&x.gather(&q.r[m]), t, t);
                assert_eq!(y, q.sym(&x, t, t).gather(&q.r[q.turn[t][m] as usize]));
            }
        }
        // the canonical words are as many as the solver's canonical sequences
        let count = |ok: &dyn Fn(usize, usize) -> bool| {
            let mut n = [1u64; 16];
            for _ in 0..5 {
                n = std::array::from_fn(|l| (0..16).filter(|&m| ok(l, m)).map(|m| n[m]).sum());
            }
            n.iter().sum::<u64>()
        };
        assert_eq!(
            count(&turn_allowed),
            count(&|l, m| allowed_after(false, l, m))
        );
    }

    #[test]
    fn ae_parts_match() {
        let q = geo();
        let f = fast();
        let mut rng = rng(3);
        for _ in 0..200 {
            let c = Cube::random(&mut rng);
            let x = Geo::of_cube(&c);
            let (ae, want) = (q.ae(&x), f.of(&c));
            assert_eq!((ae.a, ae.e, ae.ebits), (want.a, want.e, want.ebits));
            // the part seen from the other side
            let (tw, want) = (q.twin_ae(&x.r), f.of(&c.conjugate(&SWAP_AB).unwrap()));
            assert_eq!((tw.a, tw.e, tw.ebits), (want.a, want.e, want.ebits));
            let m = rng.gen_range(0..16);
            assert_eq!(q.apply_ae(&ae, m), q.ae(&q.apply(&x, m)));
        }
    }

    /// Positions of `S` pack to their normal form and back, and hash alike in every rotation.
    #[test]
    fn normal_forms() {
        let q = geo();
        let mut rng = rng(4);
        for _ in 0..500 {
            // a random position of S: A-turns from solved, then random B-centres
            let mut x = Geo::of_cube(&Cube::solved());
            for _ in 0..40 {
                let m = 2 * A_FACES[rng.gen_range(0..4)] + rng.gen_range(0..2);
                x = q.apply(&x, m);
            }
            // (by A-turns alone, each centre keeps the corner sticker next to it)
            assert_eq!(q.pairs(&x.r.b, &x.r.c), 0xfff);
            for i in (1..12).rev() {
                let j = rng.gen_range(0..=i);
                x.r.b.swap(i, j);
            }
            let k = q.pack(&x.r);
            let y = q.unpack(k);
            assert_eq!(q.pack(&y), k);
            assert_eq!(q.hash(&y), q.hash(&x.r));
            let g = rng.gen_range(0..12);
            let z = q.sym(&x.r, g, 0);
            assert_eq!((q.pack(&z), q.hash(&z)), (k, q.hash(&x.r)));
            assert_eq!(q.pairs(&z.b, &z.c), q.pairs(&x.r.b, &x.r.c));
        }
    }
}

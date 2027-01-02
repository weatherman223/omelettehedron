//! The search through the halfway set `S` (`omelettehedron::halfway`), on the small tier (built
//! in memory once): its tables, its solutions and its proofs, against the two-phase search
//! alone and against breadth-first search.

use omelettehedron::cube::*;
use omelettehedron::halfway::geo::*;
use omelettehedron::halfway::tables::{Halfway, FILE, WORDS};
use omelettehedron::halfway::JMAX;
use omelettehedron::notation::*;
use omelettehedron::progress::{Bound, Watch};
use omelettehedron::search::*;
use omelettehedron::tables::*;
use rand::{Rng, SeedableRng};
use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};
use std::time::Duration;

type T = Tables<AeSym>;

/// The small tier alone, and with the halfway tables.
fn tables() -> &'static (T, T) {
    static T: OnceLock<(T, T)> = OnceLock::new();
    T.get_or_init(|| {
        let make = || Tables::generate(AeSym::new(false), MoveSet::FACE, false);
        let (plain, mut with) = (make(), make());
        with.halfway = Some(Halfway::build(&with.ae_ix, &with.ae, false));
        (plain, with)
    })
}

fn rng(seed: u64) -> rand_xoshiro::Xoshiro256PlusPlus {
    rand_xoshiro::Xoshiro256PlusPlus::seed_from_u64(seed)
}

fn scramble(rng: &mut impl Rng, n: usize) -> Vec<PhysMove> {
    (0..n)
        .map(|_| PhysMove::face(rng.gen_range(0..8), rng.gen()))
        .collect()
}

/// The solution's length is `length`, and it solves the scramble on the sticker model.
fn check(scr: &[PhysMove], o: &Outcome) {
    let sol = o.solution.as_ref().expect("no solution");
    assert_eq!(Some(sol.len()), o.length);
    let st = apply_physical(&solved_stickers(defs()), scr);
    assert!(
        is_solved_physical(&apply_physical(&st, sol)),
        "{} does not solve {}",
        format_moves(sol),
        format_moves(scr)
    );
}

fn on_threads<R: Send>(n: usize, f: impl FnOnce() -> R + Send) -> R {
    rayon::ThreadPoolBuilder::new()
        .num_threads(n)
        .build()
        .unwrap()
        .install(f)
}

/// The counts known from the proof that every position is within 32 moves, made there by two
/// other programs: detours and positions of `S` by length.
#[test]
fn table_counts() {
    let h = tables().1.halfway.as_ref().unwrap();
    let detours = [0, 8, 0, 0, 0, 96, 384, 2400, 17_088, 104_496, 737_136];
    let near = [
        1, 8, 48, 288, 1728, 9992, 53_536, 239_911, 670_487, 1_790_700, 12_410_505,
    ];
    assert_eq!(h.detour_counts(), detours);
    assert_eq!(h.near_counts(), near);
    assert_eq!(h.words_total() as u64, WORDS);
}

/// The table of moves from 10 moves away, on the medium tier: sampled entries are the turns to
/// the closer neighbours, and the search with it makes the same arrivals and proofs as without.
#[test]
#[ignore = "needs the medium tier's tables on disk (gen two-phase --tier medium)"]
fn moves_from_ten_away() {
    let dir = table_dir(None);
    let mut t = Tables::load(&dir, AeSym::new(true), MoveSet::FACE, false).unwrap();
    t.load_halfway(&dir, false).unwrap();
    t.load_further(&dir, false).unwrap();
    let (h, f) = (t.halfway.as_ref().unwrap(), t.further.as_ref().unwrap());
    let (with, without) = f.check(h, &t.ae_ix, &t.ae, 1009).unwrap();
    // (703,614,668 states are 10 moves away; 5% have one of the rarer sets of turns, which have
    // no number and are left to the search)
    let all = 703_614_668 / 1009;
    assert!(
        (with + without).abs_diff(all) < all / 100,
        "{with} + {without}"
    );
    assert!(without * 15 < all, "{without} of {all}");
    let mut rng = rng(9);
    let cubes: Vec<(Vec<PhysMove>, Cube, Frame)> = (0..40)
        .map(|i| {
            let scr = scramble(&mut rng, 10 + i % 8);
            let (c, fr) = scramble_to_cube(&scr);
            (scr, c, fr)
        })
        .collect();
    let all = |t: &T| -> Vec<Outcome> {
        let one = |x: &(Vec<PhysMove>, Cube, Frame)| {
            solve(t, x.1, x.2, &Limits::default(), Report::Quiet)
        };
        on_threads(4, || cubes.iter().map(one).collect())
    };
    let with = all(&t);
    t.further = None;
    let without = all(&t);
    t.halfway = None;
    let plain = all(&t);
    for (((x, a), b), c) in cubes.iter().zip(&with).zip(&without).zip(&plain) {
        check(&x.0, a);
        assert!(a.optimal && b.optimal && c.optimal);
        assert_eq!((a.length, b.length), (c.length, c.length));
    }
}

#[test]
fn tables_survive_the_disk() {
    let (_, t) = tables();
    let h = t.halfway.as_ref().unwrap();
    let dir = std::env::temp_dir().join(format!("fto-halfway-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join(FILE);
    h.save(&path).unwrap();
    let g = Halfway::load(&path, &t.ae_ix).unwrap();
    assert_eq!(g.near_counts(), h.near_counts());
    let again = dir.join("again");
    g.save(&again).unwrap();
    assert!(std::fs::read(&path).unwrap() == std::fs::read(&again).unwrap());
    // a file of the first version is made again, and not mistaken for a broken one
    assert!(!Halfway::outdated(&path) && !Halfway::outdated(&dir.join("none")));
    let mut old = std::fs::read(&path).unwrap();
    old[7] = b'1';
    std::fs::write(&again, &old).unwrap();
    assert!(Halfway::outdated(&again));
    // a file cut short, or with another size in its header, is refused
    let mut bytes = std::fs::read(&path).unwrap();
    bytes.truncate(bytes.len() / 2);
    std::fs::write(&path, &bytes).unwrap();
    assert!(Halfway::load(&path, &t.ae_ix).is_err());
    bytes[8] ^= 1;
    std::fs::write(&path, &bytes).unwrap();
    assert!(Halfway::load(&path, &t.ae_ix).is_err());
    std::fs::remove_dir_all(&dir).unwrap();
}

/// Near-set distances are distances to solved: those of positions of `S` made by A-turns and
/// detours equal the optimal lengths of the two-phase search.
#[test]
fn near_distances_are_exact() {
    let (plain, t) = tables();
    let h = t.halfway.as_ref().unwrap();
    let mut rng = rng(5);
    let mut seen = [0; JMAX + 1];
    for i in 0..300 {
        // random words back into S: random class-A turns around a commutator that keeps S
        let mut w = vec![];
        for _ in 0..rng.gen_range(0..6) {
            w.push(PhysMove::face([0, 3, 5, 6][rng.gen_range(0..4)], rng.gen()));
        }
        if i % 2 == 0 {
            // (a 5-turn detour: conjugates of one found by the tables' own count of 96)
            let five = parse_moves("R U R' U R").unwrap();
            w.extend(five);
        }
        let (c, _) = scramble_to_cube(&w);
        let Some(d) = h.distance(&Geo::of_cube(&c)) else {
            continue;
        };
        if t.exact_fast(&omelettehedron::fast::fast().of(&c)).0 != 0 {
            continue;
        }
        let o = solve(
            plain,
            c,
            Frame::identity(),
            &Limits::default(),
            Report::Quiet,
        );
        if d <= JMAX && w.len() < 6 {
            assert_eq!(o.length, Some(d), "{}", format_moves(&w));
            seen[d] += 1;
        }
    }
    assert!(seen.iter().filter(|&&n| n > 0).count() >= 5, "{seen:?}");
}

/// Every position within 3 moves of solved gets its distance.
#[test]
fn near_solved() {
    let (_, t) = tables();
    let mut dist: HashMap<Cube, usize> = HashMap::from([(Cube::solved(), 0)]);
    let mut front = vec![Cube::solved()];
    for d in 1..=3 {
        let mut next = vec![];
        for c in &front {
            for m in 0..N_MOVES {
                let n = c.apply(m);
                dist.entry(n).or_insert_with(|| {
                    next.push(n);
                    d
                });
            }
        }
        front = next;
    }
    assert_eq!(dist.len(), 1 + 16 + 208 + 2688);
    for (c, d) in dist {
        let o = solve(t, c, Frame::identity(), &Limits::default(), Report::Quiet);
        assert_eq!((o.length, o.optimal), (Some(d), true));
    }
}

/// Proven lengths equal the two-phase search's, on one and on several threads, and the lower
/// bounds reported on the way never exceed them.
#[test]
fn optimal_lengths_match_the_two_phase_search() {
    let (plain, t) = tables();
    let mut rng = rng(6);
    for i in 0..60 {
        let scr = scramble(&mut rng, 1 + i % 15);
        let (c, fr) = scramble_to_cube(&scr);
        let want = solve(plain, c, fr, &Limits::default(), Report::Quiet);
        for threads in [1, 4] {
            let lower = Mutex::new(vec![]);
            let on_bound = |b: Bound| {
                if let Bound::Lower(l) = b {
                    lower.lock().unwrap().push(l);
                }
            };
            let watch = Watch {
                on_bound: Some(&on_bound),
                ..Watch::default()
            };
            let o = on_threads(threads, || {
                solve_watched(t, c, fr, &Limits::default(), Report::Quiet, &watch)
            });
            check(&scr, &o);
            assert!(o.optimal);
            assert_eq!(o.length, want.length, "{}", format_moves(&scr));
            let lower = lower.into_inner().unwrap();
            assert!(lower.is_sorted(), "{lower:?}");
            assert_eq!(lower.last().copied(), o.length);
        }
    }
}

/// Positions in `S` or a few turns from it: the near set decides few of their arrivals, so the
/// search has to resolve them one by one or leave the proof to the two-phase search.
#[test]
fn positions_near_the_halfway_set() {
    let (plain, t) = tables();
    let mut rng = rng(7);
    for i in 0..40 {
        // class-A turns with a detour between them, and up to 3 other turns
        let mut a = || PhysMove::face([0, 3, 5, 6][rng.gen_range(0..4)], rng.gen());
        let mut scr: Vec<PhysMove> = (0..4).map(|_| a()).collect();
        scr.extend(parse_moves("R U R' U R").unwrap());
        scr.extend((0..3).map(|_| a()));
        scr.extend(scramble(&mut rng, i % 4));
        let (c, fr) = scramble_to_cube(&scr);
        let want = solve(plain, c, fr, &Limits::default(), Report::Quiet);
        let o = solve(t, c, fr, &Limits::default(), Report::Quiet);
        check(&scr, &o);
        assert!(o.optimal);
        assert_eq!(o.length, want.length, "{}", format_moves(&scr));
    }
}

/// Symmetric positions: only one of each class of equivalent tasks is searched.
#[test]
fn symmetric_positions() {
    let (plain, t) = tables();
    for scr in [
        "U D U D",
        "U R' U' R L D' L' D",
        "U D' R BL' F B' L BR'",
        "U R U' R' D BL D' BL'",
        "U F U F B D B D",
    ] {
        let scr = parse_moves(scr).unwrap();
        let (c, fr) = scramble_to_cube(&scr);
        let want = solve(plain, c, fr, &Limits::default(), Report::Quiet);
        let o = solve(t, c, fr, &Limits::default(), Report::Quiet);
        check(&scr, &o);
        assert_eq!((o.length, o.optimal), (want.length, true));
    }
}

#[test]
fn limits() {
    let (_, t) = tables();
    // (its own threads: the shared ones may be busy with another test's tables for longer than
    // the time limit)
    let own_pool =
        |c: Cube, l: &Limits| on_threads(4, || solve(t, c, Frame::identity(), l, Report::Quiet));
    let mut rng = rng(8);
    for _ in 0..10 {
        let c = Cube::random(&mut rng);
        // a time limit: the improvements come in order, and a random position has a first
        // solution long before it ends
        let l = Limits {
            time: Some(Duration::from_secs(2)),
            ..Limits::default()
        };
        let o = own_pool(c, &l);
        assert!(o.elapsed < 10.0, "{} s", o.elapsed);
        assert!(o.length.is_some(), "no solution after {} nodes", o.nodes);
        assert!(o.events.windows(2).all(|w| w[0].length > w[1].length));
        // a length limit
        let l = Limits {
            max_length: Some(24),
            ..Limits::default()
        };
        assert!(own_pool(c, &l).length.unwrap() <= 24);
    }
}

/// Wide turns only change how a solution is printed: with the front corner held still, no
/// front face turns alone.
#[test]
fn wide_output() {
    let wide = MoveSet {
        wide: true,
        slice: false,
    };
    let mut t = Tables::generate(AeSym::new(false), wide, false);
    // (the tables hold for any way to print: borrow a copy of the others through the disk)
    let path = std::env::temp_dir().join(format!("fto-halfway-wide-{}", std::process::id()));
    tables().1.halfway.as_ref().unwrap().save(&path).unwrap();
    t.halfway = Some(Halfway::load(&path, &t.ae_ix).unwrap());
    std::fs::remove_file(&path).unwrap();
    let scr = parse_moves("U R' BL F D B' L BR U' F R").unwrap();
    let (c, _) = scramble_to_cube(&scr);
    let o = solve(&t, c, Frame::identity(), &Limits::default(), Report::Quiet);
    let sol = o.solution.unwrap();
    assert!(is_solved_physical(&apply_physical(&c.to_stickers(), &sol)));
    assert!(sol.iter().all(|m| m.layer == Layer::Wide || m.face >= 4));
    assert!(sol.iter().any(|m| m.layer == Layer::Wide));
}

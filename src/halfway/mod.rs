//! Search through the halfway set `S`: all positions whose A-centres are solved and whose edges
//! are home up to cycling the three edges of each A-face (up to a rotation of the whole puzzle).
//!
//! The two-phase search (`crate::search`) walks to `H_A` = <U, F, BR, BL>, to which its tables
//! give only lower bounds, so most of its nodes lead nowhere. `S` contains `H_A` and is 369,600
//! times larger, and the A-centre/edge table holds the exact distance to it: nearly every node
//! of a search for `S` leads to an arrival. Three things make an arrival cheap:
//!
//! * **Tails.** The last [`TL`] moves into `S` are not searched. A table lists, for every
//!   A-centre/edge state within `TL` moves of `S` (reduced by the 288 symmetries), all canonical
//!   words of exactly `TL` moves that enter `S` for the first time with their last move
//!   ([`tables`]). One move earlier, a second table gives the moves that lead closer.
//! * **The near set.** Only an arrival close to solved can improve on the best solution, and
//!   the positions of `S` within [`JMAX`] moves of solved are few: 15 million of 3.4e11. So an arrival is
//!   checked with one lookup in a small hash table (in the L2 cache once the best solution is
//!   good). The distances are exact and count every move, also ways that leave `S` and return.
//! * **Waves.** Nodes are expanded many at a time, so that their cache misses overlap.
//!
//! The near set comes from the coset argument behind the upper bound on God's number: every way
//! from one position of `S` to another is a product of A-turns and *detours* (words that leave
//! `S` and are back in it at their end), and which words are detours does not depend on the
//! position. The 859,520 detours of at most 10 moves thus replace a search of the whole puzzle.
//!
//! Everything here works on turns of the eight faces in space ([`geo`]) rather than in the
//! fixed-corner frame of `crate::cube`, because the symmetries permute those directly.
//!
//! What an iteration proves, and when the two-phase search takes over, is in [`search`].

pub mod geo;
pub mod search;
pub mod tables;

/// Length of the tabulated words into `S`.
pub const TL: usize = 8;
/// Largest distance to solved in the near set.
pub const JMAX: usize = 10;

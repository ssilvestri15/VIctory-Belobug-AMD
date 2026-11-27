//! What the title says of its memory when it allocates it: the console's page
//! protection, whose bits above the host's say how each processor reaches it
//! (`PAGE_GRAPHICS_*`: 0x800 no GPU access, 0x1000 GPU read-only, 0x2000 GPU
//! read-write, 0x20000 coherent; 0x200 uncached and 0x400 write-combined for
//! the CPU). `xmem` tells every `XMemVirtualAlloc` here ([`declare`]).
//!
//! A PC renderer places memory by such a use: what the CPU only writes goes
//! up and never comes back, what only the GPU touches stays on the card. The
//! layer treats every byte as shared both ways; this module is where the
//! title's own word on it is kept, so that the two can be compared
//! ([`put_back`] counts what shaders wrote and was put into title memory, by
//! the class of the memory it went to).

use std::collections::{BTreeMap, BTreeSet};
use std::sync::RwLock;
use std::sync::atomic::{AtomicU64, Ordering};

/// Start -> (end, protection), the latest declaration of each start.
static REGIONS: RwLock<BTreeMap<usize, (usize, u32)>> = RwLock::new(BTreeMap::new());

/// The classes [`class_of`] tells apart, in the order of [`PUT_BACK`].
pub const CLASSES: [&str; 6] = [
    "write-combined (the CPU only writes it)",
    "coherent (shared both ways)",
    "GPU read-only",
    "GPU read-write, cached",
    "CPU only",
    "not declared",
];

/// Bytes of shaders' writes put into title memory, by [`CLASSES`].
pub static PUT_BACK: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

/// The title allocated `[at, at + size)` with the console protection
/// `protect`.
pub fn declare(at: usize, size: usize, protect: u32) {
    if at == 0 || size == 0 {
        return;
    }
    let mut map = REGIONS.write().unwrap_or_else(|e| e.into_inner());
    map.insert(at, (at + size, protect));
}

/// The class of the memory at `at` ([`CLASSES`]).
pub fn class_of(at: usize) -> usize {
    let map = REGIONS.read().unwrap_or_else(|e| e.into_inner());
    let Some((_, &(end, protect))) = map.range(..=at).next_back() else {
        return 5;
    };
    if at >= end {
        return 5;
    }
    class_of_protection(protect)
}

/// [`class_of`] for a protection value.
fn class_of_protection(protect: u32) -> usize {
    const WRITE_COMBINED: u32 = 0x400;
    const COHERENT: u32 = 0x2_0000;
    const GPU_READ: u32 = 0x1000;
    const GPU_READ_WRITE: u32 = 0x2000;
    const GPU_ANY: u32 = 0x800 | GPU_READ | GPU_READ_WRITE | 0x4000 | 0x8000 | 0x1_0000;
    if protect & GPU_ANY == 0 || protect & GPU_ANY == 0x800 {
        4
    } else if protect & WRITE_COMBINED != 0 {
        0
    } else if protect & COHERENT != 0 {
        1
    } else if protect & GPU_READ_WRITE == 0 && protect & GPU_READ != 0 {
        2
    } else {
        3
    }
}

/// `bytes` of what shaders wrote were put into title memory at `at`.
pub(crate) fn put_back(at: usize, bytes: usize) {
    let class = class_of(at);
    PUT_BACK[class].fetch_add(bytes as u64, Ordering::Relaxed);
    #[cfg(feature = "diagnostics")]
    if class == 5 {
        let mut zones = UNDECLARED.lock().unwrap_or_else(|e| e.into_inner());
        *zones.get_or_insert_with(Default::default).entry(at >> 24).or_default() += bytes as u64;
    }
}

/// Diagnostics: bytes put back into memory nobody declared, by 16 MiB zone.
#[cfg(feature = "diagnostics")]
static UNDECLARED: std::sync::Mutex<Option<std::collections::HashMap<usize, u64>>> = std::sync::Mutex::new(None);

/// Whether what shaders wrote at `[at, at + len)` stays on the card and is
/// not put into title memory (`VICTORY_SKIP_WC_BACK=1`; off by default):
/// memory the title declared write-combined, which its CPU only writes (on
/// the console a read of it is slow, and engines do not).
///
/// Measured on an RTX 4060 Laptop (runs 29-31): ~115 MB a frame of what was
/// put back went to write-combined memory, ~100 MB to memory nobody
/// declared (two 16 MiB zones), 0.1-0.4 MB to coherent memory. Leaving all
/// of it on the card halved the copy-back (42 to 21 MB a frame) but broke the
/// picture: the title does not read that memory, other copies of ours are
/// filled from it (run 33: [`note_read`] found exact copies, fills and the
/// smaller copies reading those pages, ~18 MB a frame).
///
/// So the pages are learned: a page left on the card that our code then
/// reads from title memory ([`note_read`]) is put back from then on. What
/// was read stale that once is put right by the copy-back after it.
pub(crate) fn skip_back(at: usize, len: usize) -> bool {
    if !skip_on() || class_of(at) != 0 {
        return false;
    }
    let needed = NEEDED.read().unwrap_or_else(|e| e.into_inner());
    if (at >> 12..(at + len.max(1)).div_ceil(4096)).any(|p| needed.contains(&p)) {
        return false;
    }
    drop(needed);
    SKIPPED.fetch_add(1, Ordering::Relaxed);
    let mut owned = OWNED.write().unwrap_or_else(|e| e.into_inner());
    for page in at >> 12..(at + len.max(1)).div_ceil(4096) {
        owned.insert(page);
    }
    true
}

/// The 4 KiB pages of title memory whose bytes the card wrote and
/// [`skip_back`] left on the card.
static OWNED: RwLock<BTreeSet<usize>> = RwLock::new(BTreeSet::new());

/// Pages our code read from title memory after the card's bytes were left on
/// the card: [`skip_back`] puts them back from then on.
static NEEDED: RwLock<BTreeSet<usize>> = RwLock::new(BTreeSet::new());

/// Pages [`note_read`] moved to [`NEEDED`] since the last line.
static LEARNED: AtomicU64 = AtomicU64::new(0);

thread_local! {
    /// The copy reading is the one the card's bytes stayed in
    /// ([`own_read`]).
    static OWN: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Runs `f`, whose reads of title memory fill the copy that holds the card's
/// bytes and keep them (only the dwords the title changed are taken).
pub(crate) fn own_read<R>(f: impl FnOnce() -> R) -> R {
    OWN.set(true);
    let r = f();
    OWN.set(false);
    r
}

/// Whether a page of `[at, at + len)` holds bytes the card wrote and that
/// were left on it ([`skip_back`]).
pub(crate) fn any_owned(at: usize, len: usize) -> bool {
    skip_on() && OWNED.read().unwrap_or_else(|e| e.into_inner()).range(at >> 12..(at + len.max(1)).div_ceil(4096)).next().is_some()
}

/// Diagnostics: bytes of our reads of title memory that touched a page left
/// on the card, by the place in our code that read.
#[cfg(feature = "diagnostics")]
static STALE_READS: std::sync::Mutex<Option<std::collections::HashMap<&'static std::panic::Location<'static>, (u64, u64)>>> =
    std::sync::Mutex::new(None);

/// Our code at `place` read `[at, at + len)` of title memory.
pub(crate) fn note_read(at: usize, len: usize, place: &'static std::panic::Location<'static>) {
    if !skip_on() || OWN.get() {
        return;
    }
    let pages = at >> 12..(at + len.max(1)).div_ceil(4096);
    let hit: Vec<usize> = {
        let owned = OWNED.read().unwrap_or_else(|e| e.into_inner());
        match owned.range(pages.clone()).next() {
            None => return,
            Some(_) => owned.range(pages).copied().collect(),
        }
    };
    {
        let mut owned = OWNED.write().unwrap_or_else(|e| e.into_inner());
        let mut needed = NEEDED.write().unwrap_or_else(|e| e.into_inner());
        for p in &hit {
            owned.remove(p);
            if needed.insert(*p) {
                LEARNED.fetch_add(1, Ordering::Relaxed);
            }
        }
    }
    #[cfg(feature = "diagnostics")]
    {
        let mut reads = STALE_READS.lock().unwrap_or_else(|e| e.into_inner());
        let e = reads.get_or_insert_with(Default::default).entry(place).or_default();
        e.0 += 1;
        e.1 += len as u64;
    }
    #[cfg(not(feature = "diagnostics"))]
    let _ = place;
}

/// Whether `VICTORY_SKIP_WC_BACK=1` ([`skip_back`]).
pub(crate) fn skip_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SKIP_WC_BACK").is_some_and(|v| v == "1"))
}

/// Pieces [`skip_back`] left on the card since the last line.
pub static SKIPPED: AtomicU64 = AtomicU64::new(0);

/// The line's text: MB a frame by class, and the counters reset.
#[cfg(feature = "diagnostics")]
pub(crate) fn put_back_text(frames: f64) -> String {
    let mut parts = Vec::new();
    for (k, name) in CLASSES.iter().enumerate() {
        let b = PUT_BACK[k].swap(0, Ordering::Relaxed);
        if b > 0 {
            parts.push(format!("{:.1} MB {name}", b as f64 / 1e6 / frames.max(1.0)));
        }
    }
    if let Some(zones) = UNDECLARED.lock().unwrap_or_else(|e| e.into_inner()).take() {
        let mut zones: Vec<_> = zones.into_iter().collect();
        zones.sort_by_key(|z| std::cmp::Reverse(z.1));
        let text: Vec<String> =
            zones.iter().take(5).map(|(z, b)| format!("{:#x}: {:.1} MB", z << 24, *b as f64 / 1e6 / frames.max(1.0))).collect();
        parts.push(format!("not declared by zone [{}]", text.join(", ")));
    }
    if let Some(reads) = STALE_READS.lock().unwrap_or_else(|e| e.into_inner()).take() {
        let mut reads: Vec<_> = reads.into_iter().collect();
        reads.sort_by_key(|r| std::cmp::Reverse(r.1.1));
        let text: Vec<String> = reads
            .iter()
            .take(8)
            .map(|(p, (n, b))| format!("{}:{} {:.0}x {:.2} MB", p.file().rsplit(['/', '\\']).next().unwrap_or(""), p.line(), *n as f64 / frames.max(1.0), *b as f64 / 1e6 / frames.max(1.0)))
            .collect();
        parts.push(format!("our reads of pages left on the card, per frame [{}]", text.join(", ")));
    }
    let skipped = SKIPPED.swap(0, Ordering::Relaxed);
    if skipped > 0 {
        parts.push(format!(
            "{:.0} pieces left on the card (VICTORY_SKIP_WC_BACK), {} pages on it, {} put back as ours read them ({} new)",
            skipped as f64 / frames.max(1.0),
            OWNED.read().unwrap_or_else(|e| e.into_inner()).len(),
            NEEDED.read().unwrap_or_else(|e| e.into_inner()).len(),
            LEARNED.swap(0, Ordering::Relaxed)
        ));
    }
    parts.join(", ")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_console_protections_fall_in_their_classes() {
        assert_eq!(class_of_protection(0x2404), 0);
        assert_eq!(class_of_protection(0x1404), 0);
        assert_eq!(class_of_protection(0x22004), 1);
        assert_eq!(class_of_protection(0x1004), 2);
        assert_eq!(class_of_protection(0x2004), 3);
        assert_eq!(class_of_protection(0x4), 4);
        assert_eq!(class_of_protection(0x801), 4);
    }
}

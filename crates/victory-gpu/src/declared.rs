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

/// Diagnostics: blocks `XMemAlloc` handed out, start -> (end, attributes):
/// what the title says of memory that is not a reservation of its own
/// (the memory type is in bits 29-31, the allocator in bits 16-23).
#[cfg(feature = "diagnostics")]
static XALLOC: RwLock<BTreeMap<usize, (usize, u64)>> = RwLock::new(BTreeMap::new());

/// `XMemAlloc` gave `[at, at + size)` for `attributes` (diagnostics builds).
pub fn xalloc(at: usize, size: usize, attributes: u64) {
    #[cfg(feature = "diagnostics")]
    if at != 0 && size != 0 {
        XALLOC.write().unwrap_or_else(|e| e.into_inner()).insert(at, (at + size, attributes));
    }
    #[cfg(not(feature = "diagnostics"))]
    let _ = (at, size, attributes);
}

/// `XMemFree` took back the block at `at` (diagnostics builds).
pub fn xfree(at: usize) {
    #[cfg(feature = "diagnostics")]
    XALLOC.write().unwrap_or_else(|e| e.into_inner()).remove(&at);
    #[cfg(not(feature = "diagnostics"))]
    let _ = at;
}

/// Diagnostics: the attributes of the `XMemAlloc` block holding `at`.
#[cfg(feature = "diagnostics")]
fn xalloc_of(at: usize) -> Option<u64> {
    let map = XALLOC.read().unwrap_or_else(|e| e.into_inner());
    map.range(..=at).next_back().filter(|(_, (end, _))| at < *end).map(|(_, (_, a))| *a)
}

/// Diagnostics: bytes put back into memory nobody declared, by the
/// `XMemAlloc` memory type and allocator of the block (`None`: not a block
/// of `XMemAlloc`'s).
#[cfg(feature = "diagnostics")]
static BY_XALLOC: std::sync::Mutex<Option<std::collections::HashMap<Option<(u64, u64)>, u64>>> = std::sync::Mutex::new(None);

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
        drop(zones);
        let key = xalloc_of(at).map(|a| (a >> 29 & 7, a >> 16 & 0xff));
        let mut by = BY_XALLOC.lock().unwrap_or_else(|e| e.into_inner());
        *by.get_or_insert_with(Default::default).entry(key).or_default() += bytes as u64;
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
    // (`VICTORY_SKIP_WC_BACK=2`: memory nobody declared too.)
    if !skip_on() || !matches!((class_of(at), skip_level()), (0, _) | (5, 2)) {
        return false;
    }
    let pages = at >> 12..(at + len.max(1)).div_ceil(4096);
    let needed = NEEDED.read().unwrap_or_else(|e| e.into_inner());
    if pages.clone().any(|p| needed.contains(&p)) {
        drop(needed);
        // The piece is put back whole: none of it may stay guarded.
        release(at, len);
        return false;
    }
    drop(needed);
    SKIPPED.fetch_add(1, Ordering::Relaxed);
    let mut fresh = Vec::new();
    {
        let mut owned = OWNED.write().unwrap_or_else(|e| e.into_inner());
        for page in pages {
            if owned.insert(page) {
                fresh.push(page);
            }
        }
    }
    if read_guard_on() {
        guard(&fresh);
    }
    true
}

/// Whether pages left on the card are guarded against any access of the
/// title's (`VICTORY_SKIP_READ_GUARD=0` turns it off): the title's CPU may
/// read what shaders wrote (run 41: mouths that did not move), and only an
/// access tells. The first access puts the page back from then on
/// ([`release`]); what it read that once is stale. Only with
/// `VICTORY_SKIP_WC_BACK=2`: write-combined memory the title does not read.
///
/// Run 42 (2, guarded): faces and mouths right, but ~10,600 pages (~41 MB)
/// came back as read, the big undeclared buffer among them, and the frame
/// went from ~123 to ~150 ms (preparing 36 -> 60 ms: refreshes look up the
/// guarded pages): memory nobody declared is shared both ways.
fn read_guard_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| skip_level() == 2 && std::env::var_os("VICTORY_SKIP_READ_GUARD").is_none_or(|v| v != "0"))
}

/// Pages made inaccessible by [`guard`], with the protection each had.
static GUARDED: std::sync::Mutex<Option<std::collections::HashMap<usize, u32>>> = std::sync::Mutex::new(None);

/// Pages [`release`] gave back since the last line, by an access fault.
static FAULTED: AtomicU64 = AtomicU64::new(0);

/// Makes `pages` (4 KiB) inaccessible, remembering their protection.
fn guard(pages: &[usize]) {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_NOACCESS, VirtualProtect, VirtualQuery};
    if pages.is_empty() {
        return;
    }
    install_handler();
    let mut guarded = GUARDED.lock().unwrap_or_else(|e| e.into_inner());
    let guarded = guarded.get_or_insert_with(Default::default);
    for &page in pages {
        let at = page << 12;
        // SAFETY: plain data, filled by the query.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: a query of our own process's memory.
        let got = unsafe { VirtualQuery(at as *const _, &mut info, size_of::<MEMORY_BASIC_INFORMATION>()) };
        if got == 0 || info.State != MEM_COMMIT || info.Protect == PAGE_NOACCESS {
            continue;
        }
        let mut old = 0;
        // SAFETY: a page of title memory whose bytes stay on the card; any
        // access of it is taken by [`on_access`].
        if unsafe { VirtualProtect(at as *const _, 4096, PAGE_NOACCESS, &mut old) } != 0 {
            guarded.insert(page, old);
        }
    }
}

/// Gives the guarded pages of `[at, at + len)` their protection back and
/// puts them back from then on ([`NEEDED`]). Returns how many it gave back.
pub(crate) fn release(at: usize, len: usize) -> usize {
    use windows_sys::Win32::System::Memory::{MEMORY_BASIC_INFORMATION, PAGE_NOACCESS, VirtualProtect, VirtualQuery};
    if !skip_on() {
        return 0;
    }
    let pages = at >> 12..(at + len.max(1)).div_ceil(4096);
    let mut given = Vec::new();
    {
        let mut guarded = GUARDED.lock().unwrap_or_else(|e| e.into_inner());
        let Some(guarded) = guarded.as_mut().filter(|g| !g.is_empty()) else {
            return 0;
        };
        for page in pages {
            let Some(old) = guarded.remove(&page) else {
                continue;
            };
            let at = page << 12;
            // SAFETY: plain data, filled by the query.
            let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
            // SAFETY: a query of our own process's memory.
            let got = unsafe { VirtualQuery(at as *const _, &mut info, size_of::<MEMORY_BASIC_INFORMATION>()) };
            // (Changed since by someone else: theirs is the current state.)
            if got != 0 && info.Protect == PAGE_NOACCESS {
                let mut was = 0;
                // SAFETY: the page's own protection, from before [`guard`].
                unsafe { VirtualProtect(at as *const _, 4096, old, &mut was) };
            }
            given.push(page);
        }
    }
    if !given.is_empty() {
        let mut owned = OWNED.write().unwrap_or_else(|e| e.into_inner());
        let mut needed = NEEDED.write().unwrap_or_else(|e| e.into_inner());
        for p in &given {
            owned.remove(p);
            if needed.insert(*p) {
                LEARNED.fetch_add(1, Ordering::Relaxed);
            }
        }
    }
    given.len()
}

/// Whether the 4 KiB page at `at` is guarded by [`guard`].
pub(crate) fn guarded(at: usize) -> bool {
    GUARDED.lock().unwrap_or_else(|e| e.into_inner()).as_ref().is_some_and(|g| g.contains_key(&(at >> 12)))
}

/// Registers [`on_access`], once: ahead of the guards' own handler.
fn install_handler() {
    use windows_sys::Win32::System::Diagnostics::Debug::AddVectoredExceptionHandler;
    static ONCE: std::sync::Once = std::sync::Once::new();
    // SAFETY: the handler only touches the guarded pages' protections.
    ONCE.call_once(|| unsafe {
        AddVectoredExceptionHandler(1, Some(on_access));
    });
}

/// An access fault on a page [`guard`] made inaccessible: it is given back
/// and the access made again.
unsafe extern "system" fn on_access(info: *mut windows_sys::Win32::System::Diagnostics::Debug::EXCEPTION_POINTERS) -> i32 {
    use windows_sys::Win32::Foundation::{EXCEPTION_ACCESS_VIOLATION, NTSTATUS};
    use windows_sys::Win32::System::Diagnostics::Debug::{EXCEPTION_CONTINUE_EXECUTION, EXCEPTION_CONTINUE_SEARCH};
    // SAFETY: the system passes the exception being dispatched.
    let r = unsafe { &*(*info).ExceptionRecord };
    if r.ExceptionCode != EXCEPTION_ACCESS_VIOLATION as NTSTATUS || r.NumberParameters < 2 {
        return EXCEPTION_CONTINUE_SEARCH;
    }
    let at = r.ExceptionInformation[1];
    // (A read of the copy the card's bytes stayed in, [`own_read`]: its safe
    // copy fails on the page, which reads as zeros and is then taken as held.)
    if !guarded(at) || OWN.get() {
        return EXCEPTION_CONTINUE_SEARCH;
    }
    let given = release(at, 1);
    if given > 0 {
        FAULTED.fetch_add(1, Ordering::Relaxed);
        #[cfg(feature = "diagnostics")]
        note_access(at, r.ExceptionAddress as usize, r.ExceptionInformation[0] == 1, given);
    }
    EXCEPTION_CONTINUE_EXECUTION
}

/// Diagnostics: accesses that gave guarded pages back, by the `XMemAlloc`
/// block they lie in (0: none): pages given back, and by whom (the faulting
/// instruction, with whether it wrote; 0: our own code).
#[cfg(feature = "diagnostics")]
static BLOCK_ACCESS: std::sync::Mutex<Option<std::collections::HashMap<usize, (u64, std::collections::HashMap<(usize, bool), u64>)>>> =
    std::sync::Mutex::new(None);

/// Diagnostics: `rip` (0: our code) read or wrote (`write`) guarded memory at
/// `at`, which gave `pages` back.
#[cfg(feature = "diagnostics")]
fn note_access(at: usize, rip: usize, write: bool, pages: usize) {
    let block = {
        let map = XALLOC.read().unwrap_or_else(|e| e.into_inner());
        map.range(..=at).next_back().filter(|(_, (end, _))| at < *end).map_or(0, |(start, _)| *start)
    };
    let mut access = BLOCK_ACCESS.lock().unwrap_or_else(|e| e.into_inner());
    let e = access.get_or_insert_with(Default::default).entry(block).or_default();
    e.0 += pages as u64;
    *e.1.entry((rip, write)).or_default() += 1;
}

/// Diagnostics: the line's text of the committed resources' memory (blocks
/// of `XMemAlloc` of 64 KiB or more): what of each is left on the card and
/// guarded, what was given back by an access, and who accessed it.
#[cfg(feature = "diagnostics")]
pub(crate) fn blocks_text() -> Option<String> {
    if !skip_on() {
        return None;
    }
    let blocks: Vec<(usize, usize, u64)> = XALLOC
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .iter()
        .filter(|(start, (end, _))| *end - **start >= 64 << 10)
        .map(|(start, (end, a))| (*start, *end, *a))
        .collect();
    let access = BLOCK_ACCESS.lock().unwrap_or_else(|e| e.into_inner()).clone().unwrap_or_default();
    let owned = OWNED.read().unwrap_or_else(|e| e.into_inner());
    let needed = NEEDED.read().unwrap_or_else(|e| e.into_inner());
    let mut lines = Vec::new();
    for (start, end, a) in blocks {
        let pages = start >> 12..end.div_ceil(4096);
        let on_card = owned.range(pages.clone()).count();
        let back = needed.range(pages).count();
        if on_card == 0 && back == 0 {
            continue;
        }
        let readers = access.get(&start).map_or(String::new(), |(_, by)| {
            let mut by: Vec<_> = by.iter().collect();
            by.sort_by_key(|b| std::cmp::Reverse(*b.1));
            let text: Vec<String> = by
                .iter()
                .take(4)
                .map(|((rip, write), n)| {
                    let who = if *rip == 0 { "ours".to_string() } else { module_of(*rip) };
                    format!("{who} {} x{n}", if *write { "w" } else { "r" })
                })
                .collect();
            text.join(" ")
        });
        lines.push(format!(
            "{start:#x}+{:#x} attr {a:#x}: {on_card} pages on the card, {back} put back [{readers}]",
            end - start
        ));
    }
    (!lines.is_empty()).then(|| format!("committed resources' memory left on the card: {}", lines.join("; ")))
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
    let _given = release(at, len);
    #[cfg(feature = "diagnostics")]
    if _given > 0 {
        note_access(at, 0, false, _given);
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

/// Diagnostics: the title's instructions that wrote guarded memory (a
/// write fault, or a store done beside the guard), by the class of what they
/// wrote ([`CLASSES`]).
#[cfg(feature = "diagnostics")]
static WRITERS: std::sync::Mutex<Option<std::collections::HashMap<usize, [u64; 6]>>> = std::sync::Mutex::new(None);

/// Diagnostics: the instruction at `rip` wrote title memory at `at`, which
/// was guarded.
#[cfg(feature = "diagnostics")]
pub(crate) fn note_writer(rip: usize, at: usize) {
    // Writers of the constant buffers the title writes after its submit:
    // each instruction once, with the title's callers.
    if crate::host::late_cb(at) {
        static SEEN: std::sync::Mutex<Vec<usize>> = std::sync::Mutex::new(Vec::new());
        let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
        if !seen.contains(&rip) && seen.len() < 64 {
            seen.push(rip);
            let callers: Vec<String> =
                title_callers().map(|c| c.iter().filter(|&&r| r != 0).map(|&r| module_of(r)).collect()).unwrap_or_default();
            tracing::info!(
                at = format_args!("{at:#x}"),
                "a late constant buffer written by {} (called from {})",
                module_of(rip),
                callers.join(" < ")
            );
        }
    }
    let class = class_of(at);
    let mut w = WRITERS.lock().unwrap_or_else(|e| e.into_inner());
    w.get_or_insert_with(Default::default).entry(rip).or_default()[class] += 1;
}

/// [`module_of`] for other modules.
#[cfg(feature = "diagnostics")]
pub(crate) fn module_name(address: usize) -> String {
    module_of(address)
}

/// The module `address` lies in (its file's name, short) and where in it.
#[cfg(feature = "diagnostics")]
fn module_of(address: usize) -> String {
    use windows_sys::Win32::System::LibraryLoader::{
        GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS, GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT, GetModuleFileNameW, GetModuleHandleExW,
    };
    let mut module = std::ptr::null_mut();
    let mut path = [0u16; 260];
    // SAFETY: an address, no name; plain queries.
    unsafe {
        let flags = GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT;
        if GetModuleHandleExW(flags, address as *const u16, &mut module) == 0 {
            return format!("{address:#x}");
        }
        let len = GetModuleFileNameW(module, path.as_mut_ptr(), path.len() as u32) as usize;
        let path = String::from_utf16_lossy(&path[..len]);
        let file = path.rsplit('\\').next().unwrap_or("?");
        let file = file.strip_prefix("victory-image-").map_or(file, |h| &h[..h.len().min(8)]);
        format!("{file}+{:#x}", address - module as usize)
    }
}

/// The title's command-list copies (`VICTORY_COPIERS=1`, one in 16 taken):
/// by the title's code that recorded them, count, bytes, and of them those
/// whose destination lies in views of physical pages (streamed memory,
/// where placed textures are).
#[cfg(feature = "diagnostics")]
static COPIERS: std::sync::Mutex<Option<std::collections::HashMap<([usize; 4], &'static str), [u64; 4]>>> =
    std::sync::Mutex::new(None);

/// Whether [`note_copy`] counts (`VICTORY_COPIERS=1`).
#[cfg(feature = "diagnostics")]
pub(crate) fn copiers_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_COPIERS").is_some_and(|v| v == "1"))
}

/// The first four return addresses in the title's own image on this
/// thread's stack, innermost first (0 past the last).
#[cfg(feature = "diagnostics")]
pub(crate) fn title_callers() -> Option<[usize; 4]> {
    use windows_sys::Win32::System::Diagnostics::Debug::RtlCaptureStackBackTrace;
    use windows_sys::Win32::System::LibraryLoader::GetModuleHandleW;
    static OURS: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    // SAFETY: the module of this process's executable.
    let ours = *OURS.get_or_init(|| unsafe { GetModuleHandleW(std::ptr::null()) } as usize);
    let mut frames = [std::ptr::null_mut(); 24];
    // SAFETY: a buffer of 24 frame slots.
    let n = unsafe { RtlCaptureStackBackTrace(1, 24, frames.as_mut_ptr(), std::ptr::null_mut()) } as usize;
    static SHOWN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    if SHOWN.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 3 {
        let all: Vec<String> = frames[..n].iter().map(|&f| module_of(f as usize)).collect();
        tracing::info!(frames = n, "title_caller's stack: {}", all.join(" < "));
    }
    let mut out = [0usize; 4];
    let mut k = 0;
    for f in frames[..n].iter().map(|&f| f as usize).filter(|&f| {
        let name = module_of(f);
        !name.starts_with("victory.exe") && !name.starts_with("0x") && name.len() > 0 && f != ours && {
            let l = name.to_ascii_lowercase();
            !l.starts_with("ntdll") && !l.starts_with("kernel") && !l.starts_with("d3d12") && !l.starts_with("ucrtbase")
        }
    }) {
        out[k] = f;
        k += 1;
        if k == 4 {
            break;
        }
    }
    (k > 0).then_some(out)
}

/// Diagnostics: a command-list copy of `kind` of `len` bytes into title
/// memory at `dst` (0: a host texture) was recorded.
#[cfg(feature = "diagnostics")]
pub fn note_copy(kind: &'static str, dst: usize, len: u64) {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    static N: AtomicU64 = AtomicU64::new(0);
    // (A tally of every kind, one in 16 of them taken.)
    if !copiers_on() || N.fetch_add(1, Relaxed) % 16 != 0 {
        return;
    }
    let caller = title_callers().unwrap_or([0; 4]);
    let streamed = dst != 0 && crate::inplace::shown_bytes(dst, (len as usize).max(1)).is_some_and(|b| b > 0);
    let mut c = COPIERS.lock().unwrap_or_else(|e| e.into_inner());
    let e = c.get_or_insert_with(Default::default).entry((caller, kind)).or_default();
    e[0] += 1;
    e[1] += len;
    if streamed {
        e[2] += 1;
        e[3] += len;
    }
}

/// The line's text of [`COPIERS`]: the 30 callers with the most bytes.
#[cfg(feature = "diagnostics")]
pub(crate) fn copiers_text() -> Option<String> {
    let c = COPIERS.lock().unwrap_or_else(|e| e.into_inner()).take()?;
    let mut c: Vec<_> = c.into_iter().collect();
    c.sort_by_key(|(_, e)| std::cmp::Reverse(e[1]));
    let text: Vec<String> = c
        .iter()
        .take(30)
        .map(|((rip, kind), e)| {
            format!(
                "{} {kind} x{} {:.1} MB (into streamed memory x{} {:.1} MB)",
                rip.iter().filter(|&&r| r != 0).map(|&r| module_of(r)).collect::<Vec<_>>().join("<"),
                e[0] * 16,
                (e[1] * 16) as f64 / 1048576.0,
                e[2] * 16,
                (e[3] * 16) as f64 / 1048576.0
            )
        })
        .collect();
    Some(format!("the title's copies (VICTORY_COPIERS, since the last line, x16 sampled): {}", text.join("; ")))
}

/// The line's text of the title's writers of guarded memory: the 40 that
/// wrote most often, a frame, and the class of what they wrote.
#[cfg(feature = "diagnostics")]
pub(crate) fn writers_text(frames: f64) -> Option<String> {
    let w = WRITERS.lock().unwrap_or_else(|e| e.into_inner()).take()?;
    let total: u64 = w.values().flat_map(|c| c.iter()).sum();
    let mut w: Vec<_> = w.into_iter().collect();
    w.sort_by_key(|(_, c)| std::cmp::Reverse(c.iter().sum::<u64>()));
    let short = ["wc", "coherent", "gpu-ro", "gpu-rw", "cpu", "undeclared"];
    let text: Vec<String> = w
        .iter()
        .take(40)
        .map(|(rip, c)| {
            let classes: Vec<String> =
                c.iter().enumerate().filter(|(_, n)| **n > 0).map(|(k, n)| format!("{}:{:.1}", short[k], *n as f64 / frames.max(1.0))).collect();
            format!("{} [{}]", module_of(*rip), classes.join(" "))
        })
        .collect();
    Some(format!(
        "the title's writers of guarded memory, per frame: {} instructions, {:.0} writes; {}",
        w.len(),
        total as f64 / frames.max(1.0),
        text.join(", ")
    ))
}

/// Whether `VICTORY_SKIP_WC_BACK` is 1 or 2 ([`skip_back`]).
pub(crate) fn skip_on() -> bool {
    skip_level() > 0
}

/// `VICTORY_SKIP_WC_BACK`: 0 off, 1 write-combined memory, 2 that and
/// memory the title did not declare. Run 41 (2 on): the fetches fell from
/// ~61 to 0.3 MB a frame and the copy-back from ~20 to ~5 ms, but mouths no
/// longer moved and faces smeared: the title's own CPU reads what shaders
/// wrote there, and only our reads are learned ([`note_read`]).
fn skip_level() -> u8 {
    static LEVEL: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *LEVEL.get_or_init(|| match std::env::var("VICTORY_SKIP_WC_BACK").as_deref() {
        Ok("1") => 1,
        Ok("2") => 2,
        _ => 0,
    })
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
    if let Some(by) = BY_XALLOC.lock().unwrap_or_else(|e| e.into_inner()).take() {
        let mut by: Vec<_> = by.into_iter().collect();
        by.sort_by_key(|b| std::cmp::Reverse(b.1));
        let text: Vec<String> = by
            .iter()
            .take(8)
            .map(|(k, b)| {
                let what = match k {
                    Some((ty, id)) => format!("XMemAlloc type {ty} allocator {id:#x}"),
                    None => "not from XMemAlloc".into(),
                };
                format!("{what}: {:.1} MB", *b as f64 / 1e6 / frames.max(1.0))
            })
            .collect();
        let blocks = XALLOC.read().unwrap_or_else(|e| e.into_inner()).len();
        parts.push(format!("not declared by XMemAlloc's attributes [{}] ({blocks} blocks alive)", text.join(", ")));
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
            "{:.0} pieces left on the card (VICTORY_SKIP_WC_BACK), {} pages on it ({} guarded), {} put back as read ({} new, {} by an access fault)",
            skipped as f64 / frames.max(1.0),
            OWNED.read().unwrap_or_else(|e| e.into_inner()).len(),
            GUARDED.lock().unwrap_or_else(|e| e.into_inner()).as_ref().map_or(0, |g| g.len()),
            NEEDED.read().unwrap_or_else(|e| e.into_inner()).len(),
            LEARNED.swap(0, Ordering::Relaxed),
            FAULTED.swap(0, Ordering::Relaxed)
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

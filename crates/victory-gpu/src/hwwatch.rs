//! Diagnostics: hardware write watchpoints on title memory (`VICTORY_HW_WATCH=1`).
//!
//! The title writes a few constant buffers after its submit call
//! (`host::card_steps`' late places). Those buffers are not guarded, so no
//! fault tells who writes them. A debug register of every thread of the
//! process watches 8 bytes of such a place for writes; the trap that follows
//! a write names the title's instruction ([`caught`], from the vectored
//! handler of `crate::watch`). Four places at most (DR0-DR3); threads made
//! later are not watched.

use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use windows_sys::Win32::Foundation::{CloseHandle, NTSTATUS};
use windows_sys::Win32::System::Diagnostics::Debug::{
    CONTEXT, CONTEXT_DEBUG_REGISTERS_AMD64, EXCEPTION_CONTINUE_EXECUTION, EXCEPTION_POINTERS, GetThreadContext,
    SetThreadContext,
};
use windows_sys::Win32::System::Diagnostics::ToolHelp::{
    CreateToolhelp32Snapshot, TH32CS_SNAPTHREAD, THREADENTRY32, Thread32First, Thread32Next,
};
use windows_sys::Win32::System::Threading::{
    GetCurrentProcessId, GetCurrentThreadId, OpenThread, ResumeThread, SuspendThread, THREAD_GET_CONTEXT,
    THREAD_SET_CONTEXT, THREAD_SUSPEND_RESUME,
};

/// Whether watchpoints are asked for.
pub(crate) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_HW_WATCH").is_some_and(|v| v == "1"))
}

/// The places watched, by debug register.
static WATCHED: Mutex<Vec<usize>> = Mutex::new(Vec::new());

/// Watches the 8 bytes holding title address `at` for writes, on every
/// thread there is now (on a thread of its own: a thread cannot suspend
/// itself).
pub(crate) fn watch(at: usize) {
    if !on() {
        return;
    }
    let at = at & !7;
    let slot = {
        let mut w = WATCHED.lock().unwrap_or_else(|e| e.into_inner());
        if w.len() >= 4 || w.contains(&at) {
            return;
        }
        w.push(at);
        w.len() - 1
    };
    tracing::info!(at = format_args!("{at:#x}"), slot, "hardware write watch set (VICTORY_HW_WATCH)");
    let _ = std::thread::Builder::new().name("victory-hwwatch".into()).spawn(move || set_all(slot, at));
}

fn set_all(slot: usize, at: usize) {
    // SAFETY: plain system calls on this process's threads; each is
    // suspended while its context is changed, and resumed.
    unsafe {
        let me = GetCurrentThreadId();
        let pid = GetCurrentProcessId();
        let snap = CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0);
        if snap.is_null() || snap as isize == -1 {
            return;
        }
        let mut entry: THREADENTRY32 = std::mem::zeroed();
        entry.dwSize = std::mem::size_of::<THREADENTRY32>() as u32;
        let mut ok = Thread32First(snap, &mut entry) != 0;
        let mut done = 0;
        while ok {
            if entry.th32OwnerProcessID == pid && entry.th32ThreadID != me {
                let thread = OpenThread(
                    THREAD_GET_CONTEXT | THREAD_SET_CONTEXT | THREAD_SUSPEND_RESUME,
                    0,
                    entry.th32ThreadID,
                );
                if !thread.is_null() {
                    if SuspendThread(thread) != u32::MAX {
                        let mut ctx: Box<Aligned> = Box::new(std::mem::zeroed());
                        ctx.0.ContextFlags = CONTEXT_DEBUG_REGISTERS_AMD64;
                        if GetThreadContext(thread, &mut ctx.0) != 0 {
                            let c = &mut ctx.0;
                            match slot {
                                0 => c.Dr0 = at as u64,
                                1 => c.Dr1 = at as u64,
                                2 => c.Dr2 = at as u64,
                                _ => c.Dr3 = at as u64,
                            }
                            // Local enable, write, 8 bytes.
                            let shift = 16 + 4 * slot as u64;
                            c.Dr7 &= !(0xf << shift);
                            c.Dr7 |= (1 << (2 * slot as u64)) | (0b01 << shift) | (0b10 << (shift + 2));
                            if SetThreadContext(thread, &ctx.0) != 0 {
                                done += 1;
                            }
                        }
                        ResumeThread(thread);
                    }
                    CloseHandle(thread);
                }
            }
            ok = Thread32Next(snap, &mut entry) != 0;
        }
        CloseHandle(snap);
        tracing::info!(threads = done, slot, "hardware write watch: threads armed");
    }
}

/// A CONTEXT on 16 bytes, as Get/SetThreadContext want it.
#[repr(C, align(16))]
struct Aligned(CONTEXT);

/// Traps told so far.
static TOLD: AtomicUsize = AtomicUsize::new(0);

/// From the vectored handler: whether this exception is a watchpoint's
/// trap; if so it is told (the instruction after the write, and what is at
/// the top of the stack) and execution goes on.
pub(crate) fn caught(info: *mut EXCEPTION_POINTERS) -> Option<i32> {
    const SINGLE_STEP: NTSTATUS = 0x8000_0004_u32 as NTSTATUS;
    // SAFETY: the system passes the exception being dispatched.
    let (r, c) = unsafe { (&*(*info).ExceptionRecord, &mut *(*info).ContextRecord) };
    if r.ExceptionCode != SINGLE_STEP || c.Dr6 & 0xf == 0 {
        return None;
    }
    let hit = (c.Dr6 & 0xf).trailing_zeros() as usize;
    c.Dr6 = 0;
    static PER: [AtomicUsize; 4] = [const { AtomicUsize::new(0) }; 4];
    let _ = TOLD.fetch_add(1, Ordering::Relaxed);
    if PER[hit.min(3)].fetch_add(1, Ordering::Relaxed) < 20 {
        let at = WATCHED.lock().ok().and_then(|w| w.get(hit).copied()).unwrap_or(0);
        // SAFETY: the faulting thread's stack, readable at its top.
        let ret = unsafe { (c.Rsp as *const u64).read_unaligned() };
        // The whole stack, through the exception dispatcher: the frames of
        // ours, raw (symbolized afterwards).
        let mut frames = [std::ptr::null_mut(); 32];
        // SAFETY: a buffer of 32 frame slots.
        let n = unsafe {
            windows_sys::Win32::System::Diagnostics::Debug::RtlCaptureStackBackTrace(0, 32, frames.as_mut_ptr(), std::ptr::null_mut())
        } as usize;
        let ours: Vec<String> = frames[..n]
            .iter()
            .map(|&f| crate::declared::module_name(f as usize))
            .filter(|m| m.starts_with("victory.exe"))
            .take(12)
            .collect();
        tracing::info!(at = format_args!("{at:#x}"), "hardware write watch stack: {}", ours.join(" < "));
        tracing::info!(
            at = format_args!("{at:#x}"),
            "hardware write watch: written by the instruction before {} (top of stack {})",
            crate::declared::module_name(r.ExceptionAddress as usize),
            crate::declared::module_name(ret as usize)
        );
    }
    Some(EXCEPTION_CONTINUE_EXECUTION)
}

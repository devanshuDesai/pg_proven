//! The cache files this server has seen whole and sound, so that a new backend maps one without
//! reading all of it.
//!
//! A cache file ends with a checksum of its cache (`store::checksum`). Reading the whole file to
//! check it costs 0.1 to 0.2 s at 1M rows of 768 dimensions (608 MB), and 1 to 2 s at 10M; a
//! backend that did that the first time it mapped each file would pay it before its first answer.
//! Instead, the backend that writes a cache file, or the first that reads it whole and finds it
//! sound, notes the file here: by its device and inode, its length, its modification and change
//! times to the nanosecond, the checksum it ends with and a hash of its name. Another backend that
//! finds the file it opened with all of these the same (from `fstat`, and the last bytes of the
//! file) maps it without reading it.
//!
//! The note is in shared memory (a segment of the DSM registry, made by the first backend that
//! asks for it; so `shared_preload_libraries` is not needed), which lives as long as the server:
//! a restart, and the reinitialisation after a backend crashes, start from nothing, and each file
//! is read whole once more. So:
//!
//! - a file changed through the file system since (written, truncated, `touch`ed, copied or
//!   renamed over) has another change time or inode: read whole again. So is one changed while a
//!   backend read it whole: that backend `fstat`s it before and after, and notes it only if the two
//!   agree. (A write through a shared map of the file changes its times on disk file systems, but
//!   not on tmpfs, where `proven.cache_dir` may be: only a process of the server's own user could
//!   do that, and none of ours does.)
//! - a fold or a rebuild writes a new file (a new inode, and for a fold a new name), which its
//!   writer notes; a note of the file it replaced matches nothing any more;
//! - another cluster on the machine, or a standby, has shared memory of its own, and a server that
//!   crashed takes its notes with it;
//! - a file whose bytes change under the file system without its knowing (bad media, a fault below
//!   it, a write to the device) keeps its times: it is not read again until the server restarts.
//!   (A backend that has the file mapped never read it again either.)
//!
//! Each note is a slot of eight words under a sequence number (a seqlock): a writer that finds the
//! slot being written gives up (the file is read whole again later), and a reader that finds it
//! being written, or written meanwhile, does not trust it.

use pgrx::prelude::*;
use std::fs::Metadata;
use std::os::unix::fs::MetadataExt;
use std::sync::atomic::{fence, AtomicU64, Ordering};

/// Slots of the table, in groups of `WAYS` that a file's device and inode choose between.
const SLOTS: usize = 4096;
const WAYS: usize = 8;
/// The table's name in the DSM registry: a library of another layout, loaded by new backends
/// while older ones still run, must not take this one's segment for its own (change the number).
const NAME: &std::ffi::CStr = c"pg_proven verified caches 1";

/// A slot: its sequence number (odd while being written, 0 if never), then a `Seen`.
#[repr(C)]
struct Slot {
    seq: AtomicU64,
    words: [AtomicU64; 7],
}

/// What a backend knows of a cache file without reading it: its `fstat`, the checksum it ends with
/// and a hash of its name (which names the index, its build, fold and fold's number).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct Seen([u64; 7]);

impl Seen {
    pub(crate) fn of(stat: &Metadata, sum: u64, name: &[u8]) -> Seen {
        let ns = |s: i64, n: i64| (s as u64).wrapping_mul(1_000_000_000).wrapping_add(n as u64);
        // (FNV-1a)
        let name = name.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &b| (h ^ b as u64).wrapping_mul(0x0100_0000_01b3));
        Seen([stat.dev(), stat.ino(), stat.size(), ns(stat.mtime(), stat.mtime_nsec()), ns(stat.ctime(), stat.ctime_nsec()), sum, name])
    }
    /// The first slot of the group this file's notes go in.
    fn group(&self) -> usize {
        let h = (self.0[0] ^ self.0[1].rotate_left(32)).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        (h >> 32) as usize % (SLOTS / WAYS) * WAYS
    }
}

/// Zeroes the table as the registry makes it.
#[pg_guard]
unsafe extern "C-unwind" fn init(ptr: *mut std::ffi::c_void) {
    // SAFETY: a new segment of the size asked for, not yet seen by any other backend.
    unsafe { std::ptr::write_bytes(ptr.cast::<u8>(), 0, SLOTS * size_of::<Slot>()) };
}

/// The table, attached once in each backend; `None` outside a server's backends (single-user mode).
fn table() -> Option<&'static [Slot]> {
    thread_local! {
        static TABLE: std::cell::Cell<Option<&'static [Slot]>> = const { std::cell::Cell::new(None) };
    }
    if let Some(t) = TABLE.get() {
        return Some(t);
    }
    // SAFETY: set before any backend runs.
    if !unsafe { pg_sys::IsUnderPostmaster } {
        return None;
    }
    let mut found = false;
    // SAFETY: the registry makes the segment once, under its lock, zeroed by `init`; it stays
    // mapped in this backend until it exits, and every word of it is only read and written as an
    // atomic.
    let t = unsafe {
        let p = pg_sys::GetNamedDSMSegment(NAME.as_ptr(), SLOTS * size_of::<Slot>(), Some(init), &mut found);
        std::slice::from_raw_parts(p.cast::<Slot>(), SLOTS)
    };
    TABLE.set(Some(t));
    Some(t)
}

/// Has this server seen the file `seen` describes whole and sound?
pub(crate) fn holds(seen: &Seen) -> bool {
    let Some(t) = table() else { return false };
    t[seen.group()..][..WAYS].iter().any(|slot| {
        let before = slot.seq.load(Ordering::Acquire);
        if before == 0 || before & 1 == 1 {
            return false;
        }
        let words: [u64; 7] = std::array::from_fn(|i| slot.words[i].load(Ordering::Relaxed));
        fence(Ordering::Acquire);
        slot.seq.load(Ordering::Relaxed) == before && words == seen.0
    })
}

/// Notes that the file `seen` describes is whole and sound: in the slot of its group that has its
/// device and inode, else in an empty one, else in place of another. Best effort.
pub(crate) fn note(seen: &Seen) {
    let Some(t) = table() else { return };
    let group = &t[seen.group()..][..WAYS];
    let same = group.iter().position(|s| s.words[0].load(Ordering::Relaxed) == seen.0[0] && s.words[1].load(Ordering::Relaxed) == seen.0[1]);
    let at = same.or_else(|| group.iter().position(|s| s.seq.load(Ordering::Relaxed) == 0)).unwrap_or(seen.0[4] as usize % WAYS);
    let slot = &group[at];
    let seq = slot.seq.load(Ordering::Relaxed);
    if seq & 1 == 1 || slot.seq.compare_exchange(seq, seq + 1, Ordering::Relaxed, Ordering::Relaxed).is_err() {
        return; // another backend is writing it
    }
    fence(Ordering::Release);
    for (w, &x) in slot.words.iter().zip(&seen.0) {
        w.store(x, Ordering::Relaxed);
    }
    slot.seq.store(seq + 2, Ordering::Release);
}

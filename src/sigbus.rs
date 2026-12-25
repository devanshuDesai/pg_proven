//! A read error under a cache file's map. A backend reads its caches through `mmap`, so a read that
//! fails (a bad sector, a file cut short under the map, a lost network device) reaches it as SIGBUS
//! where Postgres's own reads of the table, through `read`, would fail one query. Killed by a
//! signal, a backend makes the postmaster end every session and run crash recovery; with the bad
//! page still there, the next backend to read it would do the same.
//!
//! So each map of a cache file is noted here (`Guarded`), and a SIGBUS whose address lies in one of
//! them puts a page of zeros where the page was, lets the read go on, and marks that map
//! (`Guarded::failed`). Zeros fail the read checks of a segment that has them, and the checksum of a
//! file read whole; each search also asks whether its map failed before it uses what it read.
//! Either way the file is taken for damaged, as one whose bytes changed under the file system is
//! (`Mapped::found_damaged`): it is removed, every backend drops its map, the query reads the
//! table, and the cache is made again. A SIGBUS anywhere else (Postgres's dynamic shared memory on
//! a full /dev/shm, say) goes to the action there was before, as if this module were not there.
//!
//! A write through a map faults the same way where the file system cannot give the page room: a
//! copy-on-write file system near full (on btrfs a write can need new room after `posix_fallocate`
//! succeeded; round 27, A5), or a file cut short under the map. (A write error the kernel meets when
//! it writes a page back raises no signal: a flush reports it, and the writers flush before they
//! trust what they read back; round 31, A1.) So the maps a build, a fold
//! and a rebuild write their files through are noted too (`GuardedMut`): a write that faults goes
//! on into a page of memory that the file never sees, and the writer, which asks `failed` before
//! it seals, names or uses the file, discards it as it would a file it could not write. Each page
//! that faulted is a new page of the process's memory, of zeros: what the page held before the
//! fault reads back as zeros, and what is written after it reads back as written. So a writer asks
//! after its last read of the map; what it wrote to the index's pages from that read is rolled
//! back with its transaction, or the metapage is not moved to it (round 30, A1). On a file system that refuses every page from some point on, a writer
//! holds the rest of its file in memory, so a fold stops at its next 8,192 rows and a rebuild at
//! its next chunk (`Watch`); a build, written by the kernel in one call, stops only at its end.
//! Where the process cannot get such a page (`vm.overcommit_memory = 2` at its limit,
//! `vm.max_map_count`), the handler gives up and the signal kills the backend, as before.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

/// Maps noted at once in one process. A backend that reads many partitions' indexes holds a map of
/// each one's cache file, its mask, and each block of its unfolded rows (`store::blocks`: about
/// ten at most at the fold line): 32,768 slots cover 3,000 such partitions (544 KB of zeros until
/// used). A map past this many is not guarded, and a read error under it kills the backend as before.
const SLOTS: usize = 32768;

static STARTS: [AtomicUsize; SLOTS] = [const { AtomicUsize::new(0) }; SLOTS];
static LENS: [AtomicUsize; SLOTS] = [const { AtomicUsize::new(0) }; SLOTS];
static FAILED: [AtomicBool; SLOTS] = [const { AtomicBool::new(false) }; SLOTS];
/// Whether the map is written through (`GuardedMut`): its pages of memory are writable.
static WRITABLE: [AtomicBool; SLOTS] = [const { AtomicBool::new(false) }; SLOTS];
static PAGE: AtomicUsize = AtomicUsize::new(4096);
/// si_code of a machine check's SIGBUS for a damaged page no access is waiting on (Linux).
const BUS_MCEERR_AO: libc::c_int = 5;
/// A slot being filled in (no map's start: a map does not begin at the last byte of the address space).
const CLAIMED: usize = usize::MAX;
static INSTALLED: AtomicBool = AtomicBool::new(false);
static mut BEFORE: std::mem::MaybeUninit<libc::sigaction> = std::mem::MaybeUninit::uninit();

/// Sets the handler, once a process (a backend forked from a postmaster that loaded the library
/// keeps it).
pub(crate) fn install() {
    if INSTALLED.swap(true, Ordering::SeqCst) {
        return;
    }
    PAGE.store(crate::store::page_size(), Ordering::SeqCst);
    // SAFETY: sigaction with a zeroed struct filled in, and the action before ours kept where only
    // the handler reads it (after this has returned).
    unsafe {
        let mut action: libc::sigaction = std::mem::zeroed();
        action.sa_sigaction = on_sigbus as extern "C" fn(libc::c_int, *mut libc::siginfo_t, *mut libc::c_void) as usize;
        action.sa_flags = libc::SA_SIGINFO;
        libc::sigemptyset(&mut action.sa_mask);
        if libc::sigaction(libc::SIGBUS, &action, std::ptr::addr_of_mut!(BEFORE).cast()) != 0 {
            INSTALLED.store(false, Ordering::SeqCst);
        }
    }
}

extern "C" fn on_sigbus(signo: libc::c_int, info: *mut libc::siginfo_t, _context: *mut libc::c_void) {
    // SAFETY: the kernel's siginfo for this signal. Only atomics, mmap and sigaction run here, all
    // system calls or loads that are safe in a signal handler.
    unsafe {
        let addr = (*info).si_addr() as usize;
        let page = PAGE.load(Ordering::Relaxed);
        if (*info).si_code > 0 {
            for (i, (start, len)) in STARTS.iter().zip(LENS.iter()).enumerate() {
                let s = start.load(Ordering::Acquire);
                if s == 0 || s == CLAIMED {
                    continue;
                }
                let l = len.load(Ordering::Acquire);
                // (the start read again: a slot freed and claimed for another map between the two
                // loads would pair one map's start with the other's length; round 30, A7)
                if start.load(Ordering::Acquire) == s && addr >= s && addr < s + l {
                    let at = (addr & !(page - 1)) as *mut libc::c_void;
                    // (marked before the zeros are there: no read sees them with the map unmarked)
                    FAILED[i].store(true, Ordering::Release);
                    // (a written map's page takes the write; neighbouring such pages are one mapping)
                    let prot = if WRITABLE[i].load(Ordering::Acquire) { libc::PROT_READ | libc::PROT_WRITE } else { libc::PROT_READ };
                    let zeros = libc::mmap(at, page, prot, libc::MAP_PRIVATE | libc::MAP_FIXED | libc::MAP_ANONYMOUS, -1, 0);
                    if zeros != libc::MAP_FAILED {
                        return;
                    }
                    break;
                }
            }
        }
        // Not under a cache's map: the action before ours. A fault runs its access again on return,
        // and faults under that action; a signal sent by kill, or a machine check's notice of a page
        // that no access is waiting on (BUS_MCEERR_AO, which has no access to run again), is sent
        // again.
        libc::sigaction(libc::SIGBUS, std::ptr::addr_of!(BEFORE).cast(), std::ptr::null_mut());
        if (*info).si_code <= 0 || (*info).si_code == BUS_MCEERR_AO {
            libc::raise(signo);
        }
    }
}

/// A map of a cache file, noted for the handler while it lives.
pub(crate) struct Guarded {
    slot: Option<usize>,
    map: memmap2::Mmap,
}

/// Notes a map of `len` bytes at `start` in a free slot (None past SLOTS maps, or before `install`).
fn claim(start: usize, len: usize, writable: bool) -> Option<usize> {
    if start == 0 || len == 0 || !INSTALLED.load(Ordering::Relaxed) {
        return None;
    }
    // (a slot is claimed with CLAIMED before its length is set, so that two threads never fill one
    // slot, and the handler never reads a start with another map's length)
    for (i, s) in STARTS.iter().enumerate() {
        if s.load(Ordering::Relaxed) == 0 && s.compare_exchange(0, CLAIMED, Ordering::AcqRel, Ordering::Relaxed).is_ok() {
            LENS[i].store(len, Ordering::Release);
            FAILED[i].store(false, Ordering::Release);
            WRITABLE[i].store(writable, Ordering::Release);
            s.store(start, Ordering::Release);
            return Some(i);
        }
    }
    None
}

impl Guarded {
    pub(crate) fn new(map: memmap2::Mmap) -> Guarded {
        let slot = claim(map.as_ptr() as usize, map.len(), false);
        Guarded { slot, map }
    }

    /// Whether a read under this map failed (a page of it now reads as zeros), and what to call it.
    pub(crate) fn failed(&self) -> Option<String> {
        self.slot
            .is_some_and(|i| FAILED[i].load(Ordering::Acquire))
            .then(|| "a read of the cache file failed (SIGBUS): a page of the map now reads as zeros".to_owned())
    }
}

impl std::ops::Deref for Guarded {
    type Target = memmap2::Mmap;
    fn deref(&self) -> &memmap2::Mmap {
        &self.map
    }
}

impl Drop for Guarded {
    fn drop(&mut self) {
        // (before the map goes: the field drops after this)
        if let Some(i) = self.slot {
            STARTS[i].store(0, Ordering::Release);
        }
    }
}

/// A map of a cache file being written, noted for the handler while it lives: a write that faults
/// goes into a page of memory instead, and marks the map, whose file the writer then discards.
pub(crate) struct GuardedMut {
    slot: Option<usize>,
    map: memmap2::MmapMut,
}

impl GuardedMut {
    pub(crate) fn new(mut map: memmap2::MmapMut) -> GuardedMut {
        let slot = claim(map.as_mut_ptr() as usize, map.len(), true);
        GuardedMut { slot, map }
    }

    /// Whether a write through this map faulted (the file did not get those bytes), and what to call it.
    pub(crate) fn failed(&self) -> Option<String> {
        self.slot.is_some_and(|i| FAILED[i].load(Ordering::Acquire)).then(|| {
            "a write or read through the file's map failed (SIGBUS: the file system gave a page no room, as a full copy-on-write file system can, could not read it, or the file was cut short)".to_owned()
        })
    }

    /// `failed` as an error, for a writer about to seal or name the file.
    pub(crate) fn check(&self) -> std::io::Result<()> {
        match self.failed() {
            Some(why) => Err(std::io::Error::other(why)),
            None => Ok(()),
        }
    }

    /// `failed`, to ask while the map is lent out for writing.
    pub(crate) fn watch(&self) -> Watch {
        Watch(self.slot)
    }
}

/// Asks whether a write through a `GuardedMut` faulted, without the map (valid while it lives).
#[derive(Clone, Copy)]
pub(crate) struct Watch(Option<usize>);

impl Watch {
    /// An ERROR if a write faulted: the writer stops, and its file goes with the unwinding.
    pub(crate) fn stop_if_failed(&self, file: &std::path::Path) {
        if self.0.is_some_and(|i| FAILED[i].load(Ordering::Acquire)) {
            pgrx::error!("calipers: could not write cache file {}: a write or read through the file's map failed (SIGBUS: the file system gave a page no room, as a full copy-on-write file system can, could not read it, or the file was cut short)", file.display());
        }
    }
}

impl std::ops::Deref for GuardedMut {
    type Target = memmap2::MmapMut;
    fn deref(&self) -> &memmap2::MmapMut {
        &self.map
    }
}

impl std::ops::DerefMut for GuardedMut {
    fn deref_mut(&mut self) -> &mut memmap2::MmapMut {
        &mut self.map
    }
}

impl AsMut<[u8]> for GuardedMut {
    fn as_mut(&mut self) -> &mut [u8] {
        &mut self.map[..]
    }
}

impl Drop for GuardedMut {
    fn drop(&mut self) {
        // (before the map goes: the field drops after this)
        if let Some(i) = self.slot {
            STARTS[i].store(0, Ordering::Release);
        }
    }
}

/// For tests (`cache_map_late`, `cache_map_late_copy`): does to the page at `addr` what the handler
/// does for a fault there, as if a write or read through that map had just faulted.
pub(crate) fn fault_for_tests(addr: usize) {
    let page = PAGE.load(Ordering::Relaxed);
    for (i, (start, len)) in STARTS.iter().zip(LENS.iter()).enumerate() {
        let s = start.load(Ordering::Acquire);
        if s != 0 && s != CLAIMED && addr >= s && addr < s + len.load(Ordering::Acquire) {
            FAILED[i].store(true, Ordering::Release);
            let prot = if WRITABLE[i].load(Ordering::Acquire) { libc::PROT_READ | libc::PROT_WRITE } else { libc::PROT_READ };
            // SAFETY: a page of a map this process noted, replaced as the handler replaces it.
            unsafe { libc::mmap((addr & !(page - 1)) as *mut libc::c_void, page, prot, libc::MAP_PRIVATE | libc::MAP_FIXED | libc::MAP_ANONYMOUS, -1, 0) };
            return;
        }
    }
}

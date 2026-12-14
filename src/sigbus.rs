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

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

/// Maps noted at once in one process. A backend that reads many partitions' indexes holds a map of
/// each one's cache file, its mask, and each block of its unfolded rows (`store::blocks`: about
/// ten at most at the fold line): 32,768 slots cover 3,000 such partitions (544 KB of zeros until
/// used). A map past this many is not guarded, and a read error under it kills the backend as before.
const SLOTS: usize = 32768;

static STARTS: [AtomicUsize; SLOTS] = [const { AtomicUsize::new(0) }; SLOTS];
static LENS: [AtomicUsize; SLOTS] = [const { AtomicUsize::new(0) }; SLOTS];
static FAILED: [AtomicBool; SLOTS] = [const { AtomicBool::new(false) }; SLOTS];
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
                if s != 0 && s != CLAIMED && addr >= s && addr < s + len.load(Ordering::Acquire) {
                    let at = (addr & !(page - 1)) as *mut libc::c_void;
                    // (marked before the zeros are there: no read sees them with the map unmarked)
                    FAILED[i].store(true, Ordering::Release);
                    let zeros = libc::mmap(at, page, libc::PROT_READ, libc::MAP_PRIVATE | libc::MAP_FIXED | libc::MAP_ANONYMOUS, -1, 0);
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

impl Guarded {
    pub(crate) fn new(map: memmap2::Mmap) -> Guarded {
        let (start, len) = (map.as_ptr() as usize, map.len());
        let mut slot = None;
        if start != 0 && len > 0 && INSTALLED.load(Ordering::Relaxed) {
            // (a slot is claimed with CLAIMED before its length is set, so that two threads never
            // fill one slot, and the handler never reads a start with another map's length)
            for (i, s) in STARTS.iter().enumerate() {
                if s.load(Ordering::Relaxed) == 0 && s.compare_exchange(0, CLAIMED, Ordering::AcqRel, Ordering::Relaxed).is_ok() {
                    LENS[i].store(len, Ordering::Release);
                    FAILED[i].store(false, Ordering::Release);
                    s.store(start, Ordering::Release);
                    slot = Some(i);
                    break;
                }
            }
        }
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

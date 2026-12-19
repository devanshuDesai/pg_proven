//! pg_proven: an index access method for pgvector columns whose nearest-neighbour results are
//! exact, on the `proven` engine.
//!
//! ```sql
//! CREATE EXTENSION vector; CREATE EXTENSION pg_proven;
//! CREATE INDEX ON items USING proven (embedding vector_cosine_ops);
//! SELECT id FROM items ORDER BY embedding <=> $1 LIMIT 10;   -- the same rows a sequential scan gives
//! SET proven.recall = 0.95;                                   -- or: about 95% of them, faster
//! SET proven.probes = 40;                                     -- or: exactly the 40 nearest lists
//! ```

use pgrx::guc::{GucContext, GucFlags, GucRegistry, GucSetting};
use pgrx::prelude::*;

mod am;
mod fold;
mod maxsim;
mod policy;
mod preload;
mod rebuild;
mod reindex;
mod serial;
mod sigbus;
mod store;
mod tableread;
mod verified;
mod vquery;

::pgrx::pg_module_magic!(name, version);

/// The tail and hedge the recall table is measured with, at build and whenever the index grows,
/// whatever the session has set; a search whose lists `proven.recall` chose uses them too, so it
/// finds what the table says. (They are proven.tail's and proven.hedge's defaults.)
pub(crate) const MEASURED: proven::Tail = proven::Tail { share: 0.5, hedge: 0.4, half_basis: true, short_basis: false };

/// Sets a background worker's handler for `signo`: Postgres 18 calls the backend's function
/// `pqsignal_be`, Postgres 17 `pqsignal`.
///
/// # Safety
/// As for the Postgres functions: call it in a background worker before it unblocks its signals.
pub(crate) unsafe fn set_signal(signo: u32, handler: pg_sys::pqsigfunc) {
    // SAFETY: as the caller's.
    unsafe {
        #[cfg(not(feature = "pg17"))]
        pg_sys::pqsignal_be(signo as i32, handler);
        #[cfg(feature = "pg17")]
        pg_sys::pqsignal(signo as i32, handler);
    }
}

/// The settings of a pg_proven background worker, over those a database or role sets for its
/// users' sessions (`ALTER DATABASE ... SET`, `ALTER ROLE ... SET`, which reach a worker's
/// connection too), as autovacuum's: a `transaction_timeout` or `statement_timeout` set for an
/// application must not end a verification, a rebuild, a fold-forward or a fold, each a long
/// transaction (red team round 29, A2; before, only the REINDEX worker had them). Read committed,
/// so that a transaction keeps no snapshot once its active one is popped. `lock_timeout`: the
/// worker's own.
pub(crate) unsafe fn worker_settings(lock_timeout: &std::ffi::CStr) {
    let set = |name: &std::ffi::CStr, value: &std::ffi::CStr| {
        // SAFETY: the worker's own settings.
        unsafe { pg_sys::SetConfigOption(name.as_ptr(), value.as_ptr(), pg_sys::GucContext::PGC_SUSET, pg_sys::GucSource::PGC_S_OVERRIDE) }
    };
    set(c"zero_damaged_pages", c"off");
    set(c"statement_timeout", c"0");
    set(c"transaction_timeout", c"0");
    set(c"idle_in_transaction_session_timeout", c"0");
    set(c"lock_timeout", lock_timeout);
    set(c"default_transaction_isolation", c"read committed");
    set(c"default_transaction_read_only", c"off");
    // SAFETY: a plain read of the server's setting.
    let off = unsafe { pg_sys::synchronous_commit } <= pg_sys::SyncCommitLevel::SYNCHRONOUS_COMMIT_OFF as std::ffi::c_int;
    set(c"synchronous_commit", if off { c"off" } else { c"local" });
}

/// For a long read's ticks: a process whose postmaster has died exits (red team round 29, A1). A
/// check for interrupts does not look, and an orphan that went on reading would keep the old
/// shared memory attached, so that a new postmaster would not start.
pub(crate) fn exit_if_orphaned() {
    // SAFETY: Postgres's own test, a read of the postmaster's pipe; and an exit as on its death.
    unsafe {
        if pg_sys::IsUnderPostmaster && !pg_sys::PostmasterIsAliveInternal() {
            pg_sys::proc_exit(1);
        }
    }
}

/// Lists a search scans, nearest first; 0 scans them all, which makes the result exact.
pub(crate) static PROBES: GucSetting<i32> = GucSetting::<i32>::new(0);
/// The share of the true nearest rows a scan should find; 1 means all of them, exactly.
pub(crate) static RECALL: GucSetting<f64> = GucSetting::<f64>::new(1.0);
/// How much of its worst case the unread part of a row is weighed at when only some lists are read:
/// the sketch and the levels past the first use this share, the first level halfway from it to 1.
pub(crate) static TAIL: GucSetting<f64> = GucSetting::<f64>::new(MEASURED.share);
/// When only some lists are read, the least share of each row's bounds' half-width that counts as
/// overlap with the k-th row's: more hands the executor more rows to check and misses fewer.
pub(crate) static HEDGE: GucSetting<f64> = GucSetting::<f64>::new(MEASURED.hedge);
/// When only some lists are read, whether the query is rotated with a 16-bit copy of the index's
/// basis (`proven::Tail::half_basis`): half the bytes to read, and memory in each backend. `auto`
/// above `HALF_BASIS_ABOVE` dimensions (see `half_basis`), `on` always, `off` never.
#[derive(PostgresGucEnum, Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum HalfBasis {
    #[name = c"auto"]
    Auto,
    #[name = c"on"]
    On,
    #[name = c"off"]
    Off,
    // The other spellings Postgres takes for a boolean, as the setting was one before `auto`.
    #[name = c"true"]
    #[hidden = true]
    True,
    #[name = c"false"]
    #[hidden = true]
    False,
    #[name = c"yes"]
    #[hidden = true]
    Yes,
    #[name = c"no"]
    #[hidden = true]
    No,
    #[name = c"1"]
    #[hidden = true]
    One,
    #[name = c"0"]
    #[hidden = true]
    Zero,
}
pub(crate) static HALF_BASIS: GucSetting<HalfBasis> = GucSetting::<HalfBasis>::new(HalfBasis::Auto);

/// Dimensions above which `proven.half_basis = auto` rotates with the 16-bit copy. At 768 the
/// stored basis is 1.5 MB. There the copy was 1.0 to 1.1 times faster from 32 lists in the kernel
/// alone (0.95 times at 512 lists), and with 64 clients on 4 cores it lost 11% to 17% of the queries
/// a second: each backend's copy pushes the others' out of the processor's cache, where the stored
/// basis, one map for all, stays. At 1,536 the copy was 1.10 to 1.37 times faster in the kernel; at
/// 3,072, 1.22 to 1.37 times in Postgres.
const HALF_BASIS_ABOVE: usize = 1024;

/// Whether a search of some lists in `d` dimensions rotates with the 16-bit copy of the basis.
pub(crate) fn half_basis(d: usize) -> bool {
    match HALF_BASIS.get() {
        HalfBasis::Auto => d > HALF_BASIS_ABOVE,
        HalfBasis::On | HalfBasis::True | HalfBasis::Yes | HalfBasis::One => true,
        HalfBasis::Off | HalfBasis::False | HalfBasis::No | HalfBasis::Zero => false,
    }
}

/// Experiment: whether a search rotates the query with the basis's int16 copy
/// (`proven::Tail::short_basis`), whose error is proved, so searches of every list may use it too.
pub(crate) static INT16_BASIS: GucSetting<bool> = GucSetting::<bool>::new(true);

/// Dimensions up to which `proven.int16_basis` makes the copy (its error bound costs a Gram matrix
/// and a Cholesky factor in each backend: 30 ms at 768 dimensions, growing with the cube).
const INT16_BASIS_UP_TO: usize = 1024;

/// Whether a search in `d` dimensions rotates with the int16 copy (`proven.int16_basis`).
pub(crate) fn short_basis(d: usize) -> bool {
    INT16_BASIS.get() && d <= INT16_BASIS_UP_TO
}

/// Experiment: whether a backend's int16 copy of a basis reads its codes from one file all
/// backends map (`share_short_codes`), instead of from its own memory.
pub(crate) static INT16_SHARED: GucSetting<bool> = GucSetting::<bool>::new(true);

/// One copy of each int16 basis copy's codes for all backends (`proven::ShareCodes`): a file in
/// `pg_proven_short` under the data directory, named by a hash of the codes, written once (by a
/// rename, never changed after), mapped read-only and locked in memory, so that backends that
/// take turns on a core read the same pages, as they do the stored basis. The kernel checks the
/// codes equal to its own before it uses them. (An experiment: the files are never removed, and
/// their locked pages are not counted in `store::LOCK_AT_MOST`.)
fn share_short_codes(codes: &[i16]) -> Option<&'static [i16]> {
    use std::hash::{Hash, Hasher};
    static MAPS: std::sync::Mutex<Vec<(u64, &'static [i16])>> = std::sync::Mutex::new(Vec::new());
    if !INT16_SHARED.get() {
        return None;
    }
    let mut hasher = std::hash::DefaultHasher::new();
    codes.hash(&mut hasher);
    let key = hasher.finish();
    let mut maps = MAPS.lock().ok()?;
    if let Some(&(_, shared)) = maps.iter().find(|&&(k, shared)| k == key && shared == codes) {
        return Some(shared);
    }
    // (the backend's working directory is the data directory)
    let dir = std::path::Path::new("pg_proven_short");
    let _ = std::fs::create_dir(dir);
    let bytes = unsafe { std::slice::from_raw_parts(codes.as_ptr().cast::<u8>(), size_of_val(codes)) };
    let path = dir.join(format!("{key:016x}-{}.i16", codes.len()));
    if !std::fs::metadata(&path).is_ok_and(|m| m.len() == bytes.len() as u64) {
        let temp = dir.join(format!("{key:016x}.{}.tmp", std::process::id()));
        if std::fs::write(&temp, bytes).and_then(|()| std::fs::rename(&temp, &path)).is_err() {
            let _ = std::fs::remove_file(&temp);
            return None;
        }
    }
    let map = unsafe { memmap2::Mmap::map(&std::fs::File::open(&path).ok()?) }.ok()?;
    // (locked in memory, as the basis is (`store::lock_basis`), and compared after the lock: no
    // check covers these pages after that, and a locked page is never dropped and read again from
    // a damaged block. Where the lock fails, the backend keeps its own codes.)
    if map.lock().is_err() || &map[..] != bytes {
        return None;
    }
    // (kept for the backend's life: one map a basis it has searched)
    let map: &'static memmap2::Mmap = Box::leak(Box::new(map));
    let shared = unsafe { std::slice::from_raw_parts(map.as_ptr().cast::<i16>(), codes.len()) };
    maps.push((key, shared));
    Some(shared)
}

/// The tail and hedge the build measures its table with (`MEASURED`), and the copy of the basis as
/// `proven.half_basis = auto` takes it in `d` dimensions.
pub(crate) fn measured(d: usize) -> proven::Tail {
    proven::Tail { half_basis: d > HALF_BASIS_ABOVE, ..MEASURED }
}
/// Rows the first search of a scan aims for; 0 takes the query's LIMIT as the planner saw it.
pub(crate) static K: GucSetting<i32> = GucSetting::<i32>::new(0);
/// Rows each query vector's stream of a MaxSim scan hands out at most; 0: no limit.
pub(crate) static MAXSIM_DEPTH: GucSetting<i32> = GucSetting::<i32>::new(0);
/// The check of a `calibrate_with` option as it is set (CREATE INDEX, ALTER INDEX, a restore):
/// one SELECT (or VALUES) statement with no semicolon and no INTO, so that `proven_recalibrate`
/// can run it as a subquery. A syntax error is raised as the parser raises it.
#[pg_guard]
unsafe extern "C-unwind" fn check_calibrate_with(value: *const std::ffi::c_char) {
    if value.is_null() {
        return;
    }
    // SAFETY: the option's text, in the caller's transaction; the parse tree is read, not kept.
    let one_select = unsafe {
        let parsed = pg_sys::raw_parser(value, pg_sys::RawParseMode::RAW_PARSE_DEFAULT);
        !parsed.is_null() && (*parsed).length == 1 && {
            let raw = (*(*parsed).elements).ptr_value.cast::<pg_sys::RawStmt>();
            let stmt = (*raw).stmt;
            // (stmt_len is 0 for a statement that runs to the end of the text, with no semicolon)
            (*raw).stmt_len == 0
                && !stmt.is_null()
                && (*stmt).type_ == pg_sys::NodeTag::T_SelectStmt
                && (*stmt.cast::<pg_sys::SelectStmt>()).intoClause.is_null()
        }
    };
    if !one_select {
        ereport!(
            ERROR,
            PgSqlErrorCode::ERRCODE_INVALID_PARAMETER_VALUE,
            "calibrate_with must be one SELECT statement, with no semicolon and no INTO"
        );
    }
}
/// A directory for the indexes' cache files other than `$PGDATA/pg_proven` (see `store::roots`).
pub(crate) static CACHE_DIR: GucSetting<Option<std::ffi::CString>> = GucSetting::<Option<std::ffi::CString>>::new(None);
/// Are cache files under `$PGDATA` put where base backups and pg_rewind copy them (see `store::roots`)?
pub(crate) static CACHE_IN_BACKUPS: GucSetting<bool> = GucSetting::<bool>::new(true);
/// Seconds a cache file that a fold (or a cache made again) replaced stays (see `store::remove_others`).
pub(crate) static REPLACED_CACHE_KEEP: GucSetting<i32> = GucSetting::<i32>::new(3600);
/// Does vacuum take the rows it removes out of the cache file and the pages at once (see
/// `store::fold`)?
pub(crate) static ERASE_REMOVED: GucSetting<bool> = GucSetting::<bool>::new(false);
/// The most rows of an index whose view a standby's scan makes itself (`once::overlay`).
pub(crate) static VIEW_ROWS_MAX: GucSetting<i32> = GucSetting::<i32>::new(2_000_000);
/// Kilobytes of its own memory a backend keeps for the unfolded rows of indexes it is not
/// scanning (see `store::keep_within_budget`).
pub(crate) static DELTA_MEMORY: GucSetting<i32> = GucSetting::<i32>::new(65536);
/// Most kilobytes of filter column orders a backend keeps (`store::ColumnOrder`; 0: none).
pub(crate) static FILTER_ORDER_MEMORY: GucSetting<i32> = GucSetting::<i32>::new(65536);
/// Most threads a build or a cache's rebuild takes on this server (0: as many as the machine has
/// cores), whatever an index's `build_threads` or a session's settings ask (round 26, A8).
pub(crate) static MAX_BUILD_THREADS: GucSetting<i32> = GucSetting::<i32>::new(0);

/// Threads for a build or a cache's rebuild that asked for `wanted`: no more than
/// `max_parallel_workers` + 1 (as Postgres's own parallel builds take their workers from that
/// pool), `proven.max_build_threads` (the server's cap, a setting a session cannot change) and the
/// machine's cores; at least 1.
pub(crate) fn capped_threads(wanted: usize) -> usize {
    // SAFETY: a setting's value, read in the backend's own thread.
    let pool = unsafe { pg_sys::max_parallel_workers }.max(0) as usize + 1;
    let cap = match MAX_BUILD_THREADS.get() {
        0 => usize::MAX,
        k => k.max(1) as usize,
    };
    wanted.min(pool).min(cap).min(std::thread::available_parallelism().map_or(1, |n| n.get())).max(1)
}
/// Whether a search asks the system for the bytes of the lists it reads before reading them
/// (`am::advise`): `auto` once a search in this backend waited on the disk, `on` always, `off` never.
#[derive(PostgresGucEnum, Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Prefetch {
    #[name = c"auto"]
    Auto,
    #[name = c"on"]
    On,
    #[name = c"off"]
    Off,
}
pub(crate) static PREFETCH: GucSetting<Prefetch> = GucSetting::<Prefetch>::new(Prefetch::Auto);
/// For tests: the point at which a proven operation fails on purpose (see `fault`).
static FAULT: GucSetting<Option<std::ffi::CString>> = GucSetting::<Option<std::ffi::CString>>::new(None);

/// Is `proven.inject_fault` set to `point`? Only in a server started with `PG_PROVEN_FAULTS=1` in
/// its environment (the tests' servers): in any other, the setting does nothing, and the first point
/// it names says so in a WARNING.
pub(crate) fn fault(point: &str) -> bool {
    static ALLOWED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    static WARNED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    // (one point, or several separated by commas)
    if !FAULT.get().is_some_and(|f| f.as_bytes().split(|&b| b == b',').any(|p| p.trim_ascii() == point.as_bytes())) {
        return false;
    }
    let allowed = *ALLOWED.get_or_init(|| std::env::var_os("PG_PROVEN_FAULTS").is_some_and(|v| v == "1"));
    if !allowed && !WARNED.swap(true, std::sync::atomic::Ordering::Relaxed) {
        pgrx::warning!("proven.inject_fault is ignored: the server was not started with PG_PROVEN_FAULTS=1 in its environment");
    }
    allowed
}

static mut RELOPT_KIND: pg_sys::relopt_kind::Type = 0;

pub(crate) fn relopt_kind() -> pg_sys::relopt_kind::Type {
    // SAFETY: written once in _PG_init, before any index of ours is opened.
    unsafe { RELOPT_KIND }
}

#[pg_guard]
pub extern "C-unwind" fn _PG_init() {
    sigbus::install();
    #[cfg(feature = "pg18")]
    am::explain::install();
    GucRegistry::define_int_guc(
        c"proven.probes",
        c"Lists a proven index scan searches, nearest first; 0 searches all of them.",
        c"With 0 the rows returned are exactly the nearest ones. A positive number searches only that many lists: faster, and rows in the other lists are missed. A search of that many lists that finds fewer rows than the LIMIT (as under filter quals that keep few rows) searches four times as many, and so on, until it has them or has searched every list. Under quals that keep so few rows that the lists it would skip hold no more than one kept row for every 8 lists, it searches every list: that costs less than finding the nearest lists, and the answer is exact.",
        &PROBES,
        0,
        i32::MAX,
        GucContext::Userset,
        GucFlags::default(),
    );
    GucRegistry::define_float_guc(
        c"proven.recall",
        c"The share of the true nearest rows a proven index scan should find; 1 finds them all.",
        c"Below 1, a scan searches the fewest lists that found this share of the true 10 nearest when the index was built (measured on its own rows). It was measured at proven.tail 0.5 and proven.hedge 0.4, whatever the session building the index had set, and such a scan searches those lists with the same 0.5 and 0.4, ignoring the session's proven.tail and proven.hedge. An index built before proven.hedge's default became 0.4 keeps the table it measured at 0.25 until it is rebuilt (its scans run at 0.4, which finds at least as much as a rule). Under filter quals it searches more lists, since the nearest rows the quals keep are farther out: as many more as the build measured it took to reach the same share under a filter of its own that keeps one row in 100 (proven_filtered_recall), scaled to the share of rows the quals keep. Rows added since, and queries unlike the rows, can do worse: proven_calibrate measures the table on a sample of real queries and stores it, and a scan then reads that table in place of the build's until the index is built again. proven.probes, if set, takes precedence (and then proven.tail and proven.hedge apply).",
        &RECALL,
        0.0,
        1.0,
        GucContext::Userset,
        GucFlags::default(),
    );
    GucRegistry::define_float_guc(
        c"proven.tail",
        c"In a search of only some lists, the weight given to the part of a row not yet read; 1 is its worst case and proves.",
        c"A search of every list always proves each row it drops. A search of some lists has already given up rows, so it drops a row once the part not yet read cannot bring it into the result: the sketch and the levels past the first weigh that part at this share of its worst case, the first level at halfway from it to 1 (0.75 at the default 0.5). It goes toward 1 with the cube of the share of the lists searched, so that a search of nearly every list nearly proves. Used by a search whose lists proven.probes named; one whose lists proven.recall chose uses 0.5, the share its table was measured with. Less drops more rows a list, most of them on the queries that are slowest, so the same recall takes more lists for a shorter tail: at Cohere's 10M rows, 0.35 with 1.5 to 2 times the lists gave the same recall up to about 0.98, with a 95th percentile 20% to 35% lower (all in memory) and half the bytes read from disk (with 4 GB of memory for a 7.2 GB cache). It cannot reach the highest recall: 0.994 at most there.",
        &TAIL,
        0.05,
        1.0,
        GucContext::Userset,
        GucFlags::default(),
    );
    GucRegistry::define_float_guc(
        c"proven.hedge",
        c"In a search of only some lists, the least share of each row's bounds that counts as overlap with the k-th nearest; more finds more and hands the executor more rows to check.",
        c"A row's bounds hold its true distance, which sits near their centre. A search of some lists returns the rows whose bounds, narrowed around their centre to this share, overlap the k-th row's (and sets its bar to halfway from this share to 1). A row keeps more when two standard deviations of what its codes got wrong are more: in few dimensions they can be all of its bounds, and a fixed share then misses neighbours however many lists are searched. The share goes toward 1 with the cube of the share of the lists searched. 1 returns every overlap. On Cohere's 10M embeddings at 512 lists, 0.25 found 97.7% of the true 10 nearest with the executor checking 16 rows, 0.4 found 98.8% with 21 rows, and 0.5 found 98.9% (what a search that proves finds in those lists) with 25 rows. A search of every list ignores it, and so does one whose lists proven.recall chose: that uses 0.4, the hedge its table was measured with.",
        &HEDGE,
        0.0,
        1.0,
        GucContext::Userset,
        GucFlags::default(),
    );
    GucRegistry::define_enum_guc(
        c"proven.half_basis",
        c"In a search of only some lists, rotate the query with a 16-bit copy of the index's basis: auto (above 1,024 dimensions), on, or off. Faster at high dimensions; memory in each backend.",
        c"Before it reads a row, a search rotates the query with the index's basis, a pass over about d x d numbers (33 MB at 3,072 dimensions, half of a search's time at 32 lists). A search of some lists, which already gives up rows, may use a copy rounded to 16 bits, half the bytes, and counts that rounding at six standard deviations in each row's bounds: on 3,072-dimension embeddings, 1.22 to 1.37 times faster at the same recall. Each backend makes the copy the first time it needs it (55 ms at 3,072 dimensions, 12 ms at 1,536) and keeps it while it keeps the index mapped: 17 MB of its own memory at 3,072 dimensions, 3.8 MB at 1,536. At 768 dimensions it gained little alone, and with 64 clients on 4 cores it cost 11% to 17% of the queries a second, as each backend's copy pushed the others' out of the processor's cache: auto (the default) makes it only above 1,024 dimensions. Off, searches use the stored basis, one map for all backends, and backends make no copy. A search of every list always uses the stored basis. Only on x86 machines with AVX-512 or F16C; elsewhere it does nothing.",
        &HALF_BASIS,
        GucContext::Userset,
        GucFlags::default(),
    );
    GucRegistry::define_bool_guc(
        c"proven.int16_basis",
        c"Experiment: rotate the query with an int16 copy of the index's basis (error proved), at 1,024 dimensions or fewer.",
        c"Before it reads a row, a search rotates the query with the index's basis. With this on, each backend makes a copy of the basis in 16-bit integers with one scale a row (half the bytes of the stored basis: 0.8 MB at 768 dimensions), proves a bound on what the copy changes in the rotated query, and adds that bound to every row's bounds, so a search of every list still proves its answer. The copy is made the first time a backend searches the index (30 ms at 768 dimensions) and kept while the index is mapped; with proven.int16_shared on, its codes are then read from one file that all backends map. Off, searches use the stored basis, one map for all backends. Where proven.half_basis applies, the 16-bit float copy is used instead. Only on x86 machines with AVX2; elsewhere it does nothing.",
        &INT16_BASIS,
        GucContext::Userset,
        GucFlags::default(),
    );
    GucRegistry::define_bool_guc(
        c"proven.int16_shared",
        c"Experiment: backends read the int16 basis copy's codes from one shared file (checked) instead of their own memory.",
        c"The file is pg_proven_short/<hash>-<codes>.i16 under the data directory, written once by a rename and never changed; each backend locks its pages in memory and checks it equal to the codes it made before it uses it, and uses its own codes where it is not or where the lock fails (RLIMIT_MEMLOCK). Takes effect when a backend makes its copy (its first search of an index after it maps the cache). The files are not removed.",
        &INT16_SHARED,
        GucContext::Userset,
        GucFlags::default(),
    );
    proven::share_short_codes(share_short_codes);
    GucRegistry::define_int_guc(
        c"proven.maxsim_depth",
        c"Rows each query vector's stream of a proven scan ordered by a set of vectors (<<=>>, <<->>) reads at most; 0 reads as many as the answer needs.",
        c"Such a scan reads one ordered scan of the index for each query vector and scores the rows they meet from the table. With 0 (and proven.recall 1) it reads each stream until no row it has not scored can be nearer than the next row it hands out: the rows come out exactly in the operator's order. A positive number stops each stream after that many rows; the rows met are then handed out in their exact order, a row no stream met is missed, and a scan that runs out of rows met reads each stream twice as deep.",
        &MAXSIM_DEPTH,
        0,
        i32::MAX,
        GucContext::Userset,
        GucFlags::default(),
    );
    GucRegistry::define_int_guc(
        c"proven.k",
        c"Rows a proven index scan prepares for at first; 0 uses the query's LIMIT.",
        c"With 0, a scan prepares for the LIMIT the planner saw (10 if it saw none, as with a LIMIT given as a parameter). A scan that is asked for more rows than it prepared searches again: for four times as many, or, where fewer rows than the LIMIT came through and they kept less than half the share the last search was sized for, for the share they kept (two to 16 times as many).",
        &K,
        0,
        1_000_000,
        GucContext::Userset,
        GucFlags::default(),
    );
    GucRegistry::define_string_guc(
        c"proven.cache_dir",
        c"A directory for proven's cache files, in place of $PGDATA/pg_proven: a RAM-backed file system keeps an index's bytes on disk once.",
        c"Searches read a cache file that every backend maps, made from what the index's pages hold (which are what is logged, replicated and backed up). By default it is under $PGDATA/pg_proven, where in format 4 (codes_in_pages) the index takes its size twice on disk. Set to a directory on a RAM-backed file system (/dev/shm, say), the caches go there instead (under a subdirectory for this cluster), and are made again after a reboot (from the table in format 5, from the pages by the first search in format 4). They then take memory that cannot be evicted, the whole index, rather than page cache. A cache that does not fit there goes to $PGDATA/pg_proven. Set it in postgresql.conf before the server starts: files under a directory it no longer names are not removed.",
        &CACHE_DIR,
        GucContext::Sighup,
        GucFlags::default(),
    );
    GucRegistry::define_enum_guc(
        c"proven.prefetch",
        c"Whether a search asks the system for the rows it is about to read past their first level, before it reads them: auto (once a search here waited on the disk often), on, or off.",
        c"A search reads the sketches of the lists it probes in runs, which the system reads ahead by itself; the rows they let through, a few a list, then go on to the first and deeper levels one at a time, scattered through the file. When the cache file is not all in memory, each page of those it lacks is a page fault that waits for the disk, one after another. With this, the search hands the system each list's rows in doubt at once (madvise MADV_WILLNEED), so that the disk reads them together, and the backend maps the first level for random reads too while it asks, so that a page it lacks costs that page, not a read-ahead window of the list. The advice costs a system call a row, so a search that needs none pays for it (8.97 ms against 2.87 at Cohere's 10M rows): auto (the default) asks in a backend once one of its searches had more than 128 major page faults, and stops after 128 searches in a row with fewer.",
        &PREFETCH,
        GucContext::Userset,
        GucFlags::default(),
    );
    // SAFETY: the assign hook is a #[pg_guard] function.
    unsafe { GucRegistry::define_bool_guc_with_hooks(
        c"proven.rewrite_policies",
        c"Rewrite row-level security policies of the form col IN (SELECT ...) or EXISTS (SELECT ... WHERE inner = col ...) so that a proven index holding col answers them.",
        c"Postgres keeps such a policy as a filter above the index scan and takes it to keep half the rows: the index never sees the tenants, and a scan for one tenant's nearest rows hands out rows of all of them. On (the default), before a query is planned, a policy of either form on a column that a proven index holds as a filter column is rewritten as col = ANY (ARRAY(SELECT ...)): the subquery runs once, before the scan, and the index searches only the rows of the values it returns. The forms are equal for every row. A subquery that refers to the row other than in that one equality, or calls volatile functions, is left as it is, and so is an EXISTS whose other conditions apply a function that is not leakproof to a column. Changing the setting makes the backend's saved plans again, as DISCARD PLANS does.",
        &policy::REWRITE_POLICIES,
        GucContext::Userset,
        GucFlags::default(),
        None,
        Some(policy::rewrite_policies_assign),
        None,
    ) };
    // SAFETY: the assign hook is a #[pg_guard] function.
    unsafe { GucRegistry::define_bool_guc_with_hooks(
        c"proven.skip_unread_distance",
        c"In SELECT ... ORDER BY col <=> $1 LIMIT k over a proven index, do not compute the distance a second time for a hidden column nothing reads.",
        c"The plan keeps the ORDER BY expression as a hidden column, which Postgres drops from the result; the scan computes it from the table's row for each row it returns, so a vector kept in TOAST is read once more. A proven scan's rows have already had their distance computed by the executor, to put them in order. On (the default), where the plan is a LIMIT straight over a proven index scan and no visible column reads that hidden one, the scan returns a null there (EXPLAIN VERBOSE shows it). Plans with WITH TIES, a merge or a sort above the scan are not changed. Changing the setting makes the backend's saved plans again, as DISCARD PLANS does.",
        &policy::SKIP_UNREAD_DISTANCE,
        GucContext::Userset,
        GucFlags::default(),
        None,
        Some(policy::skip_unread_distance_assign),
        None,
    ) };
    // SAFETY: the assign hook is a #[pg_guard] function.
    unsafe { GucRegistry::define_bool_guc_with_hooks(
        c"proven.skip_rank_sort",
        c"In SELECT ..., row_number() OVER (ORDER BY col <=> $1) AS r ... ORDER BY r LIMIT k over a proven index, do not sort the window's rows by r.",
        c"Postgres does not know that a window's row numbers come out in order, and sorts the window's rows by them: the sort reads every row, so the scan hands out every row of the table. On (the default), where a LIMIT reads such a sort, whose first key is row_number() (or whose only key is rank() or dense_rank()), ascending, of the window directly below it, with no PARTITION BY, over a proven index scan, the sort is taken out of the plan, and the LIMIT reaches the scan. A plan for a scrollable cursor is not changed; a cursor declared with neither SCROLL nor NO SCROLL over such a query can then no longer fetch backward. Where rows of equal rank() cross the LIMIT, the rows kept may be others than the sort kept. Changing the setting makes the backend's saved plans again, as DISCARD PLANS does.",
        &policy::SKIP_RANK_SORT,
        GucContext::Userset,
        GucFlags::default(),
        None,
        Some(policy::skip_rank_sort_assign),
        None,
    ) };
    GucRegistry::define_bool_guc(
        c"proven.cache_in_backups",
        c"Whether base backups (pg_basebackup) and pg_rewind copy the cache files under $PGDATA.",
        c"On (the default), a backup holds each index twice in format 4 (its pages and its cache) and its cache besides its small pages in format 5, and a node restored from it maps or folds forward that cache at once. Off puts new cache files in $PGDATA/pg_proven/pgsql_tmp, a directory both tools skip: backups are smaller by the caches' size, and a node restored from one makes each cache again, from the table (format 5) or the pages (format 4). Files already written stay where they are, and are used, until a fold or rebuild replaces them.",
        &CACHE_IN_BACKUPS,
        GucContext::Sighup,
        GucFlags::default(),
    );
    GucRegistry::define_bool_guc(
        c"proven.erase_removed",
        c"Whether vacuum takes the rows it removes out of the index's cache file and pages at once.",
        c"Off (the default), a vacuum that removes rows writes a mask that hides them, and their codes stay in the cache file until a fold writes it anew; the file a fold replaced stays for proven.replaced_cache_keep; and a removed row's record in the pages keeps its codes until a REINDEX. On, a vacuum that removes rows writes the whole cache without them (where the file system has room for it: else, in format 5, a mask with a warning), removes the files it replaced at once (proven.replaced_cache_keep does not apply, so a base backup taken meanwhile may hold no cache), and zeroes the removed rows' records in the pages (a WAL record, which standbys replay). On a standby, it folds the cache forward to a whole file instead of a mask. Set it on every node. Each such vacuum then writes the whole cache, as every fold does.",
        &ERASE_REMOVED,
        GucContext::Sighup,
        GucFlags::default(),
    );
    GucRegistry::define_int_guc(
        c"proven.replaced_cache_keep",
        c"How long the cache file that a fold replaced stays on disk next to the new one.",
        c"A backup tool lists a directory, then copies its files: a fold that replaces a cache file between the two would leave the backup without a cache of the index. The file a fold replaced stays this long after it (one file an index; older ones go at the next fold), so a backup that runs meanwhile holds a cache that a node restored from it folds forward. The removal happens at the next fold, or when a backend first maps the cache after this time. 0 removes it at once.",
        &REPLACED_CACHE_KEEP,
        0,
        i32::MAX,
        GucContext::Sighup,
        GucFlags::UNIT_S,
    );
    GucRegistry::define_int_guc(
        c"proven.view_rows_max",
        c"The most rows (built and folded) of an index whose view a scan on a node folding its cache forward makes itself.",
        c"While a rebuild worker folds a node's cache forward (a standby after a replayed fold, a promoted standby), scans search a view: the older cache file less the rows removed since, by a mask the worker writes first. Where a fold is replayed while the worker folds forward to the one before, one scan of the node makes the new view's mask from the index's pages (8 bytes a row read and sorted) while the others wait for it; past this many rows they wait for the worker instead. 0: scans never make a view's mask.",
        &VIEW_ROWS_MAX,
        0,
        i32::MAX,
        GucContext::Sighup,
        GucFlags::default(),
    );
    GucRegistry::define_int_guc(
        c"proven.delta_memory",
        c"How much of its own memory a backend keeps for the unfolded rows of indexes between their scans.",
        c"A backend keeps what it read of each index's unfolded rows (their vectors, in an index with no segment yet; the last rows past the shared files, in one with a segment) for its next search of the index. Past this much, it lets go of the indexes it searched least lately, and reads their rows again from the index's pages when it next searches them: a backend that searches many partitions, each with a small index created empty, then holds at most this much of their rows, between queries and within one: a scan of an index with no segment lets go of the vectors once it has measured them, so a query over many partitions at once, past this much, reads a partition's rows again at each rescan. The index it searched last is always kept.",
        &DELTA_MEMORY,
        0,
        i32::MAX,
        GucContext::Userset,
        GucFlags::UNIT_KB,
    );
    GucRegistry::define_int_guc(
        c"proven.filter_order_memory",
        c"How much of its own memory a backend keeps for the orders of filter columns (0: none).",
        c"A scan's comparisons on filter columns become a set of rows by a pass over each column, 8 bytes a row, and a backend keeps the sets of the last 8 sets of values. Once its scans of an index's cache have met 4 other sets of values on a column with at most one distinct value for 8 rows, the backend groups that column's rows by value, 4 bytes a row and 12 a value, and takes the rows a comparison keeps (one other than <>, keeping at most one row in 8) from there, with no pass: a new tenant on each query, behind a pool, then costs a binary search, not a pass over the column. Past this much a backend makes no more orders. Per backend, as work_mem.",
        &FILTER_ORDER_MEMORY,
        0,
        i32::MAX,
        GucContext::Userset,
        GucFlags::UNIT_KB,
    );
    GucRegistry::define_int_guc(
        c"proven.max_build_threads",
        c"Most threads a proven build or a cache's rebuild takes on this server (0: the machine's cores).",
        c"A build takes its index's build_threads, else max_parallel_maintenance_workers + 1, and a cache's rebuild proven.rebuild_threads; either is held to max_parallel_workers + 1 and to this, which only the server's configuration sets, so that a session cannot take every core.",
        &MAX_BUILD_THREADS,
        0,
        1024,
        GucContext::Sighup,
        GucFlags::default(),
    );
    GucRegistry::define_int_guc(
        c"proven.rebuild_threads",
        c"Threads that encode a format 5 index's rows when its cache is made again from the table; 0 takes max_parallel_maintenance_workers + 1.",
        c"A node with no cache of an index's current build (and no older one to fold forward from) has a background worker read the table and encode its rows again; this many threads encode while the worker reads on.",
        &rebuild::REBUILD_THREADS,
        0,
        1024,
        GucContext::Sighup,
        GucFlags::default(),
    );
    GucRegistry::define_int_guc(
        c"proven.rebuild_wait",
        c"How long an index scan of a format 5 index whose cache this node is making again from the table waits for it, before it reads the table itself; -1 (the default) waits while proven.rebuild_passes other scans of the index read the table.",
        c"An index scan that finds no cache waits this long for the rebuild (cancellation and statement_timeout end the wait), then answers from a pass over the table under its snapshot: the same rows, at the cost of a sequential scan in one process. At 0 it reads the table at once, and a query planned while the node has no cache of the index uses a sequential scan (one planned before, as a generic plan, uses the index). Above 0, a query planned while the rebuild is under way uses the index too, and waits: the wait leaves the CPU to the rebuild, which the sequential scans of many clients would take. At -1 a query planned while the rebuild is under way uses the index, and its scan reads the table at once if fewer than proven.rebuild_passes scans of the index read it on this node, or else waits for the cache or for one of them to end: a node under load answers a few queries from the table and leaves the rest of its CPU to the rebuild. With no rebuild under way (none could start, or the last failed) a scan reads the table at once.",
        &rebuild::REBUILD_WAIT,
        -1,
        i32::MAX,
        GucContext::Userset,
        GucFlags::UNIT_MS,
    );
    GucRegistry::define_int_guc(
        c"proven.rebuild_passes",
        c"With proven.rebuild_wait at -1: how many index scans of one index read its table at once on this node while its cache is made again.",
        c"Each such scan is a sequential scan in one process. More answer more queries during a rebuild and leave the rebuild less CPU: at 500k rows of 768 dimensions under 100 queries a second on 4 cores, scans that all read the table made a 10 s rebuild take 104 s.",
        &rebuild::REBUILD_PASSES,
        1,
        64,
        GucContext::Sighup,
        GucFlags::default(),
    );
    GucRegistry::define_int_guc(
        c"proven.verify_interval",
        c"How often the preload launcher reads each proven index's cache file on this node whole and checks it against its checksum; 0 never.",
        c"With proven.preload on, each database's check reads every cache file whole once an interval, as proven_verify's 'cache file' check does. A file that fails is counted as damaged: every backend drops its map of it before its next search, and the check removes the file and starts its rebuild from the table. A server reads a file whole only when it first maps it, so without this, bytes that change under the file system later are found only by proven_verify. At 10M rows of 768 dimensions a file is 7.1 GB, read in 1 to 2 s when it is in memory.",
        &preload::VERIFY_INTERVAL,
        0,
        i32::MAX,
        GucContext::Sighup,
        GucFlags::UNIT_S,
    );
    GucRegistry::define_int_guc(
        c"proven.max_check_workers",
        c"How many preload checks may run at once, over all databases (red team round 27, A3).",
        c"A check is a dynamic background worker that maps each proven index's cache in one database, and it shares max_worker_processes with parallel query, logical replication, folds and rebuilds. A database whose check would pass the cap is checked when a running check ends.",
        &preload::MAX_CHECK_WORKERS,
        1,
        1024,
        GucContext::Sighup,
        GucFlags::default(),
    );
    GucRegistry::define_int_guc(
        c"proven.verify_io_limit",
        c"How fast, in megabytes a second, the periodic verification reads cache files (0: as fast as it can).",
        c"The verification that proven.verify_interval schedules reads every cache file whole. It reads at no more than this rate, and holds neither the index's lock nor a snapshot while it reads, so it neither delays DDL nor holds back VACUUM. At the default, a 7.1 GB file (10M rows of 768 dimensions) takes about two minutes. proven_verify, run by hand, reads at full speed.",
        &preload::VERIFY_IO_LIMIT,
        0,
        1_000_000,
        GucContext::Sighup,
        GucFlags::UNIT_MB,
    );
    GucRegistry::define_bool_guc(
        c"proven.background_fold",
        c"Whether the insert that brings an index's unfolded rows to the fold line has a background worker fold them, instead of folding them itself.",
        c"A fold writes the whole cache (at Cohere's 10M rows, 7.2 GB: seconds), and an insert that folds waits for it. On (the default), a dynamic background worker does it, one per index at a time, and inserts go on meanwhile. The insert folds itself when this is off, when no worker can start (max_worker_processes), when the last worker for the index failed in the last minute, and when the rows unfolded reach four times the line (it then waits for a fold under way). proven.max_fold_workers limits the workers.",
        &fold::BACKGROUND_FOLD,
        GucContext::Userset,
        GucFlags::default(),
    );
    GucRegistry::define_int_guc(
        c"proven.max_rebuild_workers",
        c"How many cache rebuilds may start or run in background workers at once, over every proven index of the server.",
        c"A node with no cache of an index's build makes it in a background worker. Rebuild workers share max_worker_processes with parallel query, logical replication and other extensions: after an event that removes many caches (pg_upgrade, a restore, a standby's replay of REINDEXes), an index whose rebuild would pass this many reads the table, and its next scan asks again.",
        &rebuild::MAX_REBUILD_WORKERS,
        1,
        64,
        GucContext::Sighup,
        GucFlags::default(),
    );
    GucRegistry::define_int_guc(
        c"proven.max_fold_workers",
        c"How many folds may run in background workers at once, over every proven index of the server.",
        c"Fold workers share max_worker_processes with parallel query, logical replication and cache rebuilds. An index whose unfolded rows reach the fold line while this many folds run waits for the next insert past the line to ask again; at four times the line, the insert folds itself.",
        &fold::MAX_FOLD_WORKERS,
        1,
        64,
        GucContext::Sighup,
        GucFlags::default(),
    );
    GucRegistry::define_float_guc(
        c"proven.reindex_growth",
        c"The growth at which a background worker rebuilds a proven index with REINDEX CONCURRENTLY: its rows over the rows its build made its lists from (0: never).",
        c"A build makes one list for every 64 of the rows the table has then; rows added later go to those lists, which grow longer, and a search reads more rows for the same recall. After a fold, an index that holds this many times the rows its build had (at least 2; not an index whose lists the user named, since its rebuild keeps them), or (format 5) from which vacuum has removed as many rows since its build as the build had (a table whose rows are replaced: their records stay in the index's pages until a build), or whose last fold filed its rows under lists this many times as long, for those rows, as the build's lists are for its own (rows unlike the build's, such as a new embedding model's vectors, crowd the few lists nearest them; for lists the user named, this many times past what the index's growth alone makes them), once the rows added since the build reach an eighth of its rows, is rebuilt in the background by Postgres's REINDEX CONCURRENTLY, one index at a time on a server, unless it belongs to a temporary table. The worker starts when the transaction that folded commits, and runs as the table's owner. It takes the table's lock only when the lock is free, gives way as autovacuum does to a session that waits deadlock_timeout for a lock it holds (a session that waits less, or uses NOWAIT, fails, as it would against autovacuum), and checks for deadlocks often enough to be the one that fails in a deadlock with a session. It then drops what the REINDEX left, and tries again 1, 2 and 4 minutes later; after a fourth failure, the index waits an hour for a fold to try it again. It does not start without room on the disk for a second cache and for the temporary file of every row the build writes (in temp_tablespaces when that is set), nor when temp_file_limit is below that file's size.",
        &reindex::REINDEX_GROWTH,
        0.0,
        1_000_000.0,
        GucContext::Sighup,
        GucFlags::default(),
    );
    GucRegistry::define_int_guc(
        c"proven.recalibrate_timeout",
        c"How long the automatic rebuild's worker may measure a rebuilt index's recall table on its calibrate_with query before it stops (0: no limit).",
        c"After a rebuild, the worker runs proven_recalibrate on an index that has the calibrate_with option: the option's query, then for each of its rows an exact search and a search of each list count. It does this after it lets go of the rebuild's slot, so no other index waits for it, but a long measurement holds a transaction open. When it stops, the server's log says so, and proven.recall reads the build's table until proven_recalibrate runs again.",
        &reindex::RECALIBRATE_TIMEOUT,
        0,
        i32::MAX,
        GucContext::Suset,
        GucFlags::UNIT_MS,
    );
    GucRegistry::define_string_guc(
        c"proven.inject_fault",
        c"For tests: makes a proven operation fail at the named point.",
        c"fold_before_metapage: a fold that removes rows raises an ERROR after writing vacuum's verdict to the index's pages and before moving the metapage on, which leaves the pages as a crash there would. fold_before_flush: a fold PANICs after publishing its file and logging the metapage, before the WAL is flushed and the older files removed. fold_forward_before_cleanup: a fold-forward leaves the older files in place. fold_forward_slow: a fold-forward takes 3 s more. fold_forward_fail: a fold-forward fails, keeping the file it is from. no_worker_once: the backend's first start of a rebuild worker is refused. no_overlay: a standby's search makes no view of an older cache while the cache is folded forward, and waits for the worker as before. cache_write_eio: writing a new cache file out fails as a disk's EIO would. build_without_column_sums: a build writes its filter columns without their sums, as builds before them did. build_damaged_column_sums: a build writes its first filter column's sum one bit off, in its cache and its pages. commit_room_small: the build's memory check sees 450 MB left under a commit limit, as under vm.overcommit_memory = 2. build_step_slow: a build first spends 20 s in a step that reads no stop flag, as the kernel's eigendecomposition does at many dimensions. row_arrays_fail: the arrays sized by rows that a node makes for a cache's mask, view or fold-forward, or a rebuild's chunk, fail as where memory has run out. Several points may be given, separated by commas. It works only in a server started with PG_PROVEN_FAULTS=1 in its environment.",
        &FAULT,
        GucContext::Suset,
        GucFlags::NO_SHOW_ALL,
    );
    // (A postmaster setting can only be made while the postmaster loads shared_preload_libraries:
    // a backend that loads the library later leaves proven.preload to its placeholder.)
    // SAFETY: set by the postmaster while it loads shared_preload_libraries, and only then.
    if unsafe { pg_sys::process_shared_preload_libraries_in_progress } {
        GucRegistry::define_bool_guc(
            c"proven.preload",
            c"Whether a background worker has format 5 indexes' missing caches made as soon as it finds them (on for standbys).",
            c"With pg_proven in shared_preload_libraries, a launcher checks each database's proven indexes at startup, after a build or REINDEX is replayed (it watches the databases' directories), and every five minutes, and starts the rebuild of any cache this node lacks, from the table, before a query needs it. Off, a cache is made when the first query that needs it is planned. Takes effect at server start.",
            &preload::PRELOAD,
            GucContext::Postmaster,
            GucFlags::default(),
        );
        if preload::PRELOAD.get() {
            preload::register();
        }
    }
    // SAFETY: _PG_init runs once per backend; the option is registered for our kind alone.
    unsafe {
        RELOPT_KIND = pg_sys::add_reloption_kind();
        pg_sys::add_real_reloption(
            RELOPT_KIND as pg_sys::bits32,
            c"norm_headroom".as_ptr(),
            c"Under inner product, how much longer than the longest row at build a row added later may be".as_ptr(),
            am::NORM_HEADROOM,
            1.0,
            1e6,
            pg_sys::AccessExclusiveLock as pg_sys::LOCKMODE,
        );
        pg_sys::add_int_reloption(
            RELOPT_KIND as pg_sys::bits32,
            c"build_threads".as_ptr(),
            c"Threads that build the index's segment; 0 takes max_parallel_maintenance_workers + 1".as_ptr(),
            0,
            0,
            1024,
            pg_sys::ShareUpdateExclusiveLock as pg_sys::LOCKMODE,
        );
        pg_sys::add_int_reloption(
            RELOPT_KIND as pg_sys::bits32,
            c"coded_dims".as_ptr(),
            c"Leading coordinates (of the index's PCA basis) each row keeps int8 codes for; 0 for as many as leave 0.6% of the variance past them. Fewer make a smaller index whose exact search hands the executor more rows to check. Taken at CREATE INDEX, REINDEX, and when an index built empty gets its segment".as_ptr(),
            0,
            0,
            100_000,
            pg_sys::ShareUpdateExclusiveLock as pg_sys::LOCKMODE,
        );
        pg_sys::add_int_reloption(
            RELOPT_KIND as pg_sys::bits32,
            c"sketch_dims".as_ptr(),
            c"Leading coordinates (of the index's PCA basis) each row keeps a sign bit for in its sketch, which a search of some lists reads first to pass over most rows; 0 for as few (in 64s) as leave at most 18% of the variance past them (192 on Cohere's 768 dimensions). More bits let fewer rows past their sketches, so a search reads fewer of the deeper codes it would read one row at a time, at the cost of a longer sweep. Rounded down to 16. Taken at CREATE INDEX, REINDEX, and when an index built empty gets its segment".as_ptr(),
            0,
            0,
            100_000,
            pg_sys::ShareUpdateExclusiveLock as pg_sys::LOCKMODE,
        );
        pg_sys::add_bool_reloption(
            RELOPT_KIND as pg_sys::bits32,
            c"codes_in_pages".as_ptr(),
            c"Keep the index's codes in its pages as well as in its cache file (format 4, as 0.2.0). Off (format 5): the pages keep only the model, each row's ctid and a hash of its vector, so the index takes half the disk, its build writes a fortieth of the WAL and backups hold it once; but a node with no cache of the current build (a standby after a REINDEX, a restored backup without caches, pg_upgrade) makes it again from the table, minutes at 10M rows, during which queries use a sequential scan. On: a standby is ready at once after a REINDEX, at twice the disk and WAL. Taken at CREATE INDEX and REINDEX".as_ptr(),
            false,
            pg_sys::AccessExclusiveLock as pg_sys::LOCKMODE,
        );
        pg_sys::add_bool_reloption(
            RELOPT_KIND as pg_sys::bits32,
            c"read_checks".as_ptr(),
            c"Keep checksums of each part of the cache a search reads (a row's codes, a list's sketches and offsets, the model) and check them at each read. If bytes change on the disk under a running server (bad media, a lost write, a fault below the file system), a search that reads them warns, answers from the table, and has the cache made again, rather than return wrong rows. The cache is 2% larger, and searches cost more (see the README). Off: the cache has the layout of builds before read checks, which they can read, and is checked whole only when a server maps it and by proven_verify. Folds keep the build's choice. Taken at CREATE INDEX, REINDEX, and when an index built empty gets its segment".as_ptr(),
            true,
            pg_sys::ShareUpdateExclusiveLock as pg_sys::LOCKMODE,
        );
        pg_sys::add_bool_reloption(
            RELOPT_KIND as pg_sys::bits32,
            c"four_bit_levels".as_ptr(),
            c"Keep the last block of the index's coded coordinates at 4-bit codes, two a byte, rather than int8 (format 5 only; format 4 keeps 0.2.0's layout). On Cohere 10M (768 dimensions) the cache is 13% smaller (6.2 GB against 7.1), with the same recall, and searches are 5% to 12% slower, as they hand the executor some 6% more rows to check. Off by default. Taken at CREATE INDEX, REINDEX, and when an index built empty gets its segment".as_ptr(),
            false,
            pg_sys::ShareUpdateExclusiveLock as pg_sys::LOCKMODE,
        );
        pg_sys::add_int_reloption(
            RELOPT_KIND as pg_sys::bits32,
            c"lists".as_ptr(),
            c"Lists the index's segment is made of; 0 for one per 64 rows. Taken at CREATE INDEX, REINDEX, and when an index built empty gets its segment".as_ptr(),
            0,
            0,
            i32::MAX,
            pg_sys::ShareUpdateExclusiveLock as pg_sys::LOCKMODE,
        );
        pg_sys::add_string_reloption(
            RELOPT_KIND as pg_sys::bits32,
            c"calibrate_with".as_ptr(),
            c"One SELECT, with no semicolon, whose rows (one column of the indexed type, at most 10,000) are a sample of the index's real queries: proven_recalibrate measures the recall table proven.recall reads on them, as proven_calibrate does, and the automatic rebuild calls it after each rebuild, as the table's owner, so that a calibrated table outlives the rebuild. It runs with the search_path pg_catalog, pg_temp: qualify its names with their schemas".as_ptr(),
            std::ptr::null(),
            Some(check_calibrate_with),
            pg_sys::ShareUpdateExclusiveLock as pg_sys::LOCKMODE,
        );
        pg_sys::add_int_reloption(
            RELOPT_KIND as pg_sys::bits32,
            c"calibrate_k".as_ptr(),
            c"The k (the queries' LIMIT) proven_recalibrate measures the share of the true k nearest for".as_ptr(),
            10,
            1,
            100_000,
            pg_sys::ShareUpdateExclusiveLock as pg_sys::LOCKMODE,
        );
    }
    store::install();
    am::install_waiting();
    policy::install();
}

#[cfg(test)]
pub mod pg_test {
    pub fn setup(_options: Vec<&str>) {}
    pub fn postgresql_conf_options() -> Vec<&'static str> {
        vec![]
    }
}

//! PROTOTYPE for the store-once design study (docs/storage-once.md): how long a node that has no
//! cache would take to encode an index's built rows again from the table, reading each row's vector
//! by its ctid. Not part of the extension's interface; measured, then to be replaced by the real
//! rebuild.

use crate::am::{floats, kind};
use crate::store;
use pgrx::prelude::*;
use rayon::prelude::*;
use std::time::Instant;

/// Fetches every built row's vector from the table by its ctid (in ctid order, or in the segment's
/// order with `segment_order`), the way an index scan does (`index_fetch_tuple`, SnapshotAny),
/// hashes it, and encodes it with the index's model on `threads` threads (`Segment::encode`, the
/// insert's arithmetic). Returns what each step took and how the encoding compares with the cache.
#[pg_extern(volatile, parallel_unsafe)]
fn proven_reencode_bench(index: pg_sys::Oid, threads: i32, segment_order: bool) -> TableIterator<'static, (name!(what, String), name!(value, f64))> {
    let mut out: Vec<(String, f64)> = Vec::new();
    // SAFETY: an index of ours, open under AccessShareLock; its table opened likewise; tuples read
    // through the table AM's index-fetch interface, as an index scan reads them.
    unsafe {
        let heap_oid = pg_sys::IndexGetRelation(index, false);
        let rel = pg_sys::index_open(index, pg_sys::AccessShareLock as pg_sys::LOCKMODE);
        let heap = pg_sys::table_open(heap_oid, pg_sys::AccessShareLock as pg_sys::LOCKMODE);
        let mut meta = store::read_meta(rel);
        let Some(mapped) = store::mapped(rel, &mut meta) else { error!("no segment") };
        let seg = &mapped.seg;
        let n = seg.rows();
        let d = seg.dims();
        let attnum = *(*(*rel).rd_index).indkey.values.as_ptr() as i32;
        let kind = kind(rel);
        // the build's list of each row, by its place in the segment
        let word = |i: usize| u64::from_le_bytes(mapped.bytes[8 * i..8 * i + 8].try_into().unwrap()) as usize;
        let off_at = word(24 + 10);
        let lists = seg.lists();
        let mut list_of = vec![0u32; n];
        for l in 0..lists {
            let (a, b) = (word(off_at / 8 + l), word(off_at / 8 + l + 1));
            list_of[a..b].fill(l as u32);
        }
        // places in fetch order
        let ids = seg.ids();
        let mut order: Vec<u32> = (0..n as u32).collect();
        if !segment_order {
            order.sort_unstable_by_key(|&p| ids[p as usize]);
        }
        let am = (*heap).rd_tableam;
        let fetch = (*am).index_fetch_begin.unwrap()(heap);
        let slot = pg_sys::table_slot_create(heap, std::ptr::null_mut());
        let pool = rayon::ThreadPoolBuilder::new().num_threads(threads.max(1) as usize).build().unwrap();
        const BATCH: usize = 16384;
        let (mut fetch_s, mut encode_s, mut missing, mut same_list, mut hash) = (0f64, 0f64, 0usize, 0usize, 0u64);
        let mut vectors: Vec<f32> = Vec::with_capacity(BATCH * d);
        let mut places: Vec<u32> = Vec::with_capacity(BATCH);
        let t_all = Instant::now();
        for batch in order.chunks(BATCH) {
            let t = Instant::now();
            vectors.clear();
            places.clear();
            for &p in batch {
                let id = ids[p as usize];
                let mut tid = pg_sys::ItemPointerData { ip_blkid: pg_sys::BlockIdData { bi_hi: (id >> 32) as u16, bi_lo: (id >> 16) as u16 }, ip_posid: id as u16 };
                let (mut call_again, mut all_dead) = (false, false);
                let found = (*am).index_fetch_tuple.unwrap()(fetch, &mut tid, &raw mut pg_sys::SnapshotAnyData, slot, &mut call_again, &mut all_dead);
                if !found {
                    missing += 1;
                    continue;
                }
                if ((*slot).tts_nvalid as i32) < attnum {
                    pg_sys::slot_getsomeattrs_int(slot, attnum);
                }
                if *(*slot).tts_isnull.add(attnum as usize - 1) {
                    missing += 1;
                    continue;
                }
                let at = vectors.len();
                floats(*(*slot).tts_values.add(attnum as usize - 1), kind, &mut vectors);
                // (FNV-1a over the floats' bits: what the real rebuild checks a tuple against)
                hash ^= vectors[at..].iter().fold(0xcbf2_9ce4_8422_2325u64, |h, x| (h ^ x.to_bits() as u64).wrapping_mul(0x0100_0000_01b3));
                places.push(p);
                pg_sys::ExecClearTuple(slot);
            }
            pgrx::check_for_interrupts();
            fetch_s += t.elapsed().as_secs_f64();
            let t = Instant::now();
            let lists_got: Vec<u32> = pool.install(|| vectors.par_chunks_exact(d).map(|v| seg.encode(v).map_or(u32::MAX, |e| e.list)).collect());
            encode_s += t.elapsed().as_secs_f64();
            same_list += lists_got.iter().zip(&places).filter(|(l, p)| **l == list_of[**p as usize]).count();
        }
        let all_s = t_all.elapsed().as_secs_f64();
        (*am).index_fetch_end.unwrap()(fetch);
        pg_sys::ExecDropSingleTupleTableSlot(slot);
        out.push(("rows".into(), n as f64));
        out.push(("dims".into(), d as f64));
        out.push(("missing".into(), missing as f64));
        out.push(("fetch_s".into(), fetch_s));
        out.push(("encode_s".into(), encode_s));
        out.push(("total_s".into(), all_s));
        out.push(("same_list".into(), same_list as f64));
        out.push(("hash_low_bits".into(), (hash & 0xffff) as f64));
        out.push(("heap_mb".into(), pg_sys::RelationGetNumberOfBlocksInFork(heap, pg_sys::ForkNumber::MAIN_FORKNUM) as f64 * 8192.0 / 1048576.0));
        pg_sys::table_close(heap, pg_sys::AccessShareLock as pg_sys::LOCKMODE);
        pg_sys::index_close(rel, pg_sys::AccessShareLock as pg_sys::LOCKMODE);
    }
    TableIterator::new(out)
}

/// Reads every block of the index's main fork through the buffer manager, `passes` times: pinned
/// (and share-locked, with `lock`), one byte read, released, as a search that read the segment from
/// the index's pages in place would. Returns nanoseconds a page in the last pass (the pages in
/// shared buffers, if they fit) and the pages read.
#[pg_extern(volatile, parallel_unsafe)]
fn proven_pin_bench(index: pg_sys::Oid, passes: i32, lock: bool) -> TableIterator<'static, (name!(ns_per_page, f64), name!(pages, i64))> {
    // SAFETY: an open index; each buffer pinned, locked and released in turn.
    let (ns, pages) = unsafe {
        let rel = pg_sys::index_open(index, pg_sys::AccessShareLock as pg_sys::LOCKMODE);
        let n = pg_sys::RelationGetNumberOfBlocksInFork(rel, pg_sys::ForkNumber::MAIN_FORKNUM);
        let (mut ns, mut sum) = (0f64, 0u64);
        for _ in 0..passes.max(1) {
            let t = Instant::now();
            for b in 0..n {
                let buf = pg_sys::ReadBufferExtended(rel, pg_sys::ForkNumber::MAIN_FORKNUM, b, pg_sys::ReadBufferMode::RBM_NORMAL, std::ptr::null_mut());
                if lock {
                    pg_sys::LockBuffer(buf, pg_sys::BUFFER_LOCK_SHARE as i32);
                }
                sum += *pg_sys::BufferGetPage(buf).cast::<u8>().add(100) as u64;
                if lock {
                    pg_sys::UnlockReleaseBuffer(buf);
                } else {
                    pg_sys::ReleaseBuffer(buf);
                }
                if b % 4096 == 0 {
                    pgrx::check_for_interrupts();
                }
            }
            ns = t.elapsed().as_secs_f64() * 1e9 / n.max(1) as f64;
        }
        std::hint::black_box(sum);
        pg_sys::index_close(rel, pg_sys::AccessShareLock as pg_sys::LOCKMODE);
        (ns, n as i64)
    };
    TableIterator::new(vec![(ns, pages)])
}

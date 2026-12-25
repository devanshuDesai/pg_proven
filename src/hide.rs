//! Indexes the planner does not see: `calipers.hide_indexes`.
//!
//! An application that moves from another index on a vector column (pgvector's HNSW, say) to a
//! calipers one has both for a while, and Postgres takes whichever it prices lower. On 1 million rows
//! that is the calipers one from the moment `CREATE INDEX` commits, for every query of every session:
//! the application goes from the old index's approximate answers to exact ones, which take longer,
//! before anyone tried them. Postgres has no way to keep a valid index from the planner. This
//! setting names indexes, of any access method, that the planner leaves out. The new index can be
//! built hidden, tried in one session, taken into use by a change of the setting, and left again by
//! another, while both indexes are kept up to date by every write.
//!
//! Only plans change: a hidden index is written to, vacuumed and checked for uniqueness as before.

use pgrx::prelude::*;
use pgrx::{GucSetting, PgList};
use std::ffi::{CStr, CString, c_char, c_void};
use std::sync::atomic::{AtomicU64, Ordering};

pub(crate) static HIDE_INDEXES: GucSetting<Option<CString>> = GucSetting::<Option<CString>>::new(Some(c""));

static mut PREV: pg_sys::get_relation_info_hook_type = None;
/// A hash of the value last assigned (`assign`).
static LAST: AtomicU64 = AtomicU64::new(0);

/// An index's name in the setting, with its schema and database where the setting gives them.
#[derive(Debug, PartialEq)]
struct Name {
    database: Option<String>,
    schema: Option<String>,
    index: String,
}

/// The names in a value: separated by commas, each `index`, `schema.index` or `database.schema.index`,
/// written as in SQL (a name in double quotes is taken as it is, any other in lower case; each cut at 63
/// bytes, as Postgres cuts names). None where a name is empty, has four parts or more, or its quotes do
/// not close.
fn parse(value: &str) -> Option<Vec<Name>> {
    let mut names = Vec::new();
    let mut chars = value.chars().peekable();
    if value.trim().is_empty() {
        return Some(names);
    }
    loop {
        let mut parts: Vec<String> = Vec::new();
        loop {
            while chars.next_if(|c| c.is_whitespace()).is_some() {}
            let mut part = String::new();
            if chars.next_if_eq(&'"').is_some() {
                loop {
                    match chars.next()? {
                        '"' if chars.next_if_eq(&'"').is_some() => part.push('"'),
                        '"' => break,
                        c => part.push(c),
                    }
                }
            } else {
                while let Some(c) = chars.next_if(|c| !c.is_whitespace() && !matches!(c, ',' | '.' | '"')) {
                    part.push(c.to_ascii_lowercase());
                }
            }
            while chars.next_if(|c| c.is_whitespace()).is_some() {}
            if part.is_empty() {
                return None;
            }
            while part.len() >= pg_sys::NAMEDATALEN as usize {
                part.pop();
            }
            parts.push(part);
            if chars.next_if_eq(&'.').is_none() {
                break;
            }
        }
        let index = parts.pop()?;
        let schema = parts.pop();
        let database = parts.pop();
        if !parts.is_empty() {
            return None;
        }
        names.push(Name { database, schema, index });
        match chars.next() {
            None => return Some(names),
            Some(',') => {}
            Some(_) => return None,
        }
    }
}

/// The names that this session's database can have: a setting in postgresql.conf holds for all databases of
/// the server, which may have indexes of one name.
unsafe fn here(names: Vec<Name>) -> Vec<Name> {
    // SAFETY: a catalog lookup in a transaction; null for a database dropped meanwhile.
    unsafe {
        if names.iter().all(|n| n.database.is_none()) {
            return names;
        }
        let own = pg_sys::get_database_name(pg_sys::MyDatabaseId);
        let own = if own.is_null() { &[][..] } else { CStr::from_ptr(own).to_bytes() };
        names.into_iter().filter(|n| n.database.as_ref().is_none_or(|d| d.as_bytes() == own)).collect()
    }
}

/// Does the setting name this index, or a partitioned index it is a partition of?
fn hidden(names: &[Name], index: pg_sys::Oid) -> bool {
    // SAFETY: catalog lookups by oid, in the planner's transaction; each gives null for an oid with no row.
    unsafe {
        let named = |oid: pg_sys::Oid| {
            let name = pg_sys::get_rel_name(oid);
            if name.is_null() {
                return false;
            }
            let name = CStr::from_ptr(name).to_bytes();
            names.iter().filter(|n| n.index.as_bytes() == name).any(|n| {
                n.schema.as_ref().is_none_or(|schema| {
                    let own = pg_sys::get_namespace_name(pg_sys::get_rel_namespace(oid));
                    !own.is_null() && CStr::from_ptr(own).to_bytes() == schema.as_bytes()
                })
            })
        };
        named(index) || (pg_sys::get_rel_relispartition(index) && PgList::<pg_sys::Oid>::from_pg(pg_sys::get_partition_ancestors(index)).iter_oid().any(named))
    }
}

/// Takes the named indexes out of what the planner knows of a table.
///
/// The library is loaded when Postgres opens a calipers index, most often here, while the planner
/// reads a table's indexes; it calls the hook after that, so the first plan of a session obeys the
/// setting too.
#[pg_guard]
unsafe extern "C-unwind" fn relation_info(root: *mut pg_sys::PlannerInfo, table: pg_sys::Oid, inhparent: bool, rel: *mut pg_sys::RelOptInfo) {
    // SAFETY: the planner's own arguments, passed on to the hook that was here before; the list is
    // the planner's, made for this plan.
    unsafe {
        if let Some(prev) = PREV {
            pg_sys::ffi::pg_guard_ffi_boundary(|| prev(root, table, inhparent, rel));
        }
        let Some(value) = HIDE_INDEXES.get().filter(|v| !v.is_empty()) else { return };
        let names = here(value.to_str().ok().and_then(parse).unwrap_or_default());
        if names.is_empty() || (*rel).indexlist.is_null() {
            return;
        }
        let all = PgList::<pg_sys::IndexOptInfo>::from_pg((*rel).indexlist);
        let mut kept = PgList::<pg_sys::IndexOptInfo>::new();
        for info in all.iter_ptr() {
            if !hidden(&names, (*info).indexoid) {
                kept.push(info);
            }
        }
        if kept.len() < all.len() {
            (*rel).indexlist = kept.into_pg();
        }
    }
}

/// Refuses a value that is not a list of names; where a session or `ALTER DATABASE` or `ALTER ROLE`
/// sets it, says which names no index has.
#[pg_guard]
unsafe extern "C-unwind" fn check(newval: *mut *mut c_char, _extra: *mut *mut c_void, source: pg_sys::GucSource::Type) -> bool {
    // SAFETY: the setting's new value, a C string or null; catalogs are read only in a transaction.
    unsafe {
        if (*newval).is_null() {
            return true;
        }
        let Some(names) = CStr::from_ptr(*newval).to_str().ok().and_then(parse) else {
            return false;
        };
        // (a parallel worker takes its leader's settings, which the leader has told of)
        let asked = matches!(source, pg_sys::GucSource::PGC_S_SESSION | pg_sys::GucSource::PGC_S_TEST) && pg_sys::ParallelWorkerNumber < 0;
        if asked && pg_sys::IsTransactionState() && pg_sys::MyDatabaseId != pg_sys::InvalidOid {
            for name in &here(names) {
                let Ok(index) = CString::new(name.index.as_str()) else { return false };
                let oid = match &name.schema {
                    None => pg_sys::RelnameGetRelid(index.as_ptr()),
                    Some(schema) => {
                        let Ok(schema) = CString::new(schema.as_str()) else { return false };
                        match pg_sys::get_namespace_oid(schema.as_ptr(), true) {
                            pg_sys::InvalidOid => pg_sys::InvalidOid,
                            nsp => pg_sys::get_relname_relid(index.as_ptr(), nsp),
                        }
                    }
                };
                let kind = if oid == pg_sys::InvalidOid { 0 } else { pg_sys::get_rel_relkind(oid) as u8 };
                if !matches!(kind, b'i' | b'I') {
                    let shown = name.schema.iter().chain([&name.index]).cloned().collect::<Vec<_>>().join(".");
                    notice!("calipers.hide_indexes: no index \"{shown}\" is on this session's search_path or in the schema named; the name hides nothing until there is one");
                }
            }
        }
        true
    }
}

/// Has this backend's saved plans made again once the value changes, so that a change in
/// postgresql.conf reaches prepared statements too.
#[pg_guard]
unsafe extern "C-unwind" fn assign(newval: *const c_char, _extra: *mut c_void) {
    // SAFETY: a C string or null; marking saved plans invalid allocates nothing and cannot fail.
    unsafe {
        let bytes = if newval.is_null() { &[][..] } else { CStr::from_ptr(newval).to_bytes() };
        // (FNV-1a, from 0 for no names)
        let hash = bytes.iter().fold(0u64, |h, &b| (h ^ u64::from(b) ^ 0xcbf2_9ce4_8422_2325).wrapping_mul(0x0100_0000_01b3));
        if LAST.swap(hash, Ordering::Relaxed) != hash {
            pg_sys::ResetPlanCache();
        }
    }
}

pub(crate) fn install() {
    // SAFETY: _PG_init runs once per process; the hooks are #[pg_guard] functions.
    unsafe {
        PREV = pg_sys::get_relation_info_hook;
        pg_sys::get_relation_info_hook = Some(relation_info);
        pgrx::guc::GucRegistry::define_string_guc_with_hooks(
            c"calipers.hide_indexes",
            c"Names of indexes, of any kind, that the planner leaves out: to try a new index beside an old one, change over, and go back, without dropping either.",
            c"A list separated by commas; each name as in SQL: index, schema.index or database.schema.index (without a schema, an index of that name in any schema; without a database, in every database that the setting holds for). A partitioned index's name covers its partitions' indexes. Hidden indexes are still written to, so both stay up to date. It acts in sessions that have loaded pg_calipers, as every session has once it plans a query on a table with a calipers index. Changing the setting makes the backend's saved plans again, as DISCARD PLANS does.",
            &HIDE_INDEXES,
            pgrx::guc::GucContext::Userset,
            pgrx::guc::GucFlags::EXPLAIN,
            Some(check),
            Some(assign),
            None,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn names(value: &str) -> Option<Vec<(Option<String>, String)>> {
        parse(value).map(|v| v.into_iter().map(|n| (n.schema, n.index)).collect())
    }

    #[test]
    fn names_may_give_their_database() {
        let n = parse(r#"App."public".ix, public.ix"#).unwrap();
        assert_eq!((n[0].database.as_deref(), n[0].schema.as_deref(), n[0].index.as_str()), (Some("app"), Some("public"), "ix"));
        assert_eq!(n[1].database, None);
        // (cut at 63 bytes, at a character's end)
        assert_eq!(parse(&"ж".repeat(40)).unwrap()[0].index, "ж".repeat(31));
        assert_eq!(parse(&"a".repeat(80)).unwrap()[0].index.len(), 63);
    }

    #[test]
    fn names_are_read_as_in_sql() {
        let plain = |s: &str| (None, s.to_string());
        assert_eq!(names(""), Some(vec![]));
        assert_eq!(names("  "), Some(vec![]));
        assert_eq!(names("Items_Hnsw, b"), Some(vec![plain("items_hnsw"), plain("b")]));
        assert_eq!(names(r#""Items, Hnsw" ,"a""b""#), Some(vec![plain("Items, Hnsw"), plain("a\"b")]));
        assert_eq!(names(r#"Public . "Ix""#), Some(vec![(Some("public".into()), "Ix".into())]));
        for bad in [",", "a,", "a,,b", "a b", "\"a", "a.b.c.d", "a.", ".a", "\"\"", "\"a\"b"] {
            assert_eq!(names(bad), None, "{bad}");
        }
    }
}

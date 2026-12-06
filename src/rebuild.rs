//! Making a format 5 index's cache again from the table (docs/storage-once.md, "From the table").

use crate::store;
use pgrx::prelude::*;
use std::rc::Rc;

/// Notes that this node has a cache of the index's build `generation`.
pub(crate) fn have(_index: pg_sys::Relation, _generation: u64) {}

/// The index's cache, once a worker has made it from the table.
pub(crate) unsafe fn wait_for_cache(_index: pg_sys::Relation, _meta: &mut store::Meta) -> Rc<store::Mapped> {
    error!("proven: the index's cache is missing on this node")
}

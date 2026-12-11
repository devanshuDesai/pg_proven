//! Row-level security policies that a proven index can answer itself.
//!
//! A membership policy is often written as `tenant_id IN (SELECT tenant_id FROM members WHERE
//! member = current_user)`, or as `EXISTS (SELECT 1 FROM members m WHERE m.tenant_id =
//! t.tenant_id AND m.member = current_user)`. Postgres cannot turn a policy into a join (a policy
//! runs before the query's own quals), so it keeps either form as a filter above the scan, and
//! takes it to keep half the rows. The index never sees the tenants, and a scan for the 10 nearest
//! rows of a tenant that holds 1 row in 1,000 must hand out thousands of rows. The same policy
//! written `tenant_id = ANY (ARRAY(SELECT tenant_id FROM members WHERE member = current_user))`
//! runs the subquery once, before the scan, and the index takes the list as a condition on a
//! filter column it holds: it searches only the tenants' rows, and knows their share.
//!
//! Before Postgres plans a query, this rewrites the first two forms into the third, in the
//! policies (`securityQuals`) of each table that has a proven index holding the policy's column.
//! The forms are equal: `x IN (subquery)` and `x = ANY (ARRAY(subquery))` give the same true,
//! false or null for every row (both are false for no rows, null for no match where a value or
//! x is null). `EXISTS` is never null where the `= ANY` form can be, so it is rewritten only where
//! a null and a false have the same effect: a policy itself, or a term of its ANDs and ORs. The
//! subquery must not refer to the row (other than, for `EXISTS`, in the one equality rewritten),
//! nor call volatile functions: the third form runs it once a scan, where a filter runs it for
//! each row. For `EXISTS`, the rest of the subquery then runs on every row of its tables, not only
//! on the rows of the row's own tenant, so it must not apply a function that is not leakproof to
//! their columns (such a function, `used / lim`, can raise an error on another tenant's row). The
//! `= ANY` is hashed where its operator has a hash function, so where no index takes it, as a
//! filter it costs one lookup a row, as the hashed subquery did. `proven.rewrite_policies = off`
//! turns this off; changing it makes the backend's saved plans again, as `DISCARD PLANS` does.

use pgrx::prelude::*;
use pgrx::{GucSetting, PgList};
use std::ffi::{c_char, c_int};

pub(crate) static REWRITE_POLICIES: GucSetting<bool> = GucSetting::<bool>::new(true);
pub(crate) static SKIP_UNREAD_DISTANCE: GucSetting<bool> = GucSetting::<bool>::new(true);

static mut PREV_PLANNER: pg_sys::planner_hook_type = None;

/// Installs the planner hook (from `_PG_init`); the previous hook is kept and called.
pub(crate) fn install() {
    // SAFETY: _PG_init runs once per process.
    unsafe {
        PREV_PLANNER = pg_sys::planner_hook;
        pg_sys::planner_hook = Some(planner);
    }
}

#[pg_guard]
unsafe extern "C-unwind" fn planner(parse: *mut pg_sys::Query, query_string: *const c_char, options: c_int, params: pg_sys::ParamListInfo) -> *mut pg_sys::PlannedStmt {
    // SAFETY: the query the planner is given (its own copy: the planner may change it).
    unsafe {
        if !parse.is_null() && (*parse).hasRowSecurity && REWRITE_POLICIES.get() {
            rewrite_query(parse, 0);
        }
        let stmt = match PREV_PLANNER {
            // (another extension's hook: an ERROR in it must cross our frames as pgrx requires)
            Some(prev) => pg_sys::ffi::pg_guard_ffi_boundary(|| prev(parse, query_string, options, params)),
            None => pg_sys::standard_planner(parse, query_string, options, params),
        };
        if !stmt.is_null() && SKIP_UNREAD_DISTANCE.get() {
            skip_unread_distance(stmt);
        }
        stmt
    }
}

/// In `SELECT ... ORDER BY embedding <=> $1 LIMIT k` the plan keeps the ORDER BY expression as a
/// hidden column of the scan's rows, which nothing above the LIMIT reads: Postgres only drops it
/// from the result. The scan still computes it for each row it returns, from the table's row, so a
/// vector kept out of line (TOAST) is read again. A proven scan hands out lower bounds, and the
/// executor has already computed each row's distance, from the same row, to put the rows in order.
/// Where the plan is a LIMIT straight over a proven index scan, and a hidden column of the result
/// is the scan's ORDER BY expression and no other column of the result reads it, the scan returns
/// a null there instead. A LIMIT ... WITH TIES compares those columns, and a Merge Append, a Gather
/// Merge or a sort above the scan reads them: no such plan is changed. EXPLAIN VERBOSE shows the
/// null. `proven.skip_unread_distance = off` turns this off.
unsafe fn skip_unread_distance(stmt: *mut pg_sys::PlannedStmt) {
    // SAFETY: the plan the planner just made, not yet used or saved by anyone.
    unsafe {
        if (*stmt).commandType != pg_sys::CmdType::CMD_SELECT || (*stmt).hasModifyingCTE {
            return;
        }
        let top = (*stmt).planTree;
        if tag(top.cast()) != pg_sys::NodeTag::T_Limit || (*top.cast::<pg_sys::Limit>()).limitOption == pg_sys::LimitOption::LIMIT_OPTION_WITH_TIES {
            return;
        }
        let below = (*top).lefttree;
        if tag(below.cast()) != pg_sys::NodeTag::T_IndexScan {
            return;
        }
        let scan = below.cast::<pg_sys::IndexScan>();
        let order = PgList::<pg_sys::Node>::from_pg((*scan).indexorderbyorig);
        if order.len() != 1 {
            return;
        }
        let am = pg_sys::get_index_am_oid(c"proven".as_ptr(), true);
        if am == pg_sys::InvalidOid || pg_sys::get_rel_relam((*scan).indexid) != am {
            return;
        }
        let order = order.get_ptr(0).unwrap();
        // The scan's columns that a visible column of the result reads, and those only a hidden one
        // reads. (A LIMIT's columns are its input's, one for one.)
        let (mut read, mut hidden) = (Vec::new(), Vec::new());
        for entry in PgList::<pg_sys::TargetEntry>::from_pg((*top).targetlist).iter_ptr() {
            let var = (*entry).expr.cast::<pg_sys::Node>();
            if tag(var) != pg_sys::NodeTag::T_Var || (*var.cast::<pg_sys::Var>()).varno != pg_sys::OUTER_VAR as c_int {
                return;
            }
            let column = (*var.cast::<pg_sys::Var>()).varattno;
            if (*entry).resjunk { hidden.push(column) } else { read.push(column) }
        }
        let columns = PgList::<pg_sys::TargetEntry>::from_pg((*below).targetlist);
        for column in hidden {
            if read.contains(&column) || column < 1 || column as usize > columns.len() {
                continue;
            }
            let entry = columns.get_ptr(column as usize - 1).unwrap();
            let expr = (*entry).expr.cast::<pg_sys::Node>();
            if (*entry).resno != column || !pg_sys::equal(expr.cast(), order.cast()) || pg_sys::contain_volatile_functions(expr) {
                continue;
            }
            (*entry).expr = pg_sys::makeNullConst(pg_sys::exprType(expr), pg_sys::exprTypmod(expr), pg_sys::exprCollation(expr)).cast();
        }
    }
}

/// The assign hook of `proven.rewrite_policies`: a saved plan (a prepared statement's, PL/pgSQL's)
/// was made with or without the rewrite, so when the setting changes they are made again, as
/// after `DISCARD PLANS`. (Postgres calls the hook before it stores the new value.)
#[pg_guard]
pub(crate) unsafe extern "C-unwind" fn rewrite_policies_assign(newval: bool, _extra: *mut std::ffi::c_void) {
    if newval != REWRITE_POLICIES.get() {
        // SAFETY: marks this backend's saved plans invalid; it allocates nothing and cannot fail.
        unsafe { pg_sys::ResetPlanCache() };
    }
}

/// The assign hook of `proven.skip_unread_distance`: as `rewrite_policies_assign`.
#[pg_guard]
pub(crate) unsafe extern "C-unwind" fn skip_unread_distance_assign(newval: bool, _extra: *mut std::ffi::c_void) {
    if newval != SKIP_UNREAD_DISTANCE.get() {
        // SAFETY: as above.
        unsafe { pg_sys::ResetPlanCache() };
    }
}

fn tag(node: *mut pg_sys::Node) -> pg_sys::NodeTag {
    // SAFETY: a node pointer from the query tree, or null.
    if node.is_null() { pg_sys::NodeTag::T_Invalid } else { unsafe { (*node).type_ } }
}

/// The node under any RelabelType (a binary-compatible cast).
unsafe fn strip(mut node: *mut pg_sys::Node) -> *mut pg_sys::Node {
    // SAFETY: nodes of the query tree.
    unsafe {
        while tag(node) == pg_sys::NodeTag::T_RelabelType {
            node = (*node.cast::<pg_sys::RelabelType>()).arg.cast();
        }
        node
    }
}

/// The policies of each table in `query`, and in its subqueries in FROM and its CTEs.
unsafe fn rewrite_query(query: *mut pg_sys::Query, depth: usize) {
    if depth > 32 {
        return;
    }
    // SAFETY: the planner's copy of the query.
    unsafe {
        let rtable = (*query).rtable;
        let n = if rtable.is_null() { 0 } else { (*rtable).length as usize };
        for i in 0..n {
            let rte = (*(*rtable).elements.add(i)).ptr_value.cast::<pg_sys::RangeTblEntry>();
            match (*rte).rtekind {
                pg_sys::RTEKind::RTE_RELATION if !(*rte).securityQuals.is_null() => {
                    let mut table = Table { rti: i as i32 + 1, relid: (*rte).relid, columns: None };
                    rewrite_terms((*rte).securityQuals, &mut table);
                }
                pg_sys::RTEKind::RTE_SUBQUERY if !(*rte).subquery.is_null() => rewrite_query((*rte).subquery, depth + 1),
                _ => {}
            }
        }
        for cte in PgList::<pg_sys::CommonTableExpr>::from_pg((*query).cteList).iter_ptr() {
            if tag((*cte).ctequery) == pg_sys::NodeTag::T_Query {
                rewrite_query((*cte).ctequery.cast(), depth + 1);
            }
        }
    }
}

struct Table {
    rti: i32,
    relid: pg_sys::Oid,
    columns: Option<Vec<i16>>, // the filter columns of the table's proven indexes, once asked
}

impl Table {
    /// Whether a proven index on the table holds column `attno` as a filter column.
    unsafe fn filters_on(&mut self, attno: i16) -> bool {
        if attno <= 0 {
            return false;
        }
        let relid = self.relid;
        // SAFETY: the parser has locked the table; its indexes are locked as the planner will.
        let columns = self.columns.get_or_insert_with(|| unsafe {
            let mut columns = Vec::new();
            let am = pg_sys::get_index_am_oid(c"proven".as_ptr(), true);
            if am == pg_sys::InvalidOid {
                return columns;
            }
            let rel = pg_sys::relation_open(relid, pg_sys::NoLock as pg_sys::LOCKMODE);
            let list = pg_sys::RelationGetIndexList(rel);
            let n = if list.is_null() { 0 } else { (*list).length as usize };
            for i in 0..n {
                let oid = (*(*list).elements.add(i)).oid_value;
                let index = pg_sys::index_open(oid, pg_sys::AccessShareLock as pg_sys::LOCKMODE);
                if (*(*index).rd_rel).relam == am {
                    let keys = (*(*index).rd_index).indnkeyatts as usize;
                    columns.extend_from_slice(&(*(*index).rd_index).indkey.values.as_slice(keys)[1..]);
                }
                pg_sys::index_close(index, pg_sys::NoLock as pg_sys::LOCKMODE);
            }
            pg_sys::list_free(list);
            pg_sys::relation_close(rel, pg_sys::NoLock as pg_sys::LOCKMODE);
            columns
        });
        columns.contains(&attno)
    }
}

/// Each term of a list of policies, and of their ANDs and ORs, rewritten where it can be.
unsafe fn rewrite_terms(list: *mut pg_sys::List, table: &mut Table) {
    // SAFETY: a list of the planner's copy of the query.
    unsafe {
        let n = if list.is_null() { 0 } else { (*list).length as usize };
        for i in 0..n {
            let cell = (*list).elements.add(i);
            (*cell).ptr_value = rewrite_term((*cell).ptr_value.cast(), table).cast();
        }
    }
}

unsafe fn rewrite_term(node: *mut pg_sys::Node, table: &mut Table) -> *mut pg_sys::Node {
    // SAFETY: a node of the planner's copy of the query.
    unsafe {
        match tag(node) {
            pg_sys::NodeTag::T_List => rewrite_terms(node.cast(), table),
            pg_sys::NodeTag::T_BoolExpr => {
                let b = node.cast::<pg_sys::BoolExpr>();
                if matches!((*b).boolop, pg_sys::BoolExprType::AND_EXPR | pg_sys::BoolExprType::OR_EXPR) {
                    rewrite_terms((*b).args, table);
                }
            }
            pg_sys::NodeTag::T_SubLink => {
                let link = node.cast::<pg_sys::SubLink>();
                if let Some(any) = in_to_any(link, table).or_else(|| exists_to_any(link, table)) {
                    return any;
                }
            }
            _ => {}
        }
        node
    }
}

/// `x IN (SELECT y ...)`, as `x = ANY (ARRAY(SELECT y ...))`.
unsafe fn in_to_any(link: *mut pg_sys::SubLink, table: &mut Table) -> Option<*mut pg_sys::Node> {
    // SAFETY: a SubLink of the planner's copy of the query.
    unsafe {
        if (*link).subLinkType != pg_sys::SubLinkType::ANY_SUBLINK || tag((*link).testexpr) != pg_sys::NodeTag::T_OpExpr || tag((*link).subselect) != pg_sys::NodeTag::T_Query {
            return None;
        }
        let op = (*link).testexpr.cast::<pg_sys::OpExpr>();
        let args = PgList::<pg_sys::Node>::from_pg((*op).args);
        let (Some(x), Some(param), 2) = (args.get_ptr(0), args.get_ptr(1), args.len()) else { return None };
        if tag(param) != pg_sys::NodeTag::T_Param || (*param.cast::<pg_sys::Param>()).paramkind != pg_sys::ParamKind::PARAM_SUBLINK {
            return None;
        }
        let attno = column_of(x, 0, table.rti)?;
        let subselect = (*link).subselect.cast::<pg_sys::Query>();
        if !equality((*op).opno) || !uncorrelated(subselect) || !table.filters_on(attno) {
            return None;
        }
        Some(any_of(x, (*op).opno, (*op).inputcollid, subselect, (*param.cast::<pg_sys::Param>()).paramtype)?)
    }
}

/// `EXISTS (SELECT ... WHERE inner = x AND rest)`, as `x = ANY (ARRAY(SELECT inner ... WHERE
/// rest))`, where neither `inner` nor `rest` refers to the row.
unsafe fn exists_to_any(link: *mut pg_sys::SubLink, table: &mut Table) -> Option<*mut pg_sys::Node> {
    // SAFETY: a SubLink of the planner's copy of the query; the subquery is copied before it changes.
    unsafe {
        if (*link).subLinkType != pg_sys::SubLinkType::EXISTS_SUBLINK || tag((*link).subselect) != pg_sys::NodeTag::T_Query {
            return None;
        }
        let q = (*link).subselect.cast::<pg_sys::Query>();
        let plain = (*q).commandType == pg_sys::CmdType::CMD_SELECT
            && (*q).setOperations.is_null()
            && (*q).groupClause.is_null()
            && (*q).groupingSets.is_null()
            && (*q).havingQual.is_null()
            && !(*q).hasAggs
            && !(*q).hasWindowFuncs
            && !(*q).hasTargetSRFs
            && (*q).limitCount.is_null()
            && (*q).limitOffset.is_null()
            && (*q).distinctClause.is_null()
            && (*q).sortClause.is_null()
            && (*q).rowMarks.is_null()
            && (*q).cteList.is_null()
            && !(*q).hasModifyingCTE
            && !(*q).jointree.is_null()
            && !(*(*q).jointree).quals.is_null();
        if !plain {
            return None;
        }
        let q = pg_sys::copyObjectImpl(q.cast()).cast::<pg_sys::Query>();
        let terms = pg_sys::make_ands_implicit((*(*q).jointree).quals.cast());
        // The one term `inner = x` (or `x = inner`) that refers to the row.
        let mut found = None;
        for (i, term) in PgList::<pg_sys::Node>::from_pg(terms).iter_ptr().enumerate() {
            if !pg_sys::contain_vars_of_level(term, 1) {
                continue;
            }
            if found.is_some() || tag(term) != pg_sys::NodeTag::T_OpExpr {
                return None;
            }
            let op = term.cast::<pg_sys::OpExpr>();
            let args = PgList::<pg_sys::Node>::from_pg((*op).args);
            let (Some(a), Some(b), 2) = (args.get_ptr(0), args.get_ptr(1), args.len()) else { return None };
            let (x, inner, opno) = if column_of(a, 1, table.rti).is_some() && !pg_sys::contain_vars_of_level(b, 1) {
                (a, b, (*op).opno)
            } else if column_of(b, 1, table.rti).is_some() && !pg_sys::contain_vars_of_level(a, 1) {
                (b, a, pg_sys::get_commutator((*op).opno))
            } else {
                return None;
            };
            if opno == pg_sys::InvalidOid || !equality(opno) {
                return None;
            }
            found = Some((i, x, inner, opno, (*op).inputcollid));
        }
        let (at, x, inner, opno, collation) = found?;
        let attno = column_of(x, 1, table.rti)?;
        let mut rest: *mut pg_sys::List = std::ptr::null_mut();
        for (i, term) in PgList::<pg_sys::Node>::from_pg(terms).iter_ptr().enumerate() {
            if i != at {
                rest = pg_sys::lappend(rest, term.cast());
            }
        }
        (*(*q).jointree).quals = if rest.is_null() { std::ptr::null_mut() } else { pg_sys::make_ands_explicit(rest).cast() };
        let target = pg_sys::makeTargetEntry(inner.cast(), 1, c"x".as_ptr().cast_mut(), false);
        (*q).targetList = pg_sys::lappend(std::ptr::null_mut(), target.cast());
        if !uncorrelated(q) || !runs_on_any_row(q) || !table.filters_on(attno) {
            return None;
        }
        // (x, a level up in the subquery, is the row's own column in the policy)
        let x = pg_sys::copyObjectImpl(x.cast()).cast::<pg_sys::Node>();
        pg_sys::IncrementVarSublevelsUp(x, -1, 1);
        any_of(x, opno, collation, q, pg_sys::exprType(inner))
    }
}

/// The column of the table that `node` is (under any RelabelType), at `levelsup` from here.
unsafe fn column_of(node: *mut pg_sys::Node, levelsup: u32, rti: i32) -> Option<i16> {
    // SAFETY: a node of the query tree.
    unsafe {
        let var = strip(node);
        if tag(var) != pg_sys::NodeTag::T_Var {
            return None;
        }
        let var = var.cast::<pg_sys::Var>();
        ((*var).varlevelsup == levelsup && (*var).varno == rti && (*var).varattno > 0).then_some((*var).varattno)
    }
}

/// Whether `opno` is an equality (estimated as one: `eqsel`).
unsafe fn equality(opno: pg_sys::Oid) -> bool {
    // SAFETY: a catalog lookup.
    unsafe { pg_sys::get_oprrest(opno).to_u32() == pg_sys::F_EQSEL }
}

/// Whether a subquery neither refers to the query around it nor calls volatile functions.
unsafe fn uncorrelated(query: *mut pg_sys::Query) -> bool {
    // SAFETY: a query of the tree; both walkers descend into Query nodes.
    unsafe { !pg_sys::contain_vars_of_level(query.cast(), 1) && !pg_sys::contain_volatile_functions(query.cast()) }
}

/// Whether the subquery of an `EXISTS`, without its one equality on the row, may run on every row
/// of its tables: they are tables (or their joins), and neither its quals, its output, its joins'
/// conditions nor its tables' own policies apply a function that is not leakproof to a column.
/// The `EXISTS` ran it only on the rows of the row's own tenant (its equality first, or as an
/// index condition), and a leaky function (`used / lim`, a cast of text) can raise an error on
/// another tenant's row that the `EXISTS` never read.
unsafe fn runs_on_any_row(q: *mut pg_sys::Query) -> bool {
    // SAFETY: the copied subquery, before planning.
    unsafe {
        fn leaky(node: *mut pg_sys::Node) -> bool {
            // SAFETY: an expression of the subquery, or null.
            !node.is_null() && unsafe { pg_sys::contain_leaked_vars(node) }
        }
        fn leaky_from(node: *mut pg_sys::Node) -> bool {
            // SAFETY: a node of the subquery's join tree.
            unsafe {
                match tag(node) {
                    pg_sys::NodeTag::T_RangeTblRef => false,
                    pg_sys::NodeTag::T_FromExpr => {
                        let f = node.cast::<pg_sys::FromExpr>();
                        leaky((*f).quals) || PgList::<pg_sys::Node>::from_pg((*f).fromlist).iter_ptr().any(leaky_from)
                    }
                    pg_sys::NodeTag::T_JoinExpr => {
                        let j = node.cast::<pg_sys::JoinExpr>();
                        leaky((*j).quals) || leaky_from((*j).larg) || leaky_from((*j).rarg)
                    }
                    _ => true,
                }
            }
        }
        for rte in PgList::<pg_sys::RangeTblEntry>::from_pg((*q).rtable).iter_ptr() {
            match (*rte).rtekind {
                pg_sys::RTEKind::RTE_RELATION if !leaky((*rte).securityQuals.cast()) => {}
                pg_sys::RTEKind::RTE_JOIN => {}
                _ => return false,
            }
        }
        let output = PgList::<pg_sys::TargetEntry>::from_pg((*q).targetList).iter_ptr().any(|t| leaky((*t).expr.cast()));
        !output && !leaky_from((*q).jointree.cast())
    }
}

/// `x op ANY (ARRAY(subselect))`, for a subselect of one column of type `element`.
unsafe fn any_of(x: *mut pg_sys::Node, opno: pg_sys::Oid, collation: pg_sys::Oid, subselect: *mut pg_sys::Query, element: pg_sys::Oid) -> Option<*mut pg_sys::Node> {
    // SAFETY: new nodes in the planner's memory context.
    unsafe {
        let columns = PgList::<pg_sys::TargetEntry>::from_pg((*subselect).targetList).iter_ptr().filter(|t| !(**t).resjunk).count();
        if columns != 1 || pg_sys::get_array_type(element) == pg_sys::InvalidOid {
            return None;
        }
        let array = pg_sys::palloc0(size_of::<pg_sys::SubLink>()).cast::<pg_sys::SubLink>();
        (*array).xpr.type_ = pg_sys::NodeTag::T_SubLink;
        (*array).subLinkType = pg_sys::SubLinkType::ARRAY_SUBLINK;
        (*array).subselect = subselect.cast();
        (*array).location = -1;
        let any = pg_sys::palloc0(size_of::<pg_sys::ScalarArrayOpExpr>()).cast::<pg_sys::ScalarArrayOpExpr>();
        (*any).xpr.type_ = pg_sys::NodeTag::T_ScalarArrayOpExpr;
        (*any).opno = opno;
        (*any).opfuncid = pg_sys::get_opcode(opno);
        // Hashed where the operator has one hash function for both sides, as Postgres hashes `=
        // ANY` of a constant array: where no index takes the condition, the filter then costs one
        // lookup a row, not one comparison for each value. The executor builds the table at the
        // first row, from the array the subquery made; the subquery is uncorrelated, so the array
        // does not change while the plan runs, and it is never null (no rows give '{}').
        let (mut left, mut right) = (pg_sys::InvalidOid, pg_sys::InvalidOid);
        if pg_sys::get_op_hash_functions_ext(opno, pg_sys::exprType(x), &mut left, &mut right) && left == right {
            (*any).hashfuncid = left;
        }
        (*any).useOr = true;
        (*any).inputcollid = collation;
        (*any).args = pg_sys::lappend(pg_sys::lappend(std::ptr::null_mut(), x.cast()), array.cast());
        (*any).location = -1;
        Some(any.cast())
    }
}

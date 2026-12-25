//! TIN-like queries over vectors: `column ==> vquery('"Person A" AND "Person B"', names, vectors, radius)`
//! (`vquery` for a radius in cosine distance, `vquery_l2` for a Euclidean one).
//!
//! The model is a text index's, with vectors where it has words. A row holds one vector or a set of
//! them (`vector[]`: the faces in a photo, the passages of a document). A term names a vector, and
//! a row *has* the term when one of its vectors lies within the query's radius of it. Terms combine
//! as they do in TIN: juxtaposition and `AND` intersect, `OR` unites, `AND NOT` excludes,
//! `[a, b]` is `a OR b`, `ALL OF [a, b]` is `a AND b`, `AT LEAST 2 OF [a, b, c]` counts.
//! One difference: quotes make a name of several words (`"Person A"`), since vectors have no phrases.
//!
//! "Within a radius" is a question this index answers exactly (each row it drops is dropped with
//! proof), so a query means the same thing with the index as without it.

use pgrx::prelude::*;
use calipers::Metric;
use std::borrow::Cow;
use std::collections::HashSet;

/// A query's shape; terms are numbered in the order the query's names were given.
#[derive(Debug, PartialEq)]
pub(crate) enum Node {
    Term(usize),
    All(Vec<Node>),
    Any(Vec<Node>),
    Without(Box<Node>, Box<Node>),
    AtLeast(usize, Vec<Node>),
}

pub(crate) struct Query {
    pub root: Node,
    pub vectors: Vec<Vec<f32>>, // one per name
    pub metric: Metric,
    /// The radius in the engine's units: a squared distance (between unit vectors for cosine).
    pub r2: f64,
}

fn tokens(text: &str) -> Result<Vec<String>, String> {
    // (the text is capped before it is split, so that a long one costs no memory first: red team round 36, V7)
    if text.len() > MAX_QUERY_BYTES {
        return Err(format!("the query is longer than {MAX_QUERY_BYTES} bytes"));
    }
    let (mut out, mut chars) = (Vec::new(), text.chars().peekable());
    while let Some(&c) = chars.peek() {
        if c.is_whitespace() {
            chars.next();
        } else if "()[],".contains(c) {
            out.push(c.to_string());
            chars.next();
        } else if c == '"' {
            chars.next();
            let name: String = chars.by_ref().take_while(|&c| c != '"').collect();
            out.push(format!("\"{name}")); // a leading quote marks a name that is never a keyword
        } else {
            let mut word = String::new();
            while let Some(&c) = chars.peek().filter(|c| !c.is_whitespace() && !"()[],\"".contains(**c)) {
                word.push(c);
                chars.next();
            }
            out.push(word);
        }
    }
    if out.is_empty() {
        return Err("the query is empty".into());
    }
    Ok(out)
}

const MAX_DEPTH: usize = 64;
const TOO_MANY: &str = "the query's terms combine into more rows than work_mem allows";
const MAX_TOKENS: usize = 4096;
const MAX_QUERY_BYTES: usize = 65_536;

/// The parts of an AND or an OR with repeats left out: `a OR a` is `a`, and so is `a AND a`.
fn distinct(parts: Vec<Node>) -> Vec<Node> {
    let mut out: Vec<Node> = Vec::with_capacity(parts.len());
    for p in parts {
        if !out.contains(&p) {
            out.push(p);
        }
    }
    out
}

struct Parser {
    tokens: Vec<String>,
    at: usize,
    depth: usize,
    /// Each name's term number, in the order the query first uses the names (`used`): only the vectors
    /// of those names are read (red team round 37, W2), and each is looked up once, not by a pass over
    /// the names at each term (round 36, V8).
    index: std::collections::HashMap<String, usize>,
    used: Vec<String>,
}

impl Parser {
    fn peek(&self) -> Option<&str> {
        self.tokens.get(self.at).map(String::as_str)
    }
    fn take(&mut self, word: &str) -> bool {
        let found = self.peek() == Some(word);
        self.at += found as usize;
        found
    }
    fn expect(&mut self, word: &str) -> Result<(), String> {
        if self.take(word) { Ok(()) } else { Err(format!("expected {word} where the query has {}", self.peek().unwrap_or("its end"))) }
    }
    // either := both (OR both)*
    fn either(&mut self) -> Result<Node, String> {
        let mut parts = vec![self.both()?];
        while self.take("OR") {
            parts.push(self.both()?);
        }
        let mut parts = distinct(parts);
        Ok(if parts.len() == 1 { parts.pop().unwrap() } else { Node::Any(parts) })
    }
    // both := one ((AND NOT | AND | nothing) one)*
    // A chain of AND and AND NOT means every term it ANDs and none it ANDs NOT, in any order, so it
    // is kept flat: All(kept) without Any(excluded). (Built as a left-leaning tree, a chain of
    // 3,000,000 AND NOTs nested as deep, and `matches`, `rows` and the tree's drop overflowed the
    // stack: red team round 34, T10.)
    fn both(&mut self) -> Result<Node, String> {
        let (mut kept, mut out) = (vec![self.one()?], Vec::new());
        while let Some(next) = self.peek() {
            if matches!(next, "OR" | ")" | "]" | ",") {
                break;
            }
            let not = self.take("AND") && self.take("NOT");
            let right = self.one()?;
            if not { out.push(right) } else { kept.push(right) }
        }
        let (mut kept, mut out) = (distinct(kept), distinct(out));
        let kept = if kept.len() == 1 { kept.pop().unwrap() } else { Node::All(kept) };
        Ok(match out.len() {
            0 => kept,
            1 => Node::Without(Box::new(kept), Box::new(out.pop().unwrap())),
            _ => Node::Without(Box::new(kept), Box::new(Node::Any(out))),
        })
    }
    fn list(&mut self) -> Result<Vec<Node>, String> {
        self.expect("[")?;
        let mut items = Vec::new();
        while !self.take("]") {
            items.push(self.one()?);
            self.take(",");
        }
        if items.is_empty() { Err("an empty list".into()) } else { Ok(items) }
    }
    // Nesting is capped so that a deep query is an error, not a stack overflow in the parser or in
    // the recursive `matches` and `rows` over the tree it makes.
    fn one(&mut self) -> Result<Node, String> {
        self.depth += 1;
        if self.depth > MAX_DEPTH {
            return Err(format!("the query nests deeper than {MAX_DEPTH}"));
        }
        let node = self.term();
        self.depth -= 1;
        node
    }
    fn term(&mut self) -> Result<Node, String> {
        let Some(token) = self.peek().map(str::to_owned) else { return Err("the query ends where a term should be".into()) };
        self.at += 1;
        match token.as_str() {
            "(" => {
                let inner = self.either()?;
                self.expect(")")?;
                Ok(inner)
            }
            "[" => {
                self.at -= 1;
                Ok(Node::Any(distinct(self.list()?)))
            }
            "ALL" => {
                self.expect("OF")?;
                Ok(Node::All(distinct(self.list()?)))
            }
            "AT" => {
                self.expect("LEAST")?;
                let n = self.peek().and_then(|t| t.parse::<usize>().ok()).ok_or("AT LEAST needs a number")?;
                self.at += 1;
                self.expect("OF")?;
                Ok(Node::AtLeast(n, self.list()?))
            }
            "CONTAINS" => self.one(),
            "AND" | "OR" | "NOT" | "OF" | "LEAST" | ")" | "]" | "," => Err(format!("{token} where a term should be")),
            name => {
                let name = name.strip_prefix('"').unwrap_or(name);
                // Everything else TIN can say (phrases, *, ~, ^, TO, NEAR, THEN, ...) has no meaning for
                // vectors; it is refused by name, so a query never runs with another meaning.
                if name.contains(['*', '~', '^', ':', '/']) || matches!(name, "TO" | "NEAR" | "THEN") {
                    return Err(format!("{name} is not something a vector query can say"));
                }
                let next = self.used.len();
                let t = *self.index.entry(name.to_owned()).or_insert(next);
                if t == next {
                    self.used.push(name.to_owned());
                }
                Ok(Node::Term(t))
            }
        }
    }
}

/// A query's tree, and the names it uses, each once, in the order of their term numbers.
pub(crate) fn parse(text: &str) -> Result<(Node, Vec<String>), String> {
    let tokens = tokens(text)?;
    // (a cap on the query's words, and so on its terms: each term's rows are a set in memory while the
    // query is answered: red team round 35, U10)
    if tokens.len() > MAX_TOKENS {
        return Err(format!("the query has more than {MAX_TOKENS} words and signs"));
    }
    let mut p = Parser { tokens, at: 0, depth: 0, index: std::collections::HashMap::new(), used: Vec::new() };
    let root = p.either()?;
    if let Some(extra) = p.peek() {
        return Err(format!("{extra} is left over"));
    }
    Ok((root, p.used))
}

impl Node {
    /// Whether a row matches, given which terms it has.
    pub fn matches(&self, has: &dyn Fn(usize) -> bool) -> bool {
        match self {
            Node::Term(t) => has(*t),
            Node::All(parts) => parts.iter().all(|p| p.matches(has)),
            Node::Any(parts) => parts.iter().any(|p| p.matches(has)),
            Node::Without(a, b) => a.matches(has) && !b.matches(has),
            Node::AtLeast(n, parts) => parts.iter().filter(|p| p.matches(has)).count() >= *n,
        }
    }

    /// (The rows that may match, the rows that certainly do), given the same two sets per term: the
    /// rows the index cannot prove to lack the term, and those it can prove to have it. Every row
    /// that matches is among the first; only those not among the second need checking on the heap.
    /// The rows that may match and those that surely do. `left` is how many rows the sets this makes may
    /// hold in all (the AND, OR and AT LEAST nodes' sets as well as the result: red team round 36, V6):
    /// past it, an Err.
    pub fn rows(&self, may: &mut [HashSet<u64>], sure: &mut [HashSet<u64>], mut left: usize) -> Result<(HashSet<u64>, HashSet<u64>), String> {
        // (a query of one term, the commonest, answers with that term's sets, moved, not copied: the copy
        // was not counted, and its memory not taken so that a failure is an ERROR: red team round 38)
        if let Node::Term(t) = self {
            return Ok((std::mem::take(&mut may[*t]), std::mem::take(&mut sure[*t])));
        }
        let (m, s) = self.rows_of(may, sure, &mut left)?;
        // (every other node makes its own sets: these are owned, and `into_owned` copies nothing)
        Ok((m.into_owned(), s.into_owned()))
    }

    /// `rows`, with a term's sets borrowed, not copied at each place the term stands (red team round 35,
    /// U10: `a OR a OR ...` copied the set of `a` for each).
    fn rows_of<'s>(&self, may: &'s [HashSet<u64>], sure: &'s [HashSet<u64>], left: &mut usize) -> Result<(Cow<'s, HashSet<u64>>, Cow<'s, HashSet<u64>>), String> {
        // (each set is counted against `left` as it grows, and its room taken as `room_for` takes it, not
        // made whole and counted after: red team round 37, W1)
        fn gather(ids: impl Iterator<Item = u64>, left: usize) -> Result<HashSet<u64>, String> {
            let mut out = HashSet::new();
            for (i, id) in ids.enumerate() {
                if out.len() >= left && !out.contains(&id) {
                    return Err(TOO_MANY.into());
                }
                crate::am::set_room(&mut out, "the rows of a ==> query's terms");
                out.insert(id);
                if i % 65_536 == 65_535 {
                    pgrx::check_for_interrupts();
                }
            }
            Ok(out)
        }
        fn all(sets: &[Cow<HashSet<u64>>], left: usize) -> Result<HashSet<u64>, String> {
            let mut sets: Vec<&HashSet<u64>> = sets.iter().map(|s| &**s).collect();
            sets.sort_by_key(|s| s.len());
            let (first, rest) = sets.split_first().unwrap();
            gather(first.iter().copied().filter(|id| rest.iter().all(|s| s.contains(id))), left)
        }
        fn at_least(n: usize, sets: &[Cow<HashSet<u64>>], left: usize) -> Result<HashSet<u64>, String> {
            let mut count = std::collections::HashMap::new();
            for &id in sets.iter().flat_map(|s| s.iter()) {
                if count.len() >= left && !count.contains_key(&id) {
                    return Err(TOO_MANY.into());
                }
                if count.len() == count.capacity() && count.try_reserve(count.len().max(1024)).is_err() {
                    crate::am::out_of_memory("the rows of a ==> query's terms", count.len().max(1024) * 17);
                }
                *count.entry(id).or_insert(0usize) += 1;
            }
            gather(count.into_iter().filter(|&(_, c)| c >= n).map(|(id, _)| id), left)
        }
        fn parts<'s>(parts: &[Node], may: &'s [HashSet<u64>], sure: &'s [HashSet<u64>], left: &mut usize)
            -> Result<(Vec<Cow<'s, HashSet<u64>>>, Vec<Cow<'s, HashSet<u64>>>), String> {
            let (mut m, mut s) = (Vec::with_capacity(parts.len()), Vec::with_capacity(parts.len()));
            for p in parts {
                let (pm, ps) = p.rows_of(may, sure, left)?;
                m.push(pm);
                s.push(ps);
            }
            Ok((m, s))
        }
        // (each set made here counts against `left`, so that the sets held at once stay within it: the
        // first is made within `left`, the second within what the first leaves)
        let made = |left: &mut usize, m: &dyn Fn(usize) -> Result<HashSet<u64>, String>, s: &dyn Fn(usize) -> Result<HashSet<u64>, String>|
         -> Result<(Cow<'s, HashSet<u64>>, Cow<'s, HashSet<u64>>), String> {
            pgrx::check_for_interrupts();
            let m = m(*left)?;
            *left -= m.len();
            let s = s(*left)?;
            *left -= s.len();
            Ok((Cow::Owned(m), Cow::Owned(s)))
        };
        match self {
            Node::Term(t) => Ok((Cow::Borrowed(&may[*t]), Cow::Borrowed(&sure[*t]))),
            Node::All(p) => {
                let (m, s) = parts(p, may, sure, left)?;
                made(left, &|l| all(&m, l), &|l| all(&s, l))
            }
            Node::Any(p) => {
                let (m, s) = parts(p, may, sure, left)?;
                made(left, &|l| gather(m.iter().flat_map(|x| x.iter().copied()), l), &|l| gather(s.iter().flat_map(|x| x.iter().copied()), l))
            }
            // a AND NOT b: may match unless it surely has b; surely matches if it surely has a and cannot have b
            Node::Without(a, b) => {
                let ((am, asure), (bm, bsure)) = (a.rows_of(may, sure, left)?, b.rows_of(may, sure, left)?);
                made(left, &|l| gather(am.difference(&bsure).copied(), l), &|l| gather(asure.difference(&bm).copied(), l))
            }
            Node::AtLeast(n, p) => {
                let (m, s) = parts(p, may, sure, left)?;
                made(left, &|l| at_least(*n, &m, l), &|l| at_least(*n, &s, l))
            }
        }
    }
}

/// The squared distance the engine ranks by: between the vectors, or between their directions.
pub(crate) fn distance(metric: Metric, a: &[f32], b: &[f32]) -> f64 {
    let unit = |v: &[f32]| match metric {
        Metric::L2 => 1.0,
        Metric::Cosine => 1.0 / v.iter().map(|&x| x as f64 * x as f64).sum::<f64>().sqrt().max(f64::MIN_POSITIVE),
    };
    let (sa, sb) = (unit(a), unit(b));
    a.iter().zip(b).map(|(&x, &y)| (x as f64 * sa - y as f64 * sb).powi(2)).sum()
}

/// A radius in the operator's units (`<->`'s distance, `<=>`'s 1 - cos) as the engine's squared distance.
fn r2(metric: Metric, radius: f64) -> f64 {
    match metric {
        Metric::L2 => radius * radius,
        Metric::Cosine => 2.0 * radius,
    }
}

/// The non-NULL elements of an array datum.
pub(crate) unsafe fn array_elements(datum: pg_sys::Datum) -> Vec<pg_sys::Datum> {
    // SAFETY: as `elements`.
    unsafe { elements(datum, None) }
}

/// The elements of an array datum; an ERROR that names `what` for a NULL element.
pub(crate) unsafe fn elements_strict(datum: pg_sys::Datum, what: &str) -> Vec<pg_sys::Datum> {
    // SAFETY: as `elements`.
    unsafe { elements(datum, Some(what)) }
}

/// The elements of an array datum, with NULL elements dropped, or (`no_nulls`) an ERROR that names
/// them. The list's room is taken so that a failure is an ERROR, not the backend's end (red team round
/// 38: an array of up to 1 GB, each element a list entry).
unsafe fn elements(datum: pg_sys::Datum, no_nulls: Option<&str>) -> Vec<pg_sys::Datum> {
    // SAFETY: a non-null array datum; the element type's storage is looked up, not assumed.
    unsafe {
        let array = pg_sys::pg_detoast_datum(datum.cast_mut_ptr()).cast::<pg_sys::ArrayType>();
        let (mut len, mut byval, mut align) = (0i16, false, 0 as std::ffi::c_char);
        pg_sys::get_typlenbyvalalign((*array).elemtype, &mut len, &mut byval, &mut align);
        let (mut values, mut nulls, mut n) = (std::ptr::null_mut(), std::ptr::null_mut(), 0);
        pg_sys::deconstruct_array(array, (*array).elemtype, len as i32, byval, align, &mut values, &mut nulls, &mut n);
        let mut out = crate::am::with_room(n as usize, "an array's elements");
        for i in 0..n as usize {
            if *nulls.add(i) {
                if let Some(what) = no_nulls {
                    error!("calipers: {what} cannot be NULL");
                }
                continue;
            }
            out.push(*values.add(i));
        }
        // (the lists only: an element passed by reference points into the array, which stays; a
        // rescan for each outer row of a join would otherwise leave them in the query's memory)
        pg_sys::pfree(values.cast());
        pg_sys::pfree(nulls.cast());
        out
    }
}

/// Calls `f` with the floats of each vector of a datum that holds one vector of type `kind`, or
/// (`is_set`) an array of them (NULL elements are skipped).
pub(crate) unsafe fn each_vector(datum: pg_sys::Datum, is_set: bool, kind: crate::am::Kind, mut f: impl FnMut(&[f32])) {
    let mut buf = Vec::new();
    // SAFETY: a non-null datum of the type `is_set` says.
    let elements = if is_set { unsafe { array_elements(datum) } } else { vec![datum] };
    for e in elements {
        buf.clear();
        // SAFETY: a vector datum.
        unsafe { crate::am::floats(e, kind, &mut buf) };
        f(&buf);
    }
}

/// Reads a `vquery` or `vquery_l2` value: (query text, names text[], vectors vector[], radius float8).
/// The type says which distance the radius is in; the caller says which type it was.
///
/// Only the vectors of the names the query uses are read (the first, for a name given twice), and the
/// names are compared where they lie in the array, not copied; the text's size is read from its header
/// before the text is copied. (Red team round 37, W2: every name and vector was copied first, so a
/// value of 500,000 names and a short query cost 2.2 s at each use, and a 10 MB text was copied before
/// its length was checked.)
pub(crate) unsafe fn read(datum: pg_sys::Datum, metric: Metric) -> Query {
    // SAFETY: a non-null composite datum of type vquery; attributes are fetched by number.
    unsafe {
        let tuple = pg_sys::pg_detoast_datum(datum.cast_mut_ptr()).cast::<pg_sys::HeapTupleHeaderData>();
        let field = |n: i16| -> pg_sys::Datum {
            let mut null = false;
            let d = pg_sys::GetAttributeByNum(tuple, n, &mut null);
            if null {
                error!("calipers: a vquery's fields cannot be NULL");
            }
            d
        };
        // (NULL names or vectors are refused, not dropped: dropped, they paired each name after one with
        // another's vector: red team round 38)
        let (names, vectors) = (elements(field(2), Some("a vquery's names")), elements(field(3), Some("a vquery's vectors")));
        let radius = f64::from_datum(field(4), false).unwrap();
        if names.len() != vectors.len() || !(radius >= 0.0) {
            error!("calipers: a vquery needs one vector for each name and a radius of 0 or more");
        }
        let query = field(1);
        if pg_sys::toast_raw_datum_size(query) > MAX_QUERY_BYTES + 4 {
            error!("calipers: vquery: the query is longer than {MAX_QUERY_BYTES} bytes");
        }
        let text = std::ffi::CStr::from_ptr(pg_sys::text_to_cstring(query.cast_mut_ptr())).to_string_lossy().into_owned();
        let (root, used) = parse(&text).unwrap_or_else(|e| error!("calipers: vquery: {e}"));
        let wanted: std::collections::HashMap<&str, usize> = used.iter().enumerate().map(|(t, n)| (n.as_str(), t)).collect();
        let (mut at, mut found) = (vec![usize::MAX; used.len()], 0);
        for (i, &d) in names.iter().enumerate() {
            if found == used.len() {
                break;
            }
            if i % 65_536 == 65_535 {
                pgrx::check_for_interrupts();
            }
            // (an array's elements are never compressed nor out of line; the call only makes sure.
            // Compared as the text the query was read as: invalid UTF-8 as its replacement)
            let name = pgrx::varlena::varlena_to_byte_slice(pg_sys::pg_detoast_datum_packed(d.cast_mut_ptr()));
            if let Some(&t) = wanted.get(&*String::from_utf8_lossy(name)) {
                if at[t] == usize::MAX {
                    (at[t], found) = (i, found + 1);
                }
            }
        }
        if let Some(t) = at.iter().position(|&i| i == usize::MAX) {
            error!("calipers: vquery: no vector was given for {}", used[t]);
        }
        let mut out = crate::am::with_room(used.len(), "a vquery's vectors");
        for &i in &at {
            let mut v = Vec::new();
            crate::am::floats(vectors[i], crate::am::Kind::Vector, &mut v);
            out.push(v);
        }
        if metric == Metric::Cosine && out.iter().any(|v: &Vec<f32>| v.iter().all(|&x| x == 0.0)) {
            error!("calipers: cosine distance to a zero vector is undefined");
        }
        Query { root, vectors: out, metric, r2: r2(metric, radius) }
    }
}

impl Node {
    /// About how many bytes the tree holds.
    fn bytes(&self) -> usize {
        std::mem::size_of::<Node>()
            + match self {
                Node::Term(_) => 0,
                Node::All(p) | Node::Any(p) | Node::AtLeast(_, p) => p.iter().map(Node::bytes).sum(),
                Node::Without(a, b) => a.bytes() + b.bytes(),
            }
    }
}

impl Query {
    /// About how many bytes the query holds once read: what a scan's `==>` keys count against the
    /// session's budget while the scan keeps them (red team round 38).
    pub(crate) fn bytes(&self) -> usize {
        std::mem::size_of::<Query>() + self.root.bytes() + self.vectors.iter().map(|v| std::mem::size_of::<Vec<f32>>() + 4 * v.len()).sum::<usize>()
    }

    /// Whether a row holding `vectors` (`dim` floats each) matches.
    pub fn matches(&self, vectors: &[f32], dim: usize) -> bool {
        if dim != 0 && self.vectors.iter().any(|v| v.len() != dim) {
            error!("calipers: the query's vectors and the row's differ in dimensions");
        }
        self.root.matches(&|t| vectors.chunks_exact(dim.max(1)).any(|v| distance(self.metric, v, &self.vectors[t]) <= self.r2))
    }
}

/// `column ==> query` for one row, with no index: also what an index scan's candidates are checked with.
unsafe fn matches(fcinfo: pg_sys::FunctionCallInfo, metric: Metric) -> bool {
    // SAFETY: called by the function manager with two non-null arguments (the SQL declares it STRICT).
    unsafe {
        let args = (*fcinfo).args.as_slice(2);
        let is_set = pg_sys::get_element_type(pg_sys::get_fn_expr_argtype((*fcinfo).flinfo, 0)) != pg_sys::InvalidOid;
        let query = read(args[1].value, metric);
        let (mut all, mut dim) = (Vec::new(), 0);
        each_vector(args[0].value, is_set, crate::am::Kind::Vector, |v| {
            dim = v.len();
            all.extend_from_slice(v);
        });
        query.matches(&all, dim)
    }
}

#[pg_extern(sql = false)]
fn calipers_vquery_matches(fcinfo: pg_sys::FunctionCallInfo) -> bool {
    // SAFETY: the function manager's call (STRICT).
    unsafe { matches(fcinfo, Metric::Cosine) }
}

#[pg_extern(sql = false)]
fn calipers_vquery_l2_matches(fcinfo: pg_sys::FunctionCallInfo) -> bool {
    // SAFETY: the function manager's call (STRICT).
    unsafe { matches(fcinfo, Metric::L2) }
}

/// The distance from the nearest vector of a set: what `vector[] <-> vector` and `<=>` return (and
/// the same for `halfvec[]` and `halfvec`, computed from the floats the halves stand for).
unsafe fn nearest(fcinfo: pg_sys::FunctionCallInfo, metric: Metric) -> Option<f64> {
    // SAFETY: two non-null arguments, a vector[] and a vector or a halfvec[] and a halfvec.
    unsafe {
        let args = (*fcinfo).args.as_slice(2);
        set_distance(args[0].value, args[1].value, crate::am::kind_of(pg_sys::get_fn_expr_argtype((*fcinfo).flinfo, 1)), metric)
    }
}

/// `nearest`, for a set and a query vector of `kind`.
pub(crate) unsafe fn set_distance(set: pg_sys::Datum, query: pg_sys::Datum, kind: crate::am::Kind, metric: Metric) -> Option<f64> {
    // SAFETY: two non-null datums, an array of vectors of `kind` and a vector of `kind`.
    unsafe {
        let mut q = Vec::new();
        crate::am::floats(query, kind, &mut q);
        // (as a set of one query vector: the same arithmetic as `<<->>` and `<<=>>`, so that
        // `doc <=> q` and `doc <<=>> ARRAY[q]` agree to the last bit)
        let mut prepared = crate::maxsim::Prepared::new(metric);
        prepared.push(&q);
        let mut near = crate::maxsim::Near::default();
        near.read(set, kind, &prepared);
        near.sum(&prepared)
    }
}

#[pg_extern(sql = false)]
fn calipers_set_l2_distance(fcinfo: pg_sys::FunctionCallInfo) -> Option<f64> {
    // SAFETY: the function manager's call (STRICT).
    unsafe { nearest(fcinfo, Metric::L2) }
}

#[pg_extern(sql = false)]
fn calipers_set_cosine_distance(fcinfo: pg_sys::FunctionCallInfo) -> Option<f64> {
    // SAFETY: the function manager's call (STRICT).
    unsafe { nearest(fcinfo, Metric::Cosine) }
}

/// The names a query text uses, each once: what a caller looks up vectors for.
#[pg_extern(immutable, parallel_safe)]
fn vquery_terms(query: &str) -> Vec<String> {
    const WORDS: [&str; 13] = ["AND", "OR", "NOT", "ALL", "OF", "AT", "LEAST", "CONTAINS", "(", ")", "[", "]", ","];
    let mut names: Vec<String> = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();
    let all = tokens(query).unwrap_or_else(|e| error!("calipers: vquery: {e}"));
    if all.len() > MAX_TOKENS {
        error!("calipers: vquery: the query has more than {MAX_TOKENS} words and signs");
    }
    for (i, t) in all.iter().enumerate() {
        let after_least = i > 0 && all[i - 1] == "LEAST" && t.parse::<usize>().is_ok();
        let name = t.strip_prefix('"').unwrap_or(t).to_string();
        if (t.starts_with('"') || !WORDS.contains(&t.as_str())) && !after_least && seen.insert(name.clone()) {
            names.push(name);
        }
    }
    names
}

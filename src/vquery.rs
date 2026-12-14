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
use proven::Metric;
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

struct Parser<'a> {
    tokens: Vec<String>,
    at: usize,
    depth: usize,
    names: &'a [String],
}

impl Parser<'_> {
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
        Ok(if parts.len() == 1 { parts.pop().unwrap() } else { Node::Any(parts) })
    }
    // both := one ((AND NOT | AND | nothing) one)*
    fn both(&mut self) -> Result<Node, String> {
        let mut node = self.one()?;
        while let Some(next) = self.peek() {
            if matches!(next, "OR" | ")" | "]" | ",") {
                break;
            }
            let not = self.take("AND") && self.take("NOT");
            let right = self.one()?;
            node = match (not, node) {
                (true, left) => Node::Without(Box::new(left), Box::new(right)),
                (false, Node::All(mut parts)) => {
                    parts.push(right);
                    Node::All(parts)
                }
                (false, left) => Node::All(vec![left, right]),
            };
        }
        Ok(node)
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
                Ok(Node::Any(self.list()?))
            }
            "ALL" => {
                self.expect("OF")?;
                Ok(Node::All(self.list()?))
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
                self.names.iter().position(|n| n == name).map(Node::Term).ok_or_else(|| format!("no vector was given for {name}"))
            }
        }
    }
}

pub(crate) fn parse(text: &str, names: &[String]) -> Result<Node, String> {
    let mut p = Parser { tokens: tokens(text)?, at: 0, depth: 0, names };
    let root = p.either()?;
    match p.peek() {
        None => Ok(root),
        Some(extra) => Err(format!("{extra} is left over")),
    }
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
    pub fn rows(&self, may: &[HashSet<u64>], sure: &[HashSet<u64>]) -> (HashSet<u64>, HashSet<u64>) {
        fn all(mut sets: Vec<HashSet<u64>>) -> HashSet<u64> {
            sets.sort_by_key(HashSet::len);
            let (first, rest) = sets.split_first().unwrap();
            first.iter().copied().filter(|id| rest.iter().all(|s| s.contains(id))).collect()
        }
        fn at_least(n: usize, sets: Vec<HashSet<u64>>) -> HashSet<u64> {
            let mut count = std::collections::HashMap::new();
            sets.iter().flatten().for_each(|&id| *count.entry(id).or_insert(0usize) += 1);
            count.into_iter().filter(|&(_, c)| c >= n).map(|(id, _)| id).collect()
        }
        let parts = |parts: &[Node]| -> (Vec<HashSet<u64>>, Vec<HashSet<u64>>) { parts.iter().map(|p| p.rows(may, sure)).unzip() };
        match self {
            Node::Term(t) => (may[*t].clone(), sure[*t].clone()),
            Node::All(p) => {
                let (m, s) = parts(p);
                (all(m), all(s))
            }
            Node::Any(p) => {
                let (m, s) = parts(p);
                (m.into_iter().flatten().collect(), s.into_iter().flatten().collect())
            }
            // a AND NOT b: may match unless it surely has b; surely matches if it surely has a and cannot have b
            Node::Without(a, b) => {
                let ((am, asure), (bm, bsure)) = (a.rows(may, sure), b.rows(may, sure));
                (am.difference(&bsure).copied().collect(), asure.difference(&bm).copied().collect())
            }
            Node::AtLeast(n, p) => {
                let (m, s) = parts(p);
                (at_least(*n, m), at_least(*n, s))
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
    // SAFETY: a non-null array datum; the element type's storage is looked up, not assumed.
    unsafe {
        let array = pg_sys::pg_detoast_datum(datum.cast_mut_ptr()).cast::<pg_sys::ArrayType>();
        let (mut len, mut byval, mut align) = (0i16, false, 0 as std::ffi::c_char);
        pg_sys::get_typlenbyvalalign((*array).elemtype, &mut len, &mut byval, &mut align);
        let (mut values, mut nulls, mut n) = (std::ptr::null_mut(), std::ptr::null_mut(), 0);
        pg_sys::deconstruct_array(array, (*array).elemtype, len as i32, byval, align, &mut values, &mut nulls, &mut n);
        let out = (0..n as usize).filter(|&i| !*nulls.add(i)).map(|i| *values.add(i)).collect();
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
pub(crate) unsafe fn read(datum: pg_sys::Datum, metric: Metric) -> Query {
    // SAFETY: a non-null composite datum of type vquery; attributes are fetched by number.
    unsafe {
        let tuple = pg_sys::pg_detoast_datum(datum.cast_mut_ptr()).cast::<pg_sys::HeapTupleHeaderData>();
        let field = |n: i16| -> pg_sys::Datum {
            let mut null = false;
            let d = pg_sys::GetAttributeByNum(tuple, n, &mut null);
            if null {
                error!("proven: a vquery's fields cannot be NULL");
            }
            d
        };
        let text = |d: pg_sys::Datum| std::ffi::CStr::from_ptr(pg_sys::text_to_cstring(d.cast_mut_ptr())).to_string_lossy().into_owned();
        let names: Vec<String> = array_elements(field(2)).into_iter().map(text).collect();
        let mut vectors = Vec::new();
        each_vector(field(3), true, crate::am::Kind::Vector, |v| vectors.push(v.to_vec()));
        let radius = f64::from_datum(field(4), false).unwrap();
        if names.len() != vectors.len() || !(radius >= 0.0) {
            error!("proven: a vquery needs one vector for each name and a radius of 0 or more");
        }
        if metric == Metric::Cosine && vectors.iter().any(|v| v.iter().all(|&x| x == 0.0)) {
            error!("proven: cosine distance to a zero vector is undefined");
        }
        let root = parse(&text(field(1)), &names).unwrap_or_else(|e| error!("proven: vquery: {e}"));
        Query { root, vectors, metric, r2: r2(metric, radius) }
    }
}

impl Query {
    /// Whether a row holding `vectors` (`dim` floats each) matches.
    pub fn matches(&self, vectors: &[f32], dim: usize) -> bool {
        if dim != 0 && self.vectors.iter().any(|v| v.len() != dim) {
            error!("proven: the query's vectors and the row's differ in dimensions");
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
fn proven_vquery_matches(fcinfo: pg_sys::FunctionCallInfo) -> bool {
    // SAFETY: the function manager's call (STRICT).
    unsafe { matches(fcinfo, Metric::Cosine) }
}

#[pg_extern(sql = false)]
fn proven_vquery_l2_matches(fcinfo: pg_sys::FunctionCallInfo) -> bool {
    // SAFETY: the function manager's call (STRICT).
    unsafe { matches(fcinfo, Metric::L2) }
}

/// The distance from the nearest vector of a set: what `vector[] <-> vector` and `<=>` return (and
/// the same for `halfvec[]` and `halfvec`, computed from the floats the halves stand for).
unsafe fn nearest(fcinfo: pg_sys::FunctionCallInfo, metric: Metric) -> Option<f64> {
    // SAFETY: two non-null arguments, a vector[] and a vector or a halfvec[] and a halfvec.
    unsafe {
        let args = (*fcinfo).args.as_slice(2);
        let kind = crate::am::kind_of(pg_sys::get_fn_expr_argtype((*fcinfo).flinfo, 1));
        let (mut q, mut best) = (Vec::new(), None::<f64>);
        crate::am::floats(args[1].value, kind, &mut q);
        each_vector(args[0].value, true, kind, |v| {
            if v.len() != q.len() {
                error!("proven: different vector dimensions {} and {}", v.len(), q.len());
            }
            if metric == Metric::L2 || v.iter().any(|&x| x != 0.0) {
                let d = distance(metric, v, &q);
                best = Some(best.map_or(d, |b| b.min(d)));
            }
        });
        best.map(|d| match metric {
            Metric::L2 => d.sqrt(),
            Metric::Cosine => d / 2.0,
        })
    }
}

#[pg_extern(sql = false)]
fn proven_set_l2_distance(fcinfo: pg_sys::FunctionCallInfo) -> Option<f64> {
    // SAFETY: the function manager's call (STRICT).
    unsafe { nearest(fcinfo, Metric::L2) }
}

#[pg_extern(sql = false)]
fn proven_set_cosine_distance(fcinfo: pg_sys::FunctionCallInfo) -> Option<f64> {
    // SAFETY: the function manager's call (STRICT).
    unsafe { nearest(fcinfo, Metric::Cosine) }
}

/// The names a query text uses, each once: what a caller looks up vectors for.
#[pg_extern(immutable, parallel_safe)]
fn vquery_terms(query: &str) -> Vec<String> {
    const WORDS: [&str; 13] = ["AND", "OR", "NOT", "ALL", "OF", "AT", "LEAST", "CONTAINS", "(", ")", "[", "]", ","];
    let mut names: Vec<String> = Vec::new();
    let all = tokens(query).unwrap_or_else(|e| error!("proven: vquery: {e}"));
    for (i, t) in all.iter().enumerate() {
        let after_least = i > 0 && all[i - 1] == "LEAST" && t.parse::<usize>().is_ok();
        let name = t.strip_prefix('"').unwrap_or(t).to_string();
        if (t.starts_with('"') || !WORDS.contains(&t.as_str())) && !after_least && !names.contains(&name) {
            names.push(name);
        }
    }
    names
}

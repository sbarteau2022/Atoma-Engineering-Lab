//! Provenance: written in this repository for the offline TIT experiments (ONE_MIND.md §8.4.52).
//! Offline experiment only. One upper-half-space chart, no Whitehead face gluings.
//! Compare like-for-like top ten on a frozen H3 fit, using file paths from
//! c2 and c3 as query seeds. No changes to preregistered arms.
use crate::{corpus::bad, corpus::read_text, mem2::code_pairs, mem2c::embed_dim};
use om_ir::OmError;
use om_tile::Well;
use std::{
    collections::{BTreeMap, BTreeSet},
    path::Path,
    time::Instant,
};

pub fn run(args: &[String]) -> Result<(), OmError> {
    let [commit, paths] = args else {
        return Err(bad("well-probe COMMIT PATHS".into()));
    };
    let paths = read_text(paths)?;
    if commit == "--recall" {
        let (bank, queries): (Vec<Point>, Vec<Point>) =
            serde_json::from_str(&paths).map_err(|e| bad(e.to_string()))?;
        println!(
            "{}",
            serde_json::to_string(&recall(&bank, &queries)?).map_err(|e| bad(e.to_string()))?
        );
        return Ok(());
    }
    let mut pairs = code_pairs(Path::new("."), commit)?;
    pairs.retain(|(a, b)| a.starts_with("crates/") && b.starts_with("crates/"));
    let names: Vec<_> = pairs
        .iter()
        .flat_map(|(a, b)| [a.clone(), b.clone()])
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    let ids: BTreeMap<_, _> = names.iter().enumerate().map(|(i, n)| (n, i)).collect();
    let edges: BTreeSet<_> = pairs.iter().map(|(a, b)| (ids[a], ids[b])).collect();
    eprintln!(
        "linked_files={} edges={} largest={}",
        names.len(),
        edges.len(),
        crate::sig2::largest(names.len(), &edges).len()
    );
    let mut remaining = edges;
    let mut stats: [Stats; 3] = Default::default();
    loop {
        let component = crate::sig2::largest(names.len(), &remaining);
        if component.len() <= K {
            break;
        }
        let start = Instant::now();
        let s = embed_dim(&names, &remaining, 3, 3)
            .ok_or_else(|| bad("cannot fit component".into()))?;
        println!(
            "fit_ms={} steps={} settled={} loss={}",
            start.elapsed().as_millis(),
            s.steps,
            s.settled,
            s.loss
        );
        bench(&s.x, &pairs, &paths, &mut stats)?;
        remaining.retain(|(u, _)| !component.contains(u));
    }
    for (label, stat) in ["c2", "c3", "all"].into_iter().zip(stats) {
        if stat.count == 0 {
            return Err(bad(format!("no matched paths for {label}")));
        }
        println!("{label} matched={}/{} mean_scan={:.1} mean_checked={:.1} scan_mismatches=0 lorentz_order_mismatches={} quantized_order_changes={}",stat.count,stat.total,stat.scan as f64/stat.count as f64,stat.checked as f64/stat.count as f64,stat.disagreements,stat.quantized);
        for (name, mut t) in ["scan", "index", "bfs_distances_only"]
            .into_iter()
            .zip(stat.times)
        {
            t.sort_unstable();
            println!(
                "{name} median_ns={} p95_ns={}",
                t[t.len() / 2],
                t[19 * t.len() / 20 - 1]
            );
        }
    }
    Ok(())
}
#[derive(Default)]
struct Stats {
    count: usize,
    total: usize,
    checked: usize,
    scan: usize,
    disagreements: usize,
    quantized: usize,
    times: [Vec<u128>; 3],
}
type Point = [f64; 3];
type Hits = Vec<(f64, usize)>;
const K: usize = 10;

// Map spatial Lorentz coordinates to the upper half space. Rationalize
// t-z for positive z. The common positive fitted scale drops out of ranking.
fn chart(v: &[f64]) -> Point {
    let r = 1. + v[0] * v[0] + v[1] * v[1];
    let t = (r + v[2] * v[2]).sqrt();
    let h = if v[2] > 0. {
        (t + v[2]) / r
    } else {
        1. / (t - v[2])
    };
    [v[0] * h, v[1] * h, h]
}
/// Outside the range the index is measured in.
fn outside(p: Point) -> bool {
    p.iter().any(|x| !x.is_finite() || x.abs() > 1e30) || p[2] < 1e-30
}
fn score(q: Point, p: Point) -> f64 {
    let [x, y, z] = [q[0] - p[0], q[1] - p[1], q[2] - p[2]];
    (x * x + y * y + z * z) / p[2]
}
struct Cell {
    lo: Point,
    hi: Point,
    ids: Vec<usize>,
    children: Vec<Cell>,
}
impl Cell {
    fn make(p: &[Point], ids: Vec<usize>, level: i32) -> Self {
        let mut lo = [f64::INFINITY; 3];
        let mut hi = [f64::NEG_INFINITY; 3];
        for &i in &ids {
            for j in 0..3 {
                lo[j] = lo[j].min(p[i][j]);
                hi[j] = hi[j].max(p[i][j]);
            }
        }
        if ids.len() <= 12 || level < -32 {
            return Self {
                lo,
                hi,
                ids,
                children: vec![],
            };
        }
        let width = 2f64.powi(level);
        let mut groups = BTreeMap::<_, Vec<_>>::new();
        for i in ids {
            let key = (
                (p[i][0] / width).floor() as i64,
                (p[i][1] / width).floor() as i64,
            );
            groups.entry(key).or_default().push(i);
        }
        let children = groups
            .into_values()
            .map(|g| Self::make(p, g, level - 1))
            .collect();
        Self {
            lo,
            hi,
            ids: vec![],
            children,
        }
    }
    fn bound(&self, q: Point) -> f64 {
        // Closest point in the box minimizes numerator. Maximum height
        // maximizes denominator. These can occur at different points.
        let a: Point = std::array::from_fn(|j| q[j].clamp(self.lo[j], self.hi[j]));
        let [x, y, z] = [q[0] - a[0], q[1] - a[1], q[2] - a[2]];
        (x * x + y * y + z * z) / self.hi[2]
    }
    fn bytes(&self) -> usize {
        self.ids.capacity() * size_of::<usize>()
            + self.children.capacity() * size_of::<Self>()
            + self.children.iter().map(Self::bytes).sum::<usize>()
    }
}
fn index(p: &[Point]) -> Vec<Cell> {
    let mut octaves = BTreeMap::<_, Vec<_>>::new();
    for (i, v) in p.iter().enumerate() {
        octaves
            .entry(v[2].log2().floor() as i32)
            .or_default()
            .push(i);
    }
    octaves
        .into_iter()
        .map(|(level, ids)| Cell::make(p, ids, level))
        .collect()
}
fn search(p: &[Point], q: usize, roots: Option<&[Cell]>) -> (Hits, usize) {
    let mut hits: Hits = Vec::with_capacity(K + 1);
    let mut checked = 0;
    fn consider(p: &[Point], q: usize, i: usize, hits: &mut Hits, checked: &mut usize) {
        if i == q {
            return;
        }
        *checked += 1;
        let entry = (score(p[q], p[i]), i);
        if hits.len() == K && entry >= hits[K - 1] {
            return;
        }
        let pos = hits.partition_point(|x| *x < entry);
        hits.insert(pos, entry);
        hits.truncate(K);
    }
    if let Some(cells) = roots {
        let mut todo: Vec<&Cell> = cells.iter().collect();
        while let Some(cell) = todo.pop() {
            if hits.len() == K && cell.bound(p[q]) > hits[K - 1].0 {
                continue;
            }
            todo.extend(&cell.children);
            for &i in &cell.ids {
                consider(p, q, i, &mut hits, &mut checked);
            }
        }
    } else {
        for i in 0..p.len() {
            consider(p, q, i, &mut hits, &mut checked);
        }
    }
    (hits, checked)
}
fn bench(
    rows: &BTreeMap<String, Vec<f64>>,
    pairs: &BTreeSet<(String, String)>,
    paths: &str,
    stats: &mut [Stats; 3],
) -> Result<(), OmError> {
    let names: Vec<_> = rows.keys().collect();
    let mut adj = vec![vec![]; names.len()];
    for (a, b) in pairs {
        if let (Ok(i), Ok(j)) = (names.binary_search(&a), names.binary_search(&b)) {
            adj[i].push(j);
            adj[j].push(i);
        }
    }
    let v: Vec<_> = rows.values().collect();
    let p: Vec<_> = v.iter().map(|r| chart(r)).collect();
    if p.iter().copied().any(outside) {
        return Err(bad("chart outside benchmark range".into()));
    }
    let start = Instant::now();
    let cells = index(&p);
    let build = start.elapsed();
    // This dataset supplies a single chart. Keep quantization loss separate
    // from pruning errors on either representation.
    let decoded: Vec<_> = p
        .iter()
        .map(|&x| {
            Well::encode(0, x)
                .map(|w| w.decode())
                .ok_or_else(|| bad("sheet coordinate overflow".into()))
        })
        .collect::<Result<_, _>>()?;
    let quantized_cells = index(&decoded);
    println!(
        "points={} index_build_us={} extra_heap_bytes={}",
        p.len(),
        build.as_micros(),
        cells.capacity() * size_of::<Cell>() + cells.iter().map(Cell::bytes).sum::<usize>()
    );
    for (label, stat) in ["c2", "c3", "all"].into_iter().zip(stats) {
        let mut queries = vec![];
        let mut total = 0;
        if label == "all" {
            queries.extend(0..p.len());
            total = p.len();
        } else {
            for line in paths.lines() {
                let Some((corpus, path)) = line.split_once(' ') else {
                    return Err(bad("expected corpus and path".into()));
                };
                if corpus == label {
                    total += 1;
                    if let Ok(i) = names.binary_search_by_key(&path, |s| s.as_str()) {
                        queries.push(i);
                    }
                }
            }
        }
        if label == "all" {
            stat.total += total;
        } else {
            stat.total = total;
        }
        stat.count += queries.len();
        stat.scan += queries.len() * (p.len() - 1);
        for (j, &q) in queries.iter().enumerate() {
            let expected = search(&p, q, None).0;
            let (found, n) = search(&p, q, Some(&cells));
            if found != expected {
                return Err(bad(format!("index mismatch for {}", names[q])));
            }
            let rounded = search(&decoded, q, Some(&quantized_cells)).0;
            if rounded != search(&decoded, q, None).0 {
                return Err(bad(format!("quantized index mismatch for {}", names[q])));
            }
            if rounded.iter().map(|x| x.1).ne(expected.iter().map(|x| x.1)) {
                stat.quantized += 1;
            }
            stat.checked += n;
            let mut reference: Vec<_> = (0..p.len())
                .filter(|&i| i != q)
                .map(|i| (om_bench::signature::distance(v[i], v[q], 3, 0.), i))
                .collect();
            reference.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
            if reference
                .iter()
                .take(K)
                .map(|x| x.1)
                .ne(found.iter().map(|x| x.1))
            {
                stat.disagreements += 1;
            }
            for rep in 0..20 {
                for arm in 0..3 {
                    let a = (j + rep + arm) % 3;
                    let roots = if a == 0 { None } else { Some(cells.as_slice()) };
                    let start = Instant::now();
                    if a == 2 {
                        std::hint::black_box(crate::mem2c::bfs(
                            &adj,
                            std::iter::once(std::hint::black_box(q)),
                        ));
                    } else {
                        std::hint::black_box(search(&p, std::hint::black_box(q), roots));
                    }
                    stat.times[a].push(start.elapsed().as_nanos());
                }
            }
        }
    }
    Ok(())
}
// JSON input contains only prefix features. Labels and outcomes stay in the
// evaluator. Never add one query to another query's candidate set.
type Neighbors = (Vec<usize>, usize, bool);
fn recall(bank: &[Point], queries: &[Point]) -> Result<Vec<Neighbors>, OmError> {
    if bank.len() < K {
        return Err(bad("need at least ten memories".into()));
    }
    let decode = |p: Point| {
        if outside(p) {
            return Err(bad("invalid trajectory chart".into()));
        }
        Well::encode(0, p)
            .map(|w| w.decode())
            .ok_or_else(|| bad("invalid memory".into()))
    };
    let mut raw = bank.to_vec();
    let mut points: Vec<_> = bank.iter().copied().map(decode).collect::<Result<_, _>>()?;
    let cells = index(&points);
    let q = points.len();
    let mut result = Vec::new();
    for &p in queries {
        points.push(decode(p)?);
        raw.push(p);
        let (hits, checked) = search(&points, q, Some(&cells));
        if hits != search(&points, q, None).0 {
            return Err(bad("trajectory scan mismatch".into()));
        }
        let changed = hits
            .iter()
            .map(|x| x.1)
            .ne(search(&raw, q, None).0.into_iter().map(|x| x.1));
        result.push((hits.into_iter().map(|x| x.1).collect(), checked, changed));
        points.pop();
        raw.pop();
    }
    Ok(result)
}

/// Packet CITE-1 (2026-12-30): atoms the store places are found by this lookup.
#[cfg(test)]
mod placed;

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn external_queries_never_become_candidates() {
        let bank = vec![[0., 0., 1.]; 32];
        let q = [1., 0., 1.];
        let rows = recall(&bank, &[q, q]).unwrap();
        assert_eq!(rows[0], rows[1]);
        assert_eq!(rows[0].0, (0..K).collect::<Vec<_>>());
        assert!(recall(&bank, &[[0., 0., 0.]]).is_err());
        assert!(recall(&bank[..K - 1], &[q]).is_err());
        assert_eq!(recall(&bank[..K], &[q]).unwrap()[0].0.len(), K);
    }
    #[test]
    fn octaves_boundaries_and_ties() {
        let mut points = vec![[0., 0., 1.]; 24];
        for i in -100i32..100 {
            points.push([i as f64, (i % 11) as f64, 2f64.powi(i % 41)]);
        }
        let cells = index(&points);
        for q in 0..points.len() {
            assert_eq!(
                search(&points, q, None).0,
                search(&points, q, Some(&cells)).0
            );
        }
    }

    #[test]
    fn the_chart_and_the_score_by_hand() {
        assert_eq!(chart(&[0., 0., 0.]), [0., 0., 1.]);
        let t = 15f64.sqrt();
        let up = (t + 3.) / 6.;
        assert_eq!(chart(&[1., 2., 3.]), [up, 2. * up, up]);
        let down = 1. / (t + 3.);
        assert_eq!(chart(&[1., 2., -3.]), [down, 2. * down, down]);
        assert_eq!(score([1., 2., 3.], [4., 6., 5.]), 29. / 5.);
    }

    #[test]
    fn the_range_holds_its_ends() {
        for p in [[1e30, -1e30, 1e30], [0., 0., 1e-30]] {
            assert!(!outside(p), "{p:?}");
        }
        for p in [
            [2e30, 0., 1.],
            [0., -2e30, 1.],
            [0., 0., 9e-31],
            [f64::NAN, 0., 1.],
            [0., 0., -1.],
        ] {
            assert!(outside(p), "{p:?}");
        }
    }

    /// Twelve points are a leaf; thirteen are split by the unit squares of the
    /// sheet, and the bound of a box takes its nearest point and its top.
    #[test]
    fn a_cell_splits_past_twelve_points_and_bounds_from_below() {
        let points: Vec<Point> = (0..13).map(|i| [f64::from(i) * 0.25, 0., 1.5]).collect();
        let leaf = Cell::make(&points, (0..12).collect(), 0);
        assert_eq!((leaf.ids.len(), leaf.children.len()), (12, 0));
        let split = Cell::make(&points, (0..13).collect(), 0);
        let sizes: Vec<usize> = split.children.iter().map(|c| c.ids.len()).collect();
        assert_eq!(sizes, [4, 4, 4, 1]);
        let two = Cell::make(&points, (0..13).collect(), 1);
        assert_eq!(two.children.len(), 2, "squares of side 2");
        let cell = Cell {
            lo: [0., 0., 1.],
            hi: [1., 1., 2.],
            ids: Vec::with_capacity(3),
            children: Vec::new(),
        };
        assert_eq!(cell.bound([4., -4., 5.]), 34. / 2.);
        assert_eq!(cell.bytes(), 3 * size_of::<usize>());
        let mut over = Cell::make(&points, Vec::new(), 0);
        over.children = Vec::with_capacity(2);
        over.children.push(cell);
        assert_eq!(over.bytes(), 2 * size_of::<Cell>() + 3 * size_of::<usize>());
    }

    /// The split is by both sides of the square, and stops below level -32.
    #[test]
    fn a_cell_splits_by_both_sides_down_to_its_last_level() {
        let column: Vec<Point> = (0..13).map(|i| [0., f64::from(i) * 0.25, 1.5]).collect();
        let split = Cell::make(&column, (0..13).collect(), 0);
        assert_eq!(split.children.len(), 4);
        let two = Cell::make(&column, (0..13).collect(), 1);
        assert_eq!(two.children.len(), 2);
        let same = vec![[0., 0., 1.]; 13];
        let last = Cell::make(&same, (0..13).collect(), -32);
        assert_eq!(last.children.len(), 1);
        assert_eq!(last.children[0].ids.len(), 13);
        let below = Cell::make(&same, (0..13).collect(), -33);
        assert_eq!((below.ids.len(), below.children.len()), (13, 0));
    }

    /// Points on a ring are as far from one another in pairs, so rounding the
    /// coordinates, or the other form of the distance, puts some pairs the
    /// other way round, and each such query is counted.
    #[test]
    fn a_ring_of_ties_counts_both_kinds_of_reordering() {
        // The cosine and sine of a 48th of a turn, written out: each library
        // rounds its own, and the counts are of the last bits.
        let (c, s) = (0.991_444_861_373_810_4, 0.130_526_192_220_051_6);
        let mut at = [1., 0.];
        let mut rows: BTreeMap<String, Vec<f64>> = BTreeMap::new();
        for i in 0..48 {
            rows.insert(format!("p{i:02}"), vec![at[0], at[1], 0.5]);
            at = [at[0] * c - at[1] * s, at[0] * s + at[1] * c];
        }
        let mut stats: [Stats; 3] = Default::default();
        bench(&rows, &BTreeSet::new(), "c2 p00\nc3 p01\n", &mut stats).unwrap();
        let all = &stats[2];
        assert_eq!((all.count, all.quantized), (48, 46));
        // The other form takes the library's logarithm: 43 with glibc.
        assert!((24..=48).contains(&all.disagreements));
    }
}

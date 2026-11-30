//! A triangle list cut into clusters the card can build (CLAS: at most 256
//! triangles and 256 vertices each).
//!
//! The title's vertex buffers are read where they are, every frame (skinned
//! characters are written again each frame): a cluster takes triangles, in
//! their order, whose vertex indices all lie within 256 consecutive numbers
//! from its lowest. Its local indices are then the global ones less that
//! lowest, and its vertices are the title's buffer from
//! `lowest * stride` on: no gathering of vertices, per frame or ever. Meshes
//! made for a vertex cache keep a triangle's neighbours close in number, so
//! the clusters stay near full.

/// The most triangles and vertices of one cluster (NVAPI's limits).
pub const MOST: usize = 256;

/// One cluster: its first triangle in the list, how many, the lowest vertex
/// index they use, how many vertices from it, and their indices less it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Cluster {
    pub first_triangle: u32,
    pub triangles: u32,
    pub base_vertex: u32,
    pub vertices: u32,
    /// Three per triangle, each below `vertices`.
    pub local: Vec<u8>,
}

/// Cuts `indices` (three per triangle) into clusters. Triangles whose own
/// three vertices span more than 256 numbers cannot be in any cluster of
/// this kind: they are returned apart (their first index in the list).
pub fn clusters(indices: &[u32]) -> (Vec<Cluster>, Vec<u32>) {
    let mut out = Vec::new();
    let mut apart = Vec::new();
    let mut current: Option<(u32, u32, u32, Vec<[u32; 3]>)> = None; // first, low, high, triangles
    let close = |c: (u32, u32, u32, Vec<[u32; 3]>), out: &mut Vec<Cluster>| {
        let (first, low, high, tris) = c;
        let local = tris.iter().flat_map(|t| t.map(|i| (i - low) as u8)).collect();
        out.push(Cluster { first_triangle: first, triangles: tris.len() as u32, base_vertex: low, vertices: high - low + 1, local });
    };
    for (n, t) in indices.chunks_exact(3).enumerate() {
        let t = [t[0], t[1], t[2]];
        let (lo, hi) = (*t.iter().min().unwrap(), *t.iter().max().unwrap());
        if (hi - lo) as usize >= MOST {
            if let Some(c) = current.take() {
                close(c, &mut out);
            }
            apart.push(n as u32 * 3);
            continue;
        }
        let fits = current.as_ref().is_some_and(|(_, low, high, tris)| {
            tris.len() < MOST && ((hi.max(*high) - lo.min(*low)) as usize) < MOST
        });
        if fits {
            let (_, low, high, tris) = current.as_mut().unwrap();
            *low = (*low).min(lo);
            *high = (*high).max(hi);
            tris.push(t);
        } else {
            if let Some(c) = current.take() {
                close(c, &mut out);
            }
            current = Some((n as u32, lo, hi, vec![t]));
        }
    }
    if let Some(c) = current.take() {
        close(c, &mut out);
    }
    (out, apart)
}

/// A cluster whose vertices are gathered: its first triangle and count, the
/// title's vertex numbers it uses (at most 256, in first-use order), and its
/// triangles in local numbers into that list.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Gathered {
    pub first_triangle: u32,
    pub triangles: u32,
    pub vertices: Vec<u32>,
    pub local: Vec<u8>,
}

/// Cuts `indices` into clusters of at most 256 triangles and 256 distinct
/// vertices each, wherever the vertices are numbered: their positions are
/// gathered into cluster order each frame (`rtx::game`). Triangles in order,
/// a new cluster when the next would pass a limit.
pub fn gathered(indices: &[u32]) -> Vec<Gathered> {
    let mut out: Vec<Gathered> = Vec::new();
    let mut current = Gathered { first_triangle: 0, triangles: 0, vertices: Vec::new(), local: Vec::new() };
    let mut seen: std::collections::HashMap<u32, u8> = std::collections::HashMap::new();
    for (n, t) in indices.chunks_exact(3).enumerate() {
        let new = t.iter().filter(|i| !seen.contains_key(i)).collect::<std::collections::BTreeSet<_>>().len();
        if current.triangles as usize == MOST || current.vertices.len() + new > MOST {
            out.push(std::mem::replace(&mut current, Gathered { first_triangle: n as u32, triangles: 0, vertices: Vec::new(), local: Vec::new() }));
            seen.clear();
        }
        for &i in t {
            let l = *seen.entry(i).or_insert_with(|| {
                current.vertices.push(i);
                (current.vertices.len() - 1) as u8
            });
            current.local.push(l);
        }
        current.triangles += 1;
    }
    if current.triangles > 0 {
        out.push(current);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A grid of `w` by `h` quads, two triangles each, rows of vertices.
    fn grid(w: u32, h: u32) -> Vec<u32> {
        let mut v = Vec::new();
        for y in 0..h {
            for x in 0..w {
                let a = y * (w + 1) + x;
                let (b, c, d) = (a + 1, a + w + 1, a + w + 2);
                v.extend([a, b, d, a, d, c]);
            }
        }
        v
    }

    #[test]
    fn every_triangle_is_in_one_cluster_and_reads_back_the_same() {
        let indices = grid(40, 30);
        let (cs, apart) = clusters(&indices);
        assert!(apart.is_empty());
        let mut next = 0;
        for c in &cs {
            assert_eq!(c.first_triangle, next);
            assert!(c.triangles as usize <= MOST && c.vertices as usize <= MOST);
            for (k, t) in c.local.chunks(3).enumerate() {
                let n = (c.first_triangle as usize + k) * 3;
                for j in 0..3 {
                    assert!(u32::from(t[j]) < c.vertices);
                    assert_eq!(u32::from(t[j]) + c.base_vertex, indices[n + j]);
                }
            }
            next += c.triangles;
        }
        assert_eq!(next as usize, indices.len() / 3);
        // Rows of 41 vertices: about six rows a cluster, near full.
        let mean = indices.len() as f64 / 3.0 / cs.len() as f64;
        assert!(mean > 150.0, "{mean} triangles a cluster");
    }

    #[test]
    fn a_triangle_too_wide_is_set_apart() {
        let (cs, apart) = clusters(&[0, 1, 2, 0, 1, 900, 3, 4, 5]);
        assert_eq!(apart, [3]);
        assert_eq!(cs.len(), 2);
        assert_eq!(cs[1].first_triangle, 2);
    }

    #[test]
    fn the_counts_are_the_limits() {
        // 300 separate triangles: a new cluster after 256.
        let indices: Vec<u32> = (0..300).flat_map(|i| [0, 1, 2].map(|j| (i % 80) * 3 + j)).collect();
        let (cs, _) = clusters(&indices);
        assert_eq!(cs.iter().map(|c| c.triangles).collect::<Vec<_>>(), [256, 44]);
    }

    #[test]
    fn gathered_clusters_take_vertices_from_anywhere() {
        // Triangles whose vertices are 1,000 numbers apart.
        let indices: Vec<u32> = (0..900u32).flat_map(|i| [i, i + 1000, i + 2000]).collect();
        let cs = gathered(&indices);
        let mut next = 0;
        for c in &cs {
            assert_eq!(c.first_triangle, next);
            assert!(c.triangles as usize <= MOST && c.vertices.len() <= MOST);
            for (k, t) in c.local.chunks(3).enumerate() {
                let n = (c.first_triangle as usize + k) * 3;
                for j in 0..3 {
                    assert_eq!(c.vertices[usize::from(t[j])], indices[n + j]);
                }
            }
            next += c.triangles;
        }
        assert_eq!(next, 900);
        // Three new vertices a triangle: 85 triangles a cluster.
        assert_eq!(cs[0].triangles, 85);
    }
}

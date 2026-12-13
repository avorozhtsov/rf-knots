// Independent full replay in the input frame. No neural code.
use std::{
    collections::{BTreeMap, HashSet},
    fs,
};
fn least(a: &[i8]) -> Vec<i8> {
    let n = a.len();
    let i = (0..n)
        .min_by(|&i, &j| {
            a[i..]
                .iter()
                .chain(&a[..i])
                .cmp(a[j..].iter().chain(&a[..j]))
        })
        .unwrap();
    [&a[i..], &a[..i]].concat()
}
fn step(a: &mut [i8], op: u8) {
    let i = op as usize / 3;
    let j = (i + 1) % a.len();
    let k = (i + 2) % a.len();
    let x = a[i];
    let y = a[j];
    match op % 3 {
        0 => a[i] = -x,
        1 => {
            assert!((x.abs() - y.abs()).abs() >= 2);
            a.swap(i, j)
        }
        2 => {
            assert!(a[k] == x && x * y > 0 && (x - y).abs() == 1);
            a[i] = y;
            a[j] = x;
            a[k] = y
        }
        _ => unreachable!(),
    }
}
fn trivial(w: &[i8], n: usize) {
    let mut v: Vec<i8> = vec![];
    for &x in w {
        if v.last() == Some(&-x) {
            v.pop();
        } else {
            v.push(x)
        }
    }
    v.iter_mut().for_each(|t| *t = t.abs());
    v.sort_unstable();
    assert_eq!(v, (1..(n as i8)).collect::<Vec<_>>());
}
fn checkword(w: &[i8], n: usize) -> i64 {
    // One cycle. Propagate all n-1 color basis vectors. Compute det mod 1009.
    let mut pi = [0; 8];
    let mut z = [[0i64; 8]; 8];
    for j in 0..n {
        pi[j] = j;
        z[j][j] = 1
    }
    for &x in w {
        let i = x.unsigned_abs() as usize;
        assert!(i > 0 && i < n);
        let (a, b) = if x > 0 { (i - 1, i) } else { (i, i - 1) };
        for j in 0..n - 1 {
            z[b][j] = (2 * z[a][j] - z[b][j]).rem_euclid(1009)
        }
        z.swap(a, b);
        pi.swap(a, b)
    }
    let mut h = 0;
    for j in 1..=n {
        h = pi[h];
        assert_eq!(h == 0, j == n)
    }
    // Expand the determinant with a subset recurrence, no Gaussian pivots.
    let mut cache = [0i64; 128];
    cache[0] = 1;
    for mask in 1usize..(1 << (n - 1)) {
        let r = mask.count_ones() as usize - 1;
        let mut parity = 1;
        for j in (0..n - 1).rev() {
            if mask >> j & 1 == 0 {
                continue;
            }
            cache[mask] += parity * cache[mask ^ (1 << j)] * (z[r][j] - i64::from(r == j));
            parity = -parity;
        }
        cache[mask] = cache[mask].rem_euclid(1009);
    }
    let x = cache[(1 << (n - 1)) - 1];
    x.min(1009 - x)
}
fn main() {
    let avoid: HashSet<Vec<i8>> = fs::read_to_string("exclude.txt")
        .unwrap()
        .lines()
        .map(|l| l.split_whitespace().map(|s| s.parse().unwrap()).collect())
        .collect();
    assert_eq!(avoid.len(), 899);
    let mut seen = HashSet::new();
    let mut aa = HashSet::new();
    let mut bb = HashSet::new();
    let rows = fs::read("train.bin").unwrap();
    assert_eq!(rows.len(), 1228800 * 86);
    let mut counts = BTreeMap::new();
    let mut types = [0; 3];
    let mut cc = [0; 6];
    let mut labels = 0;
    for r in rows.chunks_exact(86) {
        let n = r[0] as usize;
        let l = r[1] as usize;
        let (a, b) = (
            r[5..5 + l].iter().map(|&x| x as i8).collect::<Vec<_>>(),
            r[38..38 + l].iter().map(|&x| x as i8).collect::<Vec<_>>(),
        );
        let u = least(&a);
        let v = least(&b);
        assert!(!avoid.contains(&u) && !avoid.contains(&v) && u != v);
        assert!(seen.insert([&u[..], &v[..]].concat()));
        aa.insert(u);
        bb.insert(v);
        let (da, db) = (checkword(&a, n), checkword(&b, n));
        match r[2] {
            0 => {
                trivial(&b, n);
                assert!(db == 1 && da != 1)
            }
            1 => {
                trivial(&a, n);
                assert!(da == 1 && db != 1)
            }
            2 => assert!(da != 1 && db != 1),
            _ => unreachable!(),
        }
        let mut x = a.clone();
        let path = &r[71..71 + r[4] as usize];
        let cost = path.iter().filter(|op| **op % 3 == 0).count();
        assert!(cost == r[3] as usize && (2..=5).contains(&cost) && path.len() >= cost + 2);
        let mut used = vec![false; l];
        for (j, &op) in path.iter().enumerate() {
            step(&mut x, op);
            let ix = (0..=op % 3).map(|q| ((op / 3 + q) as usize) % l);
            if ix.clone().all(|k| !used[k]) {
                let mut y = a.clone();
                step(&mut y, op);
                for &t in &path[..j] {
                    step(&mut y, t)
                }
                assert_eq!(y, x);
                labels += 1;
            }
            for k in ix {
                used[k] = true
            }
        }
        assert_eq!(x, b);
        types[r[2] as usize] += 1;
        cc[cost] += 1;
        *counts.entry((n, l)).or_insert(0) += 1;
    }
    assert_eq!(counts.len(), 15);
    assert!(counts.values().all(|&v| v == 81920));
    assert_eq!(types, [368640, 368640, 491520]);
    println!(
        "Ordered pairs {}, distinct starts {}, distinct goals {}, first actions {}",
        seen.len(),
        aa.len(),
        bb.len(),
        labels
    );
    println!(
        "Roles {:?}, witnessed CC {:?}, bins {:?}",
        types, cc, counts
    );
}

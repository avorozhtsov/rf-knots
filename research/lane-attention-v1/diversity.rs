use std::{
    collections::HashSet,
    fs,
    io::{BufWriter, Write},
};
const P: i64 = 1000000007;
fn inv(mut x: i64) -> i64 {
    let mut y = 1;
    let mut n = P - 2;
    assert!(x != 0);
    while n != 0 {
        if n & 1 != 0 {
            y = (y * x) % P;
        }
        n /= 2;
        x = (x * x) % P;
    }
    y
}
fn eval(w: &[u8], n: usize, t: i64, recip: i64) -> i64 {
    let s = n - 1;
    let mut z = [[0i64; 7]; 7];
    for j in 0..s {
        z[j][j] = 1
    }
    for &x in w {
        let a = x as i8;
        let i = a.unsigned_abs() as usize - 1;
        let (left, right, diag) = if a > 0 {
            (t, 1, P - t)
        } else {
            (1, recip, P - recip)
        };
        for j in 0..s {
            let v = z[i][j];
            if i > 0 {
                z[i - 1][j] = (z[i - 1][j] + v * left) % P;
            }
            if i + 1 < s {
                z[i + 1][j] = (z[i + 1][j] + v * right) % P;
            }
            z[i][j] = v * diag % P;
        }
    }
    // det(M-I) instead of det(I-M) differs only by a sign, cancelled in the product.
    let mut dp = [0i64; 128];
    dp[0] = 1;
    for mask in 1usize..(1 << s) {
        let row = mask.count_ones() as usize - 1;
        let mut sign = 1;
        for j in (0..s).rev() {
            if mask >> j & 1 != 0 {
                dp[mask] += sign * dp[mask ^ (1 << j)] * (z[row][j] - i64::from(row == j));
                sign = -sign;
            }
        }
        dp[mask] = dp[mask].rem_euclid(P);
    }
    let sum = (0..n).fold(0, |z, _| (1 + t * z) % P);
    (dp[(1 << s) - 1] * inv(sum)) % P
}
fn main() {
    let mut f = BufWriter::new(fs::File::create("fingerprints.u32").unwrap());
    let mut sets: [HashSet<i64>; 2] = [HashSet::new(), HashSet::new()];
    let t = 91937;
    let r = inv(t);
    for row in fs::read("train.bin").unwrap().chunks_exact(86) {
        let n = row[0] as usize;
        for j in 0..2 {
            let start = 5 + 33 * j;
            let word = &row[start..start + row[1] as usize];
            let hash = eval(word, n, t, r) * eval(word, n, r, t) % P;
            if (row[2] == 0 && j == 1) || (row[2] == 1 && j == 0) {
                assert_eq!(hash, 1);
            }
            sets[j].insert(hash);
            f.write_all(&(hash as u32).to_le_bytes()).unwrap();
        }
    }
    println!(
        "Lower bounds A {} B {} either {}",
        sets[0].len(),
        sets[1].len(),
        sets[0].union(&sets[1]).count()
    );
}

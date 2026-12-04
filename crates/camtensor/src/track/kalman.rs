//! Constant-velocity Kalman filter on boxes with real time steps.
//!
//! State `[cx, cy, w, h, vcx, vcy, vw, vh]` (pixels and pixels per second),
//! measurement `[cx, cy, w, h]`. The noise model is ByteTrack's / BoT-SORT's
//! (standard deviations proportional to the box size), expressed per second:
//! the per-frame values of those trackers hold at `reference_fps`, and the
//! process noise of a prediction grows linearly with the elapsed time, so
//! irregular frame intervals (motion gating, frame drops, keyframe-only
//! decoding) are predicted correctly.

use serde::{Deserialize, Serialize};

/// Noise parameters of the Kalman filter.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct KalmanConfig {
    /// Position noise as a fraction of the box size (ByteTrack: 1/20).
    pub std_position: f64,
    /// Velocity noise per frame at `reference_fps`, as a fraction of the box
    /// size (ByteTrack: 1/160).
    pub std_velocity: f64,
    /// Frame rate at which the per-frame noise values above apply.
    pub reference_fps: f64,
}

impl Default for KalmanConfig {
    fn default() -> Self {
        Self { std_position: 1.0 / 20.0, std_velocity: 1.0 / 160.0, reference_fps: 30.0 }
    }
}

type Mat8 = [[f64; 8]; 8];

/// Filter state of one track.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Kalman {
    pub(crate) x: [f64; 8],
    pub(crate) p: Mat8,
}

fn xywh(b: [f32; 4]) -> [f64; 4] {
    let w = (b[2] - b[0]).max(1e-3) as f64;
    let h = (b[3] - b[1]).max(1e-3) as f64;
    [b[0] as f64 + w * 0.5, b[1] as f64 + h * 0.5, w, h]
}

impl Kalman {
    /// Starts a track at box `b` (`[x1, y1, x2, y2]`) with zero velocity.
    pub(crate) fn new(b: [f32; 4], cfg: &KalmanConfig) -> Self {
        let z = xywh(b);
        let (w, h) = (z[2], z[3]);
        let sp = 2.0 * cfg.std_position;
        let sv = 10.0 * cfg.std_velocity * cfg.reference_fps;
        let std = [sp * w, sp * h, sp * w, sp * h, sv * w, sv * h, sv * w, sv * h];
        let mut p = [[0.0; 8]; 8];
        for i in 0..8 {
            p[i][i] = std[i] * std[i];
        }
        Self { x: [z[0], z[1], z[2], z[3], 0.0, 0.0, 0.0, 0.0], p }
    }

    /// Current box `[x1, y1, x2, y2]`.
    pub(crate) fn bbox(&self) -> [f32; 4] {
        let [cx, cy, w, h, ..] = self.x;
        let (w, h) = (w.max(1.0), h.max(1.0));
        [(cx - w / 2.0) as f32, (cy - h / 2.0) as f32, (cx + w / 2.0) as f32, (cy + h / 2.0) as f32]
    }

    /// Predicts `dt` seconds ahead.
    pub(crate) fn predict(&mut self, dt: f64, cfg: &KalmanConfig) {
        if dt <= 0.0 {
            return;
        }
        // x = F x
        for i in 0..4 {
            self.x[i] += dt * self.x[i + 4];
        }
        self.x[2] = self.x[2].max(1.0);
        self.x[3] = self.x[3].max(1.0);
        // P = F P F^T + Q, with F = [[I, dt I], [0, I]].
        let p = self.p;
        let mut fp = p;
        for i in 0..4 {
            for j in 0..8 {
                fp[i][j] = p[i][j] + dt * p[i + 4][j];
            }
        }
        let mut out = fp;
        for i in 0..8 {
            for j in 0..4 {
                out[i][j] = fp[i][j] + dt * fp[i][j + 4];
            }
        }
        let (w, h) = (self.x[2], self.x[3]);
        let k = dt * cfg.reference_fps;
        let sp = cfg.std_position;
        let sv = cfg.std_velocity * cfg.reference_fps;
        let q = [sp * w, sp * h, sp * w, sp * h, sv * w, sv * h, sv * w, sv * h];
        for i in 0..8 {
            out[i][i] += q[i] * q[i] * k;
        }
        self.p = out;
    }

    /// Stops the size from drifting while the track is not observed.
    pub(crate) fn freeze_size(&mut self) {
        self.x[6] = 0.0;
        self.x[7] = 0.0;
    }

    /// Corrects with the measured box `b`.
    pub(crate) fn update(&mut self, b: [f32; 4], cfg: &KalmanConfig) {
        let z = xywh(b);
        let (w, h) = (self.x[2], self.x[3]);
        let sp = cfg.std_position;
        let r = [sp * w, sp * h, sp * w, sp * h];
        // S = H P H^T + R (top-left 4x4 block of P).
        let mut s = [[0.0f64; 4]; 4];
        for i in 0..4 {
            for j in 0..4 {
                s[i][j] = self.p[i][j];
            }
            s[i][i] += r[i] * r[i];
        }
        let Some(si) = invert4(&s) else { return };
        // K = P H^T S^-1 (8x4).
        let mut k = [[0.0f64; 4]; 8];
        for i in 0..8 {
            for j in 0..4 {
                k[i][j] = (0..4).map(|m| self.p[i][m] * si[m][j]).sum();
            }
        }
        let y: [f64; 4] = std::array::from_fn(|i| z[i] - self.x[i]);
        for i in 0..8 {
            self.x[i] += (0..4).map(|j| k[i][j] * y[j]).sum::<f64>();
        }
        // P = (I - K H) P = P - K (H P)
        let p = self.p;
        for i in 0..8 {
            for j in 0..8 {
                self.p[i][j] = p[i][j] - (0..4).map(|m| k[i][m] * p[m][j]).sum::<f64>();
            }
        }
        // Keep P symmetric against round-off.
        for i in 0..8 {
            for j in i + 1..8 {
                let v = 0.5 * (self.p[i][j] + self.p[j][i]);
                self.p[i][j] = v;
                self.p[j][i] = v;
            }
        }
    }
}

/// Gauss-Jordan inverse of a 4x4 matrix with partial pivoting.
fn invert4(m: &[[f64; 4]; 4]) -> Option<[[f64; 4]; 4]> {
    let mut a = *m;
    let mut inv = [[0.0; 4]; 4];
    for (i, row) in inv.iter_mut().enumerate() {
        row[i] = 1.0;
    }
    for c in 0..4 {
        let piv = (c..4).max_by(|&x, &y| a[x][c].abs().total_cmp(&a[y][c].abs()))?;
        if a[piv][c].abs() < 1e-12 {
            return None;
        }
        a.swap(c, piv);
        inv.swap(c, piv);
        let d = a[c][c];
        for j in 0..4 {
            a[c][j] /= d;
            inv[c][j] /= d;
        }
        for r in 0..4 {
            if r != c {
                let f = a[r][c];
                if f != 0.0 {
                    for j in 0..4 {
                        a[r][j] -= f * a[c][j];
                        inv[r][j] -= f * inv[c][j];
                    }
                }
            }
        }
    }
    Some(inv)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inverse() {
        let m = [
            [4.0, 1.0, 0.0, 0.0],
            [1.0, 3.0, 0.5, 0.0],
            [0.0, 0.5, 2.0, 0.1],
            [0.0, 0.0, 0.1, 1.0],
        ];
        let inv = invert4(&m).unwrap();
        for (i, row) in m.iter().enumerate() {
            for j in 0..4 {
                let v: f64 = row.iter().zip(&inv).map(|(a, r)| a * r[j]).sum();
                assert!((v - if i == j { 1.0 } else { 0.0 }).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn learns_velocity_with_irregular_steps() {
        let cfg = KalmanConfig::default();
        // Box moving at 120 px/s to the right, observed at irregular times.
        let at = |t: f64| {
            let x = 100.0 + 120.0 * t;
            [x as f32, 50.0, x as f32 + 40.0, 130.0]
        };
        let times = [0.0, 0.033, 0.066, 0.2, 0.233, 0.5, 0.533, 0.566, 1.0, 1.033];
        let mut k = Kalman::new(at(0.0), &cfg);
        let mut last = 0.0;
        for &t in &times[1..] {
            k.predict(t - last, &cfg);
            k.update(at(t), &cfg);
            last = t;
        }
        assert!((k.x[4] - 120.0).abs() < 10.0, "vx = {}", k.x[4]);
        // A 0.7 s gap is predicted from the velocity.
        k.predict(0.7, &cfg);
        let b = k.bbox();
        let want = at(1.733);
        assert!((b[0] - want[0]).abs() < 8.0, "{b:?} vs {want:?}");
    }
}

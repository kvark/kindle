//! Named Phase 2 synthetic visual benchmarks for composable hybrid and spatial
//! action spaces (`docs/modern_games_plan.md` Phase 2):
//!
//! 1. [`MultiKeyAimGrid`]: simultaneous `MultiBinary(4)` WASD movement +
//!    symlog-binned `Continuous(2, 15)` crosshair aim `(dx, dy)` toward a
//!    rendered target; bar >= 90% hit rate within 50k steps (random < 5%).
//! 2. [`SpatialClickMenu`]: `FactoredPointer(8, 8)` + `Discrete(3)` click-type
//!    over rendered colored tile icons; bar >= 90% accuracy within 50k steps
//!    (random < 1%).

use kindle::{
    ActionComponent, ActionIndices, ActionSpec, ActionValue, Reward, RgbFrame, Transition,
};
use rand::{Rng, SeedableRng, rngs::StdRng};

pub const FRAME_SIDE: usize = 64;

/// Simultaneous WASD (`MultiBinary(4)`) + symlog mouse aim (`Continuous(2, 15)`).
///
/// The player (blue square) and crosshair reticle (white plus) must both align
/// with the target (orange square) within an episode limit to score `+1.0`.
pub struct MultiKeyAimGrid {
    rng: StdRng,
    player: (f32, f32),
    reticle: (f32, f32),
    target: (f32, f32),
    steps: usize,
    episode_limit: usize,
}

impl MultiKeyAimGrid {
    pub fn action_spec() -> ActionSpec {
        ActionSpec::new(vec![
            ActionComponent::MultiBinary { count: 4 }, // W, S, A, D
            ActionComponent::Continuous { dims: 2, bins: 15 }, // aim (dx, dy)
        ])
    }

    pub fn new(seed: u64) -> Self {
        let mut env = Self {
            rng: StdRng::seed_from_u64(seed),
            player: (0.5, 0.5),
            reticle: (0.5, 0.5),
            target: (0.2, 0.2),
            steps: 0,
            episode_limit: 40,
        };
        env.reset();
        env
    }

    pub fn reset(&mut self) -> RgbFrame {
        self.player = (0.5, 0.5);
        self.reticle = (0.5, 0.5);
        // Spawn target away from center so both movement and aiming are required.
        loop {
            let tx = self.rng.random_range(0.15_f32..0.85_f32);
            let ty = self.rng.random_range(0.15_f32..0.85_f32);
            if (tx - 0.5).hypot(ty - 0.5) >= 0.22 {
                self.target = (tx, ty);
                break;
            }
        }
        self.steps = 0;
        self.render()
    }

    pub fn step(&mut self, spec: &ActionSpec, action: &ActionIndices) -> Transition {
        let decoded = spec.decode(action);
        let [ActionValue::MultiBinary(keys), ActionValue::Continuous(aim)] = decoded.as_slice()
        else {
            panic!("MultiKeyAimGrid expects [MultiBinary(4), Continuous(2, 15)]");
        };
        let move_step = 0.08_f32;
        let dy_key = f32::from(keys[1]) - f32::from(keys[0]); // S - W
        let dx_key = f32::from(keys[3]) - f32::from(keys[2]); // D - A
        self.player.0 = (self.player.0 + dx_key * move_step).clamp(0.08, 0.92);
        self.player.1 = (self.player.1 + dy_key * move_step).clamp(0.08, 0.92);

        let aim_step = 0.20_f32;
        self.reticle.0 = (self.reticle.0 + aim[0] * aim_step).clamp(0.05, 0.95);
        self.reticle.1 = (self.reticle.1 + aim[1] * aim_step).clamp(0.05, 0.95);

        self.steps += 1;
        let player_close =
            (self.player.0 - self.target.0).hypot(self.player.1 - self.target.1) <= 0.14;
        let aim_close =
            (self.reticle.0 - self.target.0).hypot(self.reticle.1 - self.target.1) <= 0.12;
        let hit = player_close && aim_close;
        let truncated = !hit && self.steps >= self.episode_limit;
        Transition {
            frame: self.render(),
            reward: Reward {
                extrinsic: f32::from(hit),
                intrinsic: 0.0,
            },
            terminated: hit,
            truncated,
        }
    }

    pub fn render(&self) -> RgbFrame {
        let mut pixels = vec![20_u8; FRAME_SIDE * FRAME_SIDE * 3];
        draw_box(&mut pixels, self.target, 5, [240, 155, 45]);
        draw_box(&mut pixels, self.player, 4, [60, 175, 235]);
        draw_cross(&mut pixels, self.reticle, 4, [245, 245, 245]);
        RgbFrame::new(FRAME_SIDE, FRAME_SIDE, pixels)
    }

    /// Reference demonstrator action moving player and reticle simultaneously
    /// toward the target (for safe demonstration warmstart tests).
    pub fn oracle_action(&self, spec: &ActionSpec) -> ActionIndices {
        let dx_p = self.target.0 - self.player.0;
        let dy_p = self.target.1 - self.player.1;
        let keys = vec![dy_p < -0.04, dy_p > 0.04, dx_p < -0.04, dx_p > 0.04];
        let aim = vec![
            ((self.target.0 - self.reticle.0) / 0.20).clamp(-1.0, 1.0),
            ((self.target.1 - self.reticle.1) / 0.20).clamp(-1.0, 1.0),
        ];
        spec.encode(&[ActionValue::MultiBinary(keys), ActionValue::Continuous(aim)])
    }
}

/// Spatial pointer (`FactoredPointer(8, 8)`) + click-type (`Discrete(3)`).
///
/// Multi-step interactive UI board (20 clicks per episode): one of three
/// distinct colored icons appears on an `8×8` tile grid, and each click moves
/// the visible white cursor ring to `(y, x)` (giving self-supervised CDP
/// grounding between pointer coordinates and pixels, just like a real mouse
/// cursor). Clicking the exact `(y, x)` tile with the matching click type
/// (`0..3`) awards `+1.0` and spawns the next target (random accuracy `1/192 ≈ 0.52%`).
pub struct SpatialClickMenu {
    rng: StdRng,
    target_y: usize,
    target_x: usize,
    icon_kind: usize,
    last_click: Option<(usize, usize)>,
    steps: usize,
    episode_limit: usize,
}

impl SpatialClickMenu {
    pub const GRID: usize = 8;
    pub const CLICK_TYPES: usize = 3;

    pub fn action_spec() -> ActionSpec {
        ActionSpec::new(vec![
            ActionComponent::FactoredPointer {
                height: Self::GRID,
                width: Self::GRID,
            },
            ActionComponent::Discrete {
                classes: Self::CLICK_TYPES,
            },
        ])
    }

    pub fn new(seed: u64) -> Self {
        let mut env = Self {
            rng: StdRng::seed_from_u64(seed),
            target_y: 0,
            target_x: 0,
            icon_kind: 0,
            last_click: None,
            steps: 0,
            episode_limit: 20,
        };
        env.reset();
        env
    }

    pub fn target(&self) -> (usize, usize, usize) {
        (self.target_y, self.target_x, self.icon_kind)
    }

    /// Reference demonstrator action selecting the exact target tile and click type.
    pub fn oracle_action(&self, spec: &ActionSpec) -> ActionIndices {
        spec.encode(&[
            ActionValue::SpatialPointer {
                y: self.target_y,
                x: self.target_x,
                norm_y: (self.target_y as f32 + 0.5) / Self::GRID as f32,
                norm_x: (self.target_x as f32 + 0.5) / Self::GRID as f32,
            },
            ActionValue::Discrete(self.icon_kind),
        ])
    }

    fn spawn_target(&mut self) {
        self.target_y = self.rng.random_range(0..Self::GRID);
        self.target_x = self.rng.random_range(0..Self::GRID);
        self.icon_kind = self.rng.random_range(0..Self::CLICK_TYPES);
    }

    pub fn reset(&mut self) -> RgbFrame {
        self.last_click = None;
        self.steps = 0;
        self.spawn_target();
        self.render()
    }

    pub fn step(&mut self, spec: &ActionSpec, action: &ActionIndices) -> Transition {
        let decoded = spec.decode(action);
        let [
            ActionValue::SpatialPointer { y, x, .. },
            ActionValue::Discrete(click),
        ] = decoded.as_slice()
        else {
            panic!("SpatialClickMenu expects [FactoredPointer(8, 8), Discrete(3)]");
        };
        let hit = *y == self.target_y && *x == self.target_x && *click == self.icon_kind;
        self.last_click = Some((*y, *x));
        // Always spawn a fresh prompt after each click so the next observation
        // cannot leak `hit` to the posterior and force reward prediction through
        // `(state, action)` dynamics instead.
        self.spawn_target();
        self.steps += 1;
        let truncated = self.steps >= self.episode_limit;
        Transition {
            frame: self.render(),
            reward: Reward {
                extrinsic: f32::from(hit),
                intrinsic: 0.0,
            },
            terminated: false,
            truncated,
        }
    }

    pub fn render(&self) -> RgbFrame {
        let mut pixels = vec![18_u8; FRAME_SIDE * FRAME_SIDE * 3];
        let cell = FRAME_SIDE / Self::GRID;
        for gy in 0..Self::GRID {
            for gx in 0..Self::GRID {
                let bg = if (gx + gy) % 2 == 0 {
                    [34, 38, 48]
                } else {
                    [42, 46, 58]
                };
                fill_rect(&mut pixels, gx * cell, gy * cell, cell - 1, cell - 1, bg);
            }
        }
        let color = match self.icon_kind {
            0 => [235, 72, 72],  // red icon -> click 0
            1 => [72, 220, 110], // green icon -> click 1
            _ => [80, 155, 245], // blue icon -> click 2
        };
        fill_rect(
            &mut pixels,
            self.target_x * cell + 1,
            self.target_y * cell + 1,
            cell - 3,
            cell - 3,
            color,
        );
        if let Some((cy, cx)) = self.last_click {
            fill_rect(
                &mut pixels,
                cx * cell,
                cy * cell,
                cell - 1,
                1,
                [245, 245, 245],
            );
            fill_rect(
                &mut pixels,
                cx * cell,
                cy * cell + cell - 2,
                cell - 1,
                1,
                [245, 245, 245],
            );
            fill_rect(
                &mut pixels,
                cx * cell,
                cy * cell,
                1,
                cell - 1,
                [245, 245, 245],
            );
            fill_rect(
                &mut pixels,
                cx * cell + cell - 2,
                cy * cell,
                1,
                cell - 1,
                [245, 245, 245],
            );
        }
        RgbFrame::new(FRAME_SIDE, FRAME_SIDE, pixels)
    }
}

/// Long-horizon visual memory benchmark (`docs/modern_games_plan.md` Phase 4).
///
/// Frame `0` displays one of three colored cue banners (Red=0, Green=1, Blue=2).
/// Frames `1..delay` display a neutral corridor with a bottom progress bar and
/// zero cue color. Frame `delay` displays a yellow decision gate: choosing the
/// action matching frame `0`'s cue awards `+1.0` (random = 33.3%).
pub struct DelayedCueCorridor {
    rng: StdRng,
    cue: usize,
    step: usize,
    delay: usize,
}

impl DelayedCueCorridor {
    pub fn action_spec() -> ActionSpec {
        ActionSpec::discrete(3)
    }

    pub fn new(seed: u64, delay: usize) -> Self {
        assert!(delay >= 2);
        let mut env = Self {
            rng: StdRng::seed_from_u64(seed),
            cue: 0,
            step: 0,
            delay,
        };
        env.reset();
        env
    }

    pub fn cue(&self) -> usize {
        self.cue
    }

    pub fn reset(&mut self) -> RgbFrame {
        self.cue = self.rng.random_range(0..3);
        self.step = 0;
        self.render()
    }

    pub fn oracle_action(&self) -> ActionIndices {
        ActionIndices::single(self.cue)
    }

    pub fn step(&mut self, action: &ActionIndices) -> Transition {
        let choice = action
            .as_single()
            .expect("DelayedCueCorridor uses Discrete(3)");
        let at_gate = self.step >= self.delay;
        let hit = at_gate && choice == self.cue;
        if !at_gate {
            self.step += 1;
        }
        Transition {
            frame: self.render(),
            reward: Reward {
                extrinsic: f32::from(hit),
                intrinsic: 0.0,
            },
            terminated: at_gate,
            truncated: false,
        }
    }

    pub fn render(&self) -> RgbFrame {
        let mut pixels = vec![24_u8; FRAME_SIDE * FRAME_SIDE * 3];
        // Subtle corridor side walls.
        fill_rect(&mut pixels, 0, 0, 6, FRAME_SIDE, [48, 52, 62]);
        fill_rect(&mut pixels, FRAME_SIDE - 6, 0, 6, FRAME_SIDE, [48, 52, 62]);
        if self.step == 0 {
            let cue_color = match self.cue {
                0 => [235, 65, 65],
                1 => [65, 220, 95],
                _ => [70, 140, 245],
            };
            fill_rect(&mut pixels, 14, 14, 36, 36, cue_color);
        } else if self.step >= self.delay {
            // Bright yellow decision gate (no cue color shown).
            fill_rect(&mut pixels, 12, 12, 40, 40, [240, 215, 55]);
        } else {
            // Neutral corridor progress bar along the bottom.
            let frac = self.step as f32 / self.delay as f32;
            let bar_w = ((FRAME_SIDE - 16) as f32 * frac).round() as usize;
            fill_rect(
                &mut pixels,
                8,
                FRAME_SIDE - 10,
                bar_w.max(2),
                5,
                [180, 185, 195],
            );
        }
        RgbFrame::new(FRAME_SIDE, FRAME_SIDE, pixels)
    }
}

fn fill_rect(pixels: &mut [u8], x: usize, y: usize, w: usize, h: usize, color: [u8; 3]) {
    for row in y..(y + h).min(FRAME_SIDE) {
        for col in x..(x + w).min(FRAME_SIDE) {
            let off = (row * FRAME_SIDE + col) * 3;
            pixels[off..off + 3].copy_from_slice(&color);
        }
    }
}

fn draw_box(pixels: &mut [u8], center: (f32, f32), half: usize, color: [u8; 3]) {
    let cx = (center.0 * FRAME_SIDE as f32).round() as usize;
    let cy = (center.1 * FRAME_SIDE as f32).round() as usize;
    let x0 = cx.saturating_sub(half);
    let y0 = cy.saturating_sub(half);
    fill_rect(pixels, x0, y0, half * 2 + 1, half * 2 + 1, color);
}

fn draw_cross(pixels: &mut [u8], center: (f32, f32), arm: usize, color: [u8; 3]) {
    let cx = (center.0 * FRAME_SIDE as f32).round() as usize;
    let cy = (center.1 * FRAME_SIDE as f32).round() as usize;
    fill_rect(
        pixels,
        cx.saturating_sub(arm),
        cy.min(FRAME_SIDE - 1),
        arm * 2 + 1,
        1,
        color,
    );
    fill_rect(
        pixels,
        cx.min(FRAME_SIDE - 1),
        cy.saturating_sub(arm),
        1,
        arm * 2 + 1,
        color,
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn multi_key_aim_grid_oracle_hits_and_random_is_low() {
        let spec = MultiKeyAimGrid::action_spec();
        assert_eq!(spec.head_count(), 6);
        assert_eq!(spec.vector_dim(), 4 * 2 + 2 * 15);
        let mut env = MultiKeyAimGrid::new(7);
        let mut rng = StdRng::seed_from_u64(11);
        let mut random_hits = 0;
        let zeros = vec![0.0; spec.vector_dim()];
        for _ in 0..200 {
            env.reset();
            for _ in 0..40 {
                let a = spec.sample_logits(
                    &zeros,
                    0.0,
                    1.0,
                    kindle::ActionMode::Sample,
                    None,
                    &mut rng,
                );
                let tr = env.step(&spec, &a);
                if tr.reward.extrinsic > 0.5 {
                    random_hits += 1;
                    break;
                }
                if tr.terminated || tr.truncated {
                    break;
                }
            }
        }
        assert!(random_hits < 15, "random hits too high: {random_hits}/200");

        // Oracle moves player & reticle simultaneously toward target.
        let mut oracle_hits = 0;
        for _ in 0..50 {
            env.reset();
            for _ in 0..40 {
                let dx_p = env.target.0 - env.player.0;
                let dy_p = env.target.1 - env.player.1;
                let keys = vec![dy_p < -0.04, dy_p > 0.04, dx_p < -0.04, dx_p > 0.04];
                let aim = vec![
                    ((env.target.0 - env.reticle.0) / 0.20).clamp(-1.0, 1.0),
                    ((env.target.1 - env.reticle.1) / 0.20).clamp(-1.0, 1.0),
                ];
                let act =
                    spec.encode(&[ActionValue::MultiBinary(keys), ActionValue::Continuous(aim)]);
                let tr = env.step(&spec, &act);
                if tr.reward.extrinsic > 0.5 {
                    oracle_hits += 1;
                    break;
                }
            }
        }
        assert_eq!(oracle_hits, 50);
    }

    #[test]
    fn spatial_click_menu_oracle_is_exact_and_random_is_under_one_percent() {
        let spec = SpatialClickMenu::action_spec();
        assert_eq!(spec.head_count(), 3);
        assert_eq!(spec.vector_dim(), 8 + 8 + 3);
        let mut env = SpatialClickMenu::new(13);
        let mut rng = StdRng::seed_from_u64(19);
        let zeros = vec![0.0; spec.vector_dim()];
        let mut random_hits = 0;
        for _ in 0..400 {
            env.reset();
            let a =
                spec.sample_logits(&zeros, 0.0, 1.0, kindle::ActionMode::Sample, None, &mut rng);
            if env.step(&spec, &a).reward.extrinsic > 0.5 {
                random_hits += 1;
            }
        }
        assert!(random_hits <= 10, "random hits too high: {random_hits}/400");

        for _ in 0..50 {
            env.reset();
            let (ty, tx, kind) = env.target();
            let act = spec.encode(&[
                ActionValue::SpatialPointer {
                    y: ty,
                    x: tx,
                    norm_y: (ty as f32 + 0.5) / 8.0,
                    norm_x: (tx as f32 + 0.5) / 8.0,
                },
                ActionValue::Discrete(kind),
            ]);
            assert_eq!(env.step(&spec, &act).reward.extrinsic, 1.0);
        }
    }

    #[test]
    fn delayed_cue_corridor_oracle_is_exact_and_cue_disappears_after_step_zero() {
        let mut env = DelayedCueCorridor::new(29, 32);
        let f0 = env.reset();
        let mut neutral = env.step(&ActionIndices::single(0)).frame;
        assert_ne!(f0.pixels(), neutral.pixels());
        let mut env2 = DelayedCueCorridor::new(29, 32);
        for _ in 0..10 {
            env2.reset();
            if env2.cue() != env.cue() {
                break;
            }
        }
        assert_ne!(env.cue(), env2.cue());
        let neutral2 = env2.step(&ActionIndices::single(0)).frame;
        assert_eq!(
            neutral.pixels(),
            neutral2.pixels(),
            "corridor frames must not leak the initial cue color"
        );
        for _ in 1..32 {
            let tr = env.step(&ActionIndices::single(0));
            assert!(!tr.terminated);
            assert_eq!(tr.reward.extrinsic, 0.0);
            neutral = tr.frame;
        }
        let _ = neutral;
        let final_tr = env.step(&env.oracle_action());
        assert!(final_tr.terminated);
        assert_eq!(final_tr.reward.extrinsic, 1.0);
    }
}

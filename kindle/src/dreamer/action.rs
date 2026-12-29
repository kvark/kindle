//! Composable factored-categorical action spaces for modern PC games.
//!
//! Every [`ActionComponent`] compiles to one or more categorical heads:
//! - [`ActionComponent::Discrete`] — single categorical choice (Atari, menus, hotkeys)
//! - [`ActionComponent::MultiBinary`] — simultaneous keyboard/mouse buttons (`k` heads of 2 classes)
//! - [`ActionComponent::Continuous`] — continuous axes like mouse delta `(dx, dy)` or analog sticks,
//!   discretized into symmetric symlog-spaced bins in `[-1.0, 1.0]` for fine micro-aiming near 0
//!   and fast full-range turns without unimodal Gaussian collapse
//! - [`ActionComponent::SpatialPointer`] — `(y, x)` grid pointer over a screen/feature map
//!
//! Reducing all components to factored categorical heads gives exact joint
//! log-probabilities, exact joint entropy, uniform one-hot RSSM inputs, and
//! per-head action masking with zero graph overhead for single-discrete Atari.

use rand::Rng;

use super::ActionMode;
use super::distributions::{sample_probabilities_at, softmax_unimix};

const SYMLOG_BIN_CURVATURE: f32 = 2.0;

/// One semantic component of a composable game action space.
#[derive(Clone, Debug, Eq, PartialEq, serde::Deserialize, serde::Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ActionComponent {
    /// Single categorical choice with `classes >= 2`.
    Discrete { classes: usize },
    /// `count >= 1` independent binary keys/buttons held simultaneously.
    /// Each key is represented as a 2-class categorical `[off, on]`.
    MultiBinary { count: usize },
    /// `dims >= 1` continuous axes, each discretized into `bins >= 3`
    /// symmetric symlog-spaced bins in `[-1.0, 1.0]`.
    Continuous { dims: usize, bins: usize },
    /// Spatial pointer `(y, x)` over a `height x width` grid (`height * width >= 2`),
    /// parameterized as a single flat `height * width` categorical head.
    SpatialPointer { height: usize, width: usize },
    /// Factored spatial pointer `(y, x)` over a `height x width` grid (`height >= 2, width >= 2`),
    /// parameterized as two independent categoricals `(height, width)` (`height + width` logits)
    /// so large grids stay compact without cross-attention.
    FactoredPointer { height: usize, width: usize },
}

impl ActionComponent {
    /// Per-head `(num_heads, classes_per_head)` groups produced by this component.
    pub fn head_groups(&self) -> Vec<(usize, usize)> {
        match *self {
            Self::Discrete { classes } => vec![(1, classes)],
            Self::MultiBinary { count } => vec![(count, 2)],
            Self::Continuous { dims, bins } => vec![(dims, bins)],
            Self::SpatialPointer { height, width } => vec![(1, height.saturating_mul(width))],
            Self::FactoredPointer { height, width } => {
                if height == width {
                    vec![(2, height)]
                } else {
                    vec![(1, height), (1, width)]
                }
            }
        }
    }

    /// Total number of independent categorical heads in this component.
    pub fn head_count(&self) -> usize {
        self.head_groups().iter().map(|&(h, _)| h).sum()
    }

    /// Total flattened logit / one-hot vector width of this component.
    pub fn vector_dim(&self) -> usize {
        self.head_groups()
            .iter()
            .map(|&(h, c)| h.saturating_mul(c))
            .sum()
    }

    pub fn check(&self) -> Result<(), String> {
        match *self {
            Self::Discrete { classes } => {
                if classes < 2 || classes > usize::from(u16::MAX) {
                    return Err("Discrete action component requires classes in 2..=65535".into());
                }
            }
            Self::MultiBinary { count } => {
                if count == 0 {
                    return Err("MultiBinary action component requires count > 0".into());
                }
            }
            Self::Continuous { dims, bins } => {
                if dims == 0 {
                    return Err("Continuous action component requires dims > 0".into());
                }
                if bins < 3 || bins > usize::from(u16::MAX) {
                    return Err("Continuous action component requires bins in 3..=65535".into());
                }
            }
            Self::SpatialPointer { height, width } => {
                let cells = height.checked_mul(width).unwrap_or(0);
                if height == 0 || width == 0 || cells < 2 || cells > usize::from(u16::MAX) {
                    return Err(
                        "SpatialPointer action component requires height * width in 2..=65535"
                            .into(),
                    );
                }
            }
            Self::FactoredPointer { height, width } => {
                if height < 2
                    || width < 2
                    || height > usize::from(u16::MAX)
                    || width > usize::from(u16::MAX)
                {
                    return Err(
                        "FactoredPointer action component requires height and width in 2..=65535"
                            .into(),
                    );
                }
            }
        }
        Ok(())
    }
}

/// Decoded semantic value for one [`ActionComponent`].
#[derive(Clone, Debug, PartialEq)]
pub enum ActionValue {
    Discrete(usize),
    MultiBinary(Vec<bool>),
    Continuous(Vec<f32>),
    SpatialPointer {
        y: usize,
        x: usize,
        norm_y: f32,
        norm_x: f32,
    },
}

/// Compact per-head categorical bin indices for one action step.
#[derive(Clone, Debug, Eq, PartialEq, serde::Deserialize, serde::Serialize)]
pub struct ActionIndices(Box<[u16]>);

impl ActionIndices {
    pub fn single(index: usize) -> Self {
        let index = u16::try_from(index).expect("action index fits in u16");
        Self(vec![index].into_boxed_slice())
    }

    pub fn from_slice(indices: &[usize]) -> Self {
        let packed = indices
            .iter()
            .map(|&index| u16::try_from(index).expect("action index fits in u16"))
            .collect::<Vec<_>>()
            .into_boxed_slice();
        Self(packed)
    }

    pub fn len(&self) -> usize {
        self.0.len()
    }

    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    pub fn as_u16_slice(&self) -> &[u16] {
        &self.0
    }

    pub fn to_usize_vec(&self) -> Vec<usize> {
        self.0.iter().map(|&v| usize::from(v)).collect()
    }

    pub fn as_single(&self) -> Option<usize> {
        (self.0.len() == 1).then(|| usize::from(self.0[0]))
    }
}

/// Composable factored-categorical action space specification.
#[derive(Clone, Debug, Eq, PartialEq, serde::Deserialize, serde::Serialize)]
pub struct ActionSpec {
    components: Vec<ActionComponent>,
}

impl ActionSpec {
    /// Standard single-discrete action space (e.g. Atari `Discrete(18)`).
    pub fn discrete(classes: usize) -> Self {
        Self {
            components: vec![ActionComponent::Discrete { classes }],
        }
    }

    /// Composable multi-component action space.
    pub fn new(components: Vec<ActionComponent>) -> Self {
        Self { components }
    }

    pub fn components(&self) -> &[ActionComponent] {
        &self.components
    }

    pub fn check(&self) -> Result<(), String> {
        if self.components.is_empty() {
            return Err("action_spec must have at least one component".into());
        }
        let mut total_dim = 0usize;
        for component in &self.components {
            component.check()?;
            total_dim = total_dim
                .checked_add(component.vector_dim())
                .ok_or_else(|| "action_spec total vector dimension overflowed".to_owned())?;
        }
        if total_dim < 2 {
            return Err("action_spec must have total vector_dim >= 2".into());
        }
        Ok(())
    }

    /// Fast-path check for standard single-head discrete action spaces.
    pub fn is_single_discrete(&self) -> Option<usize> {
        match self.components.as_slice() {
            [ActionComponent::Discrete { classes }] => Some(*classes),
            _ => None,
        }
    }

    /// Per-head `(num_heads, classes_per_head)` groups across all components.
    pub fn head_groups(&self) -> Vec<(usize, usize)> {
        self.components
            .iter()
            .flat_map(ActionComponent::head_groups)
            .collect()
    }

    /// Total number of independent categorical heads.
    pub fn head_count(&self) -> usize {
        self.components
            .iter()
            .map(ActionComponent::head_count)
            .sum()
    }

    /// Total flattened logit / one-hot vector width across all heads.
    pub fn vector_dim(&self) -> usize {
        self.components
            .iter()
            .map(ActionComponent::vector_dim)
            .sum()
    }

    /// Verify that `indices` has one valid bin index per head.
    pub fn validate_indices(&self, indices: &[u16]) -> bool {
        if indices.len() != self.head_count() {
            return false;
        }
        let mut head_offset = 0;
        for (heads, classes) in self.head_groups() {
            for &idx in &indices[head_offset..head_offset + heads] {
                if usize::from(idx) >= classes {
                    return false;
                }
            }
            head_offset += heads;
        }
        true
    }

    /// Write multi-head one-hot encoding (`1.0` at each head's selected bin)
    /// into a zeroed slice `out` of length [`Self::vector_dim`].
    pub fn encode_one_hot(&self, indices: &[u16], out: &mut [f32]) {
        assert_eq!(out.len(), self.vector_dim());
        assert!(self.validate_indices(indices));
        out.fill(0.0);
        let mut head_offset = 0;
        let mut col_offset = 0;
        for (heads, classes) in self.head_groups() {
            for head in 0..heads {
                let bin = usize::from(indices[head_offset + head]);
                out[col_offset + head * classes + bin] = 1.0;
            }
            head_offset += heads;
            col_offset += heads * classes;
        }
    }

    /// Sample or greedily select bin indices for every head from flattened
    /// `logits` of length [`Self::vector_dim`], with optional per-logit mask.
    pub fn sample_logits<R: Rng>(
        &self,
        logits: &[f32],
        unimix: f32,
        temperature: f32,
        mode: ActionMode,
        allowed: Option<&[bool]>,
        rng: &mut R,
    ) -> ActionIndices {
        assert_eq!(logits.len(), self.vector_dim());
        if let Some(mask) = allowed {
            assert_eq!(mask.len(), self.vector_dim());
        }
        let mut selected = Vec::with_capacity(self.head_count());
        let mut col_offset = 0;
        for (heads, classes) in self.head_groups() {
            for head in 0..heads {
                let start = col_offset + head * classes;
                let head_logits = &logits[start..start + classes];
                let head_mask = allowed.map(|mask| &mask[start..start + classes]);
                let choice =
                    sample_head_logits(head_logits, unimix, temperature, mode, head_mask, rng);
                selected.push(u16::try_from(choice).expect("bin index fits in u16"));
            }
            col_offset += heads * classes;
        }
        ActionIndices(selected.into_boxed_slice())
    }

    /// Decode compact per-head bin indices into semantic [`ActionValue`]s.
    pub fn decode(&self, indices: &ActionIndices) -> Vec<ActionValue> {
        let raw = indices.as_u16_slice();
        assert!(self.validate_indices(raw));
        let mut out = Vec::with_capacity(self.components.len());
        let mut head_offset = 0;
        for component in &self.components {
            match *component {
                ActionComponent::Discrete { .. } => {
                    out.push(ActionValue::Discrete(usize::from(raw[head_offset])));
                    head_offset += 1;
                }
                ActionComponent::MultiBinary { count } => {
                    let bits = raw[head_offset..head_offset + count]
                        .iter()
                        .map(|&v| v == 1)
                        .collect();
                    out.push(ActionValue::MultiBinary(bits));
                    head_offset += count;
                }
                ActionComponent::Continuous { dims, bins } => {
                    let centers = symlog_bin_centers(bins);
                    let values = raw[head_offset..head_offset + dims]
                        .iter()
                        .map(|&bin| centers[usize::from(bin)])
                        .collect();
                    out.push(ActionValue::Continuous(values));
                    head_offset += dims;
                }
                ActionComponent::SpatialPointer { height, width } => {
                    let idx = usize::from(raw[head_offset]);
                    let y = idx / width;
                    let x = idx % width;
                    let norm_y = (y as f32 + 0.5) / height as f32;
                    let norm_x = (x as f32 + 0.5) / width as f32;
                    out.push(ActionValue::SpatialPointer {
                        y,
                        x,
                        norm_y,
                        norm_x,
                    });
                    head_offset += 1;
                }
                ActionComponent::FactoredPointer { height, width } => {
                    let y = usize::from(raw[head_offset]);
                    let x = usize::from(raw[head_offset + 1]);
                    let norm_y = (y as f32 + 0.5) / height as f32;
                    let norm_x = (x as f32 + 0.5) / width as f32;
                    out.push(ActionValue::SpatialPointer {
                        y,
                        x,
                        norm_y,
                        norm_x,
                    });
                    head_offset += 2;
                }
            }
        }
        out
    }

    /// Encode semantic [`ActionValue`]s into compact per-head bin indices
    /// (for human demonstrations / `observe_recorded_multi`).
    pub fn encode(&self, values: &[ActionValue]) -> ActionIndices {
        assert_eq!(values.len(), self.components.len());
        let mut indices = Vec::with_capacity(self.head_count());
        for (component, value) in self.components.iter().zip(values) {
            match (component, value) {
                (ActionComponent::Discrete { classes }, ActionValue::Discrete(choice)) => {
                    assert!(choice < classes);
                    indices.push(u16::try_from(*choice).expect("choice fits in u16"));
                }
                (ActionComponent::MultiBinary { count }, ActionValue::MultiBinary(bits)) => {
                    assert_eq!(bits.len(), *count);
                    indices.extend(bits.iter().map(|&on| u16::from(on)));
                }
                (ActionComponent::Continuous { dims, bins }, ActionValue::Continuous(axes)) => {
                    assert_eq!(axes.len(), *dims);
                    let centers = symlog_bin_centers(*bins);
                    for &axis in axes {
                        assert!(axis.is_finite());
                        let clamped = axis.clamp(-1.0, 1.0);
                        let bin = nearest_bin(&centers, clamped);
                        indices.push(u16::try_from(bin).expect("bin fits in u16"));
                    }
                }
                (
                    ActionComponent::SpatialPointer { height, width },
                    ActionValue::SpatialPointer { y, x, .. },
                ) => {
                    assert!(y < height && x < width);
                    let idx = y * width + x;
                    indices.push(u16::try_from(idx).expect("cell fits in u16"));
                }
                (
                    ActionComponent::FactoredPointer { height, width },
                    ActionValue::SpatialPointer { y, x, .. },
                ) => {
                    assert!(y < height && x < width);
                    indices.push(u16::try_from(*y).expect("row fits in u16"));
                    indices.push(u16::try_from(*x).expect("col fits in u16"));
                }
                _ => panic!("ActionValue variant does not match ActionComponent"),
            }
        }
        ActionIndices(indices.into_boxed_slice())
    }
}

/// Symmetric symlog-spaced bin centers in `[-1.0, 1.0]`: fine resolution near
/// zero for micro-aiming and wider steps toward `±1.0` for fast turns.
pub fn symlog_bin_centers(bins: usize) -> Vec<f32> {
    assert!(bins >= 3);
    let denom = SYMLOG_BIN_CURVATURE.exp() - 1.0;
    (0..bins)
        .map(|i| {
            let u = 2.0 * (i as f32) / ((bins - 1) as f32) - 1.0;
            if u == 0.0 {
                0.0
            } else {
                let mag = ((u.abs() * SYMLOG_BIN_CURVATURE).exp() - 1.0) / denom;
                u.signum() * mag
            }
        })
        .collect()
}

fn nearest_bin(centers: &[f32], value: f32) -> usize {
    centers
        .iter()
        .enumerate()
        .min_by(|(_, a), (_, b)| (*a - value).abs().total_cmp(&(*b - value).abs()))
        .map(|(i, _)| i)
        .unwrap()
}

fn sample_head_logits<R: Rng>(
    logits: &[f32],
    unimix: f32,
    temperature: f32,
    mode: ActionMode,
    allowed: Option<&[bool]>,
    rng: &mut R,
) -> usize {
    let mut scaled = logits
        .iter()
        .map(|&l| l / temperature)
        .collect::<Vec<f32>>();
    if let Some(mask) = allowed {
        assert!(
            mask.iter().any(|&ok| ok),
            "at least one bin per action head must be allowed"
        );
        for (logit, &ok) in scaled.iter_mut().zip(mask) {
            if !ok {
                *logit = f32::NEG_INFINITY;
            }
        }
    }
    match mode {
        ActionMode::Greedy => scaled
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.total_cmp(b))
            .map(|(i, _)| i)
            .unwrap(),
        ActionMode::Sample => {
            let mut probs = vec![0.0; scaled.len()];
            softmax_unimix(&scaled, unimix, &mut probs);
            if let Some(mask) = allowed {
                for (p, &ok) in probs.iter_mut().zip(mask) {
                    if !ok {
                        *p = 0.0;
                    }
                }
                let sum: f32 = probs.iter().sum();
                if sum > 0.0 {
                    for p in &mut probs {
                        *p /= sum;
                    }
                }
            }
            let draw = rng.random::<f32>();
            sample_probabilities_at(&probs, draw)
        }
    }
}

#[cfg(test)]
mod tests {
    use rand::{SeedableRng, rngs::StdRng};

    use super::*;

    #[test]
    fn single_discrete_matches_legacy_dimensions() {
        let spec = ActionSpec::discrete(18);
        assert!(spec.check().is_ok());
        assert_eq!(spec.is_single_discrete(), Some(18));
        assert_eq!(spec.head_count(), 1);
        assert_eq!(spec.vector_dim(), 18);
        let mut buf = vec![0.0; 18];
        spec.encode_one_hot(&[7], &mut buf);
        assert_eq!(buf[7], 1.0);
        assert_eq!(buf.iter().sum::<f32>(), 1.0);
    }

    #[test]
    fn hybrid_fps_and_crpg_specs_encode_decode_and_mask() {
        let spec = ActionSpec::new(vec![
            ActionComponent::MultiBinary { count: 4 },         // WASD
            ActionComponent::Continuous { dims: 2, bins: 15 }, // mouse (dx, dy)
            ActionComponent::SpatialPointer {
                height: 8,
                width: 8,
            }, // UI / tile click
            ActionComponent::Discrete { classes: 3 },          // click type
        ]);
        assert!(spec.check().is_ok());
        assert_eq!(spec.is_single_discrete(), None);
        assert_eq!(spec.head_count(), 4 + 2 + 1 + 1);
        assert_eq!(spec.vector_dim(), 4 * 2 + 2 * 15 + 64 + 3);

        let centers = symlog_bin_centers(15);
        assert_eq!(centers.len(), 15);
        assert_eq!(centers[7], 0.0);
        assert!((centers[0] + 1.0).abs() < 1e-6);
        assert!((centers[14] - 1.0).abs() < 1e-6);
        // Finer spacing near zero than at the edges.
        assert!(centers[8] - centers[7] < centers[14] - centers[13]);

        let values = vec![
            ActionValue::MultiBinary(vec![true, false, true, false]),
            ActionValue::Continuous(vec![0.0, -0.5]),
            ActionValue::SpatialPointer {
                y: 3,
                x: 5,
                norm_y: 3.5 / 8.0,
                norm_x: 5.5 / 8.0,
            },
            ActionValue::Discrete(2),
        ];
        let indices = spec.encode(&values);
        assert_eq!(indices.len(), 8);
        let decoded = spec.decode(&indices);
        assert_eq!(decoded[0], values[0]);
        assert_eq!(decoded[2], values[2]);
        assert_eq!(decoded[3], values[3]);
        if let ActionValue::Continuous(axes) = &decoded[1] {
            assert_eq!(axes[0], 0.0);
            assert!((axes[1] + 0.5).abs() < 0.05, "axes={axes:?}");
        } else {
            panic!("expected continuous decoded value");
        }

        let mut one_hot = vec![0.0; spec.vector_dim()];
        spec.encode_one_hot(indices.as_u16_slice(), &mut one_hot);
        assert_eq!(one_hot.iter().sum::<f32>(), 8.0);

        // Verify per-head masking forces disallowed bins to never be sampled.
        let logits = vec![0.0; spec.vector_dim()];
        let mut allowed = vec![true; spec.vector_dim()];
        // Force first binary key ON (disallow off=0), force Discrete choice=1 (disallow 0 and 2).
        allowed[0] = false;
        let disc_start = spec.vector_dim() - 3;
        allowed[disc_start] = false;
        allowed[disc_start + 2] = false;
        let mut rng = StdRng::seed_from_u64(99);
        for _ in 0..32 {
            let sampled = spec.sample_logits(
                &logits,
                0.01,
                1.0,
                ActionMode::Sample,
                Some(&allowed),
                &mut rng,
            );
            assert_eq!(sampled.as_u16_slice()[0], 1);
            assert_eq!(sampled.as_u16_slice()[7], 1);
        }
    }

    #[test]
    fn invalid_specs_are_rejected() {
        assert!(ActionSpec::new(vec![]).check().is_err());
        assert!(ActionSpec::discrete(1).check().is_err());
        assert!(
            ActionSpec::new(vec![ActionComponent::MultiBinary { count: 0 }])
                .check()
                .is_err()
        );
        assert!(
            ActionSpec::new(vec![ActionComponent::Continuous { dims: 2, bins: 2 }])
                .check()
                .is_err()
        );
        assert!(
            ActionSpec::new(vec![ActionComponent::SpatialPointer {
                height: 1,
                width: 1
            }])
            .check()
            .is_err()
        );
    }
}

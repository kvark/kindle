use super::action::ActionSpec;
use crate::vision::{OBSERVATION_CHANNELS, OBSERVATION_GRID};

/// Values retained in replay and re-encoded by the current world model.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum ObservationKind {
    #[default]
    Features,
    /// One GPU resize to `side`×`side`, channel-major RGB in [-0.5, 0.5].
    Rgb { side: usize },
}

impl ObservationKind {
    pub const fn rgb(side: usize) -> Self {
        Self::Rgb { side }
    }

    pub const fn is_rgb(self) -> bool {
        matches!(self, Self::Rgb { .. })
    }
}

impl serde::Serialize for ObservationKind {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        match *self {
            Self::Features => serializer.serialize_str("features"),
            Self::Rgb { side } => serializer.serialize_str(&format!("rgb{side}")),
        }
    }
}

impl<'de> serde::Deserialize<'de> for ObservationKind {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let tag = String::deserialize(deserializer)?;
        match tag.as_str() {
            "features" => Ok(Self::Features),
            "rgb32" => Ok(Self::Rgb { side: 32 }),
            "rgb48" => Ok(Self::Rgb { side: 48 }),
            "rgb64" => Ok(Self::Rgb { side: 64 }),
            "rgb96" => Ok(Self::Rgb { side: 96 }),
            "rgb128" => Ok(Self::Rgb { side: 128 }),
            _ => Err(serde::de::Error::unknown_variant(
                &tag,
                &["features", "rgb32", "rgb48", "rgb64", "rgb96", "rgb128"],
            )),
        }
    }
}

/// Matrix-product policy for training graphs. Parameters, optimizer state,
/// reductions and accumulators remain f32; F16 permits reduced input precision
/// in both forward and backward products, not half-storage checkpoints.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, serde::Deserialize, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum TrainingPrecision {
    #[default]
    Auto,
    F32,
    F16,
}

impl TrainingPrecision {
    pub(crate) fn coop_policy(self) -> meganeura::CoopPolicy {
        match self {
            Self::Auto => meganeura::CoopPolicy::Auto,
            Self::F32 => meganeura::CoopPolicy::NativeF32,
            Self::F16 => meganeura::CoopPolicy::AllowF16,
        }
    }
}

/// Model scaling presets, including the pinned DreamerV3 configurations.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, serde::Deserialize, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelSize {
    /// CI and wiring preset only; not an upstream benchmark size.
    Tiny,
    Size1M,
    /// Intermediate Kindle development preset; not an upstream benchmark size.
    Size4M,
    #[default]
    Size12M,
    Size25M,
    Size50M,
    Size100M,
    Size200M,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct NetworkSize {
    pub deter: usize,
    pub hidden: usize,
    pub stoch: usize,
    pub classes: usize,
    pub blocks: usize,
    pub units: usize,
    pub vision_depth: usize,
}

impl ModelSize {
    pub const fn network(self) -> NetworkSize {
        match self {
            Self::Tiny => NetworkSize {
                deter: 32,
                hidden: 16,
                stoch: 4,
                classes: 4,
                blocks: 4,
                units: 32,
                vision_depth: 4,
            },
            Self::Size1M => NetworkSize {
                deter: 512,
                hidden: 64,
                stoch: 32,
                classes: 4,
                blocks: 8,
                units: 64,
                vision_depth: 4,
            },
            Self::Size4M => NetworkSize {
                deter: 1_024,
                hidden: 128,
                stoch: 32,
                classes: 8,
                blocks: 8,
                units: 128,
                vision_depth: 8,
            },
            Self::Size12M => NetworkSize {
                deter: 2_048,
                hidden: 256,
                stoch: 32,
                classes: 16,
                blocks: 8,
                units: 256,
                vision_depth: 16,
            },
            Self::Size25M => NetworkSize {
                deter: 3_072,
                hidden: 384,
                stoch: 32,
                classes: 24,
                blocks: 8,
                units: 384,
                vision_depth: 24,
            },
            Self::Size50M => NetworkSize {
                deter: 4_096,
                hidden: 512,
                stoch: 32,
                classes: 32,
                blocks: 8,
                units: 512,
                vision_depth: 32,
            },
            Self::Size100M => NetworkSize {
                deter: 6_144,
                hidden: 768,
                stoch: 32,
                classes: 48,
                blocks: 8,
                units: 768,
                vision_depth: 48,
            },
            Self::Size200M => NetworkSize {
                deter: 8_192,
                hidden: 1_024,
                stoch: 32,
                classes: 64,
                blocks: 8,
                units: 1_024,
                vision_depth: 64,
            },
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, serde::Deserialize, serde::Serialize)]
pub struct LossScales {
    pub reconstruction: f32,
    /// Predict features from the deterministic prior. Feature observations use
    /// squared error; RGB uses CDP cosine distance to detached CNN embeddings.
    #[serde(default)]
    pub future_prediction: f32,
    pub reward: f32,
    pub continuation: f32,
    pub dynamics: f32,
    pub representation: f32,
    pub policy: f32,
    pub value: f32,
    pub replay_value: f32,
}

impl Default for LossScales {
    fn default() -> Self {
        Self {
            reconstruction: 1.0,
            future_prediction: 0.0,
            reward: 1.0,
            continuation: 1.0,
            dynamics: 1.0,
            representation: 0.1,
            policy: 1.0,
            value: 1.0,
            replay_value: 0.3,
        }
    }
}

fn is_false(value: &bool) -> bool {
    !value
}

fn is_zero(value: &f32) -> bool {
    *value == 0.0
}

fn is_zero_usize(value: &usize) -> bool {
    *value == 0
}

/// Configuration of the D3 baseline. Defaults use the upstream 12M preset;
/// the pinned upstream default is 200M. Larger presets remain one enum change.
#[derive(Clone, Debug, PartialEq, serde::Deserialize, serde::Serialize)]
pub struct DreamerConfig {
    pub action_count: usize,
    /// Optional composable factored-categorical action specification (multi-binary
    /// keys, symlog-binned continuous axes, spatial pointer, discrete heads).
    /// When `None`, defaults to `ActionSpec::discrete(self.action_count)`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub action_spec: Option<ActionSpec>,
    pub model_size: ModelSize,
    #[serde(default)]
    pub training_precision: TrainingPrecision,
    #[serde(default)]
    pub observation_kind: ObservationKind,
    /// Keep device-replay observations as one byte per value. Learned-RGB
    /// preprocessing emits `byte / 255 - 0.5`, so the byte is recovered exactly;
    /// the host's decode may differ from the device's division in the last place.
    #[serde(default, skip_serializing_if = "is_false")]
    pub replay_compact_rgb: bool,
    /// CDP ablation: center predictions and detached targets using the current
    /// full replay batch's target mean. Acting/forecast outputs stay raw.
    #[serde(default)]
    pub cdp_centered: bool,
    /// Predict each spatial CNN token independently from `deter` with a compact
    /// spatial head (~9x fewer parameters than the flat MLP) and average cosine
    /// distance per spatial location so small objects are not drowned out.
    #[serde(default, skip_serializing_if = "is_false")]
    pub cdp_spatial: bool,
    /// VICReg variance hinge weight applied directly to live CNN tokens `[N, C]`
    /// to prevent channel collapse without freezing or transplanting the encoder.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub cdp_vicreg_variance_scale: f32,
    /// VICReg off-diagonal covariance penalty applied directly to live CNN tokens
    /// `[N, C]` to prevent low-rank subspace collapse.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub cdp_vicreg_covariance_scale: f32,
    /// Optional JEPA/BYOL-style slow EMA target encoder rate in (0, 0.5) for CDP
    /// future prediction targets (`world.target_encoder.*`), giving the predictor
    /// a non-jittering target while keeping the live CNN encoder unfrozen.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cdp_target_ema_rate: Option<f32>,
    /// Optional learned cross-attention pooling over RGB spatial encoder tokens
    /// before the posterior MLP. Bounds posterior width to `queries * C` even at
    /// `96x96` or `128x128` while keeping full dense spatial tokens for CDP.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rgb_attention_pool_queries: Option<usize>,
    /// Optional shared per-token 1x1 channel projection (`C -> proj_channels`)
    /// over RGB spatial encoder tokens before the posterior MLP. Preserves exact
    /// per-cell `(y, x)` spatial slots with zero global-average dilution while
    /// bounding posterior width to `tokens * proj_channels`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rgb_token_proj_channels: Option<usize>,
    /// Use chrono-spaced multi-timescale GRU update gate biases (`-1.0` to
    /// `-4.5` across RSSM blocks) instead of DreamerV3's uniform `-1.0` bias
    /// (2.2-step half-life), preserving cues across horizons exceeding BPTT.
    #[serde(default, skip_serializing_if = "is_false")]
    pub multi_timescale_gru: bool,
    /// Number of causal episodic key-value memory slots attended by the
    /// posterior in one differentiable hop (0 disables episodic memory).
    #[serde(default, skip_serializing_if = "is_zero_usize")]
    pub episodic_memory_slots: usize,
    /// Per-patch hidden width immediately before the 64-channel feature decoder
    /// output. Fresh configs use 64 to avoid a hard affine rank bottleneck.
    /// Zero preserves the preset vision depth for legacy checkpoints.
    #[serde(default)]
    pub observation_decoder_depth: usize,
    pub replay_capacity: usize,
    pub batch_size: usize,
    pub batch_length: usize,
    /// Static truncated-BPTT chunk used by the Meganeura world graph. Replay
    /// and imagination still use the full D3 batch length.
    pub world_backprop_length: usize,
    /// Optional row microbatch for the world-model graph. Gradients are
    /// averaged across equal microbatches before one optimizer step, so this
    /// changes peak activation memory without changing the effective D3 batch.
    #[serde(default)]
    pub world_microbatch_size: Option<usize>,
    /// One cached state plus optional forward-only observations before the
    /// training sequence. The default of 1 performs no state recomputation.
    pub replay_context: usize,
    /// Replay samples per action. Zero disables scheduled updates; explicit
    /// `DreamerCore::learn` remains available for isolated diagnostics.
    pub train_ratio: f32,
    pub imagination_length: usize,
    pub horizon: usize,
    pub lambda: f32,
    /// Free-nat floor for the representation KL and, by default, dynamics KL.
    pub free_nats: f32,
    /// Optional dynamics-only floor. `None` preserves D3's shared floor;
    /// `Some(0.0)` continuously trains the prior while leaving the posterior's
    /// representation free-nat budget unchanged.
    #[serde(default)]
    pub dynamics_free_nats: Option<f32>,
    pub unimix: f32,
    pub value_bins: usize,
    pub actor_unimix: f32,
    pub actor_entropy: f32,
    pub slow_value_rate: f32,
    /// Optional online EMA rate in (0, 0.5) for live acting/evaluation actor
    /// weights (analogous to `slow_value_rate`), replacing offline checkpoint averaging.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub policy_ema_rate: Option<f32>,
    /// Optional online EMA rate in (0, 0.5) for live acting/evaluation world
    /// weights (`world_observe_live`: encoder, posterior, and RSSM dynamics).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub world_ema_rate: Option<f32>,
    pub return_norm_rate: f32,
    pub learning_rate: f32,
    /// Optional CNN/feature-adapter rate; defaults to the world learning rate.
    #[serde(default)]
    pub encoder_learning_rate: Option<f32>,
    /// Learner step from which every optimizer's learning rate is
    /// multiplied by `learning_rate_drop_factor`. Per-group multipliers
    /// stay relative. Requires the factor.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub learning_rate_drop_update: Option<u64>,
    /// Factor in (0, 1) applied from `learning_rate_drop_update`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub learning_rate_drop_factor: Option<f32>,
    /// Learner step from which the actor's entropy coefficient is
    /// multiplied by `actor_entropy_drop_factor`. With a schedule the
    /// coefficient is a graph input instead of a constant. Requires the
    /// factor.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub actor_entropy_drop_update: Option<u64>,
    /// Factor in [0, 1) applied from `actor_entropy_drop_update`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub actor_entropy_drop_factor: Option<f32>,
    /// Learner step from which the vector agent draws environment actions
    /// at `acting_temperature` with `acting_unimix`, in place of
    /// temperature one and `actor_unimix`. Imagination and the actor's
    /// loss keep `actor_unimix`. A restored agent keeps its learner step,
    /// so frozen play uses the same distribution. Requires both values.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub acting_drop_update: Option<u64>,
    /// Action softmax temperature in (0, 1] from `acting_drop_update`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub acting_temperature: Option<f32>,
    /// Uniform mix in [0, 1) of the acting distribution from
    /// `acting_drop_update`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub acting_unimix: Option<f32>,
    /// Optional RSSM (including posterior) and future-predictor learning rate.
    #[serde(default)]
    pub dynamics_learning_rate: Option<f32>,
    /// Optional actor/critic rate for optimization diagnostics. `None` keeps
    /// D3's shared world/behavior learning rate.
    #[serde(default)]
    pub behavior_learning_rate: Option<f32>,
    /// Number of completed learner updates before actor parameter updates are
    /// enabled. The behavior critic and actor optimizer moments continue
    /// training while the actor parameters are gated.
    #[serde(default)]
    pub actor_learning_starts: u64,
    /// Auxiliary behavior-cloning (BC) cross-entropy weight on recorded demo
    /// replay transitions (`FrameFlags::is_demo`). Zero omits the BC loss term.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub demo_bc_scale: f32,
    /// Linear decay horizon (in learner updates) for `demo_bc_scale` down to
    /// zero so RL smoothly overtakes demonstrations. Zero keeps BC constant.
    #[serde(default)]
    pub demo_bc_decay_updates: u64,
    /// Fraction in `[0.0, 0.5]` of each replay batch reserved for pinned demo
    /// sequences when available.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub demo_replay_fraction: f32,
    pub learning_rate_warmup: u64,
    pub optimizer_beta1: f32,
    pub optimizer_beta2: f32,
    pub optimizer_epsilon: f32,
    /// DreamerV3's per-parameter adaptive-gradient clipping ratio.
    pub agc: f32,
    /// Lower bound for the parameter norm used by adaptive clipping.
    pub agc_pmin: f32,
    pub loss_scales: LossScales,
    /// Route D3's replay-value auxiliary loss into the world representation.
    /// The behavior critic is trained regardless of this switch.
    #[serde(default = "default_replay_value_gradient")]
    pub replay_value_gradient: bool,
    /// Dreamer's optional `ac_grads`: actor and imagined-value losses shape
    /// their initial posterior states. Future imagined states remain detached.
    #[serde(default)]
    pub actor_critic_gradient: bool,
    pub extrinsic_reward_scale: f32,
    pub intrinsic_reward_scale: f32,
    /// Recompute disagreement about action effects on observation encodings in
    /// imagination and replay. Zero intrinsic scale removes the ensemble.
    #[serde(default)]
    pub disagreement_bonus: bool,
    /// Add bounded fixed-feature visitation novelty to the intrinsic channel.
    /// Counts persist across episode boundaries and model checkpoints.
    #[serde(default)]
    pub visitation_bonus: bool,
    pub seed: u64,
    pub skip_full_optimize: bool,
}

impl DreamerConfig {
    pub fn new(action_count: usize) -> Self {
        let config = Self {
            action_count,
            action_spec: None,
            model_size: ModelSize::Size12M,
            training_precision: TrainingPrecision::Auto,
            observation_kind: ObservationKind::Features,
            replay_compact_rgb: false,
            cdp_centered: false,
            cdp_spatial: false,
            cdp_vicreg_variance_scale: 0.0,
            cdp_vicreg_covariance_scale: 0.0,
            cdp_target_ema_rate: None,
            rgb_attention_pool_queries: None,
            rgb_token_proj_channels: None,
            multi_timescale_gru: false,
            episodic_memory_slots: 0,
            observation_decoder_depth: OBSERVATION_CHANNELS,
            // Full visual replay entries are intentionally compressed to a
            // fixed 7x7x64 map. 100k entries are ~1.25 GB before RSSM context.
            replay_capacity: 100_000,
            batch_size: 16,
            batch_length: 64,
            world_backprop_length: 8,
            world_microbatch_size: None,
            replay_context: 1,
            train_ratio: 32.0,
            imagination_length: 15,
            horizon: 333,
            lambda: 0.95,
            free_nats: 1.0,
            dynamics_free_nats: None,
            unimix: 0.01,
            value_bins: 255,
            // Upstream's discrete Head.categorical constructs Categorical
            // without unimix. Only the RSSM's OneHot uses the 1% mixture.
            actor_unimix: 0.0,
            actor_entropy: 3e-4,
            slow_value_rate: 0.02,
            policy_ema_rate: None,
            world_ema_rate: None,
            return_norm_rate: 0.01,
            learning_rate: 4e-5,
            encoder_learning_rate: None,
            learning_rate_drop_update: None,
            learning_rate_drop_factor: None,
            actor_entropy_drop_update: None,
            actor_entropy_drop_factor: None,
            acting_drop_update: None,
            acting_temperature: None,
            acting_unimix: None,
            dynamics_learning_rate: None,
            behavior_learning_rate: None,
            actor_learning_starts: 0,
            demo_bc_scale: 0.0,
            demo_bc_decay_updates: 0,
            demo_replay_fraction: 0.0,
            learning_rate_warmup: 1_000,
            optimizer_beta1: 0.9,
            optimizer_beta2: 0.999,
            optimizer_epsilon: 1e-20,
            agc: 0.3,
            agc_pmin: 1e-3,
            loss_scales: LossScales::default(),
            replay_value_gradient: true,
            actor_critic_gradient: false,
            extrinsic_reward_scale: 1.0,
            intrinsic_reward_scale: 0.0,
            disagreement_bonus: false,
            visitation_bonus: false,
            seed: 0,
            skip_full_optimize: false,
        };
        config.validate();
        config
    }

    pub fn tiny(action_count: usize) -> Self {
        Self {
            model_size: ModelSize::Tiny,
            replay_capacity: 1_024,
            batch_size: 2,
            batch_length: 4,
            world_backprop_length: 4,
            imagination_length: 3,
            value_bins: 15,
            learning_rate_warmup: 0,
            ..Self::new(action_count)
        }
    }

    pub fn with_action_spec(spec: ActionSpec) -> Self {
        spec.check()
            .unwrap_or_else(|e| panic!("invalid action_spec: {e}"));
        let mut config = Self::new(spec.vector_dim());
        config.action_spec = Some(spec);
        config.validate();
        config
    }

    pub fn tiny_with_action_spec(spec: ActionSpec) -> Self {
        spec.check()
            .unwrap_or_else(|e| panic!("invalid action_spec: {e}"));
        let mut config = Self::tiny(spec.vector_dim());
        config.action_spec = Some(spec);
        config.validate();
        config
    }

    pub fn action_spec(&self) -> ActionSpec {
        self.action_spec
            .clone()
            .unwrap_or_else(|| ActionSpec::discrete(self.action_count))
    }

    /// Flattened action logit / one-hot vector dimension across all heads.
    pub fn action_dim(&self) -> usize {
        self.action_spec
            .as_ref()
            .map_or(self.action_count, ActionSpec::vector_dim)
    }

    pub fn network(&self) -> NetworkSize {
        self.model_size.network()
    }

    pub fn uses_disagreement(&self) -> bool {
        self.disagreement_bonus && self.intrinsic_reward_scale > 0.0
    }

    pub fn feature_dim(&self) -> usize {
        let size = self.network();
        size.deter + size.stoch * size.classes
    }

    /// Feature width consumed by decision/value/reward heads (`feature_dim`
    /// plus the optional O(1)-hop episodic memory readout).
    pub fn decision_feature_dim(&self) -> usize {
        self.feature_dim()
            + if self.episodic_memory_slots > 0 {
                super::networks::EPISODIC_READOUT_DIM
            } else {
                0
            }
    }

    pub(crate) fn latent_parameter_classes(&self) -> usize {
        self.network().classes
    }

    pub const fn observation_dim(&self) -> usize {
        self.observation_grid() * self.observation_grid() * self.observation_channels()
    }

    pub const fn observation_grid(&self) -> usize {
        match self.observation_kind {
            ObservationKind::Features => OBSERVATION_GRID,
            ObservationKind::Rgb { side } => side,
        }
    }

    pub const fn observation_channels(&self) -> usize {
        match self.observation_kind {
            ObservationKind::Features => OBSERVATION_CHANNELS,
            ObservationKind::Rgb { .. } => 3,
        }
    }

    pub(crate) const fn observation_shape(&self, batch: usize) -> [usize; 2] {
        match self.observation_kind {
            ObservationKind::Features => [
                batch * OBSERVATION_GRID * OBSERVATION_GRID,
                OBSERVATION_CHANNELS,
            ],
            ObservationKind::Rgb { .. } => [batch, self.observation_dim()],
        }
    }

    pub(crate) fn encoded_observation_dim(&self) -> usize {
        match self.observation_kind {
            ObservationKind::Features => {
                OBSERVATION_GRID * OBSERVATION_GRID * self.network().vision_depth
            }
            ObservationKind::Rgb { side } => {
                let grid = side / self.rgb_encoder_reduction();
                grid * grid * self.network().vision_depth * 4
            }
        }
    }

    /// Total spatial reduction of the learned RGB encoder.
    pub const fn rgb_encoder_reduction(&self) -> usize {
        16
    }

    /// Number of spatial token locations `(side / 16)^2` emitted by the RGB encoder.
    pub const fn rgb_spatial_tokens(&self) -> usize {
        let side = self.observation_grid() / self.rgb_encoder_reduction();
        side * side
    }

    /// Per-location channel width emitted by the RGB encoder.
    pub fn rgb_encoded_channels(&self) -> usize {
        self.network().vision_depth * 4
    }

    /// Width of the encoded observation entering the posterior MLP after optional
    /// spatial attention pooling.
    pub(crate) fn posterior_encoded_dim(&self) -> usize {
        if self.observation_kind.is_rgb() {
            if let Some(queries) = self.rgb_attention_pool_queries {
                return queries * self.rgb_encoded_channels();
            }
            if let Some(proj) = self.rgb_token_proj_channels {
                return self.rgb_spatial_tokens() * proj;
            }
        }
        self.encoded_observation_dim()
    }

    /// Current auxiliary BC weight for recorded demo transitions at `learner_step`.
    pub fn demo_bc_weight(&self, learner_step: u64) -> f32 {
        if self.demo_bc_scale <= 0.0 {
            return 0.0;
        }
        if self.demo_bc_decay_updates == 0 {
            return self.demo_bc_scale;
        }
        if learner_step >= self.demo_bc_decay_updates {
            0.0
        } else {
            let remaining = (self.demo_bc_decay_updates - learner_step) as f32
                / self.demo_bc_decay_updates as f32;
            self.demo_bc_scale * remaining
        }
    }

    /// Width of one stored device-replay observation in 32-bit words.
    pub fn replay_observation_words(&self) -> usize {
        if self.replay_compact_rgb {
            self.observation_dim() / 4
        } else {
            self.observation_dim()
        }
    }

    pub fn observation_decoder_depth(&self) -> usize {
        if self.observation_decoder_depth == 0 {
            self.network().vision_depth
        } else {
            self.observation_decoder_depth
        }
    }

    pub fn behavior_learning_rate(&self) -> f32 {
        self.behavior_learning_rate.unwrap_or(self.learning_rate)
    }

    /// Learning-rate multiplier at a learner step: the drop factor from
    /// `learning_rate_drop_update` on, one before it or without a drop.
    pub fn learning_rate_drop(&self, learner_step: u64) -> f32 {
        match (
            self.learning_rate_drop_update,
            self.learning_rate_drop_factor,
        ) {
            (Some(update), Some(factor)) if learner_step >= update => factor,
            _ => 1.0,
        }
    }

    /// Actor entropy coefficient at a learner step: `actor_entropy`
    /// times the drop factor from `actor_entropy_drop_update` on.
    pub fn actor_entropy_at(&self, learner_step: u64) -> f32 {
        match (
            self.actor_entropy_drop_update,
            self.actor_entropy_drop_factor,
        ) {
            (Some(update), Some(factor)) if learner_step >= update => self.actor_entropy * factor,
            _ => self.actor_entropy,
        }
    }

    /// Temperature and uniform mix of the distribution the vector agent
    /// draws environment actions from at a learner step.
    pub fn acting_sampling_at(&self, learner_step: u64) -> (f32, f32) {
        match (
            self.acting_drop_update,
            self.acting_temperature,
            self.acting_unimix,
        ) {
            (Some(update), Some(temperature), Some(unimix)) if learner_step >= update => {
                (temperature, unimix)
            }
            _ => (1.0, self.actor_unimix),
        }
    }

    /// Whether training graphs take the entropy coefficient as an input.
    pub fn actor_entropy_scheduled(&self) -> bool {
        self.actor_entropy_drop_update.is_some()
    }

    pub fn uses_cdp_vicreg(&self) -> bool {
        self.cdp_vicreg_variance_scale > 0.0 || self.cdp_vicreg_covariance_scale > 0.0
    }

    pub fn is_cdp(&self) -> bool {
        self.observation_kind.is_rgb() && self.loss_scales.future_prediction > 0.0
    }

    /// Pixel loss weight: reconstruction in plain learned-RGB worlds; CDP
    /// worlds decode no pixels.
    pub fn pixel_scale(&self) -> f32 {
        if self.is_cdp() {
            0.0
        } else {
            self.loss_scales.reconstruction
        }
    }

    pub fn trains_pixels(&self) -> bool {
        self.pixel_scale() > 0.0
    }

    /// CDP forecasts CNN embeddings, not RGB images or reconstructed features.
    pub fn prediction_dim(&self) -> usize {
        if self.is_cdp() {
            self.encoded_observation_dim()
        } else {
            self.observation_dim()
        }
    }

    pub fn world_microbatch_size(&self) -> usize {
        self.world_microbatch_size.unwrap_or(self.batch_size)
    }

    pub const fn actor_update_scale(&self, learner_step: u64) -> f32 {
        if learner_step >= self.actor_learning_starts {
            1.0
        } else {
            0.0
        }
    }

    pub fn dynamics_free_nats(&self) -> f32 {
        self.dynamics_free_nats.unwrap_or(self.free_nats)
    }

    /// Eligible replay items required before scheduled learning begins.
    pub fn replay_warmup_sequences(&self) -> usize {
        self.batch_size * self.batch_length
    }

    /// Frames needed to expose [`Self::replay_warmup_sequences`] complete
    /// context-plus-training sequences.
    pub fn replay_warmup_frames(&self) -> usize {
        self.replay_warmup_sequences() + self.replay_context + self.batch_length - 1
    }

    pub fn continuation_discount(&self) -> f32 {
        1.0 - 1.0 / self.horizon as f32
    }

    pub fn validate(&self) {
        if let Err(error) = self.check() {
            panic!("invalid Dreamer configuration: {error}");
        }
    }

    pub fn check(&self) -> Result<(), String> {
        let size = self.network();
        if let Some(spec) = &self.action_spec {
            spec.check()?;
            if self.action_count != spec.vector_dim() {
                return Err(format!(
                    "action_count ({}) must equal action_spec.vector_dim() ({})",
                    self.action_count,
                    spec.vector_dim()
                ));
            }
        }
        if let ObservationKind::Rgb { side } = self.observation_kind
            && !matches!(side, 32 | 48 | 64 | 96 | 128)
        {
            return Err("RGB observation side must be 32, 48, 64, 96, or 128".into());
        }
        if let Some(queries) = self.rgb_attention_pool_queries {
            if !self.observation_kind.is_rgb() {
                return Err("rgb_attention_pool_queries requires learned-RGB observations".into());
            }
            if queries == 0 {
                return Err("rgb_attention_pool_queries must be positive".into());
            }
        }
        if let Some(proj) = self.rgb_token_proj_channels {
            if !self.observation_kind.is_rgb() {
                return Err("rgb_token_proj_channels requires learned-RGB observations".into());
            }
            if proj == 0 {
                return Err("rgb_token_proj_channels must be positive".into());
            }
            if self.rgb_attention_pool_queries.is_some() {
                return Err(
                    "rgb_token_proj_channels and rgb_attention_pool_queries are mutually exclusive"
                        .into(),
                );
            }
        }
        if self.replay_compact_rgb
            && (!self.observation_kind.is_rgb() || !self.observation_dim().is_multiple_of(4))
        {
            return Err("compact replay requires learned-RGB observations whose size is a multiple of four values".into());
        }
        if self.cdp_centered
            && (!self.is_cdp()
                || self.world_backprop_length != self.batch_length
                || self.world_microbatch_size() != self.batch_size
                || self.batch_size.saturating_mul(self.batch_length) < 2)
        {
            return Err(
                "centered CDP requires CDP with full-batch BPTT and at least two targets".into(),
            );
        }
        if self.cdp_spatial && !self.is_cdp() {
            return Err("spatial CDP requires CDP".into());
        }
        for (name, scale) in [
            ("cdp_vicreg_variance_scale", self.cdp_vicreg_variance_scale),
            (
                "cdp_vicreg_covariance_scale",
                self.cdp_vicreg_covariance_scale,
            ),
        ] {
            if !scale.is_finite() || scale < 0.0 {
                return Err(format!("{name} must be finite and non-negative"));
            }
        }
        if self
            .cdp_target_ema_rate
            .is_some_and(|rate| !(rate.is_finite() && rate > 0.0 && rate < 0.5))
        {
            return Err("cdp_target_ema_rate must be finite and in (0, 0.5)".into());
        }
        if self.cdp_target_ema_rate.is_some() && !self.is_cdp() {
            return Err("cdp_target_ema_rate requires CDP".into());
        }
        if self.uses_cdp_vicreg()
            && (!self.is_cdp()
                || self.world_backprop_length != self.batch_length
                || self.world_microbatch_size() != self.batch_size
                || self
                    .batch_size
                    .saturating_mul(self.batch_length)
                    .saturating_mul(self.rgb_spatial_tokens())
                    < 2)
        {
            return Err(
                "CDP VICReg regularization requires CDP with full-batch BPTT and at least two tokens"
                    .into(),
            );
        }
        if self.observation_kind.is_rgb()
            && (self.visitation_bonus
                || (self.loss_scales.future_prediction > 0.0)
                    == (self.loss_scales.reconstruction > 0.0))
        {
            return Err("RGB learning requires exactly one of reconstruction or CDP, without host visitation".into());
        }
        if self.episodic_memory_slots == 1 {
            return Err("episodic_memory_slots must be 0 (disabled) or >= 2".into());
        }
        if !self.demo_bc_scale.is_finite() || self.demo_bc_scale < 0.0 {
            return Err("demo_bc_scale must be finite and non-negative".into());
        }
        if !self.demo_replay_fraction.is_finite()
            || !(0.0..=0.5).contains(&self.demo_replay_fraction)
        {
            return Err("demo_replay_fraction must be finite and in [0.0, 0.5]".into());
        }
        if self.action_count <= 1 {
            return Err("action_count must be greater than one".into());
        }
        if size.deter == 0 || !size.deter.is_multiple_of(size.blocks) {
            return Err("deter must be non-zero and divisible by blocks".into());
        }
        if size.hidden == 0 || size.stoch == 0 || size.classes == 0 || size.classes == 1 {
            return Err("hidden/stoch/classes network dimensions are invalid".into());
        }
        if size.units == 0 || size.vision_depth == 0 {
            return Err("head and vision dimensions must be non-zero".into());
        }
        if self.replay_context == 0 {
            return Err("replay_context must include a cached state".into());
        }
        if self.batch_size == 0 || self.batch_length <= 1 {
            return Err("batch_size must be positive and batch_length must exceed one".into());
        }
        if self.world_backprop_length == 0
            || self.world_backprop_length > self.batch_length
            || !self.batch_length.is_multiple_of(self.world_backprop_length)
        {
            return Err("world_backprop_length must be a positive divisor of batch_length".into());
        }
        let world_microbatch_size = self.world_microbatch_size();
        if world_microbatch_size == 0
            || world_microbatch_size > self.batch_size
            || !self.batch_size.is_multiple_of(world_microbatch_size)
        {
            return Err("world_microbatch_size must be a positive divisor of batch_size".into());
        }
        let warmup_frames = self
            .replay_warmup_sequences()
            .checked_add(self.replay_context)
            .and_then(|frames| frames.checked_add(self.batch_length - 1));
        if warmup_frames.is_none_or(|frames| frames > self.replay_capacity) {
            return Err("replay_capacity cannot satisfy the D3 learner warmup gate".into());
        }
        if !self.train_ratio.is_finite() || self.train_ratio < 0.0 {
            return Err("train_ratio must be finite and non-negative".into());
        }
        if self.imagination_length == 0 || self.horizon <= 1 {
            return Err("imagination_length must be positive and horizon must exceed one".into());
        }
        if !(0.0..=1.0).contains(&self.lambda) {
            return Err("lambda must be in [0, 1]".into());
        }
        if !self.free_nats.is_finite() || self.free_nats < 0.0 {
            return Err("free_nats must be finite and non-negative".into());
        }
        if self
            .dynamics_free_nats
            .is_some_and(|free_nats| !free_nats.is_finite() || free_nats < 0.0)
        {
            return Err("dynamics_free_nats must be finite and non-negative".into());
        }
        if !(0.0..1.0).contains(&self.unimix) {
            return Err("RSSM unimix must be in [0, 1)".into());
        }
        if self.value_bins < 3 || self.value_bins.is_multiple_of(2) {
            return Err("value_bins must be odd and at least three".into());
        }
        if !(0.0..1.0).contains(&self.actor_unimix) {
            return Err("actor_unimix must be in [0, 1)".into());
        }
        if !self.actor_entropy.is_finite() || self.actor_entropy < 0.0 {
            return Err("actor_entropy must be finite and non-negative".into());
        }
        if !(0.0..0.5).contains(&self.slow_value_rate) {
            return Err("slow_value_rate must be in [0, 0.5)".into());
        }
        if self
            .policy_ema_rate
            .is_some_and(|rate| !(rate.is_finite() && rate > 0.0 && rate < 0.5))
        {
            return Err("policy_ema_rate must be finite and in (0, 0.5)".into());
        }
        if self
            .world_ema_rate
            .is_some_and(|rate| !(rate.is_finite() && rate > 0.0 && rate < 0.5))
        {
            return Err("world_ema_rate must be finite and in (0, 0.5)".into());
        }
        if !(0.0..=1.0).contains(&self.return_norm_rate) {
            return Err("return_norm_rate must be in [0, 1]".into());
        }
        if !self.learning_rate.is_finite() || self.learning_rate <= 0.0 {
            return Err("learning_rate must be finite and positive".into());
        }
        if self.learning_rate_drop_update.is_some() != self.learning_rate_drop_factor.is_some()
            || self
                .learning_rate_drop_update
                .is_some_and(|update| update == 0)
            || self
                .learning_rate_drop_factor
                .is_some_and(|factor| !(factor > 0.0 && factor < 1.0))
        {
            return Err(
                "learning_rate_drop_update must be positive and learning_rate_drop_factor in (0, 1), set together"
                    .into(),
            );
        }
        if self.actor_entropy_drop_update.is_some() != self.actor_entropy_drop_factor.is_some()
            || self
                .actor_entropy_drop_update
                .is_some_and(|update| update == 0)
            || self
                .actor_entropy_drop_factor
                .is_some_and(|factor| !(0.0..1.0).contains(&factor))
        {
            return Err(
                "actor_entropy_drop_update must be positive and actor_entropy_drop_factor in [0, 1), set together"
                    .into(),
            );
        }
        if self.acting_drop_update.is_some() != self.acting_temperature.is_some()
            || self.acting_drop_update.is_some() != self.acting_unimix.is_some()
            || self.acting_drop_update.is_some_and(|update| update == 0)
            || self
                .acting_temperature
                .is_some_and(|value| !(value.is_normal() && value > 0.0 && value <= 1.0))
            || self
                .acting_unimix
                .is_some_and(|value| !(0.0..1.0).contains(&value))
        {
            return Err(
                "acting_drop_update must be positive, acting_temperature in (0, 1] and acting_unimix in [0, 1), set together"
                    .into(),
            );
        }
        for (name, rate) in [
            ("behavior_learning_rate", self.behavior_learning_rate),
            ("encoder_learning_rate", self.encoder_learning_rate),
            ("dynamics_learning_rate", self.dynamics_learning_rate),
        ] {
            if rate.is_some_and(|rate| {
                !rate.is_finite() || rate <= 0.0 || !(rate / self.learning_rate).is_finite()
            }) {
                return Err(format!(
                    "{name} must be finite and positive with a finite rate ratio"
                ));
            }
        }
        if !self.optimizer_beta1.is_finite()
            || !self.optimizer_beta2.is_finite()
            || !(0.0..1.0).contains(&self.optimizer_beta1)
            || !(0.0..1.0).contains(&self.optimizer_beta2)
        {
            return Err("optimizer beta values must be finite and in [0, 1)".into());
        }
        if !self.optimizer_epsilon.is_finite() || self.optimizer_epsilon <= 0.0 {
            return Err("optimizer_epsilon must be finite and positive".into());
        }
        if !self.agc.is_finite() || self.agc < 0.0 {
            return Err("agc must be finite and non-negative".into());
        }
        if !self.agc_pmin.is_finite() || self.agc_pmin < 0.0 {
            return Err("agc_pmin must be finite and non-negative".into());
        }
        let loss_scales = [
            self.loss_scales.reconstruction,
            self.loss_scales.future_prediction,
            self.loss_scales.reward,
            self.loss_scales.continuation,
            self.loss_scales.dynamics,
            self.loss_scales.representation,
            self.loss_scales.policy,
            self.loss_scales.value,
            self.loss_scales.replay_value,
        ];
        if loss_scales
            .iter()
            .any(|scale| !scale.is_finite() || *scale < 0.0)
        {
            return Err("loss scales must be finite and non-negative".into());
        }
        if !self.extrinsic_reward_scale.is_finite() || !self.intrinsic_reward_scale.is_finite() {
            return Err("reward scales must be finite".into());
        }
        if self.disagreement_bonus && (self.intrinsic_reward_scale < 0.0 || self.visitation_bonus) {
            return Err(
                "disagreement requires a non-negative intrinsic scale and no host visitation"
                    .into(),
            );
        }
        Ok(())
    }
}

const fn default_replay_value_gradient() -> bool {
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn centered_cdp_requires_one_full_target_batch() {
        let mut config = DreamerConfig::tiny(3);
        assert!(!config.cdp_centered);
        config.cdp_centered = true;
        assert!(config.check().is_err());
        config.observation_kind = ObservationKind::rgb(64);
        config.loss_scales.reconstruction = 0.0;
        config.loss_scales.future_prediction = 500.0;
        assert!(config.check().is_ok());
        let json = serde_json::to_vec(&config).unwrap();
        assert_eq!(
            config,
            serde_json::from_slice::<DreamerConfig>(&json).unwrap()
        );
        config.world_microbatch_size = Some(1);
        assert!(config.check().is_err());
        config.world_microbatch_size = None;
        config.world_backprop_length = 1;
        assert!(config.check().is_err());
    }

    #[test]
    fn upstream_size_presets_are_pinned() {
        let one = ModelSize::Size1M.network();
        assert_eq!(
            (
                one.deter,
                one.hidden,
                one.stoch,
                one.classes,
                one.blocks,
                one.units,
                one.vision_depth,
            ),
            (512, 64, 32, 4, 8, 64, 4)
        );
        let twelve = ModelSize::Size12M.network();
        assert_eq!(
            (
                twelve.deter,
                twelve.hidden,
                twelve.stoch,
                twelve.classes,
                twelve.blocks,
                twelve.units,
                twelve.vision_depth,
            ),
            (2_048, 256, 32, 16, 8, 256, 16)
        );
        let two_hundred = ModelSize::Size200M.network();
        assert_eq!(
            (
                two_hundred.deter,
                two_hundred.hidden,
                two_hundred.stoch,
                two_hundred.classes,
                two_hundred.blocks,
                two_hundred.units,
                two_hundred.vision_depth,
            ),
            (8_192, 1_024, 32, 64, 8, 1_024, 64)
        );
    }

    #[test]
    fn intermediate_cdp_configuration_roundtrips() {
        let mut config = DreamerConfig::new(18);
        config.model_size = ModelSize::Size4M;
        config.observation_kind = ObservationKind::rgb(64);
        config.loss_scales.reconstruction = 0.0;
        config.loss_scales.future_prediction = 500.0;
        config.cdp_centered = true;
        config.batch_size = 8;
        config.batch_length = 16;
        config.world_backprop_length = 16;
        config.world_microbatch_size = Some(8);
        config.train_ratio = 16.0;
        assert!(config.check().is_ok());
        assert_eq!(config.feature_dim(), 1_280);
        assert_eq!(config.prediction_dim(), 512);
        let encoded = serde_json::to_value(&config).unwrap();
        assert_eq!(encoded["model_size"], "size4_m");
        assert_eq!(
            serde_json::from_value::<DreamerConfig>(encoded).unwrap(),
            config
        );
    }

    #[test]
    fn d3_data_defaults_are_explicit() {
        let config = DreamerConfig::new(18);
        assert_eq!(config.action_count, 18);
        assert_eq!(config.model_size, ModelSize::Size12M);
        assert_eq!(config.replay_capacity, 100_000);
        assert_eq!((config.batch_size, config.batch_length), (16, 64));
        assert_eq!(config.world_backprop_length, 8);
        assert_eq!(config.world_microbatch_size, None);
        assert_eq!(config.world_microbatch_size(), 16);
        assert_eq!(config.imagination_length, 15);
        assert_eq!(config.value_bins, 255);
        assert_eq!(config.replay_context, 1);
        assert_eq!(config.replay_warmup_sequences(), 1_024);
        assert_eq!(config.replay_warmup_frames(), 1_088);
        assert_eq!(config.train_ratio, 32.0);
        assert_eq!(config.horizon, 333);
        assert_eq!(config.continuation_discount(), 1.0 - 1.0 / 333.0);
        assert_eq!(config.lambda, 0.95);
        assert_eq!(config.free_nats, 1.0);
        assert_eq!(config.unimix, 0.01);
        assert_eq!(config.actor_unimix, 0.0);
        assert_eq!(config.actor_entropy, 3e-4);
        assert_eq!(config.slow_value_rate, 0.02);
        assert_eq!(config.return_norm_rate, 0.01);
        assert_eq!(config.learning_rate, 4e-5);
        assert_eq!(config.learning_rate_warmup, 1_000);
        assert_eq!(config.optimizer_beta1, 0.9);
        assert_eq!(config.optimizer_beta2, 0.999);
        assert_eq!(config.optimizer_epsilon, 1e-20);
        assert_eq!(config.agc, 0.3);
        assert_eq!(config.agc_pmin, 1e-3);
        assert_eq!(config.loss_scales, LossScales::default());
        assert_eq!(config.dynamics_free_nats, None);
        assert_eq!(config.dynamics_free_nats(), config.free_nats);
        assert_eq!(config.behavior_learning_rate, None);
        assert_eq!(config.behavior_learning_rate(), config.learning_rate);
        assert_eq!(config.actor_learning_starts, 0);
        assert_eq!(config.actor_update_scale(0), 1.0);
        assert_eq!(config.observation_decoder_depth, OBSERVATION_CHANNELS);
        assert_eq!(config.observation_decoder_depth(), OBSERVATION_CHANNELS);
        assert!(config.replay_value_gradient);
        assert_eq!(config.extrinsic_reward_scale, 1.0);
        assert_eq!(config.intrinsic_reward_scale, 0.0);
        assert_eq!(config.seed, 0);
        assert!(!config.skip_full_optimize);
    }

    #[test]
    fn world_microbatch_must_partition_the_effective_batch() {
        let mut config = DreamerConfig::new(18);
        config.world_microbatch_size = Some(4);
        assert_eq!(config.world_microbatch_size(), 4);
        assert!(config.check().is_ok());

        config.world_microbatch_size = Some(3);
        assert_eq!(
            config.check().unwrap_err(),
            "world_microbatch_size must be a positive divisor of batch_size"
        );
        config.world_microbatch_size = Some(0);
        assert!(config.check().is_err());
        config.world_microbatch_size = Some(32);
        assert!(config.check().is_err());
    }

    #[test]
    fn invalid_loss_scales_are_rejected() {
        let mut config = DreamerConfig::tiny(3);
        config.loss_scales.reconstruction = f32::NAN;
        assert_eq!(
            config.check().unwrap_err(),
            "loss scales must be finite and non-negative"
        );
        config.loss_scales.reconstruction = -1.0;
        assert!(config.check().is_err());
    }

    #[test]
    fn dynamics_floor_can_override_the_d3_shared_default() {
        let mut config = DreamerConfig::tiny(3);
        config.free_nats = 1.0;
        assert_eq!(config.dynamics_free_nats(), 1.0);
        config.dynamics_free_nats = Some(0.0);
        assert_eq!(config.dynamics_free_nats(), 0.0);
        assert!(config.check().is_ok());
        config.dynamics_free_nats = Some(-1.0);
        assert_eq!(
            config.check().unwrap_err(),
            "dynamics_free_nats must be finite and non-negative"
        );
    }

    #[test]
    fn actor_learning_gate_has_an_explicit_update_boundary() {
        let mut config = DreamerConfig::tiny(3);
        config.actor_learning_starts = 1_300;
        assert_eq!(config.actor_update_scale(0), 0.0);
        assert_eq!(config.actor_update_scale(1_299), 0.0);
        assert_eq!(config.actor_update_scale(1_300), 1.0);
    }

    #[test]
    fn training_precision_round_trips_and_selects_the_backend_policy() {
        for (precision, policy) in [
            (TrainingPrecision::Auto, meganeura::CoopPolicy::Auto),
            (TrainingPrecision::F32, meganeura::CoopPolicy::NativeF32),
            (TrainingPrecision::F16, meganeura::CoopPolicy::AllowF16),
        ] {
            let mut config = DreamerConfig::tiny(3);
            config.training_precision = precision;
            let restored: DreamerConfig =
                serde_json::from_value(serde_json::to_value(&config).unwrap()).unwrap();
            assert_eq!(restored, config);
            assert_eq!(restored.training_precision.coop_policy(), policy);
        }
    }

    #[test]
    fn cdp_configuration_and_split_rates_roundtrip() {
        let mut config = DreamerConfig::new(18);
        config.model_size = ModelSize::Size1M;
        config.observation_kind = ObservationKind::rgb(64);
        assert!(!config.is_cdp());
        assert_eq!(config.prediction_dim(), 12288);
        config.loss_scales.reconstruction = 0.0;
        config.loss_scales.future_prediction = 500.0;
        config.encoder_learning_rate = Some(6e-6);
        config.dynamics_learning_rate = Some(4e-4);
        assert!(config.check().is_ok());
        assert!(config.is_cdp());
        assert_eq!(config.prediction_dim(), 256);
        let json = serde_json::to_vec(&config).unwrap();
        assert_eq!(
            config,
            serde_json::from_slice::<DreamerConfig>(&json).unwrap()
        );
        assert!(
            serde_json::to_value(&config)
                .unwrap()
                .get("learning_rate_drop_update")
                .is_none()
        );
        let mut dropped = config.clone();
        dropped.learning_rate_drop_update = Some(150_000);
        assert!(dropped.check().is_err());
        dropped.learning_rate_drop_factor = Some(0.25);
        assert!(dropped.check().is_ok());
        assert_eq!(dropped.learning_rate_drop(149_999), 1.0);
        assert_eq!(dropped.learning_rate_drop(150_000), 0.25);
        assert_eq!(config.learning_rate_drop(150_000), 1.0);
        let json = serde_json::to_vec(&dropped).unwrap();
        assert_eq!(
            dropped,
            serde_json::from_slice::<DreamerConfig>(&json).unwrap()
        );
        dropped.learning_rate_drop_factor = Some(1.0);
        assert!(dropped.check().is_err());
        dropped.learning_rate_drop_factor = Some(0.25);
        dropped.learning_rate_drop_update = Some(0);
        assert!(dropped.check().is_err());
        assert!(
            serde_json::to_value(&config)
                .unwrap()
                .get("actor_entropy_drop_update")
                .is_none()
        );
        let mut live = config.clone();
        live.cdp_spatial = true;
        live.cdp_vicreg_variance_scale = 25.0;
        live.cdp_vicreg_covariance_scale = 1.0;
        live.policy_ema_rate = Some(0.002);
        live.world_ema_rate = Some(0.00004);
        live.world_backprop_length = live.batch_length;
        assert!(live.check().is_ok());
        assert!(live.uses_cdp_vicreg());
        let json = serde_json::to_vec(&live).unwrap();
        assert_eq!(
            live,
            serde_json::from_slice::<DreamerConfig>(&json).unwrap()
        );
        let mut bad_ema = live.clone();
        bad_ema.policy_ema_rate = Some(0.5);
        assert!(bad_ema.check().is_err());
        bad_ema.policy_ema_rate = Some(0.0);
        assert!(bad_ema.check().is_err());
        bad_ema.policy_ema_rate = Some(0.002);
        bad_ema.world_ema_rate = Some(0.5);
        assert!(bad_ema.check().is_err());
        bad_ema.world_ema_rate = Some(0.0);
        assert!(bad_ema.check().is_err());
        let mut bad_vicreg = live.clone();
        bad_vicreg.cdp_vicreg_variance_scale = -1.0;
        assert!(bad_vicreg.check().is_err());
        let mut non_cdp = DreamerConfig::new(18);
        non_cdp.cdp_spatial = true;
        assert!(non_cdp.check().is_err());
        assert!(!config.actor_entropy_scheduled());
        assert_eq!(config.actor_entropy_at(150_000), config.actor_entropy);
        let mut sharper = config.clone();
        sharper.actor_entropy_drop_update = Some(150_000);
        assert!(sharper.check().is_err());
        sharper.actor_entropy_drop_factor = Some(0.1);
        assert!(sharper.check().is_ok());
        assert!(sharper.actor_entropy_scheduled());
        assert_eq!(sharper.actor_entropy_at(149_999), sharper.actor_entropy);
        assert_eq!(
            sharper.actor_entropy_at(150_000),
            sharper.actor_entropy * 0.1
        );
        let json = serde_json::to_vec(&sharper).unwrap();
        assert_eq!(
            sharper,
            serde_json::from_slice::<DreamerConfig>(&json).unwrap()
        );
        sharper.actor_entropy_drop_factor = Some(1.0);
        assert!(sharper.check().is_err());
        sharper.actor_entropy_drop_factor = Some(0.0);
        assert!(sharper.check().is_ok());
        sharper.actor_entropy_drop_update = Some(0);
        assert!(sharper.check().is_err());
        assert!(
            serde_json::to_value(&config)
                .unwrap()
                .get("acting_drop_update")
                .is_none()
        );
        assert_eq!(
            config.acting_sampling_at(150_000),
            (1.0, config.actor_unimix)
        );
        let mut quiet = config.clone();
        quiet.actor_unimix = 0.01;
        quiet.acting_drop_update = Some(150_000);
        assert!(quiet.check().is_err());
        quiet.acting_temperature = Some(0.5);
        assert!(quiet.check().is_err());
        quiet.acting_unimix = Some(0.0);
        assert!(quiet.check().is_ok());
        assert_eq!(quiet.acting_sampling_at(149_999), (1.0, 0.01));
        assert_eq!(quiet.acting_sampling_at(150_000), (0.5, 0.0));
        let json = serde_json::to_vec(&quiet).unwrap();
        assert_eq!(
            quiet,
            serde_json::from_slice::<DreamerConfig>(&json).unwrap()
        );
        for temperature in [0.0, -1.0, 1.5, f32::NAN, f32::INFINITY] {
            quiet.acting_temperature = Some(temperature);
            assert!(quiet.check().is_err());
        }
        quiet.acting_temperature = Some(1.0);
        assert!(quiet.check().is_ok());
        for unimix in [-0.1, 1.0, f32::NAN] {
            quiet.acting_unimix = Some(unimix);
            assert!(quiet.check().is_err());
        }
        quiet.acting_unimix = Some(0.01);
        quiet.acting_drop_update = Some(0);
        assert!(quiet.check().is_err());
        for rate in [0.0, -1.0, f32::INFINITY, f32::NAN] {
            let mut invalid = config.clone();
            invalid.encoder_learning_rate = Some(rate);
            assert!(invalid.check().is_err());
            invalid = config.clone();
            invalid.dynamics_learning_rate = Some(rate);
            assert!(invalid.check().is_err());
        }
        config.loss_scales.reconstruction = 1.0;
        assert!(
            config.check().is_err(),
            "no undeclared hybrid RGB/CDP objective"
        );
    }

    #[test]
    fn older_configs_default_new_fields() {
        let mut value = serde_json::to_value(DreamerConfig::tiny(3)).unwrap();
        let object = value.as_object_mut().unwrap();
        object.remove("replay_value_gradient");
        object.remove("actor_critic_gradient");
        object.remove("behavior_learning_rate");
        object.remove("dynamics_free_nats");
        object.remove("actor_learning_starts");
        object.remove("observation_decoder_depth");
        object.remove("world_microbatch_size");
        object.remove("training_precision");
        let restored: DreamerConfig = serde_json::from_value(value).unwrap();
        assert!(restored.replay_value_gradient);
        assert!(!restored.actor_critic_gradient);
        assert_eq!(restored.behavior_learning_rate, None);
        assert_eq!(restored.behavior_learning_rate(), restored.learning_rate);
        assert_eq!(restored.dynamics_free_nats, None);
        assert_eq!(restored.dynamics_free_nats(), restored.free_nats);
        assert_eq!(restored.actor_learning_starts, 0);
        assert_eq!(restored.actor_update_scale(0), 1.0);
        assert_eq!(restored.observation_decoder_depth, 0);
        assert_eq!(
            restored.observation_decoder_depth(),
            restored.network().vision_depth
        );
        assert_eq!(restored.world_microbatch_size, None);
        assert_eq!(restored.world_microbatch_size(), restored.batch_size);
        assert_eq!(restored.training_precision, TrainingPrecision::Auto);
    }

    #[test]
    fn replay_context_validates_prefix_capacity_and_preserves_default() {
        let mut config = DreamerConfig::tiny(3);
        assert_eq!(config.replay_context, 1);
        let default = serde_json::to_value(&config).unwrap();
        assert_eq!(default["replay_context"], 1);
        let original_warmup = config.replay_warmup_frames();
        for context in [2, 9] {
            config.replay_context = context;
            config.replay_capacity = original_warmup + context - 1;
            config.check().unwrap();
            assert_eq!(config.replay_warmup_frames(), config.replay_capacity);
            let encoded = serde_json::to_value(&config).unwrap();
            assert_eq!(
                serde_json::from_value::<DreamerConfig>(encoded).unwrap(),
                config
            );
            config.replay_capacity -= 1;
            assert!(config.check().unwrap_err().contains("warmup"));
        }
        config.replay_context = 0;
        assert!(config.check().unwrap_err().contains("cached state"));
        config.replay_context = usize::MAX;
        assert!(config.check().unwrap_err().contains("warmup"));
    }

    #[test]
    fn compact_replay_is_optional_and_checked() {
        let mut config = DreamerConfig::tiny(3);
        config.observation_kind = ObservationKind::rgb(96);
        let value = serde_json::to_value(&config).unwrap();
        assert_eq!(value["observation_kind"], "rgb96");
        assert!(serde_json::from_str::<ObservationKind>("\"rgb95\"").is_err());
        assert!(value.get("replay_compact_rgb").is_none());
        let depth = config.network().vision_depth;
        assert_eq!(config.encoded_observation_dim(), 6 * 6 * 4 * depth);
        assert_eq!(config.replay_observation_words(), 3 * 96 * 96);
        config.replay_compact_rgb = true;
        assert!(config.check().is_ok());
        assert_eq!(config.encoded_observation_dim(), 6 * 6 * 4 * depth);
        assert_eq!(config.replay_observation_words(), 3 * 96 * 96 / 4);
        let value = serde_json::to_value(&config).unwrap();
        assert_eq!(value["replay_compact_rgb"], true);
        assert_eq!(
            serde_json::from_value::<DreamerConfig>(value).unwrap(),
            config
        );
        config.observation_kind = ObservationKind::Features;
        assert!(config.check().unwrap_err().contains("compact replay"));
    }

    #[test]
    fn action_spec_serde_roundtrip_and_legacy_compat() {
        use super::super::action::{ActionComponent, ActionSpec};

        let legacy = DreamerConfig::tiny(18);
        let legacy_json = serde_json::to_value(&legacy).unwrap();
        assert!(legacy_json.get("action_spec").is_none());
        assert_eq!(legacy.action_spec(), ActionSpec::discrete(18));
        assert_eq!(legacy.action_dim(), 18);

        let spec = ActionSpec::new(vec![
            ActionComponent::MultiBinary { count: 4 },
            ActionComponent::Continuous { dims: 2, bins: 15 },
            ActionComponent::SpatialPointer {
                height: 8,
                width: 8,
            },
        ]);
        let mut hybrid = DreamerConfig::tiny_with_action_spec(spec.clone());
        assert_eq!(hybrid.action_dim(), 4 * 2 + 2 * 15 + 64);
        assert_eq!(hybrid.action_count, hybrid.action_dim());
        assert!(hybrid.check().is_ok());
        let encoded = serde_json::to_vec(&hybrid).unwrap();
        let decoded: DreamerConfig = serde_json::from_slice(&encoded).unwrap();
        assert_eq!(decoded, hybrid);
        assert_eq!(decoded.action_spec(), spec);

        hybrid.action_count -= 1;
        assert!(hybrid.check().unwrap_err().contains("action_count"));
    }

    #[test]
    fn rgb128_and_episodic_config_serde_roundtrip() {
        let mut config = DreamerConfig::tiny(3);
        config.observation_kind = ObservationKind::rgb(128);
        config.replay_compact_rgb = true;
        config.rgb_token_proj_channels = Some(32);
        config.episodic_memory_slots = 32;
        assert!(config.check().is_ok());
        let encoded = serde_json::to_vec(&config).unwrap();
        let decoded: DreamerConfig = serde_json::from_slice(&encoded).unwrap();
        assert_eq!(decoded, config);
        assert_eq!(decoded.observation_kind, ObservationKind::rgb(128));
    }
}

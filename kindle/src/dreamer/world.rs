//! Categorical DreamerV3 world model graphs.

use meganeura::{Graph, graph::NodeId, nn};

use super::action::ActionSpec;
use super::behavior;
use super::config::{DreamerConfig, ObservationKind};
use super::exploration::Disagreement;
use super::networks::{
    DREAMER_NORM_EPSILON, EPISODIC_SUMMARY_DIM, EpisodicMemory, FeatureDecoder, LinearNorm,
    MlpHead, ObservationDecoder, Prior, Representation, RssmCore, augment_decision_state,
    categorical_kl, concat_columns, feature, gumbel_sample, mixed_probabilities, scale,
    slice_columns, straight_through_sample, sum, weighted_cross_entropy,
};
#[cfg(test)]
use crate::vision::{OBSERVATION_CHANNELS, OBSERVATION_GRID};

pub const LOSS_TOTAL: usize = 0;
pub const LOSS_RECONSTRUCTION: usize = 1;
pub const LOSS_DYNAMICS: usize = 2;
pub const LOSS_REPRESENTATION: usize = 3;
pub const LOSS_REWARD: usize = 4;
pub const LOSS_CONTINUATION: usize = 5;
pub const LOSS_REPLAY_VALUE: usize = 6;
pub const RAW_KL: usize = 7;
pub const LOSS_FUTURE_PREDICTION: usize = 8;
pub const FUTURE_HEAD_REVISION: &str = "spatial-deterministic-v1";

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct WorldOutputLayout {
    pub initial_policy: Option<usize>,
    pub initial_value: Option<usize>,
    pub exploration: Option<usize>,
    pub total_outputs: usize,
}

impl WorldOutputLayout {
    pub(crate) fn new(config: &DreamerConfig) -> Self {
        let mut next = LOSS_FUTURE_PREDICTION + 1;
        let (initial_policy, initial_value) = if config.actor_critic_gradient {
            let policy = next;
            let value = next + 1;
            next += 2;
            (Some(policy), Some(value))
        } else {
            (None, None)
        };
        let exploration = if config.uses_disagreement() {
            let index = next;
            next += 1;
            Some(index)
        } else {
            None
        };
        Self {
            initial_policy,
            initial_value,
            exploration,
            total_outputs: next,
        }
    }
}

mod cdp;

pub(crate) fn future_head_revision(config: &DreamerConfig) -> Option<&'static str> {
    (config.loss_scales.future_prediction > 0.0).then_some(if config.cdp_spatial {
        if config.cdp_centered {
            "spatial-centered-cosine-v1"
        } else {
            "spatial-cosine-v1"
        }
    } else if config.cdp_centered {
        "continuous-centered-cosine-v1"
    } else if config.is_cdp() {
        "continuous-cosine-v1"
    } else {
        FUTURE_HEAD_REVISION
    })
}

pub const IMAGINATION_FEATURE: usize = 0;
pub const IMAGINATION_ALL_FEATURES: usize = 1;
pub const IMAGINATION_ACTION: usize = 2;
pub const IMAGINATION_REWARD: usize = 3;
pub const IMAGINATION_CONTINUATION: usize = 4;
pub const IMAGINATION_VALUE: usize = 5;
pub const IMAGINATION_BONUS: usize = 6;
pub const POSTERIOR_BONUS: usize = 2;

struct Dynamics {
    core: RssmCore,
    prior: Prior,
}

impl Dynamics {
    fn new(graph: &mut Graph, config: &DreamerConfig) -> Self {
        Self {
            core: RssmCore::new(graph, config),
            prior: Prior::new(graph, config),
        }
    }
}

struct WorldHeads {
    action_embed: Option<LinearNorm>,
    reward: MlpHead,
    continuation: MlpHead,
    state_dim: usize,
    units: usize,
}

impl WorldHeads {
    fn new(graph: &mut Graph, config: &DreamerConfig) -> Self {
        let units = config.network().units;
        let state_dim = config.decision_feature_dim();
        let action_embed = (config.episodic_memory_slots > 0).then(|| {
            LinearNorm::new(
                graph,
                "world.reward.action_embed",
                config.action_dim(),
                units,
            )
        });
        let reward_inputs = state_dim + if action_embed.is_some() { units } else { 0 };
        let reward_layers = if config.episodic_memory_slots > 0 {
            2
        } else {
            1
        };
        Self {
            action_embed,
            reward: MlpHead::new(
                graph,
                "world.reward",
                reward_inputs,
                units,
                reward_layers,
                config.value_bins,
            ),
            continuation: MlpHead::new(graph, "world.continuation", state_dim, units, 1, 1),
            state_dim,
            units,
        }
    }

    fn forward(
        &self,
        graph: &mut Graph,
        state: NodeId,
        previous_action: Option<NodeId>,
        rows: usize,
    ) -> (NodeId, NodeId) {
        let reward_input = match (&self.action_embed, previous_action) {
            (Some(embed), Some(action)) => {
                let embedded = embed.forward(graph, action);
                concat_columns(graph, state, embedded, rows, self.state_dim, self.units)
            }
            (None, _) => state,
            (Some(_), None) => {
                panic!("previous_action is required by WorldHeads when episodic_memory_slots > 0")
            }
        };
        let reward = self.reward.forward(graph, reward_input);
        let continuation = self.continuation.forward(graph, state);
        let continuation = graph.sigmoid(continuation);
        (reward, continuation)
    }
}

struct WorldModel {
    dynamics: Dynamics,
    representation: Representation,
    episodic_memory: Option<EpisodicMemory>,
    target_encoder: Option<super::networks::rgb::Encoder>,
    decoder: Option<ObservationDecoder>,
    future_predictor: Option<FuturePredictor>,
    heads: WorldHeads,
    /// The behavior optimizer owns these parameters. They are frozen in this
    /// graph so replay-value gradients only shape the posterior/RSSM path.
    replay_value: MlpHead,
    actor: Option<MlpHead>,
    exploration: Option<Disagreement>,
}

impl WorldModel {
    fn new(graph: &mut Graph, config: &DreamerConfig) -> Self {
        let units = config.network().units;
        Self {
            dynamics: Dynamics::new(graph, config),
            representation: Representation::new(graph, config),
            episodic_memory: (config.episodic_memory_slots > 0).then(|| {
                EpisodicMemory::new(
                    graph,
                    "world.episodic_memory",
                    config.episodic_memory_slots,
                    config.feature_dim(),
                )
            }),
            target_encoder: config.cdp_target_ema_rate.map(|_| {
                super::networks::rgb::Encoder::with_prefix(graph, config, "world.target_encoder")
            }),
            decoder: config.trains_pixels().then(|| {
                ObservationDecoder::new(graph, config, "world.decoder", config.feature_dim())
            }),
            future_predictor: (config.loss_scales.future_prediction > 0.0)
                .then(|| future_predictor(graph, config)),
            heads: WorldHeads::new(graph, config),
            exploration: config
                .uses_disagreement()
                .then(|| Disagreement::new(graph, config)),
            replay_value: MlpHead::new(
                graph,
                "behavior.value",
                config.decision_feature_dim(),
                units,
                3,
                config.value_bins,
            ),
            actor: config
                .actor_critic_gradient
                .then(|| behavior::actor_head(graph, config)),
        }
    }
}

struct SpatialCdpPredictor {
    trunk: LinearNorm,
    spatial: nn::Linear,
    token_norm: nn::RmsNorm,
    output: nn::Linear,
    tokens: usize,
    channels: usize,
}

impl SpatialCdpPredictor {
    fn new(graph: &mut Graph, config: &DreamerConfig, name: &str, input: usize) -> Self {
        let units = config.network().units;
        let tokens = config.rgb_spatial_tokens();
        let channels = config.rgb_encoded_channels();
        Self {
            trunk: LinearNorm::new(graph, &format!("{name}.trunk"), input, units),
            spatial: nn::Linear::new(graph, &format!("{name}.spatial"), units, tokens * channels),
            token_norm: nn::RmsNorm::new(
                graph,
                &format!("{name}.token.norm.weight"),
                channels,
                DREAMER_NORM_EPSILON,
            ),
            output: nn::Linear::new(graph, &format!("{name}.out"), channels, channels),
            tokens,
            channels,
        }
    }

    fn forward(&self, graph: &mut Graph, deter: NodeId, batch: usize) -> NodeId {
        let value = self.trunk.forward(graph, deter);
        let value = self.spatial.forward(graph, value);
        let value = graph.reshape(value, &[batch * self.tokens, self.channels]);
        let value = self.token_norm.forward(graph, value);
        let value = graph.silu(value);
        let value = self.output.forward(graph, value);
        graph.reshape(value, &[batch, self.tokens * self.channels])
    }
}

enum FuturePredictor {
    Features(FeatureDecoder),
    Cdp(MlpHead),
    SpatialCdp(SpatialCdpPredictor),
}

impl FuturePredictor {
    fn forward(&self, graph: &mut Graph, deter: NodeId, batch: usize) -> NodeId {
        match self {
            Self::Features(head) => head.forward(graph, deter, batch),
            Self::Cdp(head) => head.forward(graph, deter),
            Self::SpatialCdp(head) => head.forward(graph, deter, batch),
        }
    }
}

fn future_predictor(graph: &mut Graph, config: &DreamerConfig) -> FuturePredictor {
    let name = "world.future_predictor";
    let input = config.network().deter;
    match config.observation_kind {
        ObservationKind::Features => {
            FuturePredictor::Features(FeatureDecoder::new(graph, config, name, input))
        }
        ObservationKind::Rgb { .. } => {
            if config.cdp_spatial {
                FuturePredictor::SpatialCdp(SpatialCdpPredictor::new(graph, config, name, input))
            } else {
                let width = config.encoded_observation_dim();
                FuturePredictor::Cdp(MlpHead::new(graph, name, input, width, 1, width))
            }
        }
    }
}

/// Full sequence loss with externally sampled hard posterior states.
///
/// The hard samples are produced immediately before this graph runs by the
/// observe graph. Inside this graph they are combined with posterior
/// probabilities using `hard + probs - stop_gradient(probs)`, exactly D3's
/// straight-through categorical estimator.
pub fn build_training_graph(config: &DreamerConfig, length: usize) -> Graph {
    training_graph(config, length, length)
}

// The RSSM and posterior stay sequential. Only row-independent operations are
// grouped across time; their RMS norms never mix rows. A one-step grouping is
// retained privately as the numerical reference for this execution change.
fn training_graph(config: &DreamerConfig, length: usize, time_batch_length: usize) -> Graph {
    config.validate();
    assert!(length > 0 && length <= config.batch_length);
    assert!(time_batch_length > 0 && length.is_multiple_of(time_batch_length));
    let batch = config.batch_size;
    let size = config.network();
    let mut graph = Graph::new();
    let model = WorldModel::new(&mut graph, config);
    let mut deter = graph.input("initial_deter", &[batch, size.deter]);
    let mut stoch = graph.input("initial_stoch", &[batch * size.stoch, size.classes]);

    let observations = (0..length)
        .map(|time| {
            graph.input(
                &format!("observation_{time}"),
                &config.observation_shape(batch),
            )
        })
        .collect::<Vec<_>>();
    let mut encodings = Vec::with_capacity(length);
    let mut target_encodings = Vec::with_capacity(length);
    for chunk in observations.chunks(time_batch_length) {
        let observation = stack_time(&mut graph, chunk, batch, config.observation_dim());
        let encoded =
            model
                .representation
                .encoder
                .forward(&mut graph, observation, batch * chunk.len());
        split_time(
            &mut graph,
            encoded,
            chunk.len(),
            batch,
            model.representation.encoder.output_dim(),
            &mut encodings,
        );
        if let Some(target_encoder) = &model.target_encoder {
            let target_encoded =
                target_encoder.forward_frozen(&mut graph, observation, batch * chunk.len());
            split_time(
                &mut graph,
                target_encoded,
                chunk.len(),
                batch,
                target_encoder.output_dim(),
                &mut target_encodings,
            );
        }
    }
    let cdp_targets = if model.target_encoder.is_some() {
        &target_encodings
    } else {
        &encodings
    };
    let cdp_center = config.cdp_centered.then(|| {
        let targets = stack_time(&mut graph, cdp_targets, batch, config.prediction_dim());
        cdp::negative_target_mean(&mut graph, targets)
    });
    let vicreg_loss = config.uses_cdp_vicreg().then(|| {
        let live_tokens = stack_time(&mut graph, &encodings, batch, config.prediction_dim());
        cdp::temporal_vicreg_regularization(
            &mut graph,
            live_tokens,
            config.rgb_spatial_tokens(),
            config.rgb_encoded_channels(),
            config.cdp_vicreg_variance_scale,
            config.cdp_vicreg_covariance_scale,
        )
    });
    let mut head_inputs = Vec::with_capacity(length);
    let mut exploration_states = Vec::new();
    let mut exploration_actions = Vec::new();
    let mut exploration_targets = Vec::new();
    let mut exploration_weights = Vec::new();

    let mut reconstruction_losses = Vec::with_capacity(length);
    let mut future_prediction_losses = Vec::with_capacity(length);
    let mut dynamics_losses = Vec::with_capacity(length);
    let mut representation_losses = Vec::with_capacity(length);
    let mut raw_kl_metrics = Vec::with_capacity(length);
    let mut reward_losses = Vec::with_capacity(length);
    let mut continuation_losses = Vec::with_capacity(length);
    let mut replay_value_losses = Vec::with_capacity(length);
    let mut initial_policy_losses = Vec::new();
    let mut initial_value_losses = Vec::new();

    for time in 0..length {
        let action = graph.input(
            &format!("previous_action_{time}"),
            &[batch, config.action_count],
        );
        let keep_deter = graph.input(&format!("keep_deter_{time}"), &[batch, size.deter]);
        let keep_stoch = graph.input(
            &format!("keep_stoch_{time}"),
            &[batch * size.stoch, size.classes],
        );
        let keep_action = graph.input(
            &format!("keep_action_{time}"),
            &[batch, config.action_count],
        );
        let masked_deter = graph.mul(deter, keep_deter);
        let masked_stoch = graph.mul(stoch, keep_stoch);
        let masked_action = graph.mul(action, keep_action);
        if model.exploration.is_some() {
            exploration_states.push(feature(
                &mut graph,
                masked_deter,
                masked_stoch,
                batch,
                config,
            ));
            exploration_actions.push(masked_action);
            let keep = graph.sum_inner(keep_action);
            exploration_weights.push(graph.scale(keep, 1.0 / config.action_count as f32));
        }
        deter = model.dynamics.core.forward(
            &mut graph,
            masked_deter,
            masked_stoch,
            masked_action,
            batch,
        );
        let prior_logits = model.dynamics.prior.forward(&mut graph, deter, batch);
        let posterior_logits =
            model
                .representation
                .posterior
                .forward(&mut graph, deter, encodings[time], batch);
        let hard_sample = graph.input(
            &format!("posterior_sample_{time}"),
            &[batch * size.stoch, size.classes],
        );
        let probabilities = mixed_probabilities(
            &mut graph,
            posterior_logits,
            batch * size.stoch,
            size.classes,
            config.unimix,
        );
        stoch = straight_through_sample(&mut graph, hard_sample, probabilities);
        if model.exploration.is_some() {
            exploration_targets.push(encodings[time]);
        }

        let state = feature(&mut graph, deter, stoch, batch, config);
        let episodic = (config.episodic_memory_slots > 0).then(|| {
            let slots = config.episodic_memory_slots + 1;
            let mem = graph.input(
                &format!("episodic_memory_{time}"),
                &[batch, slots, EPISODIC_SUMMARY_DIM],
            );
            let bias = graph.input(&format!("episodic_bias_{time}"), &[batch, slots]);
            (mem, bias)
        });
        let decision_state = augment_decision_state(
            &mut graph,
            model.episodic_memory.as_ref(),
            state,
            episodic,
            batch,
            config.feature_dim(),
        );
        head_inputs.push(HeadInputs {
            observation: if config.is_cdp() {
                cdp_targets[time]
            } else {
                observations[time]
            },
            deter,
            state,
            decision_state,
            masked_action,
            keep_action,
        });

        let dynamics_kl = categorical_kl(
            &mut graph,
            posterior_logits,
            prior_logits,
            batch,
            size.stoch,
            size.classes,
            config.unimix,
            true,
            false,
            config.dynamics_free_nats(),
        );
        dynamics_losses.push(dynamics_kl.loss);
        raw_kl_metrics.push(dynamics_kl.raw);
        let representation_kl = categorical_kl(
            &mut graph,
            posterior_logits,
            prior_logits,
            batch,
            size.stoch,
            size.classes,
            config.unimix,
            false,
            true,
            config.free_nats,
        );
        representation_losses.push(representation_kl.loss);
    }

    let exploration_loss = model.exploration.as_ref().map(|ensemble| {
        let state = stack_time(&mut graph, &exploration_states, batch, config.feature_dim());
        let action = stack_time(&mut graph, &exploration_actions, batch, config.action_count);
        let target = stack_time(
            &mut graph,
            &exploration_targets,
            batch,
            config.encoded_observation_dim(),
        );
        let weight = stack_time(&mut graph, &exploration_weights, batch, 1);
        ensemble.loss(&mut graph, state, action, target, weight)
    });

    let negative_entropy = model
        .actor
        .is_some()
        .then(|| behavior::negative_actor_entropy_input(&mut graph, config))
        .flatten();
    for (group, chunk) in head_inputs.chunks(time_batch_length).enumerate() {
        let rows = batch * chunk.len();
        let HeadInputs {
            observation,
            deter,
            state,
            decision_state,
            masked_action,
            keep_action,
        } = HeadInputs::stack(&mut graph, chunk, config);
        let mut target = |name, width| {
            let inputs = (group * time_batch_length..(group + 1) * time_batch_length)
                .map(|time| graph.input(&format!("{name}_{time}"), &[batch, width]))
                .collect::<Vec<_>>();
            stack_time(&mut graph, &inputs, batch, width)
        };
        let reward_target = target("reward_target", config.value_bins);
        let continuation_target = target("continuation_target", 1);
        let (replay_value_target, replay_slow_target, replay_value_weight) = (
            target("replay_value_target", config.value_bins),
            target("replay_slow_target", config.value_bins),
            target("replay_value_weight", 1),
        );
        let initial_targets = config.actor_critic_gradient.then(|| {
            (
                target("initial_action_target", config.action_count),
                target("initial_weight", 1),
                target("initial_value_target", config.value_bins),
                target("initial_slow_target", config.value_bins),
            )
        });
        let demo_bc_targets =
            (config.actor_critic_gradient && config.demo_bc_scale > 0.0).then(|| {
                (
                    target("replay_action_target", config.action_count),
                    target("replay_bc_weight", 1),
                )
            });
        let reward_weight = graph.constant(vec![1.0; rows], &[rows, 1]);

        if let Some(predictor) = &model.future_predictor {
            // Each row uses deter_t, before posterior_t consumes observation_t.
            let prediction = predictor.forward(&mut graph, deter, rows);
            let prediction = graph.reshape(prediction, &[rows, config.prediction_dim()]);
            let target = graph.stop_gradient(observation);
            let per_row = if config.is_cdp() {
                // Upstream CDP includes episode starts, predicting their
                // embeddings from the reset recurrent state (without pixels).
                // Per-location centering removes static spatial walls so global
                // cosine distance focuses on temporally changing objects.
                let (prediction, target) = if let Some(center) = cdp_center {
                    (
                        graph.bias_add(prediction, center),
                        graph.bias_add(target, center),
                    )
                } else {
                    (prediction, target)
                };
                cdp::cosine_distance(&mut graph, prediction, target)
            } else {
                let negative_target = graph.neg(target);
                let residual = graph.add(prediction, negative_target);
                let squared = graph.mul(residual, residual);
                let per_row = graph.sum_inner(squared);
                // Reset observations have no preceding action-conditioned state.
                let keep = graph.sum_inner(keep_action);
                let normalization =
                    graph.constant(vec![1.0 / config.action_count as f32; rows], &[rows, 1]);
                let keep = graph.mul(keep, normalization);
                graph.mul(per_row, keep)
            };
            future_prediction_losses.push(graph.mean_all(per_row));
        }
        if let Some(decoder) = &model.decoder {
            // CDP heads target embeddings; the auxiliary decoder targets pixels.
            let observation = if config.is_cdp() {
                let start = group * time_batch_length;
                stack_time(
                    &mut graph,
                    &observations[start..start + chunk.len()],
                    batch,
                    config.observation_dim(),
                )
            } else {
                observation
            };
            let reconstruction = decoder.forward(&mut graph, state, rows);
            let reconstruction = graph.reshape(reconstruction, &[rows, config.observation_dim()]);
            let target = graph.stop_gradient(observation);
            let negative_target = graph.neg(target);
            let residual = graph.add(reconstruction, negative_target);
            let squared = graph.mul(residual, residual);
            let reconstruction_loss = graph.sum_all(squared);
            // Sum event dimensions and average B*T, as in the D3 control.
            reconstruction_losses.push(scale(&mut graph, reconstruction_loss, 1.0 / rows as f32));
        }

        let (reward, continuation) =
            model
                .heads
                .forward(&mut graph, decision_state, Some(masked_action), rows);
        // Keep the reduction explicit because this value is composed into the
        // joint loss and exported as a metric. The fused backend loss stores
        // per-row partials and is only scalar when used as a terminal output.
        reward_losses.push(weighted_cross_entropy(
            &mut graph,
            reward,
            reward_target,
            reward_weight,
        ));
        continuation_losses.push(mean_binary_cross_entropy(
            &mut graph,
            continuation,
            continuation_target,
            rows,
        ));
        let replay_value_state = if config.replay_value_gradient {
            decision_state
        } else {
            graph.stop_gradient(decision_state)
        };
        let value = model
            .replay_value
            .forward_frozen(&mut graph, replay_value_state);
        let value_target =
            weighted_cross_entropy(&mut graph, value, replay_value_target, replay_value_weight);
        let slow_target =
            weighted_cross_entropy(&mut graph, value, replay_slow_target, replay_value_weight);
        replay_value_losses.push(graph.add(value_target, slow_target));
        if let (Some(actor), Some((action_target, weight, value_target, slow_target))) =
            (&model.actor, initial_targets)
        {
            // Same stopped targets and frozen heads as behavior training. Only
            // imagination t=0 is a posterior state; later states are detached.
            let logits = actor.forward_frozen(&mut graph, decision_state);
            let (policy, _, _) = behavior::policy_loss(
                &mut graph,
                config,
                logits,
                action_target,
                weight,
                rows,
                negative_entropy,
            );
            let policy = if let Some((bc_target, bc_weight)) = demo_bc_targets {
                let bc = behavior::multi_head_bc_loss(
                    &mut graph, config, logits, bc_target, bc_weight, rows,
                );
                graph.add(policy, bc)
            } else {
                policy
            };
            let value = model
                .replay_value
                .forward_frozen(&mut graph, decision_state);
            initial_policy_losses.push(policy);
            initial_value_losses.push(behavior::value_loss(
                &mut graph,
                value,
                value_target,
                slow_target,
                weight,
            ));
        }
    }

    let average = 1.0 / length as f32;
    let head_average = time_batch_length as f32 * average;
    let reconstruction = sum_or_zero(&mut graph, &reconstruction_losses);
    let reconstruction = scale(&mut graph, reconstruction, head_average);
    let future_prediction = sum_or_zero(&mut graph, &future_prediction_losses);
    let future_prediction = scale(&mut graph, future_prediction, head_average);
    let dynamics = sum(&mut graph, &dynamics_losses);
    let dynamics = scale(&mut graph, dynamics, average);
    let representation = sum(&mut graph, &representation_losses);
    let representation = scale(&mut graph, representation, average);
    let raw_kl = sum(&mut graph, &raw_kl_metrics);
    let raw_kl = scale(&mut graph, raw_kl, average);
    let reward = sum(&mut graph, &reward_losses);
    let reward = scale(&mut graph, reward, head_average);
    let continuation = sum(&mut graph, &continuation_losses);
    let continuation = scale(&mut graph, continuation, head_average);
    let replay_value = sum_or_zero(&mut graph, &replay_value_losses);
    let replay_value = scale(&mut graph, replay_value, head_average);

    let scales = config.loss_scales;
    let weighted = [
        scale(&mut graph, reconstruction, config.pixel_scale()),
        scale(&mut graph, future_prediction, scales.future_prediction),
        scale(&mut graph, dynamics, scales.dynamics),
        scale(&mut graph, representation, scales.representation),
        scale(&mut graph, reward, scales.reward),
        scale(&mut graph, continuation, scales.continuation),
        scale(&mut graph, replay_value, scales.replay_value),
    ];
    let total = sum(&mut graph, &weighted);
    let total = if let Some(loss) = vicreg_loss {
        graph.add(total, loss)
    } else {
        total
    };
    let total = if let Some(loss) = exploration_loss {
        graph.add(total, loss)
    } else {
        total
    };
    let mut initial_losses = None;
    let total = if config.actor_critic_gradient {
        let actor_scale = graph.input("actor_update_scale", &[1]);
        // Upstream averages over H imagined losses. The other H-1 states
        // contribute behavior gradients but no world/encoder gradients.
        let average = head_average / config.imagination_length as f32;
        let policy = sum(&mut graph, &initial_policy_losses);
        let policy = scale(&mut graph, policy, average);
        let value = sum(&mut graph, &initial_value_losses);
        let value = scale(&mut graph, value, average);
        initial_losses = Some((policy, value));
        let policy = scale(&mut graph, policy, scales.policy);
        let policy = graph.mul(policy, actor_scale);
        let value = scale(&mut graph, value, scales.value);
        sum(&mut graph, &[total, policy, value])
    } else {
        total
    };
    let mut outputs = vec![
        total,
        reconstruction,
        dynamics,
        representation,
        reward,
        continuation,
        replay_value,
        raw_kl,
        future_prediction,
    ];
    if let Some((policy, value)) = initial_losses {
        outputs.extend([policy, value]);
    }
    if let Some(loss) = exploration_loss {
        outputs.push(loss);
    }
    debug_assert_eq!(outputs.len(), WorldOutputLayout::new(config).total_outputs);
    graph.set_outputs(outputs);
    graph
}

struct HeadInputs {
    observation: NodeId,
    deter: NodeId,
    state: NodeId,
    decision_state: NodeId,
    masked_action: NodeId,
    keep_action: NodeId,
}

fn mean_binary_cross_entropy(
    graph: &mut Graph,
    prediction: NodeId,
    target: NodeId,
    rows: usize,
) -> NodeId {
    // The backend BCE kernel emits one partial per 256 rows, not a final
    // scalar reduction. Compose only scalar-sized pieces into the joint loss.
    let mut losses = Vec::with_capacity(rows.div_ceil(256));
    for start in (0..rows).step_by(256) {
        let count = (rows - start).min(256);
        let prediction = slice_columns(graph, prediction, 1, rows, start, count);
        let target = slice_columns(graph, target, 1, rows, start, count);
        let loss = graph.bce_loss(prediction, target);
        losses.push(scale(graph, loss, count as f32 / rows as f32));
    }
    sum(graph, &losses)
}

impl HeadInputs {
    fn stack(graph: &mut Graph, steps: &[Self], config: &DreamerConfig) -> Self {
        let mut stack = |field: fn(&Self) -> NodeId, width| {
            let values = steps.iter().map(field).collect::<Vec<_>>();
            stack_time(graph, &values, config.batch_size, width)
        };
        Self {
            observation: stack(|step| step.observation, config.prediction_dim()),
            deter: stack(|step| step.deter, config.network().deter),
            state: stack(|step| step.state, config.feature_dim()),
            decision_state: stack(|step| step.decision_state, config.decision_feature_dim()),
            masked_action: stack(|step| step.masked_action, config.action_count),
            keep_action: stack(|step| step.keep_action, config.action_count),
        }
    }
}

// Balanced trees avoid quadratic copying/padding in forward and backward.
// Row order is time-major throughout: all B rows at t, then all B rows at t+1.
fn stack_time(graph: &mut Graph, steps: &[NodeId], batch: usize, width: usize) -> NodeId {
    assert!(!steps.is_empty());
    if steps.len() == 1 {
        return graph.reshape(steps[0], &[batch, width]);
    }
    let middle = steps.len() / 2;
    let left = stack_time(graph, &steps[..middle], batch, width);
    let right = stack_time(graph, &steps[middle..], batch, width);
    let left_rows = middle * batch;
    let right_rows = (steps.len() - middle) * batch;
    let left = graph.reshape(left, &[left_rows * width]);
    let right = graph.reshape(right, &[right_rows * width]);
    let joined = graph.concat(
        left,
        right,
        1,
        left_rows as u32,
        right_rows as u32,
        width as u32,
    );
    graph.reshape(joined, &[steps.len() * batch, width])
}

fn split_time(
    graph: &mut Graph,
    input: NodeId,
    length: usize,
    batch: usize,
    width: usize,
    output: &mut Vec<NodeId>,
) {
    assert!(length > 0);
    if length == 1 {
        output.push(graph.reshape(input, &[batch, width]));
        return;
    }
    let middle = length / 2;
    let left_rows = middle * batch;
    let right_rows = (length - middle) * batch;
    let input = graph.reshape(input, &[length * batch * width]);
    let left = graph.split_a(input, 1, left_rows as u32, right_rows as u32, width as u32);
    let right = graph.split_b(input, 1, left_rows as u32, right_rows as u32, width as u32);
    split_time(graph, left, middle, batch, width, output);
    split_time(graph, right, length - middle, batch, width, output);
}

fn sum_or_zero(graph: &mut Graph, values: &[NodeId]) -> NodeId {
    if values.is_empty() {
        graph.constant(vec![0.0], &[1])
    } else {
        sum(graph, values)
    }
}

/// Unrolled posterior sampling. CPU draws and sequence inputs are installed
/// before submission; recurrence and categorical sampling never visit the host.
pub fn build_posterior_graph(config: &DreamerConfig) -> Graph {
    posterior_graph(config, config.batch_length, false)
}

/// Recompute the context without targets or gradients, returning its last state.
pub fn build_replay_prefix_graph(config: &DreamerConfig) -> Graph {
    assert!(config.replay_context > 1);
    posterior_graph(config, config.replay_context - 1, true)
}

fn posterior_graph(config: &DreamerConfig, length: usize, last_only: bool) -> Graph {
    config.validate();
    let batch = config.batch_size;
    let size = config.network();
    let mut graph = Graph::new();
    let core = RssmCore::new(&mut graph, config);
    let representation = Representation::new(&mut graph, config);
    let exploration =
        (!last_only && config.uses_disagreement()).then(|| Disagreement::new(&mut graph, config));
    let mut deter = graph.input("initial_deter", &[batch, size.deter]);
    let mut stoch = graph.input("initial_stoch", &[batch * size.stoch, size.classes]);
    let observations = (0..length)
        .map(|time| {
            graph.input(
                &format!("observation_{time}"),
                &config.observation_shape(batch),
            )
        })
        .collect::<Vec<_>>();
    let observations = stack_time(&mut graph, &observations, batch, config.observation_dim());
    let encoded = representation
        .encoder
        .forward(&mut graph, observations, batch * length);
    let mut encodings = Vec::with_capacity(length);
    split_time(
        &mut graph,
        encoded,
        length,
        batch,
        representation.encoder.output_dim(),
        &mut encodings,
    );
    let mut deters = Vec::with_capacity(length);
    let mut stochs = Vec::with_capacity(length);
    let mut exploration_states = Vec::new();
    let mut exploration_actions = Vec::new();
    let mut exploration_weights = Vec::new();
    for (time, encoded) in encodings.into_iter().enumerate() {
        let action = graph.input(
            &format!("previous_action_{time}"),
            &[batch, config.action_count],
        );
        let keep_deter = graph.input(&format!("keep_deter_{time}"), &[batch, size.deter]);
        let keep_stoch = graph.input(
            &format!("keep_stoch_{time}"),
            &[batch * size.stoch, size.classes],
        );
        let keep_action = graph.input(
            &format!("keep_action_{time}"),
            &[batch, config.action_count],
        );
        let uniforms = graph.input(
            &format!("uniforms_{time}"),
            &[batch * size.stoch, size.classes],
        );
        let previous_deter = graph.mul(deter, keep_deter);
        let previous_stoch = graph.mul(stoch, keep_stoch);
        let action = graph.mul(action, keep_action);
        if exploration.is_some() {
            exploration_states.push(feature(
                &mut graph,
                previous_deter,
                previous_stoch,
                batch,
                config,
            ));
            exploration_actions.push(action);
            let keep = graph.sum_inner(keep_action);
            exploration_weights.push(graph.scale(keep, 1.0 / config.action_count as f32));
        }
        deter = core.forward(&mut graph, previous_deter, previous_stoch, action, batch);
        let logits = representation
            .posterior
            .forward(&mut graph, deter, encoded, batch);
        stoch = gumbel_sample(
            &mut graph,
            logits,
            uniforms,
            batch * size.stoch,
            size.classes,
            config.unimix,
        );
        deters.push(deter);
        stochs.push(stoch);
    }
    if !last_only {
        deter = stack_time(&mut graph, &deters, batch, size.deter);
        stoch = stack_time(&mut graph, &stochs, batch, size.stoch * size.classes);
    }
    let mut outputs = vec![deter, stoch];
    if let Some(ensemble) = exploration {
        let state = stack_time(&mut graph, &exploration_states, batch, config.feature_dim());
        let action = stack_time(&mut graph, &exploration_actions, batch, config.action_count);
        let weight = stack_time(&mut graph, &exploration_weights, batch, 1);
        let bonus = ensemble.bonus(&mut graph, state, action);
        outputs.push(graph.mul(bonus, weight));
    }
    graph.set_outputs(outputs);
    graph
}

/// Unrolled prior/actor recurrence, followed by time-batched reward/value heads.
/// The independent slow critic consumes ALL_FEATURES in a separate GPU session.
pub fn build_imagination_graph(config: &DreamerConfig) -> Graph {
    config.validate();
    let rows = config.batch_size * config.batch_length;
    let horizon = config.imagination_length;
    let size = config.network();
    let mut graph = Graph::new();
    let dynamics = Dynamics::new(&mut graph, config);
    let episodic_memory = (config.episodic_memory_slots > 0).then(|| {
        EpisodicMemory::new(
            &mut graph,
            "world.episodic_memory",
            config.episodic_memory_slots,
            config.feature_dim(),
        )
    });
    let heads = WorldHeads::new(&mut graph, config);
    let actor = behavior::actor_head(&mut graph, config);
    let value = MlpHead::new(
        &mut graph,
        "behavior.value",
        config.decision_feature_dim(),
        size.units,
        3,
        config.value_bins,
    );
    let mut deter = graph.input("deter", &[rows, size.deter]);
    let mut stoch = graph.input("stoch", &[rows * size.stoch, size.classes]);
    let episodic = (config.episodic_memory_slots > 0).then(|| {
        let slots = config.episodic_memory_slots + 1;
        let mem = graph.input("episodic_memory", &[rows, slots, EPISODIC_SUMMARY_DIM]);
        let bias = graph.input("episodic_bias", &[rows, slots]);
        (mem, bias)
    });
    let mut features = Vec::with_capacity(horizon + 1);
    let mut raw_features = Vec::with_capacity(horizon);
    let mut actions = Vec::with_capacity(horizon);
    for time in 0..horizon {
        let state = feature(&mut graph, deter, stoch, rows, config);
        let decision_state = augment_decision_state(
            &mut graph,
            episodic_memory.as_ref(),
            state,
            episodic,
            rows,
            config.feature_dim(),
        );
        features.push(decision_state);
        if config.uses_disagreement() {
            raw_features.push(state);
        }
        let logits = actor.forward(&mut graph, decision_state);
        let uniforms = graph.input(
            &format!("action_uniforms_{time}"),
            &[rows, config.action_dim()],
        );
        let action = sample_action_spec(
            &mut graph,
            &config.action_spec(),
            logits,
            uniforms,
            rows,
            config.actor_unimix,
        );
        actions.push(action);
        deter = dynamics
            .core
            .forward(&mut graph, deter, stoch, action, rows);
        let logits = dynamics.prior.forward(&mut graph, deter, rows);
        let uniforms = graph.input(
            &format!("latent_uniforms_{time}"),
            &[rows * size.stoch, size.classes],
        );
        stoch = gumbel_sample(
            &mut graph,
            logits,
            uniforms,
            rows * size.stoch,
            size.classes,
            config.unimix,
        );
    }
    let final_state = feature(&mut graph, deter, stoch, rows, config);
    features.push(augment_decision_state(
        &mut graph,
        episodic_memory.as_ref(),
        final_state,
        episodic,
        rows,
        config.feature_dim(),
    ));
    let imagined = stack_time(
        &mut graph,
        &features[..horizon],
        rows,
        config.decision_feature_dim(),
    );
    let all = stack_time(&mut graph, &features, rows, config.decision_feature_dim());
    let all_previous_actions = (config.episodic_memory_slots > 0).then(|| {
        let initial_action = graph.input("initial_action", &[rows, config.action_count]);
        let mut seq = Vec::with_capacity(horizon + 1);
        seq.push(initial_action);
        seq.extend_from_slice(&actions);
        stack_time(&mut graph, &seq, rows, config.action_count)
    });
    let actions = stack_time(&mut graph, &actions, rows, config.action_count);
    let (reward, continuation) =
        heads.forward(&mut graph, all, all_previous_actions, rows * (horizon + 1));
    let values = value.forward(&mut graph, all);
    let mut outputs = vec![imagined, all, actions, reward, continuation, values];
    if config.uses_disagreement() {
        let ensemble = Disagreement::new(&mut graph, config);
        let raw_imagined = stack_time(&mut graph, &raw_features, rows, config.feature_dim());
        outputs.push(ensemble.bonus(&mut graph, raw_imagined, actions));
    }
    graph.set_outputs(outputs);
    graph
}

/// Sample one-hot bins per categorical head in `spec` via Gumbel-max and
/// concatenate them into a `[rows, spec.vector_dim()]` multi-head one-hot tensor.
fn sample_action_spec(
    graph: &mut Graph,
    spec: &ActionSpec,
    logits: NodeId,
    uniforms: NodeId,
    rows: usize,
    unimix: f32,
) -> NodeId {
    if let Some(classes) = spec.is_single_discrete() {
        return gumbel_sample(graph, logits, uniforms, rows, classes, unimix);
    }
    let total_dim = spec.vector_dim();
    let mut col_offset = 0;
    let mut acc: Option<(NodeId, usize)> = None;
    for (heads, classes) in spec.head_groups() {
        let width = heads * classes;
        let group_logits = slice_columns(graph, logits, rows, total_dim, col_offset, width);
        let group_logits = graph.reshape(group_logits, &[rows * heads, classes]);
        let group_uniforms = slice_columns(graph, uniforms, rows, total_dim, col_offset, width);
        let group_uniforms = graph.reshape(group_uniforms, &[rows * heads, classes]);
        let sampled = gumbel_sample(
            graph,
            group_logits,
            group_uniforms,
            rows * heads,
            classes,
            unimix,
        );
        let sampled = graph.reshape(sampled, &[rows, width]);
        acc = Some(match acc {
            None => (sampled, width),
            Some((prev, prev_width)) => (
                concat_columns(graph, prev, sampled, rows, prev_width, width),
                prev_width + width,
            ),
        });
        col_offset += width;
    }
    acc.expect("non-empty ActionSpec").0
}

/// One posterior update used by the live actor and the sequential test reference.
///
/// Outputs: next deterministic state, posterior logits, prior logits, and the
/// trainable observation-encoder output used by the posterior.
pub fn build_observe_graph(config: &DreamerConfig, batch: usize) -> Graph {
    config.validate();
    assert!(batch > 0);
    let size = config.network();
    let mut graph = Graph::new();
    let dynamics = Dynamics::new(&mut graph, config);
    let representation = Representation::new(&mut graph, config);
    let previous_deter = graph.input("previous_deter", &[batch, size.deter]);
    let previous_stoch = graph.input("previous_stoch", &[batch * size.stoch, size.classes]);
    let previous_action = graph.input("previous_action", &[batch, config.action_count]);
    let observation = graph.input("observation", &config.observation_shape(batch));
    let keep_deter = graph.input("keep_deter", &[batch, size.deter]);
    let keep_stoch = graph.input("keep_stoch", &[batch * size.stoch, size.classes]);
    let keep_action = graph.input("keep_action", &[batch, config.action_count]);
    let previous_deter = graph.mul(previous_deter, keep_deter);
    let previous_stoch = graph.mul(previous_stoch, keep_stoch);
    let previous_action = graph.mul(previous_action, keep_action);
    let deter = dynamics.core.forward(
        &mut graph,
        previous_deter,
        previous_stoch,
        previous_action,
        batch,
    );
    let prior = dynamics.prior.forward(&mut graph, deter, batch);
    let encoded = representation
        .encoder
        .forward(&mut graph, observation, batch);
    let posterior = representation
        .posterior
        .forward(&mut graph, deter, encoded, batch);
    graph.set_outputs(vec![deter, posterior, prior, encoded]);
    graph
}

/// One prior transition for imagination.
///
/// Outputs: next deterministic state and prior logits. Categorical sampling
/// happens on the CPU between this graph and the next imagined step.
pub fn build_transition_graph(config: &DreamerConfig, batch: usize) -> Graph {
    config.validate();
    assert!(batch > 0);
    let size = config.network();
    let mut graph = Graph::new();
    let dynamics = Dynamics::new(&mut graph, config);
    let deter = graph.input("deter", &[batch, size.deter]);
    let stoch = graph.input("stoch", &[batch * size.stoch, size.classes]);
    let action = graph.input("action", &[batch, config.action_count]);
    let next_deter = dynamics
        .core
        .forward(&mut graph, deter, stoch, action, batch);
    let prior = dynamics.prior.forward(&mut graph, next_deter, batch);
    graph.set_outputs(vec![next_deter, prior]);
    graph
}

/// Reward and continuation predictions for posterior or imagined states.
pub fn build_head_graph(config: &DreamerConfig, batch: usize) -> Graph {
    head_graph(config, batch, false)
}

/// Also expose the pinned state feature for device-side imagination handoffs.
#[cfg(test)]
pub fn build_imagination_head_graph(config: &DreamerConfig, batch: usize) -> Graph {
    head_graph(config, batch, true)
}

fn head_graph(config: &DreamerConfig, batch: usize, expose_state: bool) -> Graph {
    config.validate();
    assert!(batch > 0);
    let size = config.network();
    let mut graph = Graph::new();
    let episodic_memory = (config.episodic_memory_slots > 0).then(|| {
        EpisodicMemory::new(
            &mut graph,
            "world.episodic_memory",
            config.episodic_memory_slots,
            config.feature_dim(),
        )
    });
    let heads = WorldHeads::new(&mut graph, config);
    let deter = graph.input("deter", &[batch, size.deter]);
    let stoch = graph.input("stoch", &[batch * size.stoch, size.classes]);
    let state = feature(&mut graph, deter, stoch, batch, config);
    let episodic = (config.episodic_memory_slots > 0).then(|| {
        let slots = config.episodic_memory_slots + 1;
        let mem = graph.input("episodic_memory", &[batch, slots, EPISODIC_SUMMARY_DIM]);
        let bias = graph.input("episodic_bias", &[batch, slots]);
        (mem, bias)
    });
    let decision_state = augment_decision_state(
        &mut graph,
        episodic_memory.as_ref(),
        state,
        episodic,
        batch,
        config.feature_dim(),
    );
    let previous_action = (config.episodic_memory_slots > 0)
        .then(|| graph.input("previous_action", &[batch, config.action_count]));
    let (reward, continuation) = heads.forward(&mut graph, decision_state, previous_action, batch);
    let mut outputs = vec![reward, continuation];
    if expose_state {
        outputs.push(decision_state);
    }
    graph.set_outputs(outputs);
    graph
}

/// Evaluate the future head when enabled, otherwise posterior reconstruction.
/// Forecasts read only the deterministic state, including in auxiliary runs.
/// This graph is constructed lazily by diagnostics.
pub fn build_observation_prediction_graph(config: &DreamerConfig, batch: usize) -> Graph {
    config.validate();
    assert!(batch > 0);
    let size = config.network();
    let mut graph = Graph::new();
    if config.loss_scales.future_prediction > 0.0 {
        let predictor = future_predictor(&mut graph, config);
        let deter = graph.input("deter", &[batch, size.deter]);
        graph.input("stoch", &[batch * size.stoch, size.classes]);
        let observation = predictor.forward(&mut graph, deter, batch);
        graph.set_outputs(vec![observation]);
        return graph;
    }
    assert!(
        config.loss_scales.reconstruction > 0.0,
        "no observation prediction head"
    );
    let decoder =
        ObservationDecoder::new(&mut graph, config, "world.decoder", config.feature_dim());
    let deter = graph.input("deter", &[batch, size.deter]);
    let stoch = graph.input("stoch", &[batch * size.stoch, size.classes]);
    let state = feature(&mut graph, deter, stoch, batch, config);
    let observation = decoder.forward(&mut graph, state, batch);
    graph.set_outputs(vec![observation]);
    graph
}

#[cfg(test)]
mod rollout_tests;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tiny_graphs_expose_d3_shapes() {
        let config = DreamerConfig::tiny(3);
        let size = config.network();
        let training = build_training_graph(&config, config.world_backprop_length);
        assert_eq!(training.outputs().len(), 9);
        assert!(!training.nodes().iter().any(|n| matches!(
            &n.op, meganeura::graph::Op::Parameter { name } if name.starts_with("behavior.actor.")
        )));
        let grouped_weight = training
            .nodes()
            .iter()
            .find_map(|node| match &node.op {
                meganeura::graph::Op::Parameter { name }
                    if name == "world.dynamics.core.dynhid0.weight" =>
                {
                    Some(node.ty.shape.as_slice())
                }
                _ => None,
            })
            .expect("grouped RSSM weight");
        assert_eq!(
            grouped_weight,
            [
                size.blocks,
                size.deter / size.blocks + 3 * size.hidden,
                size.deter / size.blocks,
            ]
        );
        let observe = build_observe_graph(&config, 2);
        assert_eq!(
            observe.node(observe.outputs()[0]).ty.shape,
            vec![2, size.deter]
        );
        assert_eq!(
            observe.node(observe.outputs()[1]).ty.shape,
            vec![2 * size.stoch, size.classes]
        );
        assert_eq!(
            observe.node(observe.outputs()[3]).ty.shape,
            vec![2, OBSERVATION_GRID * OBSERVATION_GRID * size.vision_depth]
        );
        let transition = build_transition_graph(&config, 5);
        assert_eq!(
            transition.node(transition.outputs()[0]).ty.shape,
            vec![5, size.deter]
        );
        let heads = build_head_graph(&config, 5);
        assert_eq!(
            heads.node(heads.outputs()[0]).ty.shape,
            vec![5, config.value_bins]
        );
        assert_eq!(heads.node(heads.outputs()[1]).ty.shape, vec![5, 1]);
        assert_eq!(heads.outputs().len(), 2);
        let imagination = build_imagination_head_graph(&config, 5);
        assert_eq!(imagination.outputs().len(), 3);
        assert_eq!(
            imagination.node(imagination.outputs()[2]).ty.shape,
            vec![5, config.feature_dim()]
        );
        let decoder = build_observation_prediction_graph(&config, 5);
        assert_eq!(
            decoder.node(decoder.outputs()[0]).ty.shape,
            vec![
                5 * OBSERVATION_GRID * OBSERVATION_GRID,
                OBSERVATION_CHANNELS
            ]
        );
    }

    #[test]
    fn prediction_only_omits_decoder_parameters() {
        let mut config = DreamerConfig::tiny(3);
        config.loss_scales.reconstruction = 0.0;
        config.loss_scales.future_prediction = 0.25;
        let graph = build_training_graph(&config, config.world_backprop_length);
        let names = graph
            .nodes()
            .iter()
            .filter_map(|node| match &node.op {
                meganeura::graph::Op::Parameter { name } => Some(name.as_str()),
                _ => None,
            })
            .collect::<Vec<_>>();
        assert!(!names.iter().any(|name| name.starts_with("world.decoder.")));
        assert!(
            names
                .iter()
                .any(|name| name.starts_with("world.future_predictor."))
        );
    }

    #[test]
    fn future_and_reconstruction_heads_share_spatial_parameterization() {
        let mut config = DreamerConfig::tiny(3);
        config.loss_scales.future_prediction = 0.25;
        let graph = build_training_graph(&config, config.world_backprop_length);
        let parameters = graph
            .nodes()
            .iter()
            .filter_map(|node| match &node.op {
                meganeura::graph::Op::Parameter { name } => Some((name, &node.ty.shape)),
                _ => None,
            })
            .collect::<std::collections::HashMap<_, _>>();
        for (name, shape) in &parameters {
            if let Some(suffix) = name.strip_prefix("world.decoder.") {
                let future = parameters[&format!("world.future_predictor.{suffix}")];
                if suffix == "trunk.weight" {
                    assert_eq!(future[0], config.network().deter);
                    assert_eq!(shape[0], config.feature_dim());
                    assert_eq!(future[1..], shape[1..]);
                } else {
                    assert_eq!(future, *shape);
                }
            }
        }
    }

    #[test]
    fn tiny_world_training_graph_autodiffs_and_compiles() {
        let config = DreamerConfig::tiny(3);
        let graph = build_training_graph(&config, config.world_backprop_length);
        let (plan, _) = meganeura::compile_training_graph(&graph);
        assert!(!plan.dispatches.is_empty());
    }

    #[test]
    fn world_output_layout_matches_training_graph_across_feature_switches() {
        for actor_critic_gradient in [false, true] {
            for disagreement in [false, true] {
                let mut config = DreamerConfig::tiny(3);
                config.observation_kind = ObservationKind::rgb(64);
                config.loss_scales.reconstruction = 0.0;
                config.loss_scales.future_prediction = 500.0;
                config.actor_critic_gradient = actor_critic_gradient;
                config.disagreement_bonus = disagreement;
                config.intrinsic_reward_scale = if disagreement { 1.0 } else { 0.0 };
                let layout = WorldOutputLayout::new(&config);
                let graph = build_training_graph(&config, config.world_backprop_length);
                assert_eq!(graph.outputs().len(), layout.total_outputs);
                assert_eq!(layout.initial_policy.is_some(), actor_critic_gradient);
                assert_eq!(layout.initial_value.is_some(), actor_critic_gradient);
                assert_eq!(layout.exploration.is_some(), disagreement);
            }
        }
    }

    #[test]
    fn zero_latent_unimix_training_graph_uses_log_softmax_and_compiles() {
        let mut config = DreamerConfig::tiny(3);
        config.unimix = 0.0;
        let graph = build_training_graph(&config, config.world_backprop_length);
        assert!(
            graph
                .nodes()
                .iter()
                .any(|node| matches!(node.op, meganeura::graph::Op::LogSoftmax))
        );
        let (plan, _) = meganeura::compile_training_graph(&graph);
        assert!(!plan.dispatches.is_empty());
    }

    #[test]
    #[ignore = "checks a composed continuation loss beyond one GPU workgroup"]
    fn large_composed_continuation_loss_covers_every_row() {
        use super::super::runtime::build_session;
        use meganeura::Mode;
        use std::sync::Arc;

        let gpu = Arc::new(crate::init_gpu_context().unwrap());
        for rows in [513, 1024] {
            let mut graph = Graph::new();
            let logits = graph.parameter("logits", &[rows, 1]);
            let prediction = graph.sigmoid(logits);
            let target = graph.input("target", &[rows, 1]);
            let loss = mean_binary_cross_entropy(&mut graph, prediction, target, rows);
            let loss = scale(&mut graph, loss, 0.3);
            graph.set_outputs(vec![loss]);
            let mut session = build_session(&graph, &gpu, Mode::Training, false);
            let logits = (0..rows)
                .map(|row| (row as f32 * 0.17).sin() * 2.0)
                .collect::<Vec<_>>();
            let target = (0..rows)
                .map(|row| (row % 7) as f32 / 6.0)
                .collect::<Vec<_>>();
            session.set_parameter("logits", &logits);
            session.set_input("target", &target);
            session.step();
            session.wait();
            let mut actual_loss = [0.0];
            let mut actual_gradient = vec![0.0; rows];
            session.read_output_by_index(0, &mut actual_loss);
            session.read_param_grad("logits", &mut actual_gradient);
            let mut expected_loss = 0.0_f64;
            for ((logit, target), actual) in logits.iter().zip(&target).zip(&actual_gradient) {
                let p = 1.0 / (1.0 + (-f64::from(*logit)).exp());
                let t = f64::from(*target);
                expected_loss -= 0.3 * (t * p.ln() + (1.0 - t) * (1.0 - p).ln()) / rows as f64;
                let expected_gradient = 0.3 * (p - t) / rows as f64;
                assert!((f64::from(*actual) - expected_gradient).abs() < 1e-8);
            }
            assert!((f64::from(actual_loss[0]) - expected_loss).abs() < 1e-6);
        }
    }

    #[test]
    fn hybrid_action_spec_world_and_imagination_graphs_compile() {
        use super::super::action::{ActionComponent, ActionSpec};

        let spec = ActionSpec::new(vec![
            ActionComponent::MultiBinary { count: 4 },
            ActionComponent::Continuous { dims: 2, bins: 9 },
            ActionComponent::SpatialPointer {
                height: 4,
                width: 4,
            },
            ActionComponent::Discrete { classes: 3 },
        ]);
        let mut config = DreamerConfig::tiny_with_action_spec(spec);
        config.actor_critic_gradient = true;
        config.disagreement_bonus = true;
        config.intrinsic_reward_scale = 1.0;
        let train = build_training_graph(&config, config.world_backprop_length);
        let (train_plan, _) = meganeura::compile_training_graph(&train);
        assert!(!train_plan.dispatches.is_empty());

        let imagine = build_imagination_graph(&config);
        let imagine_plan = meganeura::compile::compile(&imagine);
        assert!(!imagine_plan.dispatches.is_empty());

        let observe = build_observe_graph(&config, 1);
        let observe_plan = meganeura::compile::compile(&observe);
        assert!(!observe_plan.dispatches.is_empty());

        let posterior = build_posterior_graph(&config);
        let posterior_plan = meganeura::compile::compile(&posterior);
        assert!(!posterior_plan.dispatches.is_empty());
    }

    #[test]
    #[ignore = "requires GPU; exact parity for multi-head sample_action_spec"]
    fn multi_head_sample_action_spec_matches_cpu_reference() {
        use super::super::action::{ActionComponent, ActionSpec};
        use super::super::runtime::build_session;
        use meganeura::Mode;
        use std::sync::Arc;

        let spec = ActionSpec::new(vec![
            ActionComponent::MultiBinary { count: 2 },
            ActionComponent::Continuous { dims: 1, bins: 5 },
            ActionComponent::FactoredPointer {
                height: 2,
                width: 2,
            },
        ]);
        let rows = 8;
        let total_dim = spec.vector_dim();
        let unimix = 0.01f32;
        let mut graph = Graph::new();
        let logits = graph.input("logits", &[rows, total_dim]);
        let uniforms = graph.input("uniforms", &[rows, total_dim]);
        let sampled = sample_action_spec(&mut graph, &spec, logits, uniforms, rows, unimix);
        graph.set_outputs(vec![sampled]);

        let gpu = Arc::new(crate::init_gpu_context().unwrap());
        let mut session = build_session(&graph, &gpu, Mode::Inference, false);
        let logits_data: Vec<f32> = (0..rows * total_dim)
            .map(|i| ((i as f32 * 0.53).sin()) * 2.0)
            .collect();
        let uniforms_data: Vec<f32> = (0..rows * total_dim)
            .map(|i| 0.05 + 0.9 * (((i * 37 + 11) % 97) as f32 / 96.0))
            .collect();
        session.set_input("logits", &logits_data);
        session.set_input("uniforms", &uniforms_data);
        session.step();
        session.wait();
        let actual = session.read_output(rows * total_dim);

        let mut expected = vec![0.0f32; rows * total_dim];
        for r in 0..rows {
            let mut offset = 0;
            for (heads, classes) in spec.head_groups() {
                for h in 0..heads {
                    let start = r * total_dim + offset + h * classes;
                    let slice = &logits_data[start..start + classes];
                    let max_v = slice.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let exps: Vec<f32> = slice.iter().map(|&v| (v - max_v).exp()).collect();
                    let sum_e: f32 = exps.iter().sum();
                    let mut best_c = 0;
                    let mut best_score = f32::NEG_INFINITY;
                    for c in 0..classes {
                        let p = (1.0 - unimix) * (exps[c] / sum_e) + unimix / classes as f32;
                        let u = uniforms_data[start + c];
                        let gumbel = -(-u.ln()).ln();
                        let score = p.ln() + gumbel;
                        if score > best_score {
                            best_score = score;
                            best_c = c;
                        }
                    }
                    expected[start + best_c] = 1.0;
                }
                offset += heads * classes;
            }
        }
        assert_eq!(
            actual, expected,
            "GPU sample_action_spec diverged from CPU reference"
        );
    }
}

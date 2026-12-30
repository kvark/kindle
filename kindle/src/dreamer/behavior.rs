//! DreamerV3 actor and distributional value model.

use meganeura::{Graph, graph::NodeId};

use super::config::DreamerConfig;
use super::networks::{
    EPISODIC_SUMMARY_DIM, EpisodicMemory, MlpHead, augment_decision_state, mixed_log_probabilities,
    scale, slice_columns, sum, weighted_cross_entropy,
};

pub const LOSS_TOTAL: usize = 0;
pub const LOSS_POLICY: usize = 1;
pub const LOSS_VALUE: usize = 2;
pub const LOSS_REPLAY_VALUE: usize = 3;
pub const POLICY_ENTROPY: usize = 4;
pub const WEIGHTED_POLICY_ENTROPY: usize = 5;

/// The actor's logits head over the decision feature.
pub(crate) fn actor_head(graph: &mut Graph, config: &DreamerConfig) -> MlpHead {
    MlpHead::new(
        graph,
        "behavior.actor",
        config.decision_feature_dim(),
        config.network().units,
        3,
        config.action_dim(),
    )
}

struct BehaviorModel {
    actor: MlpHead,
    value: MlpHead,
}

impl BehaviorModel {
    fn new(graph: &mut Graph, config: &DreamerConfig) -> Self {
        let units = config.network().units;
        Self {
            actor: actor_head(graph, config),
            value: MlpHead::new(
                graph,
                "behavior.value",
                config.decision_feature_dim(),
                units,
                3,
                config.value_bins,
            ),
        }
    }
}

pub(crate) fn value_loss(
    graph: &mut Graph,
    logits: NodeId,
    target: NodeId,
    slow_target: NodeId,
    weight: NodeId,
) -> NodeId {
    let target_loss = weighted_cross_entropy(graph, logits, target, weight);
    let slow_loss = weighted_cross_entropy(graph, logits, slow_target, weight);
    graph.add(target_loss, slow_loss)
}

/// Name of the `[1]` input holding minus the actor entropy coefficient
/// when `DreamerConfig::actor_entropy_scheduled`.
pub(crate) const NEGATIVE_ACTOR_ENTROPY: &str = "negative_actor_entropy";

/// The scheduled entropy coefficient's input, created once per graph; `None`
/// keeps the coefficient a graph constant.
pub(crate) fn negative_actor_entropy_input(
    graph: &mut Graph,
    config: &DreamerConfig,
) -> Option<NodeId> {
    config.actor_entropy_scheduled().then(|| {
        let input = graph.input(NEGATIVE_ACTOR_ENTROPY, &[1]);
        graph.stop_gradient(input)
    })
}

/// Trajectory-weighted entropy times minus the entropy coefficient.
pub(crate) fn entropy_bonus(
    graph: &mut Graph,
    config: &DreamerConfig,
    weighted_entropy: NodeId,
    negative_coefficient: Option<NodeId>,
) -> NodeId {
    match negative_coefficient {
        Some(coefficient) => graph.mul(weighted_entropy, coefficient),
        None => scale(graph, weighted_entropy, -config.actor_entropy),
    }
}

/// Score-function loss, plus unweighted and trajectory-weighted entropy.
/// `action_target` is `discount_weight * normalized_advantage * one_hot`.
/// `negative_entropy` is `negative_actor_entropy_input`'s node.
pub(crate) fn policy_loss(
    graph: &mut Graph,
    config: &DreamerConfig,
    actor_logits: NodeId,
    action_target: NodeId,
    weight: NodeId,
    rows: usize,
    negative_entropy: Option<NodeId>,
) -> (NodeId, NodeId, NodeId) {
    let spec = config.action_spec();
    if let Some(classes) = spec.is_single_discrete() {
        let log_probabilities =
            mixed_log_probabilities(graph, actor_logits, rows, classes, config.actor_unimix);
        let probabilities = graph.exp(log_probabilities);
        // Keep this reduction explicit. Meganeura's fused cross-entropy stores
        // per-row partials for terminal losses, whereas this loss is composed with
        // entropy and value terms and must remain a true scalar metric.
        let score_loss = action_cross_entropy(graph, log_probabilities, action_target);
        let p_log_p = graph.mul(probabilities, log_probabilities);
        let entropy = graph.sum_inner(p_log_p);
        let entropy = graph.neg(entropy);
        let mean_entropy = graph.mean_all(entropy);
        let weighted_entropy = graph.mul(entropy, weight);
        let weighted_entropy = graph.mean_all(weighted_entropy);
        let entropy_bonus = entropy_bonus(graph, config, weighted_entropy, negative_entropy);
        let policy = graph.add(score_loss, entropy_bonus);
        return (policy, mean_entropy, weighted_entropy);
    }

    let total_dim = spec.vector_dim();
    let mut row_scores = Vec::with_capacity(spec.components().len());
    let mut row_entropies = Vec::with_capacity(spec.components().len());
    let mut col_offset = 0;
    for (heads, classes) in spec.head_groups() {
        let width = heads * classes;
        let group_logits = slice_columns(graph, actor_logits, rows, total_dim, col_offset, width);
        let group_logits = graph.reshape(group_logits, &[rows * heads, classes]);
        let log_probs = mixed_log_probabilities(
            graph,
            group_logits,
            rows * heads,
            classes,
            config.actor_unimix,
        );
        let probs = graph.exp(log_probs);

        let group_target = slice_columns(graph, action_target, rows, total_dim, col_offset, width);
        let group_target = graph.reshape(group_target, &[rows * heads, classes]);
        let terms = graph.mul(group_target, log_probs);
        let head_score = graph.sum_inner(terms);
        let head_score = graph.reshape(head_score, &[rows, heads]);
        let group_score = if heads == 1 {
            head_score
        } else {
            graph.sum_inner(head_score)
        };
        row_scores.push(group_score);

        let p_log_p = graph.mul(probs, log_probs);
        let head_entropy_neg = graph.sum_inner(p_log_p);
        let head_entropy = graph.neg(head_entropy_neg);
        let head_entropy = graph.reshape(head_entropy, &[rows, heads]);
        let group_entropy = if heads == 1 {
            head_entropy
        } else {
            graph.sum_inner(head_entropy)
        };
        row_entropies.push(group_entropy);
        col_offset += width;
    }

    let total_row_score = sum(graph, &row_scores);
    let mean_score = graph.mean_all(total_row_score);
    let score_loss = graph.neg(mean_score);
    let entropy = sum(graph, &row_entropies);
    let mean_entropy = graph.mean_all(entropy);
    let weighted_entropy_rows = graph.mul(entropy, weight);
    let weighted_entropy = graph.mean_all(weighted_entropy_rows);
    let entropy_bonus = entropy_bonus(graph, config, weighted_entropy, negative_entropy);
    let policy = graph.add(score_loss, entropy_bonus);
    (policy, mean_entropy, weighted_entropy)
}

pub(crate) fn action_cross_entropy(
    graph: &mut Graph,
    log_probabilities: NodeId,
    target: NodeId,
) -> NodeId {
    let terms = graph.mul(target, log_probabilities);
    let loss = graph.sum_inner(terms);
    let loss = graph.mean_all(loss);
    graph.neg(loss)
}

/// Weighted multi-head cross-entropy for auxiliary demonstration behavior cloning.
pub(crate) fn multi_head_bc_loss(
    graph: &mut Graph,
    config: &DreamerConfig,
    actor_logits: NodeId,
    action_target: NodeId,
    weight: NodeId,
    rows: usize,
) -> NodeId {
    let spec = config.action_spec();
    if let Some(classes) = spec.is_single_discrete() {
        let log_probs =
            mixed_log_probabilities(graph, actor_logits, rows, classes, config.actor_unimix);
        let terms = graph.mul(action_target, log_probs);
        let per_row = graph.sum_inner(terms);
        let per_row = graph.neg(per_row);
        let weighted = graph.mul(per_row, weight);
        return graph.mean_all(weighted);
    }
    let total_dim = spec.vector_dim();
    let mut row_nll = Vec::with_capacity(spec.components().len());
    let mut col_offset = 0;
    for (heads, classes) in spec.head_groups() {
        let width = heads * classes;
        let group_logits = slice_columns(graph, actor_logits, rows, total_dim, col_offset, width);
        let group_logits = graph.reshape(group_logits, &[rows * heads, classes]);
        let log_probs = mixed_log_probabilities(
            graph,
            group_logits,
            rows * heads,
            classes,
            config.actor_unimix,
        );
        let group_target = slice_columns(graph, action_target, rows, total_dim, col_offset, width);
        let group_target = graph.reshape(group_target, &[rows * heads, classes]);
        let terms = graph.mul(group_target, log_probs);
        let head_sum = graph.sum_inner(terms);
        let head_nll = graph.neg(head_sum);
        let head_nll = graph.reshape(head_nll, &[rows, heads]);
        let group_nll = if heads == 1 {
            head_nll
        } else {
            graph.sum_inner(head_nll)
        };
        row_nll.push(group_nll);
        col_offset += width;
    }
    let total_row_nll = sum(graph, &row_nll);
    let weighted = graph.mul(total_row_nll, weight);
    graph.mean_all(weighted)
}

/// Joint actor/value update over imagined states plus D3's replay-value loss.
pub fn build_training_graph(
    config: &DreamerConfig,
    imagined_rows: usize,
    replay_rows: usize,
) -> Graph {
    config.validate();
    assert!(imagined_rows > 0 && replay_rows > 0);
    let mut graph = Graph::new();
    let model = BehaviorModel::new(&mut graph, config);

    let imagined_feature = graph.input(
        "imagined_feature",
        &[imagined_rows, config.decision_feature_dim()],
    );
    let action_target = graph.input("action_target", &[imagined_rows, config.action_count]);
    let imagined_weight = graph.input("imagined_weight", &[imagined_rows, 1]);
    let imagined_value_target =
        graph.input("imagined_value_target", &[imagined_rows, config.value_bins]);
    let imagined_slow_target =
        graph.input("imagined_slow_target", &[imagined_rows, config.value_bins]);

    let actor_logits = model.actor.forward(&mut graph, imagined_feature);
    let value_logits = model.value.forward(&mut graph, imagined_feature);
    let negative_entropy = negative_actor_entropy_input(&mut graph, config);
    let (policy, mean_entropy, weighted_entropy) = policy_loss(
        &mut graph,
        config,
        actor_logits,
        action_target,
        imagined_weight,
        imagined_rows,
        negative_entropy,
    );
    let value = value_loss(
        &mut graph,
        value_logits,
        imagined_value_target,
        imagined_slow_target,
        imagined_weight,
    );

    let replay_feature = graph.input(
        "replay_feature",
        &[replay_rows, config.decision_feature_dim()],
    );
    let replay_weight = graph.input("replay_weight", &[replay_rows, 1]);
    let replay_target = graph.input("replay_value_target", &[replay_rows, config.value_bins]);
    let replay_slow_target = graph.input("replay_slow_target", &[replay_rows, config.value_bins]);
    let replay_logits = model.value.forward(&mut graph, replay_feature);
    let replay_value = value_loss(
        &mut graph,
        replay_logits,
        replay_target,
        replay_slow_target,
        replay_weight,
    );

    let scales = config.loss_scales;
    let weighted_policy = scale(&mut graph, policy, scales.policy);
    let weighted_value = scale(&mut graph, value, scales.value);
    let weighted_replay = scale(&mut graph, replay_value, scales.replay_value);
    let mut losses = vec![weighted_policy, weighted_value, weighted_replay];
    if config.demo_bc_scale > 0.0 {
        let replay_action_target =
            graph.input("replay_action_target", &[replay_rows, config.action_count]);
        let replay_bc_weight = graph.input("replay_bc_weight", &[replay_rows, 1]);
        let replay_actor_logits = model.actor.forward(&mut graph, replay_feature);
        let bc_loss = multi_head_bc_loss(
            &mut graph,
            config,
            replay_actor_logits,
            replay_action_target,
            replay_bc_weight,
            replay_rows,
        );
        losses.push(bc_loss);
    }
    let total = sum(&mut graph, &losses);
    let outputs = vec![
        total,
        policy,
        value,
        replay_value,
        mean_entropy,
        weighted_entropy,
    ];
    graph.set_outputs(outputs);
    graph
}

/// Current actor and value prediction. Slow-value and live-policy sessions
/// use this same graph and differ only in how parameters are synchronized.
#[cfg(test)]
pub fn build_inference_graph(config: &DreamerConfig, batch: usize) -> Graph {
    config.validate();
    assert!(batch > 0);
    let mut graph = Graph::new();
    let model = BehaviorModel::new(&mut graph, config);
    let state = graph.input("feature", &[batch, config.decision_feature_dim()]);
    let actor = model.actor.forward(&mut graph, state);
    let value = model.value.forward(&mut graph, state);
    graph.set_outputs(vec![actor, value]);
    graph
}

pub fn build_actor_inference_graph(config: &DreamerConfig, batch: usize) -> Graph {
    config.validate();
    assert!(batch > 0);
    let mut graph = Graph::new();
    let episodic_memory = (config.episodic_memory_slots > 0).then(|| {
        EpisodicMemory::new(
            &mut graph,
            "world.episodic_memory",
            config.episodic_memory_slots,
            config.feature_dim(),
        )
    });
    let actor = actor_head(&mut graph, config);
    let state = graph.input("feature", &[batch, config.feature_dim()]);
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
    let logits = actor.forward(&mut graph, decision_state);
    graph.set_outputs(vec![logits]);
    graph
}

pub fn build_value_inference_graph(config: &DreamerConfig, batch: usize) -> Graph {
    config.validate();
    assert!(batch > 0);
    let mut graph = Graph::new();
    let value = MlpHead::new(
        &mut graph,
        "behavior.value",
        config.decision_feature_dim(),
        config.network().units,
        3,
        config.value_bins,
    );
    let state = graph.input("feature", &[batch, config.decision_feature_dim()]);
    let logits = value.forward(&mut graph, state);
    graph.set_outputs(vec![logits]);
    graph
}

/// Read-only critic and unscaled exploration bonus at the same live state/action.
pub(crate) fn build_diagnostic_graph(config: &DreamerConfig, batch: usize) -> Graph {
    config.validate();
    assert!(batch > 0);
    let mut graph = Graph::new();
    let episodic_memory = (config.episodic_memory_slots > 0).then(|| {
        EpisodicMemory::new(
            &mut graph,
            "world.episodic_memory",
            config.episodic_memory_slots,
            config.feature_dim(),
        )
    });
    let value = MlpHead::new(
        &mut graph,
        "behavior.value",
        config.decision_feature_dim(),
        config.network().units,
        3,
        config.value_bins,
    );
    let state = graph.input("feature", &[batch, config.feature_dim()]);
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
    let logits = value.forward(&mut graph, decision_state);
    let bonus = if config.uses_disagreement() {
        let action = graph.input("action", &[batch, config.action_count]);
        let ensemble = super::exploration::Disagreement::new(&mut graph, config);
        ensemble.bonus(&mut graph, state, action)
    } else {
        graph.constant(vec![0.0; batch], &[batch, 1])
    };
    graph.set_outputs(vec![logits, bonus]);
    graph
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use meganeura::Mode;

    use super::*;
    use crate::dreamer::runtime::{build_session, configure_d3_optimizer, initialize_d3};

    #[test]
    fn diagnostic_graph_has_only_critic_and_enabled_ensemble_parameters() {
        for enabled in [false, true] {
            let mut config = DreamerConfig::tiny(3);
            config.disagreement_bonus = enabled;
            config.intrinsic_reward_scale = 0.7;
            let graph = build_diagnostic_graph(&config, 3);
            assert_eq!(
                graph.node(graph.outputs()[0]).ty.shape,
                [3, config.value_bins]
            );
            assert_eq!(
                graph
                    .node(graph.outputs()[1])
                    .ty
                    .shape
                    .iter()
                    .product::<usize>(),
                3
            );
            let mut ensemble = 0;
            for node in graph.nodes() {
                if let meganeura::graph::Op::Parameter { name } = &node.op {
                    assert!(
                        name.starts_with("behavior.value.")
                            || name.starts_with("world.exploration.")
                    );
                    ensemble += usize::from(name.starts_with("world.exploration."));
                }
            }
            assert_eq!(ensemble > 0, enabled);
        }
    }

    #[test]
    fn behavior_graphs_have_d3_heads() {
        let config = DreamerConfig::tiny(5);
        let training = build_training_graph(&config, 12, 6);
        assert_eq!(training.outputs().len(), 6);
        let inference = build_inference_graph(&config, 7);
        assert_eq!(inference.node(inference.outputs()[0]).ty.shape, vec![7, 5]);
        assert_eq!(
            inference.node(inference.outputs()[1]).ty.shape,
            vec![7, config.value_bins]
        );
        let actor = build_actor_inference_graph(&config, 1);
        assert_eq!(actor.node(actor.outputs()[0]).ty.shape, vec![1, 5]);
        let value = build_value_inference_graph(&config, 2);
        assert_eq!(
            value.node(value.outputs()[0]).ty.shape,
            vec![2, config.value_bins]
        );
    }

    #[test]
    fn scheduled_actor_entropy_is_one_input_and_absent_by_default() {
        let mut config = DreamerConfig::tiny(3);
        let inputs = |graph: &Graph| {
            graph.nodes().iter().filter(|node|
            matches!(&node.op, meganeura::graph::Op::Input { name } if name == NEGATIVE_ACTOR_ENTROPY)).count()
        };
        let parameters = |graph: &Graph| {
            graph
                .nodes()
                .iter()
                .filter(|node| matches!(&node.op, meganeura::graph::Op::Parameter { .. }))
                .count()
        };
        let baseline = build_training_graph(&config, 12, 6);
        assert_eq!(inputs(&baseline), 0);
        config.actor_entropy_drop_update = Some(10);
        config.actor_entropy_drop_factor = Some(0.1);
        let scheduled = build_training_graph(&config, 12, 6);
        assert_eq!(inputs(&scheduled), 1);
        assert_eq!(parameters(&scheduled), parameters(&baseline));
        assert_eq!(scheduled.outputs().len(), baseline.outputs().len());
        assert_eq!(scheduled.nodes().len(), baseline.nodes().len() + 1);
        let (plan, _) = meganeura::compile_training_graph(&scheduled);
        assert!(!plan.dispatches.is_empty());
        config.actor_critic_gradient = true;
        let world =
            crate::dreamer::world::build_training_graph(&config, config.world_backprop_length);
        assert_eq!(inputs(&world), 1);
        config.actor_entropy_drop_update = None;
        config.actor_entropy_drop_factor = None;
        let world =
            crate::dreamer::world::build_training_graph(&config, config.world_backprop_length);
        assert_eq!(inputs(&world), 0);
    }

    #[test]
    fn tiny_behavior_training_graph_autodiffs_and_compiles() {
        let config = DreamerConfig::tiny(3);
        let graph = build_training_graph(&config, 12, 6);
        let (plan, _) = meganeura::compile_training_graph(&graph);
        assert!(!plan.dispatches.is_empty());
    }

    #[test]
    #[ignore = "requires a Vulkan compute device"]
    fn size12m_actor_first_layer_covers_dense_and_categorical_features() {
        let mut config = DreamerConfig::new(18);
        config.learning_rate_warmup = 0;
        let rows = 1_024;
        let graph = build_training_graph(&config, rows, rows);
        let gpu = Arc::new(crate::init_gpu_context().expect("Vulkan compute device"));
        let mut session = build_session(&graph, &gpu, Mode::Training, false);
        initialize_d3(&mut session, &graph, config.seed ^ 0x5eed_0000_0000_0001);

        let network = config.network();
        let mut feature_rng = 0xd1b5_4a32_d192_ed03_u64;
        let mut feature = vec![0.0; rows * config.feature_dim()];
        for row in 0..rows {
            for column in 0..network.deter {
                feature_rng = feature_rng
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                let unit = ((feature_rng >> 40) as f32 + 0.5) / (1_u32 << 24) as f32;
                feature[row * config.feature_dim() + column] = 2.0 * unit - 1.0;
            }
            for variable in 0..network.stoch {
                feature_rng = feature_rng
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                let class = ((feature_rng >> 32) as usize) % network.classes;
                let column = network.deter + variable * network.classes + class;
                feature[row * config.feature_dim() + column] = 1.0;
            }
        }
        let mut action_target = vec![0.0; rows * config.action_count];
        let mut target_rng = 0x94d0_49bb_1331_11eb_u64;
        for row in 0..rows {
            target_rng = target_rng
                .wrapping_mul(2_862_933_555_777_941_757)
                .wrapping_add(3_037_000_493);
            let action = (target_rng as usize) % config.action_count;
            let signed = ((target_rng >> 32) as u32) as f32 / u32::MAX as f32;
            action_target[row * config.action_count + action] = 2.0 * signed - 1.0;
        }
        let mut value_target = vec![0.0; rows * config.value_bins];
        for row in 0..rows {
            value_target[row * config.value_bins + config.value_bins / 2 + row % 7] = 1.0;
        }
        let weights = vec![1.0; rows];

        session.set_input("imagined_feature", &feature);
        session.set_input("action_target", &action_target);
        session.set_input("imagined_weight", &weights);
        session.set_input("imagined_value_target", &value_target);
        session.set_input("imagined_slow_target", &value_target);
        session.set_input("replay_feature", &feature);
        session.set_input("replay_weight", &weights);
        session.set_input("replay_value_target", &value_target);
        session.set_input("replay_slow_target", &value_target);
        configure_d3_optimizer(&mut session, &config, 1, config.behavior_learning_rate());
        session.step();
        session.wait();

        let name = "behavior.actor.layer0.weight";
        let mut momentum = vec![0.0; session.param_size(name).expect("actor parameter")];
        session.read_adam_m(name, &mut momentum);
        assert!(momentum.iter().all(|value| value.is_finite()));
        let zero_count = momentum.iter().filter(|value| **value == 0.0).count();
        let units = network.units;
        let deterministic_end = network.deter * units;
        let deterministic_zero_count = momentum[..deterministic_end]
            .iter()
            .filter(|value| **value == 0.0)
            .count();
        let categorical_zero_count = momentum[deterministic_end..]
            .iter()
            .filter(|value| **value == 0.0)
            .count();
        let missing_hidden_channels = (0..units)
            .filter(|output| {
                (0..network.deter).all(|input| momentum[input * units + output] == 0.0)
            })
            .collect::<Vec<_>>();
        let categorical_inputs_without_gradient = momentum[deterministic_end..]
            .chunks_exact(units)
            .enumerate()
            .filter_map(|(input, values)| values.iter().all(|value| *value == 0.0).then_some(input))
            .collect::<Vec<_>>();
        assert_eq!(
            deterministic_zero_count,
            0,
            "dense deterministic features left {deterministic_zero_count} actor weights without \
             gradient; total zeros {zero_count}/{}, categorical zeros {categorical_zero_count}",
            momentum.len()
        );
        assert!(
            missing_hidden_channels.is_empty(),
            "actor gradient missed hidden channels {missing_hidden_channels:?}"
        );
        assert!(
            categorical_inputs_without_gradient.is_empty(),
            "sampled categorical inputs without any gradient: \
             {categorical_inputs_without_gradient:?}"
        );
    }

    #[test]
    fn hybrid_action_spec_behavior_graph_autodiffs_and_compiles() {
        use super::super::action::{ActionComponent, ActionSpec};

        let specs = [
            // FPS / action RPG: simultaneous WASD+jump+fire + symlog mouse (dx, dy)
            ActionSpec::new(vec![
                ActionComponent::MultiBinary { count: 6 },
                ActionComponent::Continuous { dims: 2, bins: 15 },
            ]),
            // CRPG / strategy: 8x8 spatial pointer + click type + modifier keys
            ActionSpec::new(vec![
                ActionComponent::SpatialPointer {
                    height: 8,
                    width: 8,
                },
                ActionComponent::Discrete { classes: 4 },
                ActionComponent::MultiBinary { count: 3 },
            ]),
        ];
        for spec in specs {
            let config = DreamerConfig::tiny_with_action_spec(spec);
            let graph = build_training_graph(&config, 6, 4);
            let (plan, _) = meganeura::compile_training_graph(&graph);
            assert!(!plan.dispatches.is_empty());
        }
    }

    #[test]
    #[ignore = "requires GPU; exact F64 forward and gradient parity for multi-head policy_loss"]
    fn multi_head_policy_loss_matches_f64_forward_and_gradients() {
        use super::super::action::{ActionComponent, ActionSpec};

        let spec = ActionSpec::new(vec![
            ActionComponent::MultiBinary { count: 2 },
            ActionComponent::Continuous { dims: 1, bins: 5 },
            ActionComponent::FactoredPointer {
                height: 2,
                width: 2,
            },
        ]);
        let mut config = DreamerConfig::tiny_with_action_spec(spec.clone());
        config.actor_unimix = 0.01;
        config.actor_entropy = 0.003;
        let rows = 8;
        let total_dim = spec.vector_dim();
        let mut graph = Graph::new();
        let actor_logits = graph.parameter("actor_logits", &[rows, total_dim]);
        let action_target = graph.input("action_target", &[rows, total_dim]);
        let weight = graph.input("weight", &[rows, 1]);
        let (policy, mean_entropy, weighted_entropy) = policy_loss(
            &mut graph,
            &config,
            actor_logits,
            action_target,
            weight,
            rows,
            None,
        );
        graph.set_outputs(vec![policy, mean_entropy, weighted_entropy]);

        let gpu = Arc::new(crate::init_gpu_context().unwrap());
        let mut session = build_session(&graph, &gpu, Mode::Training, false);
        let logits: Vec<f32> = (0..rows * total_dim)
            .map(|i| ((i as f32 * 0.37).sin()) * 1.5)
            .collect();
        let mut targets = vec![0.0f32; rows * total_dim];
        let weights: Vec<f32> = (0..rows).map(|r| 0.5 + 0.1 * r as f32).collect();
        for r in 0..rows {
            let adv = if r % 2 == 0 { 0.7 } else { -0.4 };
            let mut offset = 0;
            for (heads, classes) in spec.head_groups() {
                for h in 0..heads {
                    let chosen = (r + h + offset) % classes;
                    targets[r * total_dim + offset + h * classes + chosen] = weights[r] * adv;
                }
                offset += heads * classes;
            }
        }
        session.set_parameter("actor_logits", &logits);
        session.set_input("action_target", &targets);
        session.set_input("weight", &weights);
        session.step();
        session.wait();

        let mut actual_policy = [0.0f32];
        let mut actual_ent = [0.0f32];
        let mut actual_went = [0.0f32];
        let mut actual_grad = vec![0.0f32; rows * total_dim];
        session.read_output_by_index(0, &mut actual_policy);
        session.read_output_by_index(1, &mut actual_ent);
        session.read_output_by_index(2, &mut actual_went);
        session.read_param_grad("actor_logits", &mut actual_grad);

        // Exact F64 reference + finite-difference gradient check
        let eval_f64 = |l: &[f64]| -> (f64, f64, f64) {
            let u = f64::from(config.actor_unimix);
            let mut score_sum = 0.0;
            let mut ent_sum = 0.0;
            let mut went_sum = 0.0;
            for (r, &w) in weights.iter().enumerate() {
                let mut row_score = 0.0;
                let mut row_ent = 0.0;
                let mut offset = 0;
                for (heads, classes) in spec.head_groups() {
                    for h in 0..heads {
                        let start = r * total_dim + offset + h * classes;
                        let slice = &l[start..start + classes];
                        let max_v = slice.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                        let exps: Vec<f64> = slice.iter().map(|&v| (v - max_v).exp()).collect();
                        let sum_e: f64 = exps.iter().sum();
                        for c in 0..classes {
                            let p = (1.0 - u) * (exps[c] / sum_e) + u / classes as f64;
                            let lp = p.ln();
                            row_score += f64::from(targets[start + c]) * lp;
                            row_ent -= p * lp;
                        }
                    }
                    offset += heads * classes;
                }
                score_sum += row_score;
                ent_sum += row_ent;
                went_sum += row_ent * f64::from(w);
            }
            let mean_score = score_sum / rows as f64;
            let mean_ent = ent_sum / rows as f64;
            let mean_went = went_sum / rows as f64;
            let pol = -mean_score - f64::from(config.actor_entropy) * mean_went;
            (pol, mean_ent, mean_went)
        };

        let mut logits_f64: Vec<f64> = logits.iter().map(|&v| f64::from(v)).collect();
        let (exp_pol, exp_ent, exp_went) = eval_f64(&logits_f64);
        eprintln!(
            "policy: actual={} expected={exp_pol} diff={:e}",
            actual_policy[0],
            (f64::from(actual_policy[0]) - exp_pol).abs()
        );
        eprintln!(
            "ent:    actual={} expected={exp_ent} diff={:e}",
            actual_ent[0],
            (f64::from(actual_ent[0]) - exp_ent).abs()
        );
        eprintln!(
            "went:   actual={} expected={exp_went} diff={:e}",
            actual_went[0],
            (f64::from(actual_went[0]) - exp_went).abs()
        );
        let eps = 1e-6;
        let mut max_grad_diff = 0.0f64;
        let mut worst = (0, 0.0f64, 0.0f64);
        for i in 0..logits_f64.len() {
            let orig = logits_f64[i];
            logits_f64[i] = orig + eps;
            let (p_plus, _, _) = eval_f64(&logits_f64);
            logits_f64[i] = orig - eps;
            let (p_minus, _, _) = eval_f64(&logits_f64);
            logits_f64[i] = orig;
            let num_grad = (p_plus - p_minus) / (2.0 * eps);
            let diff = (f64::from(actual_grad[i]) - num_grad).abs();
            if diff > max_grad_diff {
                max_grad_diff = diff;
                worst = (i, f64::from(actual_grad[i]), num_grad);
            }
        }
        eprintln!(
            "grad max_diff={max_grad_diff:e} worst_idx={} (row={}, col={}) actual={} expected={}",
            worst.0,
            worst.0 / total_dim,
            worst.0 % total_dim,
            worst.1,
            worst.2
        );
        assert!((f64::from(actual_policy[0]) - exp_pol).abs() < 1e-5);
        assert!((f64::from(actual_ent[0]) - exp_ent).abs() < 1e-5);
        assert!((f64::from(actual_went[0]) - exp_went).abs() < 1e-5);
        assert!(max_grad_diff < 1e-5);
    }
}

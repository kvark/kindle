//! Meganeura session construction, D3 initialization, and model syncing.

use std::collections::HashMap;
use std::sync::Arc;

use meganeura::graph::Op;
use meganeura::{Graph, Mode, Session, SessionConfig};
use rand::{Rng, SeedableRng, rngs::StdRng};

use super::config::DreamerConfig;

pub(crate) fn build_session(
    graph: &Graph,
    gpu: &Arc<blade_graphics::Context>,
    mode: Mode,
    skip_full_optimize: bool,
) -> Session {
    build_session_with_policy(
        graph,
        gpu,
        mode,
        skip_full_optimize,
        meganeura::CoopPolicy::Auto,
    )
}

pub(crate) fn build_training_session(
    graph: &Graph,
    gpu: &Arc<blade_graphics::Context>,
    config: &DreamerConfig,
) -> Session {
    build_session_with_policy(
        graph,
        gpu,
        Mode::Training,
        config.skip_full_optimize,
        config.training_precision.coop_policy(),
    )
}

fn build_session_with_policy(
    graph: &Graph,
    gpu: &Arc<blade_graphics::Context>,
    mode: Mode,
    skip_full_optimize: bool,
    coop: meganeura::CoopPolicy,
) -> Session {
    meganeura::build(
        graph,
        SessionConfig {
            mode,
            gpu: Some(Arc::clone(gpu)),
            options: meganeura::CompileOptions {
                conv_weight_splits: (mode == Mode::Training).then_some(
                    meganeura::compile::ConvWeightSplits {
                        workgroup_threshold: 256,
                        reduction_chunk: 4096,
                        max_partial_bytes: 128 << 20,
                    },
                ),
                ..Default::default()
            },
            skip_full_optimize: mode == Mode::Training && skip_full_optimize,
            runtime: meganeura::SessionOptions {
                coop,
                gpu_timing: meganeura::GpuOptions::from_env().timing,
                wgsl_dump_dir: std::env::var("KINDLE_PROFILE_SHADER_DIR").ok(),
                ..Default::default()
            },
            ..SessionConfig::default()
        },
    )
    .0
}

pub(crate) fn initialize_d3(session: &mut Session, graph: &Graph, seed: u64) {
    let fans = convolution_fans(graph);
    let shapes = parameter_shapes(graph);
    let parameters = session
        .param_names()
        .into_iter()
        .map(|name| {
            let size = session.param_size(name).expect("known parameter size");
            (name.to_owned(), size)
        })
        .collect::<Vec<_>>();
    for (name, size) in parameters {
        let values = d3_initial_values(&name, size, &shapes, &fans, seed);
        session.set_parameter(&name, &values);
    }
}

pub(crate) fn is_world_l2_init_param(name: &str) -> bool {
    name.starts_with("world.")
        && !name.starts_with("world.representation.encoder.")
        && !name.starts_with("world.target_encoder.")
}

/// Build a parameter-only GPU anchor session storing the deterministic D3
/// initial weights `theta_0` for `names` (zero compute dispatches, activations,
/// gradients, or optimizer buffers). Used for on-GPU L2-Init / Shrink-and-Perturb
/// regenerative regularization via `Session::blend_parameters_from`.
pub(crate) fn build_init_anchor_session(
    source_graph: &Graph,
    gpu: &Arc<blade_graphics::Context>,
    names: &[String],
    seed: u64,
) -> Session {
    let fans = convolution_fans(source_graph);
    let shapes = parameter_shapes(source_graph);
    let mut graph = Graph::new();
    let mut outputs = Vec::with_capacity(names.len());
    for name in names {
        let shape = shapes
            .get(name.as_str())
            .copied()
            .unwrap_or_else(|| panic!("parameter {name} missing from source graph"));
        outputs.push(graph.parameter(name, shape));
    }
    graph.set_outputs(outputs);
    let mut session = build_session(&graph, gpu, Mode::Inference, true);
    for name in names {
        let size = session
            .param_size(name)
            .unwrap_or_else(|| panic!("anchor parameter {name} missing from session"));
        let values = d3_initial_values(name, size, &shapes, &fans, seed);
        session.set_parameter(name, &values);
    }
    session
}

fn convolution_fans(graph: &Graph) -> HashMap<&str, usize> {
    // Conv2d's flat OIHW storage does not encode fan-in in its parameter shape.
    graph
        .nodes()
        .iter()
        .filter_map(|node| {
            if let Op::Conv2d {
                in_channels,
                kernel_h,
                kernel_w,
                ..
            } = node.op
                && let Op::Parameter { ref name } = graph.node(node.inputs[1]).op
            {
                return Some((name.as_str(), (in_channels * kernel_h * kernel_w) as usize));
            }
            None
        })
        .collect()
}

fn parameter_shapes(graph: &Graph) -> HashMap<&str, &[usize]> {
    graph
        .nodes()
        .iter()
        .filter_map(|node| match &node.op {
            Op::Parameter { name } => Some((name.as_str(), node.ty.shape.as_slice())),
            _ => None,
        })
        .collect()
}

fn d3_initial_values(
    name: &str,
    size: usize,
    shapes: &HashMap<&str, &[usize]>,
    convolution_fans: &HashMap<&str, usize>,
    seed: u64,
) -> Vec<f32> {
    let shape = shapes
        .get(name)
        .copied()
        .unwrap_or_else(|| panic!("parameter {name} missing from source graph"));
    if name.ends_with(".norm.weight") {
        vec![1.0; size]
    } else if name.ends_with(".bias") {
        vec![0.0; size]
    } else if name == "world.reward.out.weight"
        || name == "behavior.value.out.weight"
        || name == "behavior.actor.residual.weight"
    {
        // Reward/value predictions and optional policy corrections start at zero.
        vec![0.0; size]
    } else {
        let output_scale = if name == "behavior.actor.out.weight" {
            0.01
        } else {
            1.0
        };
        let fan_in = convolution_fans
            .get(name)
            .copied()
            .unwrap_or_else(|| d3_fan_in(shape));
        // Match reconstruction's spatial-head initialization in the causal
        // ablation. Only the trunk's smaller deterministic input differs.
        let initialization_name = match name.strip_prefix("world.future_predictor.") {
            Some(suffix) => format!("world.decoder.{suffix}"),
            None => name.to_owned(),
        };
        truncated_normal(&initialization_name, size, fan_in, output_scale, seed)
    }
}

fn d3_fan_in(shape: &[usize]) -> usize {
    match shape {
        [] | [_] => 1,
        [input, _] => *input,
        _ => shape[..shape.len() - 1].iter().product(),
    }
}

fn truncated_normal(
    name: &str,
    size: usize,
    fan_in: usize,
    output_scale: f32,
    seed: u64,
) -> Vec<f32> {
    let mut hash = seed ^ 0xcbf2_9ce4_8422_2325;
    for byte in name.bytes() {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    let mut rng = StdRng::seed_from_u64(hash);
    let scale = 1.1368 / (fan_in as f32).sqrt() * output_scale;
    let mut output = Vec::with_capacity(size);
    while output.len() < size {
        let u1 = rng.random_range(f32::EPSILON..1.0);
        let u2 = rng.random::<f32>();
        let radius = (-2.0 * u1.ln()).sqrt();
        let angle = std::f32::consts::TAU * u2;
        for normal in [radius * angle.cos(), radius * angle.sin()] {
            if normal.abs() <= 2.0 {
                output.push(normal * scale);
                if output.len() == size {
                    break;
                }
            }
        }
    }
    output
}

pub(crate) fn sync_matching(source: &Session, target: &mut Session, prefix: &str) {
    sync_matching_many(source, &mut [target], prefix);
}

/// Share only direct, identically stored weights. Fused parameter images are
/// separate allocations; keep their inputs private and refresh via set_parameter.
pub(crate) fn share_matching(source: &mut Session, target: &mut Session, prefix: &str) {
    let names = source
        .param_names()
        .into_iter()
        .filter(|name| name.starts_with(prefix))
        .map(str::to_owned)
        .collect::<Vec<_>>();
    for name in names {
        let (Some(source_buffer), Some(target_buffer)) =
            (source.param_buffer(&name), target.param_buffer(&name))
        else {
            continue;
        };
        let source_plan = source.plan();
        let target_plan = target.plan();
        let derived = target_plan
            .derived_params
            .iter()
            .any(|(buffer, inputs, _)| {
                *buffer == target_buffer || inputs.iter().any(|(input, _)| input == &name)
            });
        if !derived
            && source.param_size(&name) == target.param_size(&name)
            && source_plan.param_types.get(&source_buffer)
                == target_plan.param_types.get(&target_buffer)
            && source_plan.weight_buffers.get(&source_buffer)
                == target_plan.weight_buffers.get(&target_buffer)
        {
            target
                .share_parameter_from(source, &name)
                .expect("matching parameters must share one GPU context");
        }
    }
    sync_matching(source, target, prefix);
}

pub(crate) fn sync_matching_many(source: &Session, targets: &mut [&mut Session], prefix: &str) {
    let names = source
        .param_names()
        .into_iter()
        .filter(|name| name.starts_with(prefix))
        .filter(|name| {
            targets.iter().any(|target| {
                source.param_size(name) == target.param_size(name)
                    && !target.shares_parameter(source, name)
            })
        })
        .collect::<Vec<_>>();
    if names.is_empty() {
        return;
    }
    let values = source.read_params(&names);
    for target in targets {
        for (name, values) in names.iter().zip(&values) {
            if target.param_size(name) == Some(values.len())
                && !target.shares_parameter(source, name)
            {
                target.set_parameter(name, values);
            }
        }
    }
}

pub(crate) fn ema_matching(source: &mut Session, target: &mut Session, prefix: &str, rate: f32) {
    assert!((0.0..0.5).contains(&rate));
    let names = source
        .param_names()
        .into_iter()
        .filter(|name| name.starts_with(prefix))
        .filter(|name| source.param_size(name) == target.param_size(name))
        .map(str::to_owned)
        .collect::<Vec<_>>();
    target
        .blend_parameters_from(
            source,
            &names.iter().map(String::as_str).collect::<Vec<_>>(),
            rate,
        )
        .expect("matching dense slow-critic parameters");
}

pub(crate) fn configure_d3_optimizer(
    session: &mut Session,
    config: &DreamerConfig,
    learner_step: u64,
    learning_rate: f32,
) {
    let downstream_scale = config.downstream_warmup_scale(learner_step);
    if config.encoder_learning_rate.is_some() || config.downstream_warmup_updates > 0 {
        let encoder_rate = config.encoder_learning_rate.unwrap_or(config.learning_rate);
        session.set_lr_multiplier(
            "world.representation.encoder.",
            (encoder_rate / config.learning_rate) / downstream_scale,
        );
    }
    if let Some(rate) = config.dynamics_learning_rate {
        for prefix in [
            "world.dynamics.",
            "world.representation.posterior.",
            "world.future_predictor.",
            "world.exploration.",
        ] {
            session.set_lr_multiplier(prefix, rate / config.learning_rate);
        }
    }
    if config.actor_entropy_scheduled()
        && session.has_input(crate::dreamer::behavior::NEGATIVE_ACTOR_ENTROPY)
    {
        session.set_input(
            crate::dreamer::behavior::NEGATIVE_ACTOR_ENTROPY,
            &[-config.actor_entropy_at(learner_step)],
        );
    }
    session.set_laprop(
        d3_learning_rate(learning_rate, config.learning_rate_warmup, learner_step)
            * config.learning_rate_drop(learner_step)
            * downstream_scale,
        config.optimizer_beta1,
        config.optimizer_beta2,
        config.optimizer_epsilon,
    );
    session.set_weight_decay(config.weight_decay);
    session.set_adaptive_grad_clip(config.agc, config.agc_pmin);
}

fn d3_learning_rate(learning_rate: f32, warmup: u64, learner_step: u64) -> f32 {
    let multiplier = if warmup == 0 {
        1.0
    } else {
        (learner_step as f32 / warmup as f32).min(1.0)
    };
    learning_rate * multiplier
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires a GPU"]
    fn tiny_shared_parameters_preserve_refreshed_inference() {
        use crate::dreamer::{readback::Readback, world};
        let gpu = Arc::new(crate::init_gpu_context().unwrap());
        let config = DreamerConfig::tiny(3);
        let graph = world::build_training_graph(&config, config.world_backprop_length);
        let mut source = build_session(&graph, &gpu, Mode::Training, false);
        if let Ok(expected) = std::env::var("KINDLE_EXPECT_DEVICE_NAME") {
            let device = crate::gpu_device_info(source.device_information());
            assert!(!device.is_software_emulated);
            assert_eq!(device.device_name, expected);
            let memory = gpu.memory_stats();
            assert!(memory.budget.saturating_sub(memory.usage) >= 2 << 30);
        }
        let inference = world::build_observe_graph(&config, 2);
        let mut shared = build_session(&inference, &gpu, Mode::Inference, false);
        let mut control = build_session(&inference, &gpu, Mode::Inference, false);
        initialize_d3(&mut source, &graph, 7);
        share_matching(&mut source, &mut shared, "world.");
        assert!(
            shared
                .param_names()
                .iter()
                .any(|name| { shared.shares_parameter(&source, name) })
        );
        for (derived, inputs, _) in &shared.plan().derived_params {
            for (name, _) in inputs {
                assert!(!shared.shares_parameter(&source, name));
            }
            for (name, buffer) in &shared.plan().param_buffers {
                if buffer == derived {
                    assert!(!shared.shares_parameter(&source, name));
                }
            }
        }
        let mut readback = Readback::new(gpu);
        for seed in [7, 19, 37] {
            shared.wait();
            control.wait();
            initialize_d3(&mut source, &graph, seed);
            sync_matching_many(&source, &mut [&mut shared, &mut control], "world.");
            let inputs = shared
                .plan()
                .input_buffers
                .iter()
                .map(|(name, buffer)| (name.clone(), shared.plan().buffers[buffer.0 as usize] / 4))
                .collect::<Vec<_>>();
            for (name, count) in inputs {
                let values = vec![0.125; count];
                shared.set_input(&name, &values);
                control.set_input(&name, &values);
            }
            shared.step();
            control.step();
            for index in 0..shared.num_outputs() {
                let count = shared
                    .slot_size(meganeura::ExternalSlot::Output(index))
                    .unwrap()
                    / 4;
                let mut actual = vec![0.0; count];
                let mut expected = vec![0.0; count];
                readback.read_many(&mut [
                    (&shared, index, &mut actual),
                    (&control, index, &mut expected),
                ]);
                assert!(actual.iter().all(|v| v.is_finite()));
                assert_eq!(actual, expected, "refreshed output {index}, seed {seed}");
            }
        }
    }

    #[test]
    fn truncation_is_deterministic_and_bounded() {
        let left = truncated_normal("weight", 10_000, 100, 1.0, 7);
        let right = truncated_normal("weight", 10_000, 100, 1.0, 7);
        assert_eq!(left, right);
        let bound = 2.0 * 1.1368 / 10.0;
        assert!(left.iter().all(|value| value.abs() <= bound));
    }

    #[test]
    fn truncation_changes_with_experiment_seed() {
        let seed_zero = truncated_normal("weight", 10_000, 100, 1.0, 0);
        let seed_one = truncated_normal("weight", 10_000, 100, 1.0, 1);
        assert_ne!(seed_zero, seed_one);
    }

    #[test]
    fn grouped_block_linear_uses_upstream_fan_in() {
        assert_eq!(d3_fan_in(&[8, 96, 64]), 768);
        assert_eq!(d3_fan_in(&[96, 64]), 96);
    }

    #[test]
    fn learning_rate_warmup_matches_optax_step_indexing() {
        let mut config = DreamerConfig::tiny(2);
        config.learning_rate = 4e-5;
        config.learning_rate_warmup = 1_000;
        assert_eq!(d3_learning_rate(config.learning_rate, 1_000, 0), 0.0);
        assert_eq!(d3_learning_rate(config.learning_rate, 1_000, 500), 2e-5);
        assert_eq!(d3_learning_rate(config.learning_rate, 1_000, 1_000), 4e-5);
        assert_eq!(d3_learning_rate(config.learning_rate, 1_000, 2_000), 4e-5);
    }

    #[test]
    fn world_l2_init_filter_excludes_encoders_and_behavior() {
        assert!(is_world_l2_init_param("world.dynamics.core.dyngru.weight"));
        assert!(is_world_l2_init_param(
            "world.representation.posterior.mlp.0.weight"
        ));
        assert!(is_world_l2_init_param("world.future_predictor.0.weight"));
        assert!(is_world_l2_init_param("world.reward.out.weight"));
        assert!(is_world_l2_init_param("world.continuation.out.weight"));
        assert!(is_world_l2_init_param("world.exploration.0.out.weight"));
        assert!(!is_world_l2_init_param(
            "world.representation.encoder.conv0.weight"
        ));
        assert!(!is_world_l2_init_param("world.target_encoder.conv0.weight"));
        assert!(!is_world_l2_init_param("behavior.actor.out.weight"));
        assert!(!is_world_l2_init_param("behavior.value.out.weight"));
    }
}

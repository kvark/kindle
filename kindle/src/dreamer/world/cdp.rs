//! Continuous deterministic prediction: cosine distance to detached CNN tokens.

use super::*;

/// One detached mean over every B*T target, independent of head time grouping.
pub(super) fn negative_target_mean(graph: &mut Graph, target: NodeId) -> NodeId {
    let shape = graph.node(target).ty.shape.clone();
    assert_eq!(shape.len(), 2);
    let target = graph.stop_gradient(target);
    let transposed = graph.transpose(target);
    let sum = graph.sum_inner(transposed);
    let negative_mean = graph.scale(sum, -1.0 / shape[0] as f32);
    graph.reshape(negative_mean, &[shape[1]])
}

/// Optax's cosine distance with a floor on each squared norm, not its root.
pub(super) fn cosine_distance(graph: &mut Graph, prediction: NodeId, target: NodeId) -> NodeId {
    assert_eq!(graph.node(prediction).ty.shape, graph.node(target).ty.shape);
    let shape = graph.node(prediction).ty.shape.clone();
    assert_eq!(shape.len(), 2);
    let mut normalize = |value| {
        let squared = graph.mul(value, value);
        let norm_squared = graph.sum_inner(squared);
        let floor = graph.constant(vec![1e-8; shape[0]], &[shape[0], 1]);
        let negative_floor = graph.neg(floor);
        let above_floor = graph.add(norm_squared, negative_floor);
        let above_floor = graph.relu(above_floor);
        let bounded = graph.add(above_floor, floor);
        let log = graph.log(bounded);
        let log_inverse_root = graph.scale(log, -0.5);
        let inverse_root = graph.exp(log_inverse_root);
        let inverse_root = graph.broadcast_inner(inverse_root, shape[1]);
        graph.mul(value, inverse_root)
    };
    let prediction = normalize(prediction);
    let target = normalize(target);
    let product = graph.mul(prediction, target);
    let similarity = graph.sum_inner(product);
    let negative = graph.neg(similarity);
    let one = graph.constant(vec![1.0; shape[0]], &[shape[0], 1]);
    graph.add(one, negative)
}

/// VICReg variance hinge + off-diagonal covariance regularization directly on
/// live `[samples, channels]` encoder tokens to prevent constant and low-rank
/// subspace collapse without freezing the encoder.
pub(super) fn vicreg_regularization(
    graph: &mut Graph,
    tokens: NodeId,
    variance_scale: f32,
    covariance_scale: f32,
) -> NodeId {
    let shape = graph.node(tokens).ty.shape.clone();
    assert_eq!(shape.len(), 2);
    let (samples, channels) = (shape[0], shape[1]);
    assert!(samples >= 2 && channels >= 1);
    assert!(variance_scale > 0.0 || covariance_scale > 0.0);

    // Center per channel along the sample axis (differentiable through tokens).
    let transposed = graph.transpose(tokens);
    let sum = graph.sum_inner(transposed);
    let negative_mean = graph.scale(sum, -1.0 / samples as f32);
    let negative_mean = graph.reshape(negative_mean, &[channels]);
    let centered = graph.bias_add(tokens, negative_mean);
    let centered_t = graph.transpose(centered);

    let mut terms = Vec::with_capacity(2);
    if variance_scale > 0.0 {
        let squared = graph.mul(centered_t, centered_t);
        let variance_sum = graph.sum_inner(squared);
        let variance = graph.scale(variance_sum, 1.0 / (samples - 1) as f32);
        let epsilon = graph.constant(vec![1e-4; channels], &[channels, 1]);
        let bounded = graph.add(variance, epsilon);
        let log_var = graph.log(bounded);
        let half_log = graph.scale(log_var, 0.5);
        let std = graph.exp(half_log);
        let negative_std = graph.neg(std);
        let ones = graph.constant(vec![1.0; channels], &[channels, 1]);
        let margin = graph.add(ones, negative_std);
        let hinge = graph.relu(margin);
        let variance_loss = graph.mean_all(hinge);
        terms.push(scale(graph, variance_loss, variance_scale));
    }
    if covariance_scale > 0.0 {
        let cov = graph.matmul(centered_t, centered);
        let cov = graph.scale(cov, 1.0 / (samples - 1) as f32);
        let mut off_diagonal = vec![1.0; channels * channels];
        for i in 0..channels {
            off_diagonal[i * channels + i] = 0.0;
        }
        let mask = graph.constant(off_diagonal, &[channels, channels]);
        let masked = graph.mul(cov, mask);
        let squared = graph.mul(masked, masked);
        let total = graph.sum_all(squared);
        let covariance_loss = scale(graph, total, 1.0 / channels as f32);
        terms.push(scale(graph, covariance_loss, covariance_scale));
    }
    super::sum(graph, &terms)
}

/// Remove each spatial location's temporal mean across the batch before
/// applying VICReg so static background/wall differences across the spatial
/// grid cannot satisfy variance/covariance regularization.
pub(super) fn temporal_vicreg_regularization(
    graph: &mut Graph,
    live_tokens: NodeId,
    spatial_tokens: usize,
    channels: usize,
    variance_scale: f32,
    covariance_scale: f32,
) -> NodeId {
    let shape = graph.node(live_tokens).ty.shape.clone();
    assert_eq!(shape.len(), 2);
    let (rows, width) = (shape[0], shape[1]);
    assert!(rows >= 2 && width == spatial_tokens * channels);

    let transposed = graph.transpose(live_tokens);
    let sum = graph.sum_inner(transposed);
    let negative_mean = graph.scale(sum, -1.0 / rows as f32);
    let negative_mean = graph.reshape(negative_mean, &[width]);
    let temporal_delta = graph.bias_add(live_tokens, negative_mean);
    let reshaped = graph.reshape(temporal_delta, &[rows * spatial_tokens, channels]);
    vicreg_regularization(graph, reshaped, variance_scale, covariance_scale)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cdp_graph_has_embedding_predictor_without_pixel_decoder() {
        use meganeura::graph::Op;
        let mut config = DreamerConfig::tiny(3);
        config.observation_kind = ObservationKind::rgb(64);
        config.loss_scales.reconstruction = 0.0;
        config.loss_scales.future_prediction = 500.0;
        let graph = build_training_graph(&config, config.world_backprop_length);
        let parameters = graph
            .nodes()
            .iter()
            .filter_map(|node| {
                if let Op::Parameter { name } = &node.op {
                    Some(name.as_str())
                } else {
                    None
                }
            })
            .collect::<Vec<_>>();
        assert!(
            !parameters
                .iter()
                .any(|name| name.starts_with("world.decoder."))
        );
        assert!(parameters.contains(&"world.future_predictor.layer0.weight"));
        assert!(parameters.contains(&"world.representation.encoder.cnn0.weight"));
        assert_eq!(future_head_revision(&config), Some("continuous-cosine-v1"));
        let backward = meganeura::autodiff::differentiate(&graph);
        assert!(!backward.outputs().is_empty());
    }

    #[test]
    fn spatial_cdp_with_vicreg_cuts_predictor_params_and_trains_live_encoder() {
        use meganeura::graph::Op;
        let mut flat_config = DreamerConfig::tiny(3);
        flat_config.observation_kind = ObservationKind::rgb(96);
        flat_config.loss_scales.reconstruction = 0.0;
        flat_config.loss_scales.future_prediction = 500.0;
        flat_config.cdp_centered = true;

        let mut spatial_config = flat_config.clone();
        spatial_config.cdp_spatial = true;
        spatial_config.cdp_vicreg_variance_scale = 25.0;
        spatial_config.cdp_vicreg_covariance_scale = 1.0;

        let flat = build_training_graph(&flat_config, flat_config.world_backprop_length);
        let spatial = build_training_graph(&spatial_config, spatial_config.world_backprop_length);
        assert_eq!(
            future_head_revision(&spatial_config),
            Some("spatial-centered-cosine-v1")
        );
        let predictor_params = |g: &Graph| -> usize {
            g.nodes()
                .iter()
                .filter_map(|n| match &n.op {
                    Op::Parameter { name } if name.starts_with("world.future_predictor.") => {
                        Some(n.ty.shape.iter().product::<usize>())
                    }
                    _ => None,
                })
                .sum()
        };
        assert!(
            predictor_params(&spatial) < predictor_params(&flat),
            "spatial predictor ({}) should be smaller than flat MLP ({})",
            predictor_params(&spatial),
            predictor_params(&flat)
        );
        let (plan, _) = meganeura::compile_training_graph(&spatial);
        assert!(!plan.dispatches.is_empty());
        let grad_params: std::collections::HashSet<_> = plan
            .param_grad_pairs
            .iter()
            .map(|(param, _)| *param)
            .collect();
        assert!(
            plan.param_buffers.iter().any(|(name, buf)| {
                name.starts_with("world.representation.encoder.") && grad_params.contains(buf)
            }),
            "live encoder must receive gradients under spatial CDP + VICReg"
        );
    }

    #[test]
    fn cdp_target_ema_encoder_is_frozen_while_live_encoder_trains() {
        let mut config = DreamerConfig::tiny(3);
        config.observation_kind = ObservationKind::rgb(96);
        config.loss_scales.reconstruction = 0.0;
        config.loss_scales.future_prediction = 500.0;
        config.cdp_centered = true;
        config.cdp_vicreg_variance_scale = 0.2;
        config.cdp_vicreg_covariance_scale = 0.01;
        config.cdp_target_ema_rate = Some(0.002);
        let graph = build_training_graph(&config, config.world_backprop_length);
        let (plan, _) = meganeura::compile_training_graph(&graph);
        let grad_params: std::collections::HashSet<_> = plan
            .param_grad_pairs
            .iter()
            .map(|(param, _)| *param)
            .collect();
        assert!(
            plan.param_buffers
                .iter()
                .any(|(name, _)| name.starts_with("world.target_encoder.")),
            "target encoder parameters must exist in the training graph"
        );
        assert!(
            plan.param_buffers
                .iter()
                .filter(|(name, _)| name.starts_with("world.target_encoder."))
                .all(|(_, buf)| !grad_params.contains(buf)),
            "target encoder must receive zero gradients"
        );
        assert!(
            plan.param_buffers.iter().any(|(name, buf)| {
                name.starts_with("world.representation.encoder.") && grad_params.contains(buf)
            }),
            "live encoder must stay trainable"
        );
    }

    #[test]
    #[ignore = "requires separately guarded GPU; independent F64 CDP cosine values, raw gradients and detached targets"]
    fn cosine_matches_f64_values_and_gradients() {
        check_cosine_values_and_gradients(false);
    }

    #[test]
    #[ignore = "requires separately guarded GPU; centered cosine F64 gradients and detached batch mean"]
    fn centered_cosine_matches_f64_values_and_gradients() {
        check_cosine_values_and_gradients(true);
    }

    fn check_cosine_values_and_gradients(centered: bool) {
        use crate::dreamer::runtime::build_session;
        let rows = if centered { 128 } else { 4 };
        const WIDTH: usize = 256;
        let mut graph = Graph::new();
        let prediction = graph.parameter("prediction", &[rows, WIDTH]);
        let target = graph.parameter("target", &[rows, WIDTH]);
        let detached = graph.stop_gradient(target);
        let (prediction, detached) = if centered {
            let mean = negative_target_mean(&mut graph, target);
            (
                graph.bias_add(prediction, mean),
                graph.bias_add(detached, mean),
            )
        } else {
            (prediction, detached)
        };
        let distances = cosine_distance(&mut graph, prediction, detached);
        let loss = graph.mean_all(distances);
        graph.set_outputs(vec![loss, distances]);
        let gpu = std::sync::Arc::new(crate::init_gpu_context().unwrap());
        assert_eq!(
            gpu.device_information().device_name,
            std::env::var("KINDLE_EXPECT_DEVICE_NAME").unwrap()
        );
        assert!(!gpu.device_information().is_software_emulated);
        let mut session = build_session(&graph, &gpu, meganeura::Mode::Training, false);
        let target = (0..rows * WIDTH)
            .map(|i| (i % 19) as f32 * 0.07 - 0.5)
            .collect::<Vec<_>>();
        let prediction = (0..rows * WIDTH)
            .map(|i| match i / WIDTH {
                0 => 0.0,
                1 => (i % 13) as f32 * 1e-8,
                2 => (i % 23) as f32 * 0.03 - 0.2,
                _ => -target[i],
            })
            .collect::<Vec<_>>();
        // A large common component tests the centered objective; the original
        // uncentered fixture retains zero/tiny-norm and antiparallel rows.
        let target = target
            .iter()
            .map(|v| v + if centered { 8.0 } else { 0.0 })
            .collect::<Vec<_>>();
        let prediction = prediction
            .iter()
            .map(|v| v + if centered { 8.0 } else { 0.0 })
            .collect::<Vec<_>>();
        session.set_parameter("prediction", &prediction);
        session.set_parameter("target", &target);
        session.step();
        session.wait();
        assert!(
            !session.has_param_grad("target"),
            "target side must be detached"
        );
        let mut actual = vec![0.0; rows];
        let mut gradients = vec![0.0; rows * WIDTH];
        session.read_output_by_index(1, &mut actual);
        session.read_param_grad("prediction", &mut gradients);
        let mut loss = 0.0;
        let center = (0..WIDTH)
            .map(|column| {
                if centered {
                    (0..rows)
                        .map(|row| f64::from(target[row * WIDTH + column]))
                        .sum::<f64>()
                        / rows as f64
                } else {
                    0.0
                }
            })
            .collect::<Vec<_>>();
        for row in 0..rows {
            let x = prediction[row * WIDTH..(row + 1) * WIDTH]
                .iter()
                .zip(&center)
                .map(|(&v, center)| f64::from(v) - center)
                .collect::<Vec<_>>();
            let y = target[row * WIDTH..(row + 1) * WIDTH]
                .iter()
                .zip(&center)
                .map(|(&v, center)| f64::from(v) - center)
                .collect::<Vec<_>>();
            let square = x.iter().map(|v| v * v).sum::<f64>();
            let norm_x = square.max(f64::from(1e-8_f32)).sqrt();
            let norm_y = y
                .iter()
                .map(|v| v * v)
                .sum::<f64>()
                .max(f64::from(1e-8_f32))
                .sqrt();
            let cosine = x.iter().zip(&y).map(|(a, b)| a * b).sum::<f64>() / (norm_x * norm_y);
            assert!((f64::from(actual[row]) - (1.0 - cosine)).abs() < 3e-6);
            loss += (1.0 - cosine) / rows as f64;
            for i in 0..WIDTH {
                let derivative = (-y[i] / (norm_x * norm_y)
                    + if square > f64::from(1e-8_f32) {
                        cosine * x[i] / square
                    } else {
                        0.0
                    })
                    / rows as f64;
                let actual = f64::from(gradients[row * WIDTH + i]);
                assert!(
                    actual.is_finite()
                        && (actual - derivative).abs() <= 2e-5 + 2e-5 * derivative.abs(),
                    "gradient {row}/{i}: {actual} != {derivative}"
                );
            }
        }
        assert!((f64::from(session.read_output(1)[0]) - loss).abs() < 3e-6);
        let memory = session.device_memory_stats().unwrap();
        assert!(memory.budget_bytes.saturating_sub(memory.usage_bytes) >= 2 << 30);
        println!(
            "CDP cosine (centered={centered}): {rows} distances, {} raw gradients, detached targets/mean pass F64 reference",
            rows * WIDTH
        );
    }
}

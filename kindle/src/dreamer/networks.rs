//! Reusable graph pieces for the DreamerV3 model.

use meganeura::{Graph, graph::NodeId, nn};

use super::config::{DreamerConfig, ObservationKind};
use crate::vision::{OBSERVATION_CHANNELS, OBSERVATION_GRID};

pub(crate) const DREAMER_NORM_EPSILON: f32 = 1e-4;

pub(crate) mod rgb;

pub(crate) fn concat_columns(
    graph: &mut Graph,
    left: NodeId,
    right: NodeId,
    batch: usize,
    left_dim: usize,
    right_dim: usize,
) -> NodeId {
    let left = graph.reshape(left, &[batch * left_dim]);
    let right = graph.reshape(right, &[batch * right_dim]);
    let joined = graph.concat(
        left,
        right,
        batch as u32,
        left_dim as u32,
        right_dim as u32,
        1,
    );
    graph.reshape(joined, &[batch, left_dim + right_dim])
}

pub(crate) fn slice_columns(
    graph: &mut Graph,
    input: NodeId,
    batch: usize,
    total: usize,
    start: usize,
    length: usize,
) -> NodeId {
    assert!(length > 0 && start + length <= total);
    if start == 0 && length == total {
        return graph.reshape(input, &[batch, length]);
    }
    let input = graph.reshape(input, &[batch * total]);
    let suffix = if start == 0 {
        input
    } else {
        graph.split_b(input, batch as u32, start as u32, (total - start) as u32, 1)
    };
    let remaining = total - start;
    let result = if length == remaining {
        suffix
    } else {
        graph.split_a(
            suffix,
            batch as u32,
            length as u32,
            (remaining - length) as u32,
            1,
        )
    };
    graph.reshape(result, &[batch, length])
}

fn repeat_columns(
    graph: &mut Graph,
    input: NodeId,
    batch: usize,
    width: usize,
    copies: usize,
) -> NodeId {
    assert!(copies > 0);
    if copies == 1 {
        return input;
    }
    let half = repeat_columns(graph, input, batch, width, copies / 2);
    let repeated = concat_columns(
        graph,
        half,
        half,
        batch,
        width * (copies / 2),
        width * (copies / 2),
    );
    if copies % 2 == 1 {
        concat_columns(graph, repeated, input, batch, width * (copies - 1), width)
    } else {
        repeated
    }
}

pub(crate) fn repeat_rows(graph: &mut Graph, input: NodeId, repeats: usize) -> NodeId {
    let shape = graph.node(input).ty.shape.clone();
    let input = graph.reshape(input, &[shape[0] * shape[1], 1]);
    let input = graph.broadcast_inner(input, repeats);
    let input = graph.reshape(input, &[shape[0], shape[1], repeats]);
    let input = graph.transpose(input);
    graph.reshape(input, &[shape[0] * repeats, shape[1]])
}

fn grouped_rssm_input(
    graph: &mut Graph,
    deter: NodeId,
    shared: NodeId,
    batch: usize,
    blocks: usize,
) -> NodeId {
    let deter_width = graph.node(deter).ty.shape[1];
    let shared_width = graph.node(shared).ty.shape[1];
    let block_deter = deter_width / blocks;
    let repeated = repeat_columns(graph, shared, batch, shared_width, blocks);
    let repeated = graph.reshape(repeated, &[batch * blocks, shared_width]);
    let deter = graph.reshape(deter, &[batch * blocks, block_deter]);
    let grouped = concat_columns(
        graph,
        deter,
        repeated,
        batch * blocks,
        block_deter,
        shared_width,
    );
    graph.reshape(grouped, &[batch, deter_width + blocks * shared_width])
}

fn grouped_gru_update(
    graph: &mut Graph,
    deter: NodeId,
    gates: NodeId,
    batch: usize,
    blocks: usize,
    multi_timescale: bool,
) -> NodeId {
    let deter_width = graph.node(deter).ty.shape[1];
    let block_deter = deter_width / blocks;
    let rows = batch * blocks;
    let gates = graph.reshape(gates, &[rows, 3 * block_deter]);
    let reset = slice_columns(graph, gates, rows, 3 * block_deter, 0, block_deter);
    let candidate = slice_columns(
        graph,
        gates,
        rows,
        3 * block_deter,
        block_deter,
        block_deter,
    );
    let update = slice_columns(
        graph,
        gates,
        rows,
        3 * block_deter,
        2 * block_deter,
        block_deter,
    );
    let reset = graph.sigmoid(reset);
    let candidate = graph.mul(reset, candidate);
    let candidate = graph.tanh(candidate);
    let update_bias = if multi_timescale && blocks > 1 {
        // Chrono-spaced update gate biases from -1.0 (fast, ~2-step half-life)
        // down to -4.5 (slow, ~63-step half-life) across RSSM blocks so cues
        // survive horizons longer than truncated BPTT without extra parameters.
        let mut bias = Vec::with_capacity(batch * deter_width);
        for _ in 0..batch {
            for b in 0..blocks {
                let frac = b as f32 / (blocks - 1) as f32;
                let value = -1.0 - 3.5 * frac;
                bias.extend(std::iter::repeat_n(value, block_deter));
            }
        }
        graph.constant(bias, &[rows, block_deter])
    } else {
        graph.constant(vec![-1.0; batch * deter_width], &[rows, block_deter])
    };
    let update = graph.add(update, update_bias);
    let update = graph.sigmoid(update);
    let updated = graph.mul(update, candidate);
    let ones = graph.constant(vec![1.0; batch * deter_width], &[rows, block_deter]);
    let negative_update = graph.neg(update);
    let keep = graph.add(ones, negative_update);
    let deter = graph.reshape(deter, &[rows, block_deter]);
    let kept = graph.mul(keep, deter);
    let result = graph.add(updated, kept);
    graph.reshape(result, &[batch, deter_width])
}

pub(crate) fn scale(graph: &mut Graph, value: NodeId, coefficient: f32) -> NodeId {
    let coefficient = graph.scalar(coefficient);
    graph.mul(value, coefficient)
}

pub(crate) fn sum(graph: &mut Graph, values: &[NodeId]) -> NodeId {
    assert!(!values.is_empty());
    let mut result = values[0];
    for value in &values[1..] {
        result = graph.add(result, *value);
    }
    result
}

pub(crate) fn weighted_cross_entropy(
    graph: &mut Graph,
    logits: NodeId,
    target: NodeId,
    weight: NodeId,
) -> NodeId {
    let log_probability = graph.log_softmax(logits);
    let product = graph.mul(target, log_probability);
    let per_row = graph.sum_inner(product);
    let per_row = graph.neg(per_row);
    let weighted = graph.mul(per_row, weight);
    graph.mean_all(weighted)
}

// Upstream `nn.Norm("rms")` applies a learned scale but no shift. Its `shift`
// option is only read by the layer-normalization branch.
pub(crate) struct LinearNorm {
    linear: nn::Linear,
    norm: nn::RmsNorm,
}

impl LinearNorm {
    pub(crate) fn new(graph: &mut Graph, name: &str, input: usize, output: usize) -> Self {
        Self {
            linear: nn::Linear::new(graph, name, input, output),
            norm: nn::RmsNorm::new(
                graph,
                &format!("{name}.norm.weight"),
                output,
                DREAMER_NORM_EPSILON,
            ),
        }
    }

    pub(crate) fn forward(&self, graph: &mut Graph, input: NodeId) -> NodeId {
        let value = self.linear.forward(graph, input);
        let value = self.norm.forward(graph, value);
        graph.silu(value)
    }

    /// Evaluate with fixed parameters while retaining gradients with respect
    /// to the input. This lets the replay critic shape the RSSM state without
    /// giving two independent optimizers ownership of critic parameters.
    fn forward_frozen(&self, graph: &mut Graph, input: NodeId) -> NodeId {
        let weight = graph.stop_gradient(self.linear.weight);
        let value = graph.matmul(input, weight);
        let value = if let Some(bias) = self.linear.bias {
            let bias = graph.stop_gradient(bias);
            graph.bias_add(value, bias)
        } else {
            value
        };
        let norm_weight = graph.stop_gradient(self.norm.weight);
        let value = graph.rms_norm(value, norm_weight, self.norm.eps);
        graph.silu(value)
    }
}

/// D3 BlockLinear expressed with one grouped weight and bias parameter.
/// Grouped products preserve upstream's parameter leaves for initialization,
/// AGC, and checkpointing; batch-one keeps the serial GEMV path.
struct BlockLinear {
    weight: NodeId,
    bias: NodeId,
    blocks: usize,
    input_per_block: usize,
    output_per_block: usize,
}

impl BlockLinear {
    fn new(
        graph: &mut Graph,
        name: &str,
        blocks: usize,
        input_per_block: usize,
        output_per_block: usize,
    ) -> Self {
        Self {
            weight: graph.parameter(
                &format!("{name}.weight"),
                &[blocks, input_per_block, output_per_block],
            ),
            bias: graph.parameter(&format!("{name}.bias"), &[blocks * output_per_block]),
            blocks,
            input_per_block,
            output_per_block,
        }
    }

    fn forward(&self, graph: &mut Graph, input: NodeId, batch: usize) -> NodeId {
        // Replay batch width also multiplies the number of imagined starts.
        // Do not silently return to sliced graphs when that width increases.
        if batch > 1 {
            assert_eq!(
                graph.node(input).ty.shape,
                [batch, self.blocks * self.input_per_block]
            );
            let value = graph.block_matmul(input, self.weight);
            return graph.bias_add(value, self.bias);
        }
        self.forward_serial(graph, input, batch)
    }

    fn forward_serial(&self, graph: &mut Graph, input: NodeId, batch: usize) -> NodeId {
        let total_input = self.input_per_block * self.blocks;
        let weight_size = self.input_per_block * self.output_per_block;
        let mut outputs = Vec::with_capacity(self.blocks);
        for block in 0..self.blocks {
            let block_input = slice_columns(
                graph,
                input,
                batch,
                total_input,
                block * self.input_per_block,
                self.input_per_block,
            );
            let weight = slice_columns(
                graph,
                self.weight,
                1,
                self.blocks * weight_size,
                block * weight_size,
                weight_size,
            );
            let weight = graph.reshape(weight, &[self.input_per_block, self.output_per_block]);
            let value = graph.matmul(block_input, weight);
            let bias = slice_columns(
                graph,
                self.bias,
                1,
                self.blocks * self.output_per_block,
                block * self.output_per_block,
                self.output_per_block,
            );
            let bias = graph.reshape(bias, &[self.output_per_block]);
            outputs.push(graph.bias_add(value, bias));
        }
        let mut joined = outputs[0];
        let mut width = self.output_per_block;
        for output in &outputs[1..] {
            joined = concat_columns(graph, joined, *output, batch, width, self.output_per_block);
            width += self.output_per_block;
        }
        joined
    }
}

pub(crate) struct RssmCore {
    deter_input: LinearNorm,
    stoch_input: LinearNorm,
    action_input: LinearNorm,
    hidden: BlockLinear,
    hidden_norm: nn::RmsNorm,
    gru: BlockLinear,
    deter: usize,
    hidden_width: usize,
    stoch_width: usize,
    action_count: usize,
    blocks: usize,
    multi_timescale: bool,
}

impl RssmCore {
    pub(crate) fn new(graph: &mut Graph, config: &DreamerConfig) -> Self {
        let size = config.network();
        let block_deter = size.deter / size.blocks;
        let block_input = block_deter + 3 * size.hidden;
        Self {
            deter_input: LinearNorm::new(
                graph,
                "world.dynamics.core.dynin0",
                size.deter,
                size.hidden,
            ),
            stoch_input: LinearNorm::new(
                graph,
                "world.dynamics.core.dynin1",
                size.stoch * size.classes,
                size.hidden,
            ),
            action_input: LinearNorm::new(
                graph,
                "world.dynamics.core.dynin2",
                config.action_count,
                size.hidden,
            ),
            hidden: BlockLinear::new(
                graph,
                "world.dynamics.core.dynhid0",
                size.blocks,
                block_input,
                block_deter,
            ),
            hidden_norm: nn::RmsNorm::new(
                graph,
                "world.dynamics.core.dynhid0.norm.weight",
                size.deter,
                DREAMER_NORM_EPSILON,
            ),
            gru: BlockLinear::new(
                graph,
                "world.dynamics.core.dyngru",
                size.blocks,
                block_deter,
                3 * block_deter,
            ),
            deter: size.deter,
            hidden_width: size.hidden,
            stoch_width: size.stoch * size.classes,
            action_count: config.action_count,
            blocks: size.blocks,
            multi_timescale: config.multi_timescale_gru,
        }
    }

    pub(crate) fn forward(
        &self,
        graph: &mut Graph,
        deter: NodeId,
        stoch: NodeId,
        action: NodeId,
        batch: usize,
    ) -> NodeId {
        let stoch = graph.reshape(stoch, &[batch, self.stoch_width]);
        let x0 = self.deter_input.forward(graph, deter);
        let x1 = self.stoch_input.forward(graph, stoch);
        let x2 = self.action_input.forward(graph, action);
        let shared = concat_columns(graph, x0, x1, batch, self.hidden_width, self.hidden_width);
        let shared = concat_columns(
            graph,
            shared,
            x2,
            batch,
            2 * self.hidden_width,
            self.hidden_width,
        );

        let input = grouped_rssm_input(graph, deter, shared, batch, self.blocks);
        let hidden = self.hidden.forward(graph, input, batch);
        let hidden = self.hidden_norm.forward(graph, hidden);
        let hidden = graph.silu(hidden);
        let gates = self.gru.forward(graph, hidden, batch);

        // BlockLinear's [batch, block, reset/candidate/update, lane] layout
        // becomes a larger row axis, without copying individual block slices.
        let result = grouped_gru_update(
            graph,
            deter,
            gates,
            batch,
            self.blocks,
            self.multi_timescale,
        );
        debug_assert_eq!(graph.node(result).ty.shape[1], self.deter);
        debug_assert_eq!(self.action_count, config_action_width(graph, action));
        result
    }
}

fn config_action_width(graph: &Graph, action: NodeId) -> usize {
    graph.node(action).ty.shape[1]
}

pub(crate) struct Prior {
    layer0: LinearNorm,
    layer1: LinearNorm,
    output: nn::Linear,
    stoch: usize,
    classes: usize,
}

impl Prior {
    pub(crate) fn new(graph: &mut Graph, config: &DreamerConfig) -> Self {
        let size = config.network();
        Self {
            layer0: LinearNorm::new(graph, "world.dynamics.prior0", size.deter, size.hidden),
            layer1: LinearNorm::new(graph, "world.dynamics.prior1", size.hidden, size.hidden),
            output: nn::Linear::new(
                graph,
                "world.dynamics.priorlogit",
                size.hidden,
                size.stoch * config.latent_parameter_classes(),
            ),
            stoch: size.stoch,
            classes: config.latent_parameter_classes(),
        }
    }

    pub(crate) fn forward(&self, graph: &mut Graph, deter: NodeId, batch: usize) -> NodeId {
        let value = self.layer0.forward(graph, deter);
        let value = self.layer1.forward(graph, value);
        let logits = self.output.forward(graph, value);
        graph.reshape(logits, &[batch * self.stoch, self.classes])
    }
}

pub(crate) enum ObservationEncoder {
    Features(FeatureEncoder),
    Rgb(rgb::Encoder),
}

impl ObservationEncoder {
    pub(crate) fn new(graph: &mut Graph, config: &DreamerConfig) -> Self {
        match config.observation_kind {
            ObservationKind::Features => Self::Features(FeatureEncoder::new(graph, config)),
            ObservationKind::Rgb { .. } => Self::Rgb(rgb::Encoder::new(graph, config)),
        }
    }

    pub(crate) fn output_dim(&self) -> usize {
        match self {
            Self::Features(encoder) => encoder.output_dim(),
            Self::Rgb(encoder) => encoder.output_dim(),
        }
    }

    pub(crate) fn forward(&self, graph: &mut Graph, observation: NodeId, batch: usize) -> NodeId {
        match self {
            Self::Features(encoder) => encoder.forward(graph, observation, batch),
            Self::Rgb(encoder) => encoder.forward(graph, observation, batch),
        }
    }
}

pub(crate) struct FeatureEncoder {
    patch0: LinearNorm,
    patch1: LinearNorm,
    depth: usize,
}

impl FeatureEncoder {
    pub(crate) fn new(graph: &mut Graph, config: &DreamerConfig) -> Self {
        let depth = config.network().vision_depth;
        Self {
            patch0: LinearNorm::new(
                graph,
                "world.representation.encoder.patch0",
                OBSERVATION_CHANNELS,
                depth,
            ),
            patch1: LinearNorm::new(graph, "world.representation.encoder.patch1", depth, depth),
            depth,
        }
    }

    pub(crate) fn output_dim(&self) -> usize {
        OBSERVATION_GRID * OBSERVATION_GRID * self.depth
    }

    pub(crate) fn forward(&self, graph: &mut Graph, observation: NodeId, batch: usize) -> NodeId {
        let patches = OBSERVATION_GRID * OBSERVATION_GRID;
        let observation = graph.reshape(observation, &[batch * patches, OBSERVATION_CHANNELS]);
        let value = self.patch0.forward(graph, observation);
        let value = self.patch1.forward(graph, value);
        graph.reshape(value, &[batch, self.output_dim()])
    }
}

/// Learned cross-attention pooler over RGB spatial tokens `[batch, tokens, C]`
/// producing `[batch, queries * C]` so higher-resolution encoders (`96x96`,
/// `128x128`) keep a bounded posterior MLP without dropping dense spatial CDP.
pub(crate) struct SpatialAttentionPool {
    pos_embed: NodeId,
    queries: NodeId,
    key_proj: nn::Linear,
    key_norm: nn::RmsNorm,
    val_proj: nn::Linear,
    tokens: usize,
    queries_count: usize,
    channels: usize,
}

impl SpatialAttentionPool {
    pub(crate) fn new(
        graph: &mut Graph,
        prefix: &str,
        tokens: usize,
        queries_count: usize,
        channels: usize,
    ) -> Self {
        Self {
            pos_embed: graph.parameter(&format!("{prefix}.pos_embed"), &[tokens, channels]),
            queries: graph.parameter(&format!("{prefix}.queries"), &[queries_count, channels]),
            key_proj: nn::Linear::new(graph, &format!("{prefix}.key"), channels, channels),
            key_norm: nn::RmsNorm::new(
                graph,
                &format!("{prefix}.key.norm.weight"),
                channels,
                DREAMER_NORM_EPSILON,
            ),
            val_proj: nn::Linear::new(graph, &format!("{prefix}.val"), channels, channels),
            tokens,
            queries_count,
            channels,
        }
    }

    pub(crate) fn output_dim(&self) -> usize {
        self.queries_count * self.channels
    }

    pub(crate) fn forward(&self, graph: &mut Graph, encoded: NodeId, batch: usize) -> NodeId {
        let width = self.tokens * self.channels;
        let pos_flat = graph.reshape(self.pos_embed, &[width]);
        let x = graph.bias_add(encoded, pos_flat);
        let x_flat = graph.reshape(x, &[batch * self.tokens, self.channels]);
        let k = self.key_proj.forward(graph, x_flat);
        let k = self.key_norm.forward(graph, k);
        let v = self.val_proj.forward(graph, x_flat);
        let v = graph.reshape(v, &[batch, self.tokens, self.channels]);
        // `[batch * tokens, C] x [Q, C]^T -> [batch * tokens, Q]`
        let scores = graph.matmul_bt(k, self.queries);
        let scores = graph.reshape(scores, &[batch, self.tokens, self.queries_count]);
        let scores = graph.transpose(scores);
        let scores = graph.scale(scores, (self.channels as f32).sqrt().recip());
        let scores = graph.reshape(scores, &[batch * self.queries_count, self.tokens]);
        let attn = graph.softmax(scores);
        let attn = graph.reshape(attn, &[batch, self.queries_count, self.tokens]);
        let pooled = graph.batch_matmul(attn, v);
        graph.reshape(pooled, &[batch, self.output_dim()])
    }
}

/// Shared per-token 1x1 channel projection `[batch, tokens, C] -> [batch, tokens * proj]`
/// that keeps exact `(y, x)` spatial slots intact (zero global-average dilution
/// of small objects) while bounding posterior width at higher resolutions.
pub(crate) struct SpatialTokenProjector {
    proj: LinearNorm,
    tokens: usize,
    in_channels: usize,
    out_channels: usize,
}

impl SpatialTokenProjector {
    pub(crate) fn new(
        graph: &mut Graph,
        prefix: &str,
        tokens: usize,
        in_channels: usize,
        out_channels: usize,
    ) -> Self {
        Self {
            proj: LinearNorm::new(graph, prefix, in_channels, out_channels),
            tokens,
            in_channels,
            out_channels,
        }
    }

    pub(crate) fn output_dim(&self) -> usize {
        self.tokens * self.out_channels
    }

    pub(crate) fn forward(&self, graph: &mut Graph, encoded: NodeId, batch: usize) -> NodeId {
        let flat = graph.reshape(encoded, &[batch * self.tokens, self.in_channels]);
        let projected = self.proj.forward(graph, flat);
        graph.reshape(projected, &[batch, self.output_dim()])
    }
}

pub(crate) enum SpatialReducer {
    Attention(SpatialAttentionPool),
    TokenProjector(SpatialTokenProjector),
}

impl SpatialReducer {
    fn output_dim(&self) -> usize {
        match self {
            Self::Attention(pool) => pool.output_dim(),
            Self::TokenProjector(proj) => proj.output_dim(),
        }
    }

    fn forward(&self, graph: &mut Graph, encoded: NodeId, batch: usize) -> NodeId {
        match self {
            Self::Attention(pool) => pool.forward(graph, encoded, batch),
            Self::TokenProjector(proj) => proj.forward(graph, encoded, batch),
        }
    }
}

pub(crate) const EPISODIC_SUMMARY_DIM: usize = 48;
pub(crate) const EPISODIC_QUERIES: usize = 4;
pub(crate) const EPISODIC_KEY_DIM: usize = 32;
pub(crate) const EPISODIC_READOUT_DIM: usize = EPISODIC_QUERIES * EPISODIC_KEY_DIM;

/// O(1)-hop causal episodic key-value attention over past episode visual
/// summaries `[batch, slots + 1, 48]` (where slot `slots` is a dedicated zero
/// null slot with bias `0.0`), conditioned on the latent state `[deter, stoch]`.
pub(crate) struct EpisodicMemory {
    query_proj: nn::Linear,
    query_norm: nn::RmsNorm,
    key_proj: nn::Linear,
    key_norm: nn::RmsNorm,
    val_weight: NodeId,
    slot_bias: NodeId,
    out_norm: nn::RmsNorm,
    slots_with_null: usize,
    query_in_dim: usize,
}

impl EpisodicMemory {
    pub(crate) fn new(graph: &mut Graph, prefix: &str, slots: usize, query_in_dim: usize) -> Self {
        let slots_with_null = slots + 1;
        Self {
            query_proj: nn::Linear::new(
                graph,
                &format!("{prefix}.query"),
                query_in_dim,
                EPISODIC_QUERIES * EPISODIC_KEY_DIM,
            ),
            query_norm: nn::RmsNorm::new(
                graph,
                &format!("{prefix}.query.norm.weight"),
                EPISODIC_KEY_DIM,
                DREAMER_NORM_EPSILON,
            ),
            key_proj: nn::Linear::new(
                graph,
                &format!("{prefix}.key"),
                EPISODIC_SUMMARY_DIM,
                EPISODIC_KEY_DIM,
            ),
            key_norm: nn::RmsNorm::new(
                graph,
                &format!("{prefix}.key.norm.weight"),
                EPISODIC_KEY_DIM,
                DREAMER_NORM_EPSILON,
            ),
            val_weight: graph.parameter(
                &format!("{prefix}.val.weight"),
                &[EPISODIC_SUMMARY_DIM, EPISODIC_KEY_DIM],
            ),
            slot_bias: graph.parameter(
                &format!("{prefix}.slot_bias"),
                &[EPISODIC_QUERIES, slots_with_null],
            ),
            out_norm: nn::RmsNorm::new(
                graph,
                &format!("{prefix}.out.norm.weight"),
                EPISODIC_READOUT_DIM,
                DREAMER_NORM_EPSILON,
            ),
            slots_with_null,
            query_in_dim,
        }
    }

    pub(crate) fn forward(
        &self,
        graph: &mut Graph,
        query_context: NodeId,
        memory: NodeId,
        memory_bias: NodeId,
        batch: usize,
    ) -> NodeId {
        debug_assert_eq!(
            graph.node(query_context).ty.shape,
            [batch, self.query_in_dim]
        );
        let s = self.slots_with_null;
        let q = self.query_proj.forward(graph, query_context);
        let q = graph.reshape(q, &[batch * EPISODIC_QUERIES, EPISODIC_KEY_DIM]);
        let q = self.query_norm.forward(graph, q);
        let q = graph.reshape(q, &[batch, EPISODIC_QUERIES, EPISODIC_KEY_DIM]);

        let mem_flat = graph.reshape(memory, &[batch * s, EPISODIC_SUMMARY_DIM]);
        let k = self.key_proj.forward(graph, mem_flat);
        let k = self.key_norm.forward(graph, k);
        let k = graph.reshape(k, &[batch, s, EPISODIC_KEY_DIM]);
        // Bias-free value projection keeps the zero null slot at exact zero.
        let v = graph.matmul(mem_flat, self.val_weight);
        let v = graph.reshape(v, &[batch, s, EPISODIC_KEY_DIM]);

        // `[B, Q, D] x [B, S, D]^T -> [B, Q, S]`
        let scores = graph.batch_matmul_bt(q, k);
        let scores = graph.scale(scores, (EPISODIC_KEY_DIM as f32).sqrt().recip());
        let scores = graph.reshape(scores, &[batch, EPISODIC_QUERIES * s]);
        let slot_bias = graph.reshape(self.slot_bias, &[EPISODIC_QUERIES * s]);
        let scores = graph.bias_add(scores, slot_bias);
        let scores = graph.reshape(scores, &[batch, EPISODIC_QUERIES, s]);
        let bias = graph.reshape(memory_bias, &[batch * s, 1]);
        let bias = graph.broadcast_inner(bias, EPISODIC_QUERIES);
        let bias = graph.reshape(bias, &[batch, s, EPISODIC_QUERIES]);
        let bias = graph.transpose(bias);
        let scores = graph.add(scores, bias);
        let scores = graph.reshape(scores, &[batch * EPISODIC_QUERIES, s]);
        let attn = graph.softmax(scores);
        let attn = graph.reshape(attn, &[batch, EPISODIC_QUERIES, s]);
        let readout = graph.batch_matmul(attn, v);
        let readout = graph.reshape(readout, &[batch, EPISODIC_READOUT_DIM]);
        self.out_norm.forward(graph, readout)
    }
}

pub(crate) fn augment_decision_state(
    graph: &mut Graph,
    memory: Option<&EpisodicMemory>,
    state: NodeId,
    episodic: Option<(NodeId, NodeId)>,
    batch: usize,
    feature_dim: usize,
) -> NodeId {
    match (memory, episodic) {
        (Some(memory), Some((mem_slots, mem_bias))) => {
            let readout = memory.forward(graph, state, mem_slots, mem_bias, batch);
            concat_columns(
                graph,
                state,
                readout,
                batch,
                feature_dim,
                EPISODIC_READOUT_DIM,
            )
        }
        (None, None) => state,
        _ => panic!("episodic memory inputs must match config.episodic_memory_slots"),
    }
}

pub(crate) struct Posterior {
    reducer: Option<SpatialReducer>,
    hidden: LinearNorm,
    output: nn::Linear,
    encoded_dim: usize,
    deter: usize,
    stoch: usize,
    classes: usize,
}

impl Posterior {
    pub(crate) fn new(graph: &mut Graph, config: &DreamerConfig, encoded_dim: usize) -> Self {
        let size = config.network();
        let reducer = if config.observation_kind.is_rgb() {
            if let Some(queries) = config.rgb_attention_pool_queries {
                Some(SpatialReducer::Attention(SpatialAttentionPool::new(
                    graph,
                    "world.representation.posterior.pool",
                    config.rgb_spatial_tokens(),
                    queries,
                    config.rgb_encoded_channels(),
                )))
            } else {
                config.rgb_token_proj_channels.map(|proj| {
                    SpatialReducer::TokenProjector(SpatialTokenProjector::new(
                        graph,
                        "world.representation.posterior.token_proj",
                        config.rgb_spatial_tokens(),
                        config.rgb_encoded_channels(),
                        proj,
                    ))
                })
            }
        } else {
            None
        };
        let posterior_in_dim = reducer
            .as_ref()
            .map_or(encoded_dim, SpatialReducer::output_dim);
        debug_assert_eq!(posterior_in_dim, config.posterior_encoded_dim());
        Self {
            reducer,
            hidden: LinearNorm::new(
                graph,
                "world.representation.posterior.obs0",
                size.deter + posterior_in_dim,
                size.hidden,
            ),
            output: nn::Linear::new(
                graph,
                "world.representation.posterior.obslogit",
                size.hidden,
                size.stoch * config.latent_parameter_classes(),
            ),
            encoded_dim: posterior_in_dim,
            deter: size.deter,
            stoch: size.stoch,
            classes: config.latent_parameter_classes(),
        }
    }

    pub(crate) fn forward(
        &self,
        graph: &mut Graph,
        deter: NodeId,
        encoded: NodeId,
        batch: usize,
    ) -> NodeId {
        let pooled = match &self.reducer {
            Some(reducer) => reducer.forward(graph, encoded, batch),
            None => encoded,
        };
        let value = concat_columns(graph, deter, pooled, batch, self.deter, self.encoded_dim);
        let value = self.hidden.forward(graph, value);
        let logits = self.output.forward(graph, value);
        graph.reshape(logits, &[batch * self.stoch, self.classes])
    }
}

pub(crate) struct Representation {
    pub(crate) encoder: ObservationEncoder,
    pub(crate) posterior: Posterior,
}

impl Representation {
    pub(crate) fn new(graph: &mut Graph, config: &DreamerConfig) -> Self {
        let encoder = ObservationEncoder::new(graph, config);
        let posterior = Posterior::new(graph, config, encoder.output_dim());
        Self { encoder, posterior }
    }
}

pub(crate) fn mixed_probabilities(
    graph: &mut Graph,
    logits: NodeId,
    rows: usize,
    classes: usize,
    unimix: f32,
) -> NodeId {
    let probabilities = graph.softmax(logits);
    if unimix == 0.0 {
        return probabilities;
    }
    let retained = graph.constant(vec![1.0 - unimix; rows * classes], &[rows, classes]);
    let probabilities = graph.mul(probabilities, retained);
    let uniform = graph.constant(
        vec![unimix / classes as f32; rows * classes],
        &[rows, classes],
    );
    graph.add(probabilities, uniform)
}

pub(crate) fn mixed_log_probabilities(
    graph: &mut Graph,
    logits: NodeId,
    rows: usize,
    classes: usize,
    unimix: f32,
) -> NodeId {
    if unimix == 0.0 {
        graph.log_softmax(logits)
    } else {
        let probabilities = mixed_probabilities(graph, logits, rows, classes, unimix);
        graph.log(probabilities)
    }
}

/// Hard categorical sample with supplied uniform draws and first-maximum ties.
pub(crate) fn gumbel_sample(
    graph: &mut Graph,
    logits: NodeId,
    uniforms: NodeId,
    rows: usize,
    classes: usize,
    unimix: f32,
) -> NodeId {
    let log_probabilities = mixed_log_probabilities(graph, logits, rows, classes, unimix);
    let uniforms = graph.clamp(uniforms, f32::MIN_POSITIVE, 1.0 - f32::EPSILON);
    let log_uniforms = graph.log(uniforms);
    let negative_log_uniforms = graph.neg(log_uniforms);
    let log_negative_log_uniforms = graph.log(negative_log_uniforms);
    let noise = graph.neg(log_negative_log_uniforms);
    let perturbed = graph.add(log_probabilities, noise);
    graph.argmax_one_hot(perturbed)
}

pub(crate) fn straight_through_sample(
    graph: &mut Graph,
    hard_sample: NodeId,
    probabilities: NodeId,
) -> NodeId {
    let detached = graph.stop_gradient(probabilities);
    let negative = graph.neg(detached);
    let correction = graph.add(probabilities, negative);
    graph.add(hard_sample, correction)
}

pub(crate) struct KlLoss {
    pub(crate) loss: NodeId,
    pub(crate) raw: NodeId,
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn categorical_kl(
    graph: &mut Graph,
    posterior_logits: NodeId,
    prior_logits: NodeId,
    batch: usize,
    stoch: usize,
    classes: usize,
    unimix: f32,
    stop_posterior: bool,
    stop_prior: bool,
    free_nats: f32,
) -> KlLoss {
    let posterior_logits = if stop_posterior {
        graph.stop_gradient(posterior_logits)
    } else {
        posterior_logits
    };
    let prior_logits = if stop_prior {
        graph.stop_gradient(prior_logits)
    } else {
        prior_logits
    };
    let rows = batch * stoch;
    let (posterior, posterior_log, prior_log) = if unimix == 0.0 {
        // Use log_softmax directly so saturated logits never produce 0 * -inf = NaN.
        let posterior_log = graph.log_softmax(posterior_logits);
        let posterior = graph.exp(posterior_log);
        let prior_log = graph.log_softmax(prior_logits);
        (posterior, posterior_log, prior_log)
    } else {
        let posterior = mixed_probabilities(graph, posterior_logits, rows, classes, unimix);
        let prior = mixed_probabilities(graph, prior_logits, rows, classes, unimix);
        (posterior, graph.log(posterior), graph.log(prior))
    };
    let negative_prior = graph.neg(prior_log);
    let log_ratio = graph.add(posterior_log, negative_prior);
    let elements = graph.mul(posterior, log_ratio);
    let per_variable = graph.sum_inner(elements);
    let per_variable = graph.reshape(per_variable, &[batch, stoch]);
    let per_state = graph.sum_inner(per_variable);
    let raw = graph.mean_all(per_state);
    let loss = if free_nats == 0.0 {
        raw
    } else {
        let negative_floor = graph.constant(vec![-free_nats; batch], &[batch, 1]);
        let excess = graph.add(per_state, negative_floor);
        let excess = graph.relu(excess);
        let floor = graph.constant(vec![free_nats; batch], &[batch, 1]);
        let clamped = graph.add(excess, floor);
        graph.mean_all(clamped)
    };
    KlLoss { loss, raw }
}

pub(crate) fn feature(
    graph: &mut Graph,
    deter: NodeId,
    stoch: NodeId,
    batch: usize,
    config: &DreamerConfig,
) -> NodeId {
    let size = config.network();
    let stoch = graph.reshape(stoch, &[batch, size.stoch * size.classes]);
    concat_columns(
        graph,
        deter,
        stoch,
        batch,
        size.deter,
        size.stoch * size.classes,
    )
}

pub(crate) struct MlpHead {
    layers: Vec<LinearNorm>,
    output: nn::Linear,
}

impl MlpHead {
    pub(crate) fn new(
        graph: &mut Graph,
        name: &str,
        input: usize,
        units: usize,
        layers: usize,
        output: usize,
    ) -> Self {
        let mut network = Vec::with_capacity(layers);
        let mut width = input;
        for layer in 0..layers {
            network.push(LinearNorm::new(
                graph,
                &format!("{name}.layer{layer}"),
                width,
                units,
            ));
            width = units;
        }
        Self {
            layers: network,
            output: nn::Linear::new(graph, &format!("{name}.out"), width, output),
        }
    }

    pub(crate) fn forward(&self, graph: &mut Graph, input: NodeId) -> NodeId {
        let mut value = input;
        for layer in &self.layers {
            value = layer.forward(graph, value);
        }
        self.output.forward(graph, value)
    }

    fn all_action_hidden(&self, graph: &mut Graph, state: NodeId, actions: usize) -> NodeId {
        let shape = graph.node(state).ty.shape.clone();
        let (rows, features) = (shape[0], shape[1]);
        let first = &self.layers[0];
        let units = graph.node(first.linear.weight).ty.shape[1];
        assert!(actions > 0);
        assert_eq!(
            graph.node(first.linear.weight).ty.shape,
            [features + actions, units]
        );
        let total = (features + actions) * units;
        let state_weight = slice_columns(graph, first.linear.weight, 1, total, 0, features * units);
        let state_weight = graph.reshape(state_weight, &[features, units]);
        let action_weight = slice_columns(
            graph,
            first.linear.weight,
            1,
            total,
            features * units,
            actions * units,
        );
        let action_weight = graph.reshape(action_weight, &[actions * units]);
        let projected = graph.matmul(state, state_weight);
        let expanded = repeat_rows(graph, projected, actions);
        let expanded = graph.reshape(expanded, &[rows, actions * units]);
        let value = graph.bias_add(expanded, action_weight);
        let mut value = graph.reshape(value, &[rows * actions, units]);
        if let Some(bias) = first.linear.bias {
            value = graph.bias_add(value, bias);
        }
        let value = first.norm.forward(graph, value);
        let mut value = graph.silu(value);
        for layer in &self.layers[1..] {
            value = layer.forward(graph, value);
        }
        value
    }

    /// Center in the smaller hidden space, then project only the selected
    /// action's effect. The final affine bias cancels. Actions must be one-hot
    /// (including NOOP) or all zero for reset rows, as in Dreamer's replay/policy.
    pub(crate) fn action_effect(
        &self,
        graph: &mut Graph,
        state: NodeId,
        action: NodeId,
        actions: usize,
    ) -> NodeId {
        let rows = graph.node(state).ty.shape[0];
        let hidden = self.all_action_hidden(graph, state, actions);
        let units = graph.node(hidden).ty.shape[1];
        let hidden = graph.reshape(hidden, &[rows, actions, units]);
        let hidden = graph.transpose(hidden);
        let hidden = graph.reshape(hidden, &[rows * units, actions]);
        let weights = repeat_rows(graph, action, units);
        let selected = graph.mul(hidden, weights);
        let selected = graph.sum_inner(selected);
        let total = graph.sum_inner(hidden);
        let negative_mean = graph.scale(total, -1.0 / actions as f32);
        // A zero-action reset must have zero bonus, not minus the all-action mean.
        let mass = graph.sum_inner(action);
        let mass = repeat_rows(graph, mass, units);
        let negative_mean = graph.mul(negative_mean, mass);
        let centered = graph.add(selected, negative_mean);
        let centered = graph.reshape(centered, &[rows, units]);
        graph.matmul(centered, self.output.weight)
    }

    /// Forward pass with frozen weights and an input gradient.
    pub(crate) fn forward_frozen(&self, graph: &mut Graph, input: NodeId) -> NodeId {
        let mut value = input;
        for layer in &self.layers {
            value = layer.forward_frozen(graph, value);
        }
        let weight = graph.stop_gradient(self.output.weight);
        let value = graph.matmul(value, weight);
        if let Some(bias) = self.output.bias {
            let bias = graph.stop_gradient(bias);
            graph.bias_add(value, bias)
        } else {
            value
        }
    }
}

pub(crate) enum ObservationDecoder {
    Features(FeatureDecoder),
    Rgb(rgb::Decoder),
}

impl ObservationDecoder {
    pub(crate) fn new(
        graph: &mut Graph,
        config: &DreamerConfig,
        name: &str,
        input_dim: usize,
    ) -> Self {
        match config.observation_kind {
            ObservationKind::Features => {
                Self::Features(FeatureDecoder::new(graph, config, name, input_dim))
            }
            ObservationKind::Rgb { .. } => {
                Self::Rgb(rgb::Decoder::new(graph, config, name, input_dim))
            }
        }
    }

    pub(crate) fn forward(&self, graph: &mut Graph, input: NodeId, batch: usize) -> NodeId {
        match self {
            Self::Features(decoder) => decoder.forward(graph, input, batch),
            Self::Rgb(decoder) => decoder.forward(graph, input, batch),
        }
    }
}

pub(crate) struct FeatureDecoder {
    trunk: LinearNorm,
    spatial: nn::Linear,
    patch_norm: nn::RmsNorm,
    output: nn::Linear,
    depth: usize,
}

impl FeatureDecoder {
    pub(crate) fn new(
        graph: &mut Graph,
        config: &DreamerConfig,
        name: &str,
        input_dim: usize,
    ) -> Self {
        let size = config.network();
        let patches = OBSERVATION_GRID * OBSERVATION_GRID;
        let depth = config.observation_decoder_depth();
        Self {
            trunk: LinearNorm::new(graph, &format!("{name}.trunk"), input_dim, size.units),
            spatial: nn::Linear::new(
                graph,
                &format!("{name}.spatial"),
                size.units,
                patches * depth,
            ),
            patch_norm: nn::RmsNorm::new(
                graph,
                &format!("{name}.patch.norm.weight"),
                depth,
                DREAMER_NORM_EPSILON,
            ),
            output: nn::Linear::new(graph, &format!("{name}.out"), depth, OBSERVATION_CHANNELS),
            depth,
        }
    }

    pub(crate) fn forward(&self, graph: &mut Graph, input: NodeId, batch: usize) -> NodeId {
        let patches = OBSERVATION_GRID * OBSERVATION_GRID;
        let value = self.trunk.forward(graph, input);
        let value = self.spatial.forward(graph, value);
        let value = graph.reshape(value, &[batch * patches, self.depth]);
        let value = self.patch_norm.forward(graph, value);
        let value = graph.silu(value);
        self.output.forward(graph, value)
    }
}

#[cfg(test)]
mod layout_tests;

#[cfg(test)]
mod block_matmul_tests {
    use super::*;
    use meganeura::{Mode, SessionConfig, graph::Op};

    fn graph(
        batch: usize,
        input_width: usize,
        output_width: usize,
        grouped: bool,
        training: bool,
    ) -> Graph {
        let mut graph = Graph::new();
        let input = graph.parameter("probe.input", &[batch, 8 * input_width]);
        let block = BlockLinear::new(&mut graph, "probe.block", 8, input_width, output_width);
        let value = if grouped {
            block.forward(&mut graph, input, batch)
        } else {
            block.forward_serial(&mut graph, input, batch)
        };
        if training {
            let square = graph.mul(value, value);
            let mean = graph.mean_all(square);
            let loss = graph.scale(mean, -0.7);
            graph.set_outputs(vec![loss, value]);
        } else {
            graph.set_outputs(vec![value]);
        }
        graph
    }

    #[test]
    fn grouped_blocks_preserve_parameters_and_reduce_dispatches() {
        for batch in [2, 4, 6, 8, 16, 17, 64, 128, 256, 512] {
            for (input, output) in [(1024, 256), (256, 768), (256, 64), (64, 192)] {
                let candidate = graph(batch, input, output, true, false);
                let control = graph(batch, input, output, false, false);
                let parameters = |g: &Graph| {
                    g.nodes()
                        .iter()
                        .filter_map(|n| match &n.op {
                            Op::Parameter { name } => Some((name.clone(), n.ty.clone())),
                            _ => None,
                        })
                        .collect::<Vec<_>>()
                };
                assert_eq!(parameters(&candidate), parameters(&control));
                for (mode, candidate, control) in [
                    ("raw", &candidate, &control),
                    (
                        "optimized",
                        &meganeura::optimize::optimize(&candidate),
                        &meganeura::optimize::optimize(&control),
                    ),
                ] {
                    let candidate_plan = meganeura::compile::compile(candidate);
                    let control_plan = meganeura::compile::compile(control);
                    eprintln!(
                        "block graph {mode} rows={batch} groups=8 input={input} output={output}: dispatches {} -> {}",
                        control_plan.dispatches.len(),
                        candidate_plan.dispatches.len()
                    );
                    assert_eq!(candidate_plan.dispatches.len(), 2);
                    assert!(control_plan.dispatches.len() > candidate_plan.dispatches.len());
                }
                assert_eq!(
                    candidate
                        .nodes()
                        .iter()
                        .filter(|n| matches!(n.op, Op::BlockMatMul))
                        .count(),
                    1
                );
                assert_eq!(
                    control
                        .nodes()
                        .iter()
                        .filter(|n| matches!(n.op, Op::MatMul))
                        .count(),
                    8
                );
            }
        }
    }

    #[test]
    fn gemv_graph_remains_exact() {
        let candidate = graph(1, 5, 7, true, false);
        let control = graph(1, 5, 7, false, false);
        assert!(
            serde_json::to_vec(candidate.nodes()).unwrap()
                == serde_json::to_vec(control.nodes()).unwrap()
        );
        assert_eq!(candidate.outputs(), control.outputs());
    }

    #[test]
    fn block_training_keeps_all_parameter_gradients_full_precision() {
        let graph = graph(6, 5, 7, true, true);
        let differentiated = meganeura::autodiff::differentiate(&graph);
        let block_gradients = differentiated.nodes()[graph.nodes().len()..]
            .iter()
            .filter(|n| matches!(n.op, Op::BlockMatMulAT { .. } | Op::BlockMatMulBT))
            .collect::<Vec<_>>();
        assert_eq!(block_gradients.len(), 2);
        assert!(block_gradients.iter().all(|n| n.full_precision()));
        let (plan, _) = meganeura::compile_training_graph(&graph);
        assert_eq!(plan.param_grad_pairs.len(), 3);
    }

    #[test]
    #[ignore = "requires exclusive GPU; independent F64 reference at imagination batch sizes"]
    fn imagination_blocks_match_f64_forward() {
        use rand::{Rng, SeedableRng, rngs::StdRng};
        let gpu = std::sync::Arc::new(crate::init_gpu_context().unwrap());
        assert_eq!(
            gpu.device_information().device_name,
            std::env::var("KINDLE_EXPECT_DEVICE_NAME").unwrap()
        );
        assert!(!gpu.device_information().is_software_emulated);
        let mut rng = StdRng::seed_from_u64(7301);
        for batch in [17, 64, 128, 256, 512] {
            for (input_width, output_width) in [(256, 64), (64, 192), (1024, 256), (256, 768)] {
                let graph = graph(batch, input_width, output_width, true, false);
                let mut session =
                    crate::dreamer::runtime::build_session(&graph, &gpu, Mode::Inference, false);
                let memory = gpu.memory_stats();
                assert!(memory.budget.saturating_sub(memory.usage) >= 2 << 30);
                let input = (0..batch * 8 * input_width)
                    .map(|_| rng.random_range(-1.0f32..1.0))
                    .collect::<Vec<_>>();
                let scale = (input_width as f32).sqrt().recip();
                let weight = (0..8 * input_width * output_width)
                    .map(|_| rng.random_range(-scale..scale))
                    .collect::<Vec<_>>();
                let bias = (0..8 * output_width)
                    .map(|_| rng.random_range(-0.1f32..0.1))
                    .collect::<Vec<_>>();
                for (name, data) in [
                    ("probe.input", &input),
                    ("probe.block.weight", &weight),
                    ("probe.block.bias", &bias),
                ] {
                    session.set_parameter(name, data);
                }
                session.step();
                session.wait();
                let actual = session.read_output(batch * 8 * output_width);
                let (mut squared_error, mut squared_norm, mut max_error) = (0.0f64, 0.0f64, 0.0f64);
                for row in 0..batch {
                    for block in 0..8 {
                        for col in 0..output_width {
                            let mut expected = f64::from(bias[block * output_width + col]);
                            for inner in 0..input_width {
                                expected +=
                                    f64::from(input[(row * 8 + block) * input_width + inner])
                                        * f64::from(
                                            weight[(block * input_width + inner) * output_width
                                                + col],
                                        );
                            }
                            let index = (row * 8 + block) * output_width + col;
                            let error = (f64::from(actual[index]) - expected).abs();
                            assert!(actual[index].is_finite());
                            assert!(
                                error <= 2e-6 * (1.0 + expected.abs()),
                                "B{batch}/{input_width}/{output_width}[{index}]: {} != {expected}",
                                actual[index]
                            );
                            squared_error += error * error;
                            squared_norm += expected * expected;
                            max_error = max_error.max(error);
                        }
                    }
                }
                let relative_l2 = (squared_error / squared_norm.max(1e-30)).sqrt();
                assert!(relative_l2 <= 2e-5);
                eprintln!(
                    "F64 B{batch}/{input_width}/{output_width}: outputs={} max_abs={max_error:e} relative_l2={relative_l2:e}",
                    actual.len()
                );
            }
        }
    }

    #[test]
    #[ignore = "requires exclusive GPU and precedes full-learning/runtime qualification"]
    fn production_blocks_match_serial_outputs_and_all_gradients_exactly() {
        for batch in [6, 16] {
            for (input, output) in [(1024, 256), (256, 768)] {
                let control_graph = graph(batch, input, output, false, true);
                let mut control = meganeura::build(
                    &control_graph,
                    SessionConfig {
                        mode: Mode::Training,
                        ..SessionConfig::default()
                    },
                )
                .0;
                let candidate_graph = graph(batch, input, output, true, true);
                let mut candidate = meganeura::build(
                    &candidate_graph,
                    SessionConfig {
                        mode: Mode::Training,
                        gpu: Some(control.context()),
                        ..SessionConfig::default()
                    },
                )
                .0;
                for (session, graph) in [
                    (&mut control, &control_graph),
                    (&mut candidate, &candidate_graph),
                ] {
                    crate::dreamer::runtime::initialize_d3(session, graph, 7301);
                    session.set_adam(0.0, 0.9, 0.999, 1e-8);
                    session.step();
                    session.wait();
                }
                let exact = |label: &str, a: &[f32], b: &[f32]| {
                    assert_eq!(a.len(), b.len());
                    for (index, (&a, &b)) in a.iter().zip(b).enumerate() {
                        assert!(a.is_finite() && b.is_finite());
                        assert_eq!(
                            a.to_bits(),
                            b.to_bits(),
                            "{batch}/{input}/{output} {label}[{index}]: {a} != {b}"
                        );
                    }
                };
                exact("loss", &[control.read_loss()], &[candidate.read_loss()]);
                let mut a = vec![0.0; batch * 8 * output];
                let mut b = a.clone();
                control.read_output_by_index(1, &mut a);
                candidate.read_output_by_index(1, &mut b);
                exact("output", &a, &b);
                for name in ["probe.input", "probe.block.weight", "probe.block.bias"] {
                    let size = control.param_size(name).unwrap();
                    let mut a = vec![0.0; size];
                    let mut b = a.clone();
                    control.read_param_grad(name, &mut a);
                    candidate.read_param_grad(name, &mut b);
                    exact(name, &a, &b);
                }
            }
        }
    }

    #[test]
    fn rgb128_attention_pool_bounds_posterior_width_and_compiles() {
        let mut config = DreamerConfig::tiny(4);
        config.observation_kind = ObservationKind::rgb(128);
        config.replay_compact_rgb = true;
        config.loss_scales.reconstruction = 0.0;
        config.loss_scales.future_prediction = 500.0;
        config.cdp_centered = true;
        config.cdp_spatial = true;
        config.cdp_target_ema_rate = Some(0.002);
        config.rgb_attention_pool_queries = Some(16);
        config.validate();

        assert_eq!(config.rgb_spatial_tokens(), 64);
        assert_eq!(
            config.posterior_encoded_dim(),
            16 * config.rgb_encoded_channels()
        );
        let graph =
            crate::dreamer::world::build_training_graph(&config, config.world_backprop_length);
        let obs0 = graph
            .nodes()
            .iter()
            .find_map(|n| match &n.op {
                Op::Parameter { name } if name == "world.representation.posterior.obs0.weight" => {
                    Some(n.ty.shape.as_slice())
                }
                _ => None,
            })
            .expect("posterior obs0 weight");
        let size = config.network();
        assert_eq!(
            obs0,
            [size.deter + 16 * config.rgb_encoded_channels(), size.hidden]
        );
        let (plan, _) = meganeura::compile_training_graph(&graph);
        assert!(!plan.dispatches.is_empty());

        let observe = crate::dreamer::world::build_observe_graph(&config, 1);
        let observe_plan = meganeura::compile::compile(&observe);
        assert!(!observe_plan.dispatches.is_empty());
    }

    #[test]
    fn rgb128_token_projector_bounds_posterior_width_and_compiles() {
        let mut config = DreamerConfig::tiny(4);
        config.observation_kind = ObservationKind::rgb(128);
        config.replay_compact_rgb = true;
        config.loss_scales.reconstruction = 0.0;
        config.loss_scales.future_prediction = 500.0;
        config.cdp_centered = true;
        config.cdp_spatial = true;
        config.cdp_target_ema_rate = Some(0.002);
        config.rgb_token_proj_channels = Some(32);
        config.multi_timescale_gru = true;
        config.validate();

        assert_eq!(config.rgb_spatial_tokens(), 64);
        assert_eq!(config.posterior_encoded_dim(), 64 * 32);
        let graph =
            crate::dreamer::world::build_training_graph(&config, config.world_backprop_length);
        let obs0 = graph
            .nodes()
            .iter()
            .find_map(|n| match &n.op {
                Op::Parameter { name } if name == "world.representation.posterior.obs0.weight" => {
                    Some(n.ty.shape.as_slice())
                }
                _ => None,
            })
            .expect("posterior obs0 weight");
        let size = config.network();
        assert_eq!(obs0, [size.deter + 64 * 32, size.hidden]);
        let (plan, _) = meganeura::compile_training_graph(&graph);
        assert!(!plan.dispatches.is_empty());
    }

    #[test]
    #[ignore = "requires GPU; exact F64 forward and gradient parity for SpatialAttentionPool"]
    fn spatial_attention_pool_matches_f64_forward_and_gradients() {
        let (batch, tokens, queries_count, channels) = (3, 9, 4, 8);
        let mut graph = Graph::new();
        let encoded = graph.parameter("probe.encoded", &[batch, tokens * channels]);
        let pool =
            SpatialAttentionPool::new(&mut graph, "probe.pool", tokens, queries_count, channels);
        let out = pool.forward(&mut graph, encoded, batch);
        let target = graph.input("probe.target", &[batch, queries_count * channels]);
        let prod = graph.mul(out, target);
        let loss = graph.mean_all(prod);
        graph.set_outputs(vec![loss, out]);

        let gpu = std::sync::Arc::new(crate::init_gpu_context().unwrap());
        let mut session =
            crate::dreamer::runtime::build_session(&graph, &gpu, Mode::Training, false);

        let make_vec = |len: usize, seed: f32| -> Vec<f32> {
            (0..len)
                .map(|i| ((i as f32 * 0.31 + seed).sin()) * 0.5)
                .collect()
        };
        let encoded_v = make_vec(batch * tokens * channels, 0.1);
        let pos_v = make_vec(tokens * channels, 1.3);
        let queries_v = make_vec(queries_count * channels, 2.7);
        let kw_v = make_vec(channels * channels, 3.9);
        let kb_v = make_vec(channels, 4.1);
        let kn_v: Vec<f32> = (0..channels).map(|i| 0.8 + 0.05 * i as f32).collect();
        let vw_v = make_vec(channels * channels, 5.2);
        let vb_v = make_vec(channels, 6.4);
        let target_v = make_vec(batch * queries_count * channels, 7.5);

        session.set_parameter("probe.encoded", &encoded_v);
        session.set_parameter("probe.pool.pos_embed", &pos_v);
        session.set_parameter("probe.pool.queries", &queries_v);
        session.set_parameter("probe.pool.key.weight", &kw_v);
        session.set_parameter("probe.pool.key.bias", &kb_v);
        session.set_parameter("probe.pool.key.norm.weight", &kn_v);
        session.set_parameter("probe.pool.val.weight", &vw_v);
        session.set_parameter("probe.pool.val.bias", &vb_v);
        session.set_input("probe.target", &target_v);
        session.step();
        session.wait();

        let mut actual_loss = [0.0f32];
        let mut actual_out = vec![0.0f32; batch * queries_count * channels];
        let mut grad_encoded = vec![0.0f32; encoded_v.len()];
        let mut grad_queries = vec![0.0f32; queries_v.len()];
        session.read_output_by_index(0, &mut actual_loss);
        session.read_output_by_index(1, &mut actual_out);
        session.read_param_grad("probe.encoded", &mut grad_encoded);
        session.read_param_grad("probe.pool.queries", &mut grad_queries);

        let eval_f64 = |enc: &[f64], q_param: &[f64]| -> (f64, Vec<f64>) {
            let scale = 1.0 / (channels as f64).sqrt();
            let mut out = vec![0.0f64; batch * queries_count * channels];
            for b in 0..batch {
                let mut k_mat = vec![0.0f64; tokens * channels];
                let mut v_mat = vec![0.0f64; tokens * channels];
                for t in 0..tokens {
                    let mut x = vec![0.0f64; channels];
                    for c in 0..channels {
                        x[c] = enc[b * tokens * channels + t * channels + c]
                            + f64::from(pos_v[t * channels + c]);
                    }
                    let mut k_raw = vec![0.0f64; channels];
                    for co in 0..channels {
                        let mut ks = f64::from(kb_v[co]);
                        let mut vs = f64::from(vb_v[co]);
                        for ci in 0..channels {
                            ks += x[ci] * f64::from(kw_v[ci * channels + co]);
                            vs += x[ci] * f64::from(vw_v[ci * channels + co]);
                        }
                        k_raw[co] = ks;
                        v_mat[t * channels + co] = vs;
                    }
                    let ms = k_raw.iter().map(|v| v * v).sum::<f64>() / channels as f64;
                    let inv_rms = 1.0 / (ms + f64::from(DREAMER_NORM_EPSILON)).sqrt();
                    for c in 0..channels {
                        k_mat[t * channels + c] = k_raw[c] * inv_rms * f64::from(kn_v[c]);
                    }
                }
                for q in 0..queries_count {
                    let mut logits = vec![0.0f64; tokens];
                    let mut max_l = f64::NEG_INFINITY;
                    for t in 0..tokens {
                        let mut dot = 0.0;
                        for c in 0..channels {
                            dot += k_mat[t * channels + c] * q_param[q * channels + c];
                        }
                        logits[t] = dot * scale;
                        max_l = max_l.max(logits[t]);
                    }
                    let exps: Vec<f64> = logits.iter().map(|&l| (l - max_l).exp()).collect();
                    let sum_e: f64 = exps.iter().sum();
                    for c in 0..channels {
                        let mut acc = 0.0;
                        for t in 0..tokens {
                            acc += (exps[t] / sum_e) * v_mat[t * channels + c];
                        }
                        out[b * queries_count * channels + q * channels + c] = acc;
                    }
                }
            }
            let loss = out
                .iter()
                .zip(&target_v)
                .map(|(&o, &t)| o * f64::from(t))
                .sum::<f64>()
                / out.len() as f64;
            (loss, out)
        };

        let mut enc_f64: Vec<f64> = encoded_v.iter().map(|&v| f64::from(v)).collect();
        let mut q_f64: Vec<f64> = queries_v.iter().map(|&v| f64::from(v)).collect();
        let (exp_loss, exp_out) = eval_f64(&enc_f64, &q_f64);
        assert!((f64::from(actual_loss[0]) - exp_loss).abs() < 1e-6);
        for (&a, &e) in actual_out.iter().zip(&exp_out) {
            assert!((f64::from(a) - e).abs() < 1e-5);
        }
        let eps = 1e-6;
        for i in 0..q_f64.len() {
            let orig = q_f64[i];
            q_f64[i] = orig + eps;
            let (lp, _) = eval_f64(&enc_f64, &q_f64);
            q_f64[i] = orig - eps;
            let (lm, _) = eval_f64(&enc_f64, &q_f64);
            q_f64[i] = orig;
            let num = (lp - lm) / (2.0 * eps);
            assert!(
                (f64::from(grad_queries[i]) - num).abs() < 1e-5,
                "queries grad[{i}]: actual={} expected={num}",
                grad_queries[i]
            );
        }
        for i in (0..enc_f64.len()).step_by(5) {
            let orig = enc_f64[i];
            enc_f64[i] = orig + eps;
            let (lp, _) = eval_f64(&enc_f64, &q_f64);
            enc_f64[i] = orig - eps;
            let (lm, _) = eval_f64(&enc_f64, &q_f64);
            enc_f64[i] = orig;
            let num = (lp - lm) / (2.0 * eps);
            assert!(
                (f64::from(grad_encoded[i]) - num).abs() < 1e-5,
                "encoded grad[{i}]: actual={} expected={num}",
                grad_encoded[i]
            );
        }
    }

    #[test]
    fn episodic_memory_world_and_observe_graphs_compile() {
        let mut config = DreamerConfig::tiny(3);
        config.observation_kind = ObservationKind::rgb(64);
        config.replay_compact_rgb = true;
        config.replay_context = 3;
        config.episodic_memory_slots = 16;
        config.validate();

        let train =
            crate::dreamer::world::build_training_graph(&config, config.world_backprop_length);
        let reward_w = train
            .nodes()
            .iter()
            .find_map(|n| match &n.op {
                Op::Parameter { name } if name == "world.reward.layer0.weight" => {
                    Some(n.ty.shape.as_slice())
                }
                _ => None,
            })
            .expect("world reward layer0 weight");
        let size = config.network();
        assert_eq!(
            reward_w,
            [
                config.feature_dim() + EPISODIC_READOUT_DIM + size.units,
                size.units
            ]
        );
        let (train_plan, _) = meganeura::compile_training_graph(&train);
        assert!(!train_plan.dispatches.is_empty());

        for g in [
            crate::dreamer::world::build_posterior_graph(&config),
            crate::dreamer::world::build_replay_prefix_graph(&config),
            crate::dreamer::world::build_observe_graph(&config, 1),
            crate::dreamer::world::build_imagination_graph(&config),
            crate::dreamer::behavior::build_actor_inference_graph(&config, 1),
        ] {
            let plan = meganeura::compile::compile(&g);
            assert!(!plan.dispatches.is_empty());
        }
    }

    #[test]
    #[ignore = "requires GPU; exact F64 forward and gradient parity for EpisodicMemory"]
    fn episodic_memory_matches_f64_forward_and_gradients() {
        let (batch, slots, query_in_dim) = (2, 4, 10);
        let slots_with_null = slots + 1;
        let mut graph = Graph::new();
        let query_ctx = graph.parameter("probe.query_ctx", &[batch, query_in_dim]);
        let memory = graph.parameter(
            "probe.memory",
            &[batch, slots_with_null, EPISODIC_SUMMARY_DIM],
        );
        let bias = graph.input("probe.bias", &[batch, slots_with_null]);
        let mem = EpisodicMemory::new(&mut graph, "probe.mem", slots, query_in_dim);
        let out = mem.forward(&mut graph, query_ctx, memory, bias, batch);
        let target = graph.input("probe.target", &[batch, EPISODIC_READOUT_DIM]);
        let prod = graph.mul(out, target);
        let loss = graph.mean_all(prod);
        graph.set_outputs(vec![loss, out]);

        let gpu = std::sync::Arc::new(crate::init_gpu_context().unwrap());
        let mut session =
            crate::dreamer::runtime::build_session(&graph, &gpu, Mode::Training, false);

        let make_vec = |len: usize, seed: f32| -> Vec<f32> {
            (0..len)
                .map(|i| ((i as f32 * 0.27 + seed).sin()) * 0.4)
                .collect()
        };
        let qctx_v = make_vec(batch * query_in_dim, 0.2);
        let mut mem_v = make_vec(batch * slots_with_null * EPISODIC_SUMMARY_DIM, 0.9);
        // Zero out the null slot (index `slots`) in each batch row.
        for b in 0..batch {
            let off = (b * slots_with_null + slots) * EPISODIC_SUMMARY_DIM;
            mem_v[off..off + EPISODIC_SUMMARY_DIM].fill(0.0);
        }
        // Row 0: 2 filled slots + 2 masked + null; Row 1: 0 filled + 4 masked + null.
        let bias_v = vec![
            0.0, 0.0, -1.0e4, -1.0e4, 0.0, -1.0e4, -1.0e4, -1.0e4, -1.0e4, 0.0,
        ];
        let qw_v = make_vec(query_in_dim * EPISODIC_READOUT_DIM, 1.4);
        let qb_v = make_vec(EPISODIC_READOUT_DIM, 2.1);
        let qn_v: Vec<f32> = (0..EPISODIC_KEY_DIM)
            .map(|i| 0.7 + 0.02 * i as f32)
            .collect();
        let kw_v = make_vec(EPISODIC_SUMMARY_DIM * EPISODIC_KEY_DIM, 3.3);
        let kb_v = make_vec(EPISODIC_KEY_DIM, 4.2);
        let kn_v: Vec<f32> = (0..EPISODIC_KEY_DIM)
            .map(|i| 0.9 + 0.01 * i as f32)
            .collect();
        let vw_v = make_vec(EPISODIC_SUMMARY_DIM * EPISODIC_KEY_DIM, 5.1);
        let sb_v = make_vec(EPISODIC_QUERIES * slots_with_null, 5.8);
        let on_v: Vec<f32> = (0..EPISODIC_READOUT_DIM)
            .map(|i| 0.8 + 0.005 * i as f32)
            .collect();
        let target_v = make_vec(batch * EPISODIC_READOUT_DIM, 7.2);

        session.set_parameter("probe.query_ctx", &qctx_v);
        session.set_parameter("probe.memory", &mem_v);
        session.set_input("probe.bias", &bias_v);
        session.set_parameter("probe.mem.query.weight", &qw_v);
        session.set_parameter("probe.mem.query.bias", &qb_v);
        session.set_parameter("probe.mem.query.norm.weight", &qn_v);
        session.set_parameter("probe.mem.key.weight", &kw_v);
        session.set_parameter("probe.mem.key.bias", &kb_v);
        session.set_parameter("probe.mem.key.norm.weight", &kn_v);
        session.set_parameter("probe.mem.val.weight", &vw_v);
        session.set_parameter("probe.mem.slot_bias", &sb_v);
        session.set_parameter("probe.mem.out.norm.weight", &on_v);
        session.set_input("probe.target", &target_v);
        session.step();
        session.wait();

        let mut actual_loss = [0.0f32];
        let mut actual_out = vec![0.0f32; batch * EPISODIC_READOUT_DIM];
        let mut grad_qctx = vec![0.0f32; qctx_v.len()];
        let mut grad_val_w = vec![0.0f32; vw_v.len()];
        session.read_output_by_index(0, &mut actual_loss);
        session.read_output_by_index(1, &mut actual_out);
        session.read_param_grad("probe.query_ctx", &mut grad_qctx);
        session.read_param_grad("probe.mem.val.weight", &mut grad_val_w);

        let eval_f64 = |qctx: &[f64], vw: &[f64]| -> (f64, Vec<f64>) {
            let scale = 1.0 / (EPISODIC_KEY_DIM as f64).sqrt();
            let mut out = vec![0.0f64; batch * EPISODIC_READOUT_DIM];
            for b in 0..batch {
                // Queries: [Q, D]
                let mut q_mat = vec![0.0f64; EPISODIC_QUERIES * EPISODIC_KEY_DIM];
                for q in 0..EPISODIC_QUERIES {
                    let mut raw = vec![0.0f64; EPISODIC_KEY_DIM];
                    for (d, slot) in raw.iter_mut().enumerate().take(EPISODIC_KEY_DIM) {
                        let col = q * EPISODIC_KEY_DIM + d;
                        let mut s = f64::from(qb_v[col]);
                        for i in 0..query_in_dim {
                            s += qctx[b * query_in_dim + i]
                                * f64::from(qw_v[i * EPISODIC_READOUT_DIM + col]);
                        }
                        *slot = s;
                    }
                    let ms = raw.iter().map(|v| v * v).sum::<f64>() / EPISODIC_KEY_DIM as f64;
                    let inv_rms = 1.0 / (ms + f64::from(DREAMER_NORM_EPSILON)).sqrt();
                    for d in 0..EPISODIC_KEY_DIM {
                        q_mat[q * EPISODIC_KEY_DIM + d] = raw[d] * inv_rms * f64::from(qn_v[d]);
                    }
                }
                // Keys and values: [S, D]
                let mut k_mat = vec![0.0f64; slots_with_null * EPISODIC_KEY_DIM];
                let mut v_mat = vec![0.0f64; slots_with_null * EPISODIC_KEY_DIM];
                for s in 0..slots_with_null {
                    let m_off = (b * slots_with_null + s) * EPISODIC_SUMMARY_DIM;
                    let mut k_raw = vec![0.0f64; EPISODIC_KEY_DIM];
                    for d in 0..EPISODIC_KEY_DIM {
                        let mut ks = f64::from(kb_v[d]);
                        let mut vs = 0.0;
                        for i in 0..EPISODIC_SUMMARY_DIM {
                            let mv = f64::from(mem_v[m_off + i]);
                            ks += mv * f64::from(kw_v[i * EPISODIC_KEY_DIM + d]);
                            vs += mv * vw[i * EPISODIC_KEY_DIM + d];
                        }
                        k_raw[d] = ks;
                        v_mat[s * EPISODIC_KEY_DIM + d] = vs;
                    }
                    let ms = k_raw.iter().map(|v| v * v).sum::<f64>() / EPISODIC_KEY_DIM as f64;
                    let inv_rms = 1.0 / (ms + f64::from(DREAMER_NORM_EPSILON)).sqrt();
                    for d in 0..EPISODIC_KEY_DIM {
                        k_mat[s * EPISODIC_KEY_DIM + d] = k_raw[d] * inv_rms * f64::from(kn_v[d]);
                    }
                }
                // Attention + output RmsNorm
                let mut raw_out = vec![0.0f64; EPISODIC_READOUT_DIM];
                for q in 0..EPISODIC_QUERIES {
                    let mut logits = vec![0.0f64; slots_with_null];
                    let mut max_l = f64::NEG_INFINITY;
                    for s in 0..slots_with_null {
                        let mut dot = 0.0;
                        for d in 0..EPISODIC_KEY_DIM {
                            dot +=
                                q_mat[q * EPISODIC_KEY_DIM + d] * k_mat[s * EPISODIC_KEY_DIM + d];
                        }
                        logits[s] = dot * scale
                            + f64::from(sb_v[q * slots_with_null + s])
                            + f64::from(bias_v[b * slots_with_null + s]);
                        max_l = max_l.max(logits[s]);
                    }
                    let exps: Vec<f64> = logits.iter().map(|&l| (l - max_l).exp()).collect();
                    let sum_e: f64 = exps.iter().sum();
                    for d in 0..EPISODIC_KEY_DIM {
                        let mut acc = 0.0;
                        for s in 0..slots_with_null {
                            acc += (exps[s] / sum_e) * v_mat[s * EPISODIC_KEY_DIM + d];
                        }
                        raw_out[q * EPISODIC_KEY_DIM + d] = acc;
                    }
                }
                let ms = raw_out.iter().map(|v| v * v).sum::<f64>() / EPISODIC_READOUT_DIM as f64;
                let inv_rms = 1.0 / (ms + f64::from(DREAMER_NORM_EPSILON)).sqrt();
                for i in 0..EPISODIC_READOUT_DIM {
                    out[b * EPISODIC_READOUT_DIM + i] = raw_out[i] * inv_rms * f64::from(on_v[i]);
                }
            }
            let loss = out
                .iter()
                .zip(&target_v)
                .map(|(&o, &t)| o * f64::from(t))
                .sum::<f64>()
                / out.len() as f64;
            (loss, out)
        };

        let mut qctx_f64: Vec<f64> = qctx_v.iter().map(|&v| f64::from(v)).collect();
        let mut vw_f64: Vec<f64> = vw_v.iter().map(|&v| f64::from(v)).collect();
        let (exp_loss, exp_out) = eval_f64(&qctx_f64, &vw_f64);
        assert!(
            (f64::from(actual_loss[0]) - exp_loss).abs() < 1e-6,
            "loss: actual={} expected={exp_loss}",
            actual_loss[0]
        );
        for (idx, (&a, &e)) in actual_out.iter().zip(&exp_out).enumerate() {
            assert!(
                (f64::from(a) - e).abs() < 1e-5,
                "out[{idx}]: actual={a} expected={e}"
            );
        }
        let eps = 1e-6;
        for i in 0..qctx_f64.len() {
            let orig = qctx_f64[i];
            qctx_f64[i] = orig + eps;
            let (lp, _) = eval_f64(&qctx_f64, &vw_f64);
            qctx_f64[i] = orig - eps;
            let (lm, _) = eval_f64(&qctx_f64, &vw_f64);
            qctx_f64[i] = orig;
            let num = (lp - lm) / (2.0 * eps);
            assert!(
                (f64::from(grad_qctx[i]) - num).abs() < 1e-5,
                "query_ctx grad[{i}]: actual={} expected={num}",
                grad_qctx[i]
            );
        }
        for i in (0..vw_f64.len()).step_by(31) {
            let orig = vw_f64[i];
            vw_f64[i] = orig + eps;
            let (lp, _) = eval_f64(&qctx_f64, &vw_f64);
            vw_f64[i] = orig - eps;
            let (lm, _) = eval_f64(&qctx_f64, &vw_f64);
            vw_f64[i] = orig;
            let num = (lp - lm) / (2.0 * eps);
            assert!(
                (f64::from(grad_val_w[i]) - num).abs() < 1e-5,
                "val.weight grad[{i}]: actual={} expected={num}",
                grad_val_w[i]
            );
        }
    }
}

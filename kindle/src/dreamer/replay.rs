//! Online-first sequence replay with D3-aligned frame semantics.

use std::collections::VecDeque;

use rand::Rng;

use super::action::ActionIndices;
use super::config::DreamerConfig;
use super::networks::EPISODIC_SUMMARY_DIM;
use super::replay_gpu::DeviceReplay;
use crate::env::RgbFrame;
use crate::vision::Observation;

/// Squared L2 distance threshold between consecutive `4x4x3` summaries before
/// appending a new slot to the causal episodic ring (`L2 > 0.20`).
pub const EPISODIC_NOVELTY_L2_SQ: f32 = 0.04;
/// Additive attention mask bias for unfilled episodic memory slots.
pub const EPISODIC_EMPTY_BIAS: f32 = -1.0e4;
const EPISODIC_MAX_LOOKBACK: usize = 2_048;

/// Deterministic, stationary `4x4x3 = 48` spatial RGB summary in `[-0.5, 0.5]`.
pub fn summarize_rgb_frame(frame: &RgbFrame) -> [f32; EPISODIC_SUMMARY_DIM] {
    let mut out = [0.0_f32; EPISODIC_SUMMARY_DIM];
    let w = frame.width();
    let h = frame.height();
    let pixels = frame.pixels();
    if w == 0 || h == 0 {
        return out;
    }
    for gy in 0..4 {
        let y0 = gy * h / 4;
        let y1 = ((gy + 1) * h / 4).max(y0 + 1).min(h);
        for gx in 0..4 {
            let x0 = gx * w / 4;
            let x1 = ((gx + 1) * w / 4).max(x0 + 1).min(w);
            let mut sum = [0.0_f32; 3];
            let mut count = 0u32;
            for y in y0..y1 {
                let row = y * w * 3;
                for x in x0..x1 {
                    let off = row + x * 3;
                    sum[0] += f32::from(pixels[off]);
                    sum[1] += f32::from(pixels[off + 1]);
                    sum[2] += f32::from(pixels[off + 2]);
                    count += 1;
                }
            }
            let inv = 1.0 / (count.max(1) as f32 * 255.0);
            let cell = (gy * 4 + gx) * 3;
            out[cell] = sum[0] * inv - 0.5;
            out[cell + 1] = sum[1] * inv - 0.5;
            out[cell + 2] = sum[2] * inv - 0.5;
        }
    }
    out
}

/// Deterministic `48`-float summary matching [`summarize_rgb_frame`] for centered
/// CHW RGB observations, or uniform bin averages for feature observations.
pub fn summarize_observation(obs: &[f32], config: &DreamerConfig) -> [f32; EPISODIC_SUMMARY_DIM] {
    let mut out = [0.0_f32; EPISODIC_SUMMARY_DIM];
    if config.observation_kind.is_rgb() {
        let side = config.observation_grid();
        let plane = side * side;
        for gy in 0..4 {
            let y0 = gy * side / 4;
            let y1 = ((gy + 1) * side / 4).max(y0 + 1).min(side);
            for gx in 0..4 {
                let x0 = gx * side / 4;
                let x1 = ((gx + 1) * side / 4).max(x0 + 1).min(side);
                let count = ((y1 - y0) * (x1 - x0)).max(1) as f32;
                let cell = (gy * 4 + gx) * 3;
                for c in 0..3 {
                    let base = c * plane;
                    let mut sum = 0.0_f32;
                    for y in y0..y1 {
                        let row = base + y * side;
                        for x in x0..x1 {
                            sum += obs[row + x];
                        }
                    }
                    out[cell + c] = sum / count;
                }
            }
        }
    } else if !obs.is_empty() {
        let n = obs.len();
        for (bin, slot) in out.iter_mut().enumerate() {
            let start = bin * n / EPISODIC_SUMMARY_DIM;
            let end = ((bin + 1) * n / EPISODIC_SUMMARY_DIM).max(start + 1).min(n);
            let sum: f32 = obs[start..end].iter().sum();
            *slot = sum / (end - start).max(1) as f32;
        }
    }
    out
}

/// Causal novelty-filtered ring of past episode visual summaries.
#[derive(Clone, Debug)]
pub struct EpisodicRing {
    capacity: usize,
    slots: VecDeque<[f32; EPISODIC_SUMMARY_DIM]>,
}

impl EpisodicRing {
    pub fn new(capacity: usize) -> Self {
        Self {
            capacity,
            slots: VecDeque::with_capacity(capacity),
        }
    }

    pub fn clear(&mut self) {
        self.slots.clear();
    }

    #[cfg(test)]
    pub fn len(&self) -> usize {
        self.slots.len()
    }

    pub fn push_if_novel(&mut self, summary: [f32; EPISODIC_SUMMARY_DIM]) -> bool {
        if self.capacity == 0 {
            return false;
        }
        if let Some(last) = self.slots.back() {
            let dist_sq: f32 = last
                .iter()
                .zip(&summary)
                .map(|(a, b)| {
                    let d = a - b;
                    d * d
                })
                .sum();
            if dist_sq <= EPISODIC_NOVELTY_L2_SQ {
                return false;
            }
        }
        if self.slots.len() == self.capacity {
            self.slots.pop_front();
        }
        self.slots.push_back(summary);
        true
    }

    /// Pack into `[capacity + 1, EPISODIC_SUMMARY_DIM]` memory and `[capacity + 1]`
    /// additive attention bias, with index `capacity` as the zero null slot (`0.0` bias).
    pub fn pack_into(&self, mem_out: &mut [f32], bias_out: &mut [f32]) {
        let s = self.capacity + 1;
        debug_assert_eq!(mem_out.len(), s * EPISODIC_SUMMARY_DIM);
        debug_assert_eq!(bias_out.len(), s);
        mem_out.fill(0.0);
        bias_out.fill(EPISODIC_EMPTY_BIAS);
        for (i, slot) in self.slots.iter().enumerate() {
            let off = i * EPISODIC_SUMMARY_DIM;
            mem_out[off..off + EPISODIC_SUMMARY_DIM].copy_from_slice(slot);
            bias_out[i] = 0.0;
        }
        bias_out[self.capacity] = 0.0;
    }
}

#[derive(Clone, Copy, Debug, Default, serde::Deserialize, serde::Serialize)]
pub struct Reward {
    pub extrinsic: f32,
    pub intrinsic: f32,
}

impl Reward {
    pub fn combined(self, config: &DreamerConfig) -> f32 {
        let combined = config.extrinsic_reward_scale * self.extrinsic
            + config.intrinsic_reward_scale * self.intrinsic;
        assert!(combined.is_finite(), "scaled reward must remain finite");
        combined
    }
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, serde::Deserialize, serde::Serialize)]
pub struct FrameFlags {
    /// Reset the recurrent state before incorporating this observation.
    pub is_first: bool,
    /// This frame ends a replay return trace (timeout or terminal).
    pub is_last: bool,
    /// This frame is a true terminal and must not bootstrap.
    pub is_terminal: bool,
    /// Recorded demonstration transition (eligible for pinned demo replay and
    /// optional decaying BC warmstart).
    #[serde(default)]
    pub is_demo: bool,
}

#[derive(Clone, Debug)]
pub struct ReplayFrame {
    pub observation: Observation,
    /// Action taken from the preceding frame to reach this observation.
    pub previous_action: Option<ActionIndices>,
    /// Reward observed together with this frame, caused by `previous_action`.
    pub reward: Reward,
    pub flags: FrameFlags,
    /// Cached posterior context from acting or the latest replay refresh.
    pub deter: Box<[f32]>,
    pub stoch: Box<[f32]>,
}

impl ReplayFrame {
    pub fn validate(&self, config: &DreamerConfig) {
        let size = config.network();
        let spec = config.action_spec();
        assert_eq!(self.observation.as_slice().len(), config.observation_dim());
        assert!(
            self.previous_action
                .as_ref()
                .is_none_or(|action| spec.validate_indices(action.as_u16_slice()))
        );
        assert!(self.reward.extrinsic.is_finite() && self.reward.intrinsic.is_finite());
        assert_eq!(self.deter.len(), size.deter);
        assert_eq!(self.stoch.len(), size.stoch * size.classes);
        if self.flags.is_first {
            assert!(self.previous_action.is_none());
        }
        if self.flags.is_terminal {
            assert!(self.flags.is_last);
        }
    }
}

pub struct SequenceReplay {
    capacity: usize,
    streams: Vec<ReplayStream>,
    demo_stream: ReplayStream,
    pinned_device_slots: usize,
    arrival_order: VecDeque<usize>,
    fresh_starts: VecDeque<(usize, u64)>,
    device: Option<DeviceReplay>,
    next_device_slot: usize,
}

struct StoredFrame {
    values: FrameValues,
    previous_action: Option<ActionIndices>,
    reward: Reward,
    flags: FrameFlags,
    episodic_summary: Option<[f32; EPISODIC_SUMMARY_DIM]>,
}

pub(super) type DeviceReplayArrival = (
    usize,
    Option<ActionIndices>,
    Reward,
    FrameFlags,
    Option<[f32; EPISODIC_SUMMARY_DIM]>,
);

struct ReplayContext {
    deter: Box<[f32]>,
    stoch: Box<[f32]>,
}

enum FrameValues {
    Host {
        observation: Observation,
        deter: Box<[f32]>,
        stoch: Box<[f32]>,
    },
    Device {
        slot: usize,
        refreshed: Option<ReplayContext>,
    },
}

#[derive(Default)]
struct ReplayStream {
    frames: VecDeque<StoredFrame>,
    total_frames: u64,
}

impl ReplayStream {
    fn oldest_frame(&self) -> u64 {
        self.total_frames - self.frames.len() as u64
    }
}

impl SequenceReplay {
    pub fn new(capacity: usize) -> Self {
        Self::with_streams(capacity, 1)
    }

    pub fn with_streams(capacity: usize, streams: usize) -> Self {
        assert!(capacity > 1);
        assert!(streams > 0);
        Self {
            capacity,
            streams: (0..streams).map(|_| ReplayStream::default()).collect(),
            demo_stream: ReplayStream::default(),
            pinned_device_slots: 0,
            arrival_order: VecDeque::with_capacity(capacity.min(65_536)),
            fresh_starts: VecDeque::new(),
            device: None,
            next_device_slot: 0,
        }
    }

    pub fn len(&self) -> usize {
        self.arrival_order.len() + self.demo_stream.frames.len()
    }

    pub fn demo_len(&self) -> usize {
        self.demo_stream.frames.len()
    }

    /// Number of complete context-plus-training sequences currently eligible
    /// for sampling. Upstream D3 gates scheduled training on at least
    /// `batch_size * batch_length` such replay items.
    pub fn valid_sequence_count(&self, config: &DreamerConfig) -> usize {
        let required = config.replay_context + config.batch_length;
        self.streams
            .iter()
            .chain(std::iter::once(&self.demo_stream))
            .map(|stream| stream.frames.len().saturating_sub(required - 1))
            .sum()
    }

    pub fn push(&mut self, frame: ReplayFrame, config: &DreamerConfig) {
        self.push_stream(0, frame, config);
    }

    pub fn push_stream(&mut self, stream: usize, frame: ReplayFrame, config: &DreamerConfig) {
        assert!(
            self.device.is_none(),
            "cannot mix host and device replay storage"
        );
        frame.validate(config);
        let episodic_summary = (config.episodic_memory_slots > 0)
            .then(|| summarize_observation(frame.observation.as_slice(), config));
        self.push_stored(
            stream,
            StoredFrame {
                values: FrameValues::Host {
                    observation: frame.observation,
                    deter: frame.deter,
                    stoch: frame.stoch,
                },
                previous_action: frame.previous_action,
                reward: frame.reward,
                flags: frame.flags,
                episodic_summary,
            },
            config,
        );
    }

    pub(super) fn enable_device(
        &mut self,
        gpu: std::sync::Arc<blade_graphics::Context>,
        config: &DreamerConfig,
    ) {
        assert_eq!(self.len(), 0);
        self.device = Some(DeviceReplay::new(gpu, config));
    }

    pub(super) fn wait_device(&mut self) {
        if let Some(device) = &mut self.device {
            device.wait();
        }
    }

    /// Called after posterior commit, before overwriting observation/state inputs.
    pub(super) fn push_device(
        &mut self,
        session: &meganeura::Session,
        arrivals: &[DeviceReplayArrival],
        config: &DreamerConfig,
    ) {
        assert!(arrivals.len() <= self.capacity);
        let max_pinned = self.capacity / 4;
        let mut slots = Vec::with_capacity(arrivals.len());
        let mut pin_flags = Vec::with_capacity(arrivals.len());
        for a in arrivals {
            let can_pin = a.3.is_demo
                && self.arrival_order.is_empty()
                && self.pinned_device_slots < max_pinned;
            let slot = self.next_device_slot;
            slots.push((a.0, slot));
            pin_flags.push(can_pin);
            if can_pin {
                self.pinned_device_slots += 1;
                self.next_device_slot = self.pinned_device_slots;
            } else {
                let ring_start = self.pinned_device_slots;
                let ring_len = self.capacity - ring_start;
                assert!(ring_len > 1, "online replay ring has no remaining capacity");
                let rel = self.next_device_slot.saturating_sub(ring_start);
                self.next_device_slot = ring_start + (rel + 1) % ring_len;
            }
        }
        self.device
            .as_mut()
            .expect("device replay enabled")
            .store(session, &slots);
        for (((stream, previous_action, reward, flags, episodic_summary), &(_, slot)), pin) in
            arrivals.iter().zip(&slots).zip(pin_flags)
        {
            let target_stream = if pin { self.streams.len() } else { *stream };
            self.push_stored(
                target_stream,
                StoredFrame {
                    values: FrameValues::Device {
                        slot,
                        refreshed: None,
                    },
                    previous_action: previous_action.clone(),
                    reward: *reward,
                    flags: *flags,
                    episodic_summary: *episodic_summary,
                },
                config,
            );
        }
    }

    fn push_stored(&mut self, stream: usize, frame: StoredFrame, config: &DreamerConfig) {
        let demo_idx = self.streams.len();
        let is_pinned_demo = stream == demo_idx || (frame.flags.is_demo && self.device.is_none());
        if is_pinned_demo {
            let history = &mut self.demo_stream;
            history.frames.push_back(frame);
            history.total_frames = history
                .total_frames
                .checked_add(1)
                .expect("demo replay frame index overflowed");
            return;
        }
        assert!(stream < self.streams.len());
        let online_capacity = self
            .capacity
            .saturating_sub(self.pinned_device_slots)
            .max(2);
        if self.arrival_order.len() == online_capacity {
            let oldest = self.arrival_order.pop_front().unwrap();
            self.streams[oldest].frames.pop_front();
        }
        self.arrival_order.push_back(stream);
        let history = &mut self.streams[stream];
        history.frames.push_back(frame);

        history.total_frames = history
            .total_frames
            .checked_add(1)
            .expect("replay frame index overflowed");
        let required = (config.replay_context + config.batch_length) as u64;
        // D3's online counter is checked before it is incremented, so it skips
        // start zero and queues fresh non-overlapping starts 1, 1 + required,
        // and so on. Learner batches drain this queue before sampling uniformly.
        if history.total_frames > required && (history.total_frames - 1).is_multiple_of(required) {
            self.fresh_starts
                .push_back((stream, history.total_frames - required));
        }

        // Prune lazily at the head; stale items later in the queue are skipped
        // when reached. No scan proportional to replay capacity on every action.
        while self
            .fresh_starts
            .front()
            .is_some_and(|&(stream, start)| start < self.streams[stream].oldest_frame())
        {
            self.fresh_starts.pop_front();
        }
    }

    pub fn sample(&mut self, config: &DreamerConfig, rng: &mut impl Rng) -> Option<SequenceBatch> {
        let required = config.replay_context + config.batch_length;
        let counts: Vec<_> = self
            .streams
            .iter()
            .map(|stream| stream.frames.len().saturating_sub(required - 1))
            .collect();
        let online_valid: usize = counts.iter().sum();
        let demo_valid = self.demo_stream.frames.len().saturating_sub(required - 1);
        if online_valid == 0 && demo_valid == 0 {
            return None;
        }
        let size = config.network();
        let batch = config.batch_size;
        let demo_rows = if demo_valid == 0 {
            0
        } else if online_valid == 0 {
            batch
        } else if config.demo_replay_fraction > 0.0 {
            ((batch as f32 * config.demo_replay_fraction).round() as usize)
                .clamp(1, batch.saturating_sub(1).max(1))
        } else {
            0
        };
        let demo_stream_id = self.streams.len();
        let prefix_length = config.replay_context - 1;
        let length = prefix_length + config.batch_length;
        let mut initial_deter = vec![0.0; batch * size.deter];
        let mut initial_stoch = vec![0.0; batch * size.stoch * size.classes];
        let mut observations = (0..length)
            .map(|_| vec![0.0; batch * config.observation_dim()])
            .collect::<Vec<_>>();
        let mut previous_actions = (0..length)
            .map(|_| vec![0.0; batch * config.action_count])
            .collect::<Vec<_>>();
        let mut rewards = (0..length).map(|_| vec![0.0; batch]).collect::<Vec<_>>();
        let mut flags = (0..length)
            .map(|_| vec![FrameFlags::default(); batch])
            .collect::<Vec<_>>();
        let episodic_slots = config.episodic_memory_slots;
        let episodic_slots_with_null = if episodic_slots > 0 {
            episodic_slots + 1
        } else {
            0
        };
        let mut episodic_memory = if episodic_slots > 0 {
            (0..length)
                .map(|_| vec![0.0; batch * episodic_slots_with_null * EPISODIC_SUMMARY_DIM])
                .collect::<Vec<_>>()
        } else {
            Vec::new()
        };
        let mut episodic_bias = if episodic_slots > 0 {
            (0..length)
                .map(|_| vec![0.0; batch * episodic_slots_with_null])
                .collect::<Vec<_>>()
        } else {
            Vec::new()
        };
        let mut frame_indices = (0..length).map(|_| vec![(0, 0); batch]).collect::<Vec<_>>();
        let mut device_copies = Vec::new();

        for row in 0..batch {
            let (stream, start) = if row < demo_rows {
                (demo_stream_id, rng.random_range(0..demo_valid))
            } else {
                let fresh = loop {
                    match self.fresh_starts.pop_front() {
                        Some((stream, start)) if start >= self.streams[stream].oldest_frame() => {
                            break Some((
                                stream,
                                (start - self.streams[stream].oldest_frame()) as usize,
                            ));
                        }
                        Some(_) => continue,
                        None => break None,
                    }
                };
                if let Some(fresh) = fresh {
                    fresh
                } else {
                    let mut start = rng.random_range(0..online_valid);
                    let stream = counts
                        .iter()
                        .position(|&count| {
                            if start < count {
                                true
                            } else {
                                start -= count;
                                false
                            }
                        })
                        .unwrap();
                    (stream, start)
                }
            };
            let frames = if stream == demo_stream_id {
                &self.demo_stream.frames
            } else {
                &self.streams[stream].frames
            };
            assert!(
                start + required <= frames.len(),
                "fresh replay start is invalid"
            );
            let context = &frames[start];
            let stoch_width = size.stoch * size.classes;
            let deter_target = &mut initial_deter[row * size.deter..(row + 1) * size.deter];
            let stoch_target = &mut initial_stoch[row * stoch_width..(row + 1) * stoch_width];
            match &context.values {
                FrameValues::Host { deter, stoch, .. }
                | FrameValues::Device {
                    refreshed: Some(ReplayContext { deter, stoch }),
                    ..
                } => {
                    deter_target.copy_from_slice(deter);
                    stoch_target.copy_from_slice(stoch);
                }
                FrameValues::Device {
                    slot,
                    refreshed: None,
                } => {
                    device_copies.push((
                        *slot,
                        config.replay_observation_words(),
                        0,
                        row * size.deter,
                        size.deter,
                    ));
                    device_copies.push((
                        *slot,
                        config.replay_observation_words() + size.deter,
                        1,
                        row * stoch_width,
                        stoch_width,
                    ));
                }
            }

            let mut ring = if episodic_slots > 0 {
                let mut ep_start = start;
                let mut walked = 0usize;
                while ep_start > 0
                    && !frames[ep_start].flags.is_first
                    && walked < EPISODIC_MAX_LOOKBACK
                {
                    ep_start -= 1;
                    walked += 1;
                }
                let mut ring = EpisodicRing::new(episodic_slots);
                for frame in frames.iter().take(start + 1).skip(ep_start) {
                    if frame.flags.is_first {
                        ring.clear();
                    }
                    if let Some(summary) = frame.episodic_summary {
                        ring.push_if_novel(summary);
                    }
                }
                Some(ring)
            } else {
                None
            };

            for time in 0..length {
                let index = start + 1 + time;
                let frame = &frames[index];
                if let Some(ring) = &mut ring {
                    if frame.flags.is_first {
                        ring.clear();
                    }
                    if let Some(summary) = frame.episodic_summary {
                        ring.push_if_novel(summary);
                    }
                    let mem_width = episodic_slots_with_null * EPISODIC_SUMMARY_DIM;
                    ring.pack_into(
                        &mut episodic_memory[time][row * mem_width..(row + 1) * mem_width],
                        &mut episodic_bias[time]
                            [row * episodic_slots_with_null..(row + 1) * episodic_slots_with_null],
                    );
                }
                match &frame.values {
                    FrameValues::Host { observation, .. } => observations[time]
                        [row * config.observation_dim()..(row + 1) * config.observation_dim()]
                        .copy_from_slice(observation.as_slice()),
                    FrameValues::Device { slot, .. } => device_copies.push((
                        *slot,
                        0,
                        time + 2,
                        row * config.observation_dim(),
                        config.replay_observation_words(),
                    )),
                }
                if let Some(action) = &frame.previous_action {
                    let dim = config.action_dim();
                    config.action_spec().encode_one_hot(
                        action.as_u16_slice(),
                        &mut previous_actions[time][row * dim..(row + 1) * dim],
                    );
                }
                rewards[time][row] = frame.reward.combined(config);
                flags[time][row] = frame.flags;
                frame_indices[time][row] = (stream, index);
            }
        }

        if !device_copies.is_empty() {
            let device = self.device.as_mut().unwrap();
            let mut downloaded: Vec<Vec<f32>> =
                device_copies.iter().map(|row| vec![0.0; row.4]).collect();
            let mut regions: Vec<_> = device_copies
                .iter()
                .zip(&mut downloaded)
                .map(|(row, values)| (device.region(row.0, row.1), values.as_mut_slice()))
                .collect();
            device.readback.read_regions(&mut regions);
            for ((_, _, target, offset, width), values) in device_copies.into_iter().zip(downloaded)
            {
                let target = match target {
                    0 => &mut initial_deter,
                    1 => &mut initial_stoch,
                    time if config.replay_compact_rgb => {
                        // Four stored bytes per word, centered as the
                        // preprocessing shader centers them.
                        let frame =
                            &mut observations[time - 2][offset..offset + config.observation_dim()];
                        for (centered, word) in frame.as_chunks_mut::<4>().0.iter_mut().zip(&values)
                        {
                            for (centered, byte) in
                                centered.iter_mut().zip(word.to_bits().to_le_bytes())
                            {
                                *centered = f32::from(byte) / 255.0 - 0.5;
                            }
                        }
                        continue;
                    }
                    time => &mut observations[time - 2],
                };
                target[offset..offset + width].copy_from_slice(&values);
            }
        }

        let prefix = if prefix_length == 0 {
            None
        } else {
            let training_observations = observations.split_off(prefix_length);
            let training_actions = previous_actions.split_off(prefix_length);
            let training_flags = flags.split_off(prefix_length);
            if episodic_slots > 0 {
                episodic_memory = episodic_memory.split_off(prefix_length);
                episodic_bias = episodic_bias.split_off(prefix_length);
            }
            let prefix = ReplayPrefix {
                observations,
                previous_actions,
                flags,
            };
            observations = training_observations;
            previous_actions = training_actions;
            flags = training_flags;
            rewards = rewards.split_off(prefix_length);
            frame_indices = frame_indices.split_off(prefix_length);
            Some(prefix)
        };

        Some(SequenceBatch {
            initial_deter,
            initial_stoch,
            prefix,
            observations,
            previous_actions,
            rewards,
            flags,
            episodic_memory,
            episodic_bias,
            frame_indices,
        })
    }

    pub fn update_context(
        &mut self,
        batch: &SequenceBatch,
        deter: &[Vec<f32>],
        stoch: &[Vec<f32>],
        config: &DreamerConfig,
    ) {
        let size = config.network();
        assert_eq!(deter.len(), config.batch_length);
        assert_eq!(stoch.len(), config.batch_length);
        for time in 0..config.batch_length {
            assert_eq!(deter[time].len(), config.batch_size * size.deter);
            assert_eq!(
                stoch[time].len(),
                config.batch_size * size.stoch * size.classes
            );
            for row in 0..config.batch_size {
                let (stream, index) = batch.frame_indices[time][row];
                let frame = if stream == self.streams.len() {
                    &mut self.demo_stream.frames[index]
                } else {
                    &mut self.streams[stream].frames[index]
                };
                let width = size.stoch * size.classes;
                let next_deter = &deter[time][row * size.deter..(row + 1) * size.deter];
                let next_stoch = &stoch[time][row * width..(row + 1) * width];
                match &mut frame.values {
                    FrameValues::Host { deter, stoch, .. } => {
                        deter.copy_from_slice(next_deter);
                        stoch.copy_from_slice(next_stoch);
                    }
                    FrameValues::Device { refreshed, .. } => {
                        *refreshed = Some(ReplayContext {
                            deter: next_deter.into(),
                            stoch: next_stoch.into(),
                        });
                    }
                }
            }
        }
    }
}

#[cfg_attr(test, derive(Default))]
pub struct SequenceBatch {
    pub initial_deter: Vec<f32>,
    pub initial_stoch: Vec<f32>,
    pub prefix: Option<ReplayPrefix>,
    pub observations: Vec<Vec<f32>>,
    pub previous_actions: Vec<Vec<f32>>,
    pub rewards: Vec<Vec<f32>>,
    pub flags: Vec<Vec<FrameFlags>>,
    pub episodic_memory: Vec<Vec<f32>>,
    pub episodic_bias: Vec<Vec<f32>>,
    frame_indices: Vec<Vec<(usize, usize)>>,
}

pub struct ReplayPrefix {
    pub observations: Vec<Vec<f32>>,
    pub previous_actions: Vec<Vec<f32>>,
    pub flags: Vec<Vec<FrameFlags>>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::{SeedableRng, rngs::StdRng};

    pub(super) fn frame(index: usize, config: &DreamerConfig) -> ReplayFrame {
        let size = config.network();
        let values = vec![index as f32; config.observation_dim()];
        let observation = if config.observation_kind.is_rgb() {
            Observation::rgb(values, config.observation_grid())
        } else {
            Observation::from_vec(values)
        };
        ReplayFrame {
            observation,
            previous_action: (index > 0)
                .then(|| ActionIndices::single(index % config.action_count)),
            reward: Reward {
                extrinsic: index as f32,
                intrinsic: 100.0,
            },
            flags: FrameFlags {
                is_first: index == 0,
                ..FrameFlags::default()
            },
            deter: vec![index as f32; size.deter].into_boxed_slice(),
            stoch: vec![index as f32; size.stoch * size.classes].into_boxed_slice(),
        }
    }

    #[test]
    fn replay_fixture_supports_feature_and_rgb_geometry() {
        use super::super::ObservationKind;
        let mut config = DreamerConfig::tiny(3);
        for kind in [
            ObservationKind::Features,
            ObservationKind::rgb(32),
            ObservationKind::rgb(48),
            ObservationKind::rgb(64),
        ] {
            config.observation_kind = kind;
            frame(7, &config).validate(&config);
        }
    }

    #[test]
    fn context_frame_precedes_every_training_sequence() {
        let mut config = DreamerConfig::tiny(3);
        config.batch_size = 1;
        config.batch_length = 3;
        config.intrinsic_reward_scale = 0.5;
        let mut replay = SequenceReplay::new(16);
        for index in 0..4 {
            replay.push(frame(index, &config), &config);
        }
        let mut rng = StdRng::seed_from_u64(1);
        let batch = replay.sample(&config, &mut rng).unwrap();
        assert_eq!(replay.valid_sequence_count(&config), 1);
        assert_eq!(batch.initial_deter[0], 0.0);
        assert_eq!(batch.observations[0][0], 1.0);
        assert_eq!(batch.rewards[0][0], 51.0);
        assert_eq!(batch.previous_actions[0], vec![0.0, 1.0, 0.0]);
        assert!(batch.prefix.is_none());
    }

    #[test]
    fn prefix_preserves_boundaries_and_refreshes_only_training_rows() {
        let mut config = DreamerConfig::tiny(3);
        config.batch_size = 16;
        config.batch_length = 16;
        config.replay_context = 9;
        config.intrinsic_reward_scale = 0.0;
        let mut replay = SequenceReplay::new(32);
        for index in 0..25 {
            let mut arrival = frame(index, &config);
            if index == 4 {
                arrival.flags.is_last = true;
                arrival.flags.is_terminal = true;
            } else if index == 5 {
                arrival.flags.is_first = true;
                arrival.previous_action = None;
            }
            replay.push(arrival, &config);
        }
        assert_eq!(replay.valid_sequence_count(&config), 1);
        let batch = replay
            .sample(&config, &mut StdRng::seed_from_u64(13))
            .unwrap();
        let prefix = batch.prefix.as_ref().unwrap();
        assert_eq!(prefix.observations.len(), 8);
        assert!(batch.initial_deter.iter().all(|&value| value == 0.0));
        for time in 0..8 {
            assert!(
                prefix.observations[time]
                    .iter()
                    .all(|&value| value == (time + 1) as f32)
            );
            for row in 0..16 {
                let action = &prefix.previous_actions[time][row * 3..(row + 1) * 3];
                assert_eq!(action.iter().sum::<f32>(), f32::from(time != 4));
                assert_eq!(prefix.flags[time][row].is_first, time == 4);
                assert_eq!(prefix.flags[time][row].is_terminal, time == 3);
            }
        }
        for time in 0..16 {
            assert!(
                batch.observations[time]
                    .iter()
                    .all(|&value| value == (time + 9) as f32)
            );
            assert_eq!(batch.rewards[time], vec![(time + 9) as f32; 16]);
            assert_eq!(batch.frame_indices[time], vec![(0, time + 9); 16]);
        }
        let size = config.network();
        replay.update_context(
            &batch,
            &vec![vec![123.0; 16 * size.deter]; 16],
            &vec![vec![456.0; 16 * size.stoch * size.classes]; 16],
            &config,
        );
        for (index, stored) in replay.streams[0].frames.iter().enumerate() {
            let FrameValues::Host { deter, stoch, .. } = &stored.values else {
                panic!("host fixture")
            };
            assert!(
                deter
                    .iter()
                    .all(|&value| value == if index < 9 { index as f32 } else { 123.0 })
            );
            assert!(
                stoch
                    .iter()
                    .all(|&value| value == if index < 9 { index as f32 } else { 456.0 })
            );
        }
    }

    #[test]
    fn replay_prefix_stays_with_its_stream_after_eviction() {
        let mut config = DreamerConfig::tiny(3);
        config.batch_size = 8;
        config.batch_length = 3;
        config.replay_context = 3;
        let mut replay = SequenceReplay::with_streams(25, 3);
        for tick in 0..40 {
            for stream in 0..3 {
                if stream == 2 && tick % 2 == 0 {
                    continue;
                }
                let index = replay.streams[stream].total_frames as usize;
                replay.push_stream(stream, frame(stream * 100 + index, &config), &config);
            }
        }
        let mut rng = StdRng::seed_from_u64(19);
        for _ in 0..20 {
            let batch = replay.sample(&config, &mut rng).unwrap();
            let prefix = batch.prefix.as_ref().unwrap();
            for row in 0..8 {
                let (stream, index) = batch.frame_indices[0][row];
                assert!(index >= 3);
                let first = batch.observations[0][row * config.observation_dim()];
                assert_eq!(first as usize / 100, stream);
                assert_eq!(
                    batch.initial_deter[row * config.network().deter],
                    first - 3.0
                );
                for (time, obs) in prefix.observations.iter().enumerate().take(2) {
                    assert_eq!(
                        obs[row * config.observation_dim()],
                        first - 2.0 + time as f32
                    );
                }
                for time in 0..3 {
                    assert_eq!(batch.frame_indices[time][row], (stream, index + time));
                    assert_eq!(
                        batch.observations[time][row * config.observation_dim()],
                        first + time as f32
                    );
                }
            }
        }
    }

    #[test]
    #[ignore = "requires separately guarded GPU; device prefix readback, eviction and refresh match stored host rows"]
    fn device_replay_prefix_matches_host_storage() {
        device_replay_matches_host(false);
    }

    #[test]
    #[ignore = "requires separately guarded GPU; byte-packed device observations restore the stored host rows exactly"]
    fn compact_device_replay_matches_host_storage() {
        device_replay_matches_host(true);
    }

    fn device_replay_matches_host(compact: bool) {
        use std::sync::Arc;
        let gpu = Arc::new(crate::init_gpu_context().unwrap());
        if let Ok(expected) = std::env::var("KINDLE_EXPECT_DEVICE_NAME") {
            let info = gpu.device_information();
            assert_eq!(info.device_name, expected);
            assert!(!info.is_software_emulated);
            let memory = gpu.memory_stats();
            assert!(memory.budget.saturating_sub(memory.usage) >= 2 << 30);
        }
        let mut config = DreamerConfig::tiny(3);
        config.observation_kind = super::super::ObservationKind::rgb(32);
        config.batch_length = 16;
        config.world_backprop_length = 16;
        config.replay_context = 9;
        config.replay_capacity = 64;
        config.replay_compact_rgb = compact;
        config.check().unwrap();
        let size = config.network();
        let latent = size.stoch * size.classes;
        let mut graph = meganeura::Graph::new();
        let observations = graph.input("observation", &[2, config.observation_dim()]);
        let deters = graph.input("previous_deter", &[2, size.deter]);
        let stochs = graph.input("previous_stoch", &[2, latent]);
        graph.set_outputs(vec![observations, deters, stochs]);
        let mut session =
            super::super::runtime::build_session(&graph, &gpu, meganeura::Mode::Inference, false);
        let mut host = SequenceReplay::with_streams(64, 2);
        let mut device = SequenceReplay::with_streams(64, 2);
        device.enable_device(Arc::clone(&gpu), &config);
        for time in 0..40 {
            let mut observations = Vec::new();
            let mut deters = Vec::new();
            let mut stochs = Vec::new();
            let mut arrivals = Vec::new();
            for stream in 0..2 {
                let mut arrival = frame(stream * 100 + time, &config);
                if compact {
                    // Every byte level, in an order that differs per frame.
                    let values = (0..config.observation_dim())
                        .map(|i| ((i * 7 + (stream * 100 + time) * 31) % 256) as f32 / 255.0 - 0.5)
                        .collect();
                    arrival.observation = Observation::rgb(values, config.observation_grid());
                }
                if time == 0 || (stream == 1 && time == 14) {
                    arrival.flags.is_first = true;
                    arrival.previous_action = None;
                }
                arrivals.push((
                    stream,
                    arrival.previous_action.clone(),
                    arrival.reward,
                    arrival.flags,
                    None,
                ));
                observations.extend_from_slice(arrival.observation.as_slice());
                deters.extend_from_slice(&arrival.deter);
                stochs.extend_from_slice(&arrival.stoch);
                host.push_stream(stream, arrival, &config);
            }
            session.set_input("observation", &observations);
            session.set_input("previous_deter", &deters);
            session.set_input("previous_stoch", &stochs);
            device.push_device(&session, &arrivals, &config);
            device.wait_device();
        }
        let mut host_rng = StdRng::seed_from_u64(73);
        let mut device_rng = host_rng.clone();
        let mut resets = 0;
        for _ in 0..16 {
            let left = host.sample(&config, &mut host_rng).unwrap();
            let right = device.sample(&config, &mut device_rng).unwrap();
            assert_eq!(left.initial_deter, right.initial_deter);
            assert_eq!(left.initial_stoch, right.initial_stoch);
            assert_eq!(left.observations, right.observations);
            assert_eq!(left.previous_actions, right.previous_actions);
            assert_eq!(left.rewards, right.rewards);
            assert_eq!(left.flags, right.flags);
            assert_eq!(left.frame_indices, right.frame_indices);
            let (lp, rp) = (
                left.prefix.as_ref().unwrap(),
                right.prefix.as_ref().unwrap(),
            );
            assert_eq!(lp.observations, rp.observations);
            assert_eq!(lp.previous_actions, rp.previous_actions);
            assert_eq!(lp.flags, rp.flags);
            resets += lp
                .flags
                .iter()
                .flatten()
                .filter(|flag| flag.is_first)
                .count();
            let deters = vec![vec![123.0; 2 * size.deter]; 16];
            let stochs = vec![vec![456.0; 2 * latent]; 16];
            host.update_context(&left, &deters, &stochs, &config);
            device.update_context(&right, &deters, &stochs, &config);
        }
        assert!(resets > 0);
    }

    #[test]
    fn replay_preserves_episode_boundaries_and_action_alignment() {
        let mut config = DreamerConfig::tiny(3);
        config.batch_size = 1;
        config.batch_length = 3;
        let mut replay = SequenceReplay::new(16);

        replay.push(frame(0, &config), &config);
        let mut terminal = frame(1, &config);
        terminal.flags.is_last = true;
        terminal.flags.is_terminal = true;
        let terminal_flags = terminal.flags;
        replay.push(terminal, &config);
        let mut reset = frame(2, &config);
        reset.previous_action = None;
        reset.reward = Reward::default();
        reset.flags.is_first = true;
        let reset_flags = reset.flags;
        replay.push(reset, &config);
        replay.push(frame(3, &config), &config);

        let mut rng = StdRng::seed_from_u64(1);
        let batch = replay.sample(&config, &mut rng).unwrap();

        assert_eq!(batch.flags[0][0], terminal_flags);
        assert_eq!(batch.flags[1][0], reset_flags);
        assert_eq!(batch.flags[2][0], FrameFlags::default());
        assert_eq!(batch.previous_actions[0], vec![0.0, 1.0, 0.0]);
        assert_eq!(batch.previous_actions[1], vec![0.0, 0.0, 0.0]);
        assert_eq!(batch.previous_actions[2], vec![1.0, 0.0, 0.0]);
    }

    #[test]
    fn d3_prefill_counts_complete_sequence_starts() {
        let mut config = DreamerConfig::tiny(3);
        config.batch_size = 2;
        config.batch_length = 4;
        let mut replay = SequenceReplay::new(16);
        for index in 0..11 {
            replay.push(frame(index, &config), &config);
        }
        assert_eq!(replay.valid_sequence_count(&config), 7);
        replay.push(frame(11, &config), &config);
        assert_eq!(replay.valid_sequence_count(&config), 8);
    }

    #[test]
    fn d3_online_queue_precedes_uniform_sampling() {
        let mut config = DreamerConfig::tiny(3);
        config.batch_size = 2;
        config.batch_length = 3;
        let mut replay = SequenceReplay::new(16);
        for index in 0..9 {
            replay.push(frame(index, &config), &config);
        }

        let mut rng = StdRng::seed_from_u64(1);
        let batch = replay.sample(&config, &mut rng).unwrap();
        assert_eq!(batch.frame_indices[0], vec![(0, 2), (0, 6)]);
    }

    #[test]
    fn replay_prefix_fresh_starts_skip_whole_prefix_and_training_windows() {
        let mut config = DreamerConfig::tiny(3);
        config.batch_size = 2;
        config.batch_length = 3;
        config.replay_context = 9;
        let mut replay = SequenceReplay::new(32);
        for index in 0..25 {
            replay.push(frame(index, &config), &config);
        }
        assert_eq!(replay.valid_sequence_count(&config), 14);
        let batch = replay
            .sample(&config, &mut StdRng::seed_from_u64(1))
            .unwrap();
        assert_eq!(batch.initial_deter[0], 1.0);
        assert_eq!(batch.initial_deter[config.network().deter], 13.0);
        assert_eq!(batch.frame_indices[0], vec![(0, 10), (0, 22)]);
        assert!(replay.fresh_starts.is_empty());
    }

    #[test]
    fn evicted_online_sequences_are_pruned() {
        let mut config = DreamerConfig::tiny(3);
        config.batch_size = 1;
        config.batch_length = 3;
        let mut replay = SequenceReplay::new(4);
        for index in 0..9 {
            replay.push(frame(index, &config), &config);
        }

        let mut rng = StdRng::seed_from_u64(1);
        let batch = replay.sample(&config, &mut rng).unwrap();
        assert_eq!(batch.frame_indices[0], vec![(0, 1)]);
        assert_eq!(batch.observations[0][0], 6.0);
    }

    #[test]
    fn terminal_implies_last() {
        let config = DreamerConfig::tiny(2);
        let mut invalid = frame(1, &config);
        invalid.flags.is_terminal = true;
        let result = std::panic::catch_unwind(|| invalid.validate(&config));
        assert!(result.is_err());
    }

    #[test]
    fn vector_sequences_never_cross_streams_even_after_eviction_and_refresh() {
        let mut config = DreamerConfig::tiny(3);
        config.batch_size = 8;
        config.batch_length = 3;
        let mut replay = SequenceReplay::with_streams(19, 3);
        for tick in 0..30 {
            for stream in 0..3 {
                // Unequal arrival rates and a shared global eviction budget.
                if stream == 2 && tick % 2 == 0 {
                    continue;
                }
                let index = replay.streams[stream].total_frames as usize;
                replay.push_stream(stream, frame(stream * 100 + index, &config), &config);
            }
        }
        assert_eq!(replay.len(), 19);
        assert_eq!(replay.valid_sequence_count(&config), 10);
        let mut rng = StdRng::seed_from_u64(17);
        for _ in 0..20 {
            let batch = replay.sample(&config, &mut rng).unwrap();
            for row in 0..config.batch_size {
                let (stream, index) = batch.frame_indices[0][row];
                for time in 0..config.batch_length {
                    assert_eq!(batch.frame_indices[time][row], (stream, index + time));
                    assert_eq!(
                        batch.observations[time][row * config.observation_dim()],
                        batch.observations[0][row * config.observation_dim()] + time as f32
                    );
                    assert_eq!((batch.rewards[time][row] / 100.0) as usize, stream);
                }
            }
            let size = config.network();
            let deter = vec![vec![123.0; config.batch_size * size.deter]; config.batch_length];
            let stoch = vec![
                vec![456.0; config.batch_size * size.stoch * size.classes];
                config.batch_length
            ];
            replay.update_context(&batch, &deter, &stoch, &config);
            for indices in &batch.frame_indices {
                for &(stream, index) in indices {
                    let FrameValues::Host { deter, stoch, .. } =
                        &replay.streams[stream].frames[index].values
                    else {
                        panic!("expected host fixture")
                    };
                    assert_eq!(deter[0], 123.0);
                    assert_eq!(stoch[0], 456.0);
                }
            }
        }
    }

    #[test]
    fn replay_encodes_multi_head_action_indices_across_components() {
        use super::super::action::{ActionComponent, ActionSpec};

        let spec = ActionSpec::new(vec![
            ActionComponent::MultiBinary { count: 4 },
            ActionComponent::Continuous { dims: 2, bins: 7 },
            ActionComponent::SpatialPointer {
                height: 4,
                width: 4,
            },
        ]);
        let config = DreamerConfig::tiny_with_action_spec(spec.clone());
        let size = config.network();
        let mut replay = SequenceReplay::new(64);
        for index in 0..16 {
            let action = (index > 0).then(|| {
                ActionIndices::from_slice(&[
                    index % 2,
                    (index / 2) % 2,
                    1,
                    0,
                    index % 7,
                    (index + 3) % 7,
                    index % 16,
                ])
            });
            replay.push(
                ReplayFrame {
                    observation: Observation::from_vec(vec![
                        index as f32;
                        config.observation_dim()
                    ]),
                    previous_action: action,
                    reward: Reward {
                        extrinsic: 0.0,
                        intrinsic: 0.0,
                    },
                    flags: FrameFlags {
                        is_first: index == 0,
                        ..FrameFlags::default()
                    },
                    deter: vec![0.0; size.deter].into_boxed_slice(),
                    stoch: vec![0.0; size.stoch * size.classes].into_boxed_slice(),
                },
                &config,
            );
        }
        let mut rng = StdRng::seed_from_u64(5);
        let batch = replay.sample(&config, &mut rng).unwrap();
        let dim = config.action_dim();
        assert_eq!(dim, 4 * 2 + 2 * 7 + 16);
        for actions in batch.previous_actions.iter().take(config.batch_length) {
            for row in 0..config.batch_size {
                let slice = &actions[row * dim..(row + 1) * dim];
                let ones = slice.iter().filter(|&&v| v == 1.0).count();
                assert_eq!(ones, spec.head_count());
            }
        }
    }

    #[test]
    fn demo_frames_are_pinned_across_online_eviction_and_mixed_into_batches() {
        let mut config = DreamerConfig::tiny(3);
        config.batch_size = 4;
        config.demo_replay_fraction = 0.25;
        let size = config.network();
        let mut replay = SequenceReplay::new(32);
        for i in 0..10 {
            replay.push(
                ReplayFrame {
                    observation: Observation::from_vec(vec![1.0; config.observation_dim()]),
                    previous_action: (i > 0).then(|| ActionIndices::single(i % 3)),
                    reward: Reward::default(),
                    flags: FrameFlags {
                        is_first: i == 0,
                        is_demo: true,
                        ..FrameFlags::default()
                    },
                    deter: vec![0.0; size.deter].into_boxed_slice(),
                    stoch: vec![0.0; size.stoch * size.classes].into_boxed_slice(),
                },
                &config,
            );
        }
        assert_eq!(replay.demo_len(), 10);
        // Push 100 online frames (> capacity 32): pinned demo frames must survive.
        for i in 0..100 {
            replay.push(
                ReplayFrame {
                    observation: Observation::from_vec(vec![0.0; config.observation_dim()]),
                    previous_action: (i > 0).then(|| ActionIndices::single(0)),
                    reward: Reward::default(),
                    flags: FrameFlags {
                        is_first: i == 0,
                        ..FrameFlags::default()
                    },
                    deter: vec![0.0; size.deter].into_boxed_slice(),
                    stoch: vec![0.0; size.stoch * size.classes].into_boxed_slice(),
                },
                &config,
            );
        }
        assert_eq!(replay.demo_len(), 10);
        let mut rng = StdRng::seed_from_u64(42);
        let batch = replay.sample(&config, &mut rng).expect("mixed batch");
        let demo_rows = (0..config.batch_size)
            .filter(|&row| batch.flags[0][row].is_demo)
            .count();
        assert_eq!(demo_rows, 1, "expected 25% of batch_size=4 to be demo rows");
    }

    #[test]
    fn episodic_memory_batch_is_causal_and_deduplicates_corridor_frames() {
        use super::super::ObservationKind;
        let mut config = DreamerConfig::tiny(3);
        config.observation_kind = ObservationKind::rgb(32);
        config.batch_size = 1;
        config.batch_length = 4;
        config.replay_context = 1;
        config.episodic_memory_slots = 8;

        // Verify RGB frame and centered CHW observation summaries match.
        let mut rgb_bytes = vec![0u8; 32 * 32 * 3];
        for y in 0..32 {
            for x in 0..32 {
                let off = (y * 32 + x) * 3;
                rgb_bytes[off] = (x * 7) as u8;
                rgb_bytes[off + 1] = (y * 5) as u8;
                rgb_bytes[off + 2] = 128;
            }
        }
        let rgb_frame = RgbFrame::new(32, 32, rgb_bytes.clone());
        let mut chw = vec![0.0f32; 3 * 32 * 32];
        for y in 0..32 {
            for x in 0..32 {
                let off = (y * 32 + x) * 3;
                for c in 0..3 {
                    chw[c * 32 * 32 + y * 32 + x] = f32::from(rgb_bytes[off + c]) / 255.0 - 0.5;
                }
            }
        }
        let s_rgb = summarize_rgb_frame(&rgb_frame);
        let s_obs = summarize_observation(&chw, &config);
        for (&a, &b) in s_rgb.iter().zip(&s_obs) {
            assert!((a - b).abs() < 1e-6, "summary mismatch: {a} vs {b}");
        }

        // Build a 40-step episode: step 0 = bright red cue, steps 1..40 = identical dark corridor.
        let size = config.network();
        let make_obs = |r: f32, g: f32, b: f32| {
            let mut vals = vec![0.0f32; 3 * 32 * 32];
            vals[0..32 * 32].fill(r);
            vals[32 * 32..2 * 32 * 32].fill(g);
            vals[2 * 32 * 32..3 * 32 * 32].fill(b);
            Observation::rgb(vals, 32)
        };
        let mut replay = SequenceReplay::new(128);
        for step in 0..40 {
            let obs = if step == 0 {
                make_obs(0.45, -0.45, -0.45)
            } else {
                make_obs(-0.4, -0.4, -0.4)
            };
            replay.push(
                ReplayFrame {
                    observation: obs,
                    previous_action: (step > 0).then(|| ActionIndices::single(0)),
                    reward: Reward::default(),
                    flags: FrameFlags {
                        is_first: step == 0,
                        is_last: step == 39,
                        is_terminal: step == 39,
                        is_demo: false,
                    },
                    deter: vec![0.0; size.deter].into_boxed_slice(),
                    stoch: vec![0.0; size.stoch * size.classes].into_boxed_slice(),
                },
                &config,
            );
        }
        // Start a second episode at step 40 with a green cue to verify ring reset on is_first.
        for step in 0..6 {
            let obs = if step == 0 {
                make_obs(-0.45, 0.45, -0.45)
            } else {
                make_obs(-0.4, -0.4, -0.4)
            };
            replay.push(
                ReplayFrame {
                    observation: obs,
                    previous_action: (step > 0).then(|| ActionIndices::single(1)),
                    reward: Reward::default(),
                    flags: FrameFlags {
                        is_first: step == 0,
                        ..FrameFlags::default()
                    },
                    deter: vec![0.0; size.deter].into_boxed_slice(),
                    stoch: vec![0.0; size.stoch * size.classes].into_boxed_slice(),
                },
                &config,
            );
        }

        // Verify ring deduplication directly: 1 cue + 39 corridor frames -> only 2 slots used!
        let mut ring = EpisodicRing::new(8);
        assert!(ring.push_if_novel(summarize_observation(
            make_obs(0.45, -0.45, -0.45).as_slice(),
            &config
        )));
        for _ in 1..40 {
            ring.push_if_novel(summarize_observation(
                make_obs(-0.4, -0.4, -0.4).as_slice(),
                &config,
            ));
        }
        assert_eq!(ring.len(), 2, "corridor frames must deduplicate to 1 slot");

        let mut rng = StdRng::seed_from_u64(17);
        let slots_with_null = config.episodic_memory_slots + 1;
        let mut saw_late_cue = false;
        let mut saw_reset = false;
        for _ in 0..200 {
            let batch = replay.sample(&config, &mut rng).unwrap();
            for t in 0..config.batch_length {
                let mem = &batch.episodic_memory[t];
                let bias = &batch.episodic_bias[t];
                assert_eq!(mem.len(), slots_with_null * EPISODIC_SUMMARY_DIM);
                assert_eq!(bias.len(), slots_with_null);
                // Null slot always has bias 0.0 and zero values.
                assert_eq!(bias[config.episodic_memory_slots], 0.0);
                let null_slice = &mem[config.episodic_memory_slots * EPISODIC_SUMMARY_DIM..];
                assert!(null_slice.iter().all(|&v| v == 0.0));
                if batch.flags[t][0].is_first {
                    saw_reset = true;
                    // On is_first, M_{<=0} contains only frame 0 in slot 0; later slots are masked.
                    assert_eq!(bias[0], 0.0);
                    assert!(
                        bias[1..config.episodic_memory_slots]
                            .iter()
                            .all(|&b| b == EPISODIC_EMPTY_BIAS)
                    );
                } else {
                    // Slot 0 must be active and hold either the red or green cue from step 0.
                    assert_eq!(bias[0], 0.0);
                    let r = mem[0];
                    let g = mem[1];
                    if (r - 0.45).abs() < 1e-4 && (g + 0.45).abs() < 1e-4 {
                        saw_late_cue = true;
                    }
                }
            }
        }
        assert!(saw_late_cue, "red cue from step 0 must persist in slot 0");
        assert!(saw_reset, "expected at least one sampled episode boundary");
    }
}

//! Synchronous vector collection for one learner. No independent model replicas.

use super::super::acting_gpu::ActingGpu;
use super::*;
use crate::dreamer::ObservationKind;
use crate::vision::{
    levjepa::LeVJepaPerception,
    preprocess_gpu::{GpuFrame, GpuPreprocessor},
};

struct LiveStream {
    policy_rng: StdRng,
    posterior_rng: StdRng,
    episodic_ring: EpisodicRing,
    active: bool,
    needs_reset: bool,
    pending_action: Option<ActionIndices>,
}

pub(super) struct VectorCore {
    acting: ActingGpu,
    copies: DeviceCopies,
    pub(super) learner: Box<DreamerCore>,
    streams: Vec<LiveStream>,
    observe: Session,
    policy: Session,
    diagnostics: Option<Session>,
    action_temperature: Option<f32>,
    action_unimix: Option<f32>,
    use_ema_acting: bool,
}

fn check_action_temperature(temperature: f32) -> Result<(), &'static str> {
    if !temperature.is_normal() || temperature <= 0.0 {
        return Err("action temperature must be a positive normal finite F32 value");
    }
    Ok(())
}

fn check_capacity(config: &DreamerConfig, streams: usize) -> Result<(), &'static str> {
    if config.visitation_bonus {
        return Err(
            "GPU collection does not support host hash visitation; supply adapter intrinsic rewards instead",
        );
    }
    if streams == 0 {
        return Err("at least one environment is required");
    }
    let needed = (config.replay_context + config.batch_length - 1)
        .checked_mul(streams)
        .and_then(|context| context.checked_add(config.replay_warmup_sequences()));
    if needed.is_none_or(|needed| needed > config.replay_capacity) {
        return Err("replay capacity cannot warm up this many independent streams");
    }
    Ok(())
}

fn check_action_overrides(
    overrides: &[Option<usize>],
    streams: usize,
    action_count: usize,
) -> Result<(), &'static str> {
    if overrides.len() != streams {
        return Err("action overrides must have one entry per stream");
    }
    if overrides
        .iter()
        .flatten()
        .any(|&action| action >= action_count)
    {
        return Err("action override is outside the action vocabulary");
    }
    Ok(())
}

#[cfg(test)]
fn select_action(
    logits: &[f32],
    unimix: f32,
    mode: ActionMode,
    rng: &mut StdRng,
    override_action: Option<usize>,
) -> usize {
    let mut probabilities = vec![0.0; logits.len()];
    softmax_unimix(logits, unimix, &mut probabilities);
    let proposed = match mode {
        ActionMode::Sample => sample_probabilities(&probabilities, rng),
        ActionMode::Greedy => argmax(&probabilities),
    };
    override_action.unwrap_or(proposed)
}

impl VectorCore {
    fn new(learner: DreamerCore, streams: usize) -> Self {
        Self::new_with_ema(learner, streams, false)
    }

    fn new_restored(learner: DreamerCore, streams: usize) -> Self {
        let use_ema = learner.learner_step > 0 || learner.environment_step > 0;
        Self::new_with_ema(learner, streams, use_ema)
    }

    fn new_with_ema(mut learner: DreamerCore, streams: usize, use_ema_acting: bool) -> Self {
        check_capacity(&learner.config, streams).unwrap();
        assert_eq!(learner.replay_len(), 0);
        learner.collection_streams = streams;
        learner.replay = SequenceReplay::with_streams(learner.config.replay_capacity, streams);
        learner
            .replay
            .enable_device(Arc::clone(&learner.gpu), &learner.config);
        assert!(
            learner.visitation.is_none(),
            "GPU collection does not support host hash visitation"
        );
        let config = &learner.config;
        let mut observe = build_session(
            &world::build_observe_graph(config, streams),
            &learner.gpu,
            Mode::Inference,
            false,
        );
        let mut policy = build_session(
            &behavior::build_actor_inference_graph(config, streams),
            &learner.gpu,
            Mode::Inference,
            false,
        );
        let world_source = if use_ema_acting && config.world_ema_rate.is_some() {
            &mut learner.world_observe_live
        } else {
            &mut learner.world_train
        };
        share_matching(world_source, &mut observe, "world.");
        if config.episodic_memory_slots > 0 {
            share_matching(world_source, &mut policy, "world.episodic_memory.");
        }
        let policy_source = if use_ema_acting && config.policy_ema_rate.is_some() {
            &mut learner.policy_live
        } else {
            &mut learner.behavior_train
        };
        share_matching(policy_source, &mut policy, "behavior.actor.");
        let acting = ActingGpu::new(Arc::clone(&learner.gpu), config, streams);
        let copies = DeviceCopies::new(Arc::clone(&learner.gpu));
        let size = config.network();
        observe.set_input("previous_deter", &vec![0.0; streams * size.deter]);
        observe.set_input(
            "previous_stoch",
            &vec![0.0; streams * size.stoch * size.classes],
        );
        let streams = (0..streams)
            .map(|stream| {
                let seed = config.seed.wrapping_add(stream as u64);
                let rngs = if learner.environment_step == 0 && learner.learner_step == 0 {
                    DreamerRngs::new(seed)
                } else {
                    DreamerRngs::resumed(seed, learner.learner_step, learner.environment_step)
                };
                LiveStream {
                    policy_rng: rngs.policy,
                    posterior_rng: rngs.live_posterior,
                    episodic_ring: EpisodicRing::new(config.episodic_memory_slots),
                    active: false,
                    needs_reset: false,
                    pending_action: None,
                }
            })
            .collect();
        Self {
            acting,
            copies,
            learner: Box::new(learner),
            streams,
            observe,
            policy,
            diagnostics: None,
            action_temperature: None,
            action_unimix: None,
            use_ema_acting,
        }
    }

    fn set_action_temperature_for_evaluation(
        &mut self,
        temperature: f32,
    ) -> Result<(), &'static str> {
        check_action_temperature(temperature)?;
        if self.streams.iter().any(|stream| stream.active) {
            return Err("action temperature must be selected before the first observation");
        }
        self.action_temperature = Some(temperature);
        Ok(())
    }

    fn set_action_unimix_for_evaluation(&mut self, unimix: f32) -> Result<(), &'static str> {
        if !(0.0..1.0).contains(&unimix) {
            return Err("action unimix must be in [0, 1)");
        }
        if self.streams.iter().any(|stream| stream.active) {
            return Err("action unimix must be selected before the first observation");
        }
        self.action_unimix = Some(unimix);
        Ok(())
    }

    fn check_arrivals(&self, arrivals: impl Iterator<Item = (usize, FrameFlags, Reward)>) {
        let mut seen = vec![false; self.streams.len()];
        for (id, flags, reward) in arrivals {
            assert!(id < seen.len() && !seen[id], "invalid or repeated stream");
            seen[id] = true;
            assert!(reward.extrinsic.is_finite() && reward.intrinsic.is_finite());
            assert!(!flags.is_terminal || flags.is_last);
            let stream = &self.streams[id];
            if flags.is_first {
                assert!(!flags.is_last && !flags.is_terminal);
                assert!(
                    stream.pending_action.is_none(),
                    "cannot reset a pending action"
                );
                assert!(
                    !stream.active || stream.needs_reset,
                    "reset requires an episode boundary"
                );
            } else {
                assert!(stream.pending_action.is_some(), "act must precede observe");
            }
        }
    }

    fn ingest(&mut self, arrivals: Vec<(usize, Observation, FrameFlags, Reward)>) -> Vec<Reward> {
        self.check_arrivals(arrivals.iter().map(|a| (a.0, a.2, a.3)));
        if arrivals.is_empty() {
            return Vec::new();
        }
        self.acting.wait();
        self.learner.replay.wait_device();
        let mut observations =
            vec![0.0; self.streams.len() * self.learner.config.observation_dim()];
        let width = self.learner.config.observation_dim();
        for (id, observation, _, _) in &arrivals {
            observations[id * width..(id + 1) * width].copy_from_slice(observation.as_slice());
        }
        let use_episodic = self.learner.config.episodic_memory_slots > 0;
        let summaries = use_episodic.then(|| {
            let mut list = vec![None; self.streams.len()];
            for (id, observation, _, _) in &arrivals {
                list[*id] = Some(summarize_observation(
                    observation.as_slice(),
                    &self.learner.config,
                ));
            }
            list
        });
        self.observe.set_input("observation", &observations);
        self.ingest_prepared(
            &arrivals.iter().map(|a| (a.0, a.2, a.3)).collect::<Vec<_>>(),
            summaries.as_deref(),
        )
    }

    #[cfg(test)]
    fn feature(&mut self, stream: usize) -> Vec<f32> {
        if let Ok(expected) = std::env::var("KINDLE_EXPECT_DEVICE_NAME") {
            let device = self.learner.gpu_device();
            assert!(!device.is_software_emulated);
            assert_eq!(device.device_name, expected);
            let memory = self.learner.gpu_memory_budget();
            assert!(memory.budget_bytes.saturating_sub(memory.usage_bytes) >= 2 << 30);
            eprintln!("device={} memory={memory:?}", device.device_name);
        }
        let width = self.learner.config.feature_dim();
        let mut source = self.policy.input_buffer("feature").unwrap();
        source.offset += (stream * width * 4) as u64;
        let mut values = vec![0.0; width];
        self.learner
            .readback
            .read_regions(&mut [(source, &mut values)]);
        values
    }

    fn ingest_encoded(
        &mut self,
        perception: &LeVJepaPerception,
        arrivals: &[(usize, FrameFlags, Reward)],
        summaries: Option<&[Option<[f32; EPISODIC_SUMMARY_DIM]>]>,
    ) -> Vec<Reward> {
        if arrivals.is_empty() {
            return Vec::new();
        }
        self.copies.copy(&[DeviceCopy {
            source: (perception.session(), ExternalSlot::Output(0)),
            target: (&self.observe, "observation"),
            target_offset_bytes: 0,
        }]);
        self.ingest_prepared(arrivals, summaries)
    }

    fn ingest_prepared(
        &mut self,
        arrivals: &[(usize, FrameFlags, Reward)],
        summaries: Option<&[Option<[f32; EPISODIC_SUMMARY_DIM]>]>,
    ) -> Vec<Reward> {
        self.check_arrivals(arrivals.iter().copied());
        let config = &self.learner.config;
        let size = config.network();
        let rows = self.streams.len();
        let dim = config.action_dim();
        let spec = config.action_spec();
        let mut actions = vec![0.0; rows * dim];
        let mut keep_deter = vec![0.0; rows * size.deter];
        let mut keep_stoch = vec![0.0; rows * size.stoch * size.classes];
        let mut keep_action = vec![0.0; rows * dim];
        let mut active = vec![0; rows];
        let mut draws = vec![0.0; rows * size.stoch];
        for &(id, flags, _) in arrivals {
            active[id] = 1;
            for draw in &mut draws[id * size.stoch..(id + 1) * size.stoch] {
                *draw = self.streams[id].posterior_rng.random();
            }
            if !flags.is_first {
                let pending = self.streams[id]
                    .pending_action
                    .as_ref()
                    .expect("pending action checked by check_arrivals");
                spec.encode_one_hot(
                    pending.as_u16_slice(),
                    &mut actions[id * dim..(id + 1) * dim],
                );
                keep_deter[id * size.deter..(id + 1) * size.deter].fill(1.0);
                keep_stoch[id * size.stoch * size.classes..(id + 1) * size.stoch * size.classes]
                    .fill(1.0);
                keep_action[id * dim..(id + 1) * dim].fill(1.0);
            }
        }
        self.observe.wait();
        for (name, values) in [
            ("previous_action", &actions),
            ("keep_deter", &keep_deter),
            ("keep_stoch", &keep_stoch),
            ("keep_action", &keep_action),
        ] {
            self.observe.set_input(name, values);
        }
        self.observe.step();
        self.acting.posterior(
            &self.observe,
            &self.policy,
            &active,
            &draws,
            ActionMode::Sample,
        );
        let episodic_slots = config.episodic_memory_slots;
        if episodic_slots > 0 {
            let slots_with_null = episodic_slots + 1;
            let mem_width = slots_with_null * EPISODIC_SUMMARY_DIM;
            let mut mem = vec![0.0; rows * mem_width];
            let mut bias = vec![0.0; rows * slots_with_null];
            for &(id, flags, _) in arrivals {
                if flags.is_first {
                    self.streams[id].episodic_ring.clear();
                }
                if let Some(summary) = summaries.and_then(|s| s[id]) {
                    self.streams[id].episodic_ring.push_if_novel(summary);
                }
            }
            for (id, stream) in self.streams.iter().enumerate() {
                stream.episodic_ring.pack_into(
                    &mut mem[id * mem_width..(id + 1) * mem_width],
                    &mut bias[id * slots_with_null..(id + 1) * slots_with_null],
                );
            }
            self.policy.wait();
            self.policy.set_input("episodic_memory", &mem);
            self.policy.set_input("episodic_bias", &bias);
        }
        let frames: Vec<_> = arrivals
            .iter()
            .map(|&(id, flags, reward)| {
                let stream = &mut self.streams[id];
                let previous_action = stream.pending_action.take();
                stream.active = true;
                stream.needs_reset = flags.is_last;
                if !flags.is_first && !flags.is_demo {
                    self.learner.environment_step += 1;
                    self.learner.train_scheduler.observe(
                        config.train_ratio / (config.batch_size * config.batch_length) as f32,
                    );
                }
                let summary = summaries.and_then(|s| s[id]);
                (id, previous_action, reward, flags, summary)
            })
            .collect();
        self.learner
            .replay
            .push_device(&self.observe, &frames, config);
        arrivals.iter().map(|a| a.2).collect()
    }

    fn act(&mut self, mode: ActionMode) -> Vec<usize> {
        self.act_inner(mode, None, None)
    }

    fn act_with_overrides(
        &mut self,
        mode: ActionMode,
        overrides: &[Option<usize>],
    ) -> Result<Vec<usize>, &'static str> {
        check_action_overrides(
            overrides,
            self.streams.len(),
            self.learner.config.action_count,
        )?;
        Ok(self.act_inner(mode, Some(overrides), None))
    }

    pub(super) fn act_inner(
        &mut self,
        mode: ActionMode,
        overrides: Option<&[Option<usize>]>,
        mask: Option<&[bool]>,
    ) -> Vec<usize> {
        if let Some(mask) = mask {
            assert_eq!(
                mask.len(),
                self.streams.len() * self.learner.config.action_count
            );
            assert!(
                mask.chunks(self.learner.config.action_count)
                    .all(|row| row.iter().any(|&v| v))
            );
        }
        for stream in &self.streams {
            assert!(
                stream.active && !stream.needs_reset,
                "begin every episode before act"
            );
            assert!(
                stream.pending_action.is_none(),
                "observe every pending action first"
            );
        }
        self.policy.step();
        let draws: Vec<f32> = self
            .streams
            .iter_mut()
            .map(|stream| match mode {
                ActionMode::Sample => stream.policy_rng.random(),
                ActionMode::Greedy => 0.0,
            })
            .collect();
        let (temperature, unimix) = self
            .learner
            .config
            .acting_sampling_at(self.learner.learner_step);
        let selected = self.acting.actions(
            &self.policy,
            &draws,
            mode,
            mask,
            self.action_temperature.unwrap_or(temperature),
            self.action_unimix.unwrap_or(unimix),
        );
        let mut actions = vec![0.0; self.streams.len()];
        self.learner
            .readback
            .read_regions(&mut [(selected, &mut actions)]);
        actions
            .iter()
            .enumerate()
            .map(|(id, &proposed)| {
                assert!(
                    proposed.is_finite()
                        && proposed >= 0.0
                        && proposed < self.learner.config.action_count as f32
                        && proposed.fract() == 0.0,
                    "invalid GPU policy action: {proposed}"
                );
                let action = overrides.and_then(|a| a[id]).unwrap_or(proposed as usize);
                self.streams[id].pending_action = Some(ActionIndices::single(action));
                action
            })
            .collect()
    }

    pub(super) fn act_multi(
        &mut self,
        mode: ActionMode,
        mask: Option<&[bool]>,
    ) -> Vec<ActionIndices> {
        let dim = self.learner.config.action_dim();
        let spec = self.learner.config.action_spec();
        if let Some(mask) = mask {
            assert_eq!(mask.len(), self.streams.len() * dim);
        }
        for stream in &self.streams {
            assert!(
                stream.active && !stream.needs_reset,
                "begin every episode before act_multi"
            );
            assert!(
                stream.pending_action.is_none(),
                "observe every pending action first"
            );
        }
        self.policy.step();
        self.policy.wait();
        let mut logits = vec![0.0; self.streams.len() * dim];
        self.policy.read_output_by_index(0, &mut logits);
        let (temperature, unimix) = self
            .learner
            .config
            .acting_sampling_at(self.learner.learner_step);
        let temperature = self.action_temperature.unwrap_or(temperature);
        let unimix = self.action_unimix.unwrap_or(unimix);
        self.streams
            .iter_mut()
            .enumerate()
            .map(|(id, stream)| {
                let row_logits = &logits[id * dim..(id + 1) * dim];
                let row_mask = mask.map(|m| &m[id * dim..(id + 1) * dim]);
                let action = spec.sample_logits(
                    row_logits,
                    unimix,
                    temperature,
                    mode,
                    row_mask,
                    &mut stream.policy_rng,
                );
                stream.pending_action = Some(action.clone());
                action
            })
            .collect()
    }

    pub(super) fn learn(&mut self) -> Option<LearnReport> {
        assert!(
            self.action_temperature.is_none() && self.action_unimix.is_none(),
            "action temperature and unimix overrides are evaluation only"
        );
        let mut report = self.learner.learn()?;
        self.sync_live(&mut report);
        Some(report)
    }

    fn policy_inputs_and_logits(&mut self) -> Result<(Vec<f32>, Vec<f32>), &'static str> {
        if self
            .streams
            .iter()
            .any(|stream| !stream.active || stream.pending_action.is_none())
        {
            return Err("policy readback requires a pending action in every stream");
        }
        let rows = self.streams.len();
        let config = &self.learner.config;
        let mut features = vec![0.0; rows * config.feature_dim()];
        let mut logits = vec![0.0; rows * config.action_count];
        self.learner.readback.read_regions(&mut [
            (self.policy.input_buffer("feature").unwrap(), &mut features),
            (self.policy.output_buffer(0).unwrap(), &mut logits),
        ]);
        Ok((features, logits))
    }

    fn behavior_predictions(&mut self) -> Result<(Vec<f32>, Vec<f32>), &'static str> {
        if self
            .streams
            .iter()
            .any(|stream| !stream.active || stream.pending_action.is_none())
        {
            return Err("behavior predictions require a pending action in every stream");
        }
        let learner = &mut *self.learner;
        let config = &learner.config;
        let rows = self.streams.len();
        let session = self.diagnostics.get_or_insert_with(|| {
            let mut session = build_session(
                &behavior::build_diagnostic_graph(config, rows),
                &learner.gpu,
                Mode::Inference,
                false,
            );
            share_matching(&mut learner.behavior_train, &mut session, "behavior.value.");
            share_matching(&mut learner.world_train, &mut session, "world.exploration.");
            if config.episodic_memory_slots > 0 {
                share_matching(
                    &mut learner.world_train,
                    &mut session,
                    "world.episodic_memory.",
                );
            }
            session
        });
        sync_matching(&learner.behavior_train, session, "behavior.value.");
        sync_matching(&learner.world_train, session, "world.exploration.");
        if config.episodic_memory_slots > 0 {
            sync_matching(&learner.world_train, session, "world.episodic_memory.");
            let slots_with_null = config.episodic_memory_slots + 1;
            let mem_width = slots_with_null * EPISODIC_SUMMARY_DIM;
            let mut mem = vec![0.0; rows * mem_width];
            let mut bias = vec![0.0; rows * slots_with_null];
            for (id, stream) in self.streams.iter().enumerate() {
                stream.episodic_ring.pack_into(
                    &mut mem[id * mem_width..(id + 1) * mem_width],
                    &mut bias[id * slots_with_null..(id + 1) * slots_with_null],
                );
            }
            session.set_input("episodic_memory", &mem);
            session.set_input("episodic_bias", &bias);
        }
        if config.uses_disagreement() {
            let dim = config.action_dim();
            let spec = config.action_spec();
            let mut actions = vec![0.0; rows * dim];
            for (row, stream) in self.streams.iter().enumerate() {
                let pending = stream
                    .pending_action
                    .as_ref()
                    .expect("pending action required for behavior_predictions");
                spec.encode_one_hot(
                    pending.as_u16_slice(),
                    &mut actions[row * dim..(row + 1) * dim],
                );
            }
            session.set_input("action", &actions);
        }
        self.copies.copy(&[DeviceCopy {
            source: (&self.policy, ExternalSlot::Input("feature")),
            target: (session, "feature"),
            target_offset_bytes: 0,
        }]);
        session.step();
        let mut logits = vec![0.0; rows * config.value_bins];
        let mut bonuses = vec![0.0; rows];
        learner
            .readback
            .read_many(&mut [(session, 0, &mut logits), (session, 1, &mut bonuses)]);
        for bonus in &mut bonuses {
            *bonus *= config.intrinsic_reward_scale;
        }
        Ok((decode_rows(&logits, rows, &learner.bins), bonuses))
    }

    pub(super) fn read_diagnostics(&mut self) {
        assert_eq!(self.streams.len(), 1);
        let learner = &mut *self.learner;
        learner.readback.read_regions(&mut [
            (
                self.policy.input_buffer("feature").unwrap(),
                &mut learner.feature,
            ),
            (
                self.observe.input_buffer("previous_deter").unwrap(),
                &mut learner.deter,
            ),
            (
                self.observe.input_buffer("previous_stoch").unwrap(),
                &mut learner.stoch,
            ),
            (
                self.observe.input_buffer("observation").unwrap(),
                &mut learner.observation,
            ),
            (
                self.observe.output_buffer(3).unwrap(),
                &mut learner.encoded_observation,
            ),
        ]);
        learner.active = self.streams[0].active;
        if learner.config.episodic_memory_slots > 0 {
            learner.episodic_ring = self.streams[0].episodic_ring.clone();
        }
    }

    fn learn_scheduled(&mut self, maximum_updates: usize) -> Vec<LearnReport> {
        assert!(
            self.action_temperature.is_none() && self.action_unimix.is_none(),
            "action temperature and unimix overrides are evaluation only"
        );
        let mut reports = self.learner.learn_scheduled(maximum_updates);
        if let Some(last) = reports.last_mut() {
            self.sync_live(last);
        }
        reports
    }

    fn sync_live(&mut self, last: &mut LearnReport) {
        let started = Instant::now();
        let world_source = if self.use_ema_acting && self.learner.config.world_ema_rate.is_some() {
            &self.learner.world_observe_live
        } else {
            &self.learner.world_train
        };
        sync_matching(world_source, &mut self.observe, "world.");
        if self.learner.config.episodic_memory_slots > 0 {
            sync_matching(world_source, &mut self.policy, "world.episodic_memory.");
        }
        let world = started.elapsed().as_secs_f64();
        let started = Instant::now();
        let actor_source = if self.use_ema_acting && self.learner.config.policy_ema_rate.is_some() {
            &self.learner.policy_live
        } else {
            &self.learner.behavior_train
        };
        sync_matching(actor_source, &mut self.policy, "behavior.actor.");
        let behavior = started.elapsed().as_secs_f64();
        last.timing.world_sync_seconds += world;
        last.timing.behavior_sync_seconds += behavior;
        last.timing.total_seconds += world + behavior;
    }
}

/// Small-image or symbolic observations with a jointly learned encoder.
///
/// The adapter supplies losslessly packed `[7 * 7, 64]` observations. It does
/// not supply pretrained features, privileged reward information or an RSSM
/// state. Batched belief/policy, replay and learning use the same GPU path as
/// the pixel agent; only the frozen LeVJEPA frontend is bypassed.
pub struct FeatureVectorAgent {
    core: VectorCore,
}

impl FeatureVectorAgent {
    pub fn new(config: DreamerConfig, streams: usize) -> Result<Self, Box<dyn std::error::Error>> {
        config.check()?;
        check_capacity(&config, streams)?;
        if config.observation_kind != ObservationKind::Features {
            return Err(
                "FeatureVectorAgent requires supplied features, not pixel/causal replay".into(),
            );
        }
        Ok(Self {
            core: VectorCore::new(DreamerCore::new(config)?, streams),
        })
    }

    pub fn learner(&self) -> &DreamerCore {
        &self.core.learner
    }

    pub fn stream_count(&self) -> usize {
        self.core.streams.len()
    }

    pub fn training_debt(&self) -> f32 {
        self.core.learner.train_scheduler.credit
    }

    pub fn begin_episodes(&mut self, observations: Vec<(usize, Observation)>) {
        self.core.ingest(
            observations
                .into_iter()
                .map(|(id, observation)| {
                    (
                        id,
                        observation,
                        FrameFlags {
                            is_first: true,
                            ..Default::default()
                        },
                        Reward::default(),
                    )
                })
                .collect(),
        );
    }

    pub fn act(&mut self, mode: ActionMode) -> Vec<usize> {
        self.core.act(mode)
    }

    /// Choose multi-head actions across every stream for any composable [`ActionSpec`].
    pub fn act_multi(&mut self, mode: ActionMode, mask: Option<&[bool]>) -> Vec<ActionIndices> {
        self.core.act_multi(mode, mask)
    }

    pub fn observe(
        &mut self,
        arrivals: Vec<(usize, Observation, FrameFlags, Reward)>,
    ) -> Vec<Reward> {
        self.core.ingest(arrivals)
    }

    pub fn learn_scheduled(&mut self, maximum_updates: usize) -> Vec<LearnReport> {
        self.core.learn_scheduled(maximum_updates)
    }

    pub fn save_checkpoint(&mut self, path: impl AsRef<Path>) -> io::Result<()> {
        self.core.learner.save_checkpoint(path)
    }
}

impl Drop for FeatureVectorAgent {
    fn drop(&mut self) {
        self.core.acting.wait();
        self.core.copies.wait();
        self.core.learner.replay.wait_device();
    }
}

#[allow(clippy::large_enum_variant)]
enum VectorPerception {
    Causal(LeVJepaPerception),
    Learned(GpuPreprocessor),
}

impl VectorPerception {
    fn ingest(
        &mut self,
        core: &mut VectorCore,
        frames: &[(usize, &RgbFrame)],
        metadata: &[(usize, FrameFlags, Reward)],
    ) -> Vec<Reward> {
        let summaries = (core.learner.config.episodic_memory_slots > 0).then(|| {
            let mut list = vec![None; core.streams.len()];
            for &(id, frame) in frames {
                list[id] = Some(summarize_rgb_frame(frame));
            }
            list
        });
        match self {
            Self::Causal(perception) => {
                let frames = frames
                    .iter()
                    .zip(metadata)
                    .map(|(&(id, frame), &(_, flags, _))| (id, frame, flags.is_first))
                    .collect::<Vec<_>>();
                perception.submit_frames_rgb8(&frames);
                core.ingest_encoded(perception, metadata, summaries.as_deref())
            }
            Self::Learned(pixels) => {
                core.acting.wait();
                core.learner.replay.wait_device();
                let frames = frames
                    .iter()
                    .map(|&(id, frame)| (id, frame.pixels(), frame.width(), frame.height()))
                    .collect::<Vec<_>>();
                pixels.cpu_frames(&mut core.observe, &frames);
                core.ingest_prepared(metadata, summaries.as_deref())
            }
        }
    }
}

/// Independent environments sharing one batched GPU perception/policy and learner.
/// Frozen LeVJEPA retains features; the jointly learned CNN retains RGB pixels.
pub struct VectorDreamerAgent {
    perception: VectorPerception,
    pub(super) core: VectorCore,
}

impl VectorDreamerAgent {
    pub fn learned_rgb(
        config: DreamerConfig,
        streams: usize,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        config.check()?;
        check_capacity(&config, streams)?;
        if !config.observation_kind.is_rgb() {
            return Err(
                "learned RGB requires observation_kind=rgb32, rgb48, rgb64 or rgb96".into(),
            );
        }
        let side = config.observation_grid();
        let learner = DreamerCore::new(config)?;
        let pixels = GpuPreprocessor::rgb(Arc::clone(&learner.gpu), streams, side);
        Ok(Self {
            perception: VectorPerception::Learned(pixels),
            core: VectorCore::new(learner, streams),
        })
    }

    pub fn restore_rgb(
        checkpoint: impl AsRef<Path>,
        streams: usize,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        let metadata = read_checkpoint_metadata(checkpoint.as_ref())?;
        check_capacity(&metadata.config, streams)?;
        if !metadata.config.observation_kind.is_rgb() || metadata.perception.is_some() {
            return Err("checkpoint is not a jointly learned RGB model".into());
        }
        let gpu = Arc::new(crate::init_gpu_context()?);
        let pixels = GpuPreprocessor::rgb(
            Arc::clone(&gpu),
            streams,
            metadata.config.observation_grid(),
        );
        let learner = DreamerCore::restore_with_gpu(checkpoint.as_ref(), gpu, metadata)?;
        Ok(Self {
            perception: VectorPerception::Learned(pixels),
            core: VectorCore::new_restored(learner, streams),
        })
    }

    pub fn new(
        config: DreamerConfig,
        streams: usize,
        encoder_checkpoint: impl AsRef<Path>,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        Self::with_perception(
            config,
            streams,
            PerceptionKind::LeVJepaTiny,
            encoder_checkpoint,
        )
    }

    pub fn with_perception(
        config: DreamerConfig,
        streams: usize,
        kind: PerceptionKind,
        encoder_checkpoint: impl AsRef<Path>,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        config.check()?;
        check_capacity(&config, streams)?;
        if config.observation_kind != ObservationKind::Features {
            return Err("frozen LeVJEPA requires feature observations".into());
        }
        let architecture = kind
            .levjepa_architecture()
            .ok_or("vector perception requires LeVJEPA")?;
        let identity = kind.identity(crate::vision::checkpoint_sha256(
            encoder_checkpoint.as_ref(),
        )?);
        let gpu = Arc::new(crate::init_gpu_context()?);
        let perception = LeVJepaPerception::load_batched_with_architecture(
            architecture,
            encoder_checkpoint.as_ref(),
            streams,
            Some(Arc::clone(&gpu)),
            None,
        )?;
        let mut learner = DreamerCore::with_gpu(config, gpu);
        learner.perception_identity = Some(identity);
        Ok(Self {
            perception: VectorPerception::Causal(perception),
            core: VectorCore::new(learner, streams),
        })
    }

    pub fn restore(
        checkpoint: impl AsRef<Path>,
        streams: usize,
        encoder_checkpoint: impl AsRef<Path>,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        if streams == 0 {
            return Err("at least one environment is required".into());
        }
        let metadata = read_checkpoint_metadata(checkpoint.as_ref())?;
        check_capacity(&metadata.config, streams)?;
        let identity = metadata
            .perception
            .as_ref()
            .ok_or("missing perception identity")?;
        let architecture = identity
            .kind
            .levjepa_architecture()
            .ok_or("vector perception requires LeVJEPA")?;
        identity.verify_file(encoder_checkpoint.as_ref())?;
        let gpu = Arc::new(crate::init_gpu_context()?);
        let perception = LeVJepaPerception::load_batched_with_architecture(
            architecture,
            encoder_checkpoint,
            streams,
            Some(Arc::clone(&gpu)),
            None,
        )?;
        let learner = DreamerCore::restore_with_gpu(checkpoint.as_ref(), gpu, metadata)?;
        Ok(Self {
            perception: VectorPerception::Causal(perception),
            core: VectorCore::new_restored(learner, streams),
        })
    }

    pub fn config(&self) -> &DreamerConfig {
        self.core.learner.config()
    }
    pub fn provenance(&self) -> ModelProvenance {
        self.core.learner.provenance()
    }
    pub fn gpu_device(&self) -> crate::GpuDeviceInfo {
        self.core.learner.gpu_device()
    }
    pub fn gpu_memory_budget(&self) -> crate::GpuMemoryBudget {
        self.core.learner.gpu_memory_budget()
    }
    pub fn trainable_parameter_counts(&self) -> (usize, usize) {
        self.core.learner.trainable_parameter_counts()
    }
    pub fn learner_step(&self) -> u64 {
        self.core.learner.learner_step()
    }
    pub fn environment_step(&self) -> u64 {
        self.core.learner.environment_step()
    }
    pub fn replay_len(&self) -> usize {
        self.core.learner.replay_len()
    }
    pub fn cpu_worker_threads(&self) -> usize {
        self.core.learner.cpu_worker_threads()
    }
    pub fn stream_count(&self) -> usize {
        self.core.streams.len()
    }
    pub fn training_debt(&self) -> f32 {
        self.core.learner.train_scheduler.credit
    }

    pub fn begin_episodes(&mut self, frames: &[(usize, RgbFrame)]) {
        self.begin_refs(
            &frames
                .iter()
                .map(|(id, frame)| (*id, frame))
                .collect::<Vec<_>>(),
        );
    }

    pub(super) fn begin_refs(&mut self, frames: &[(usize, &RgbFrame)]) {
        self.begin_refs_with_flags(
            frames,
            FrameFlags {
                is_first: true,
                ..Default::default()
            },
        );
    }

    pub(super) fn begin_demo_refs(&mut self, frames: &[(usize, &RgbFrame)]) {
        self.begin_refs_with_flags(
            frames,
            FrameFlags {
                is_first: true,
                is_demo: true,
                ..Default::default()
            },
        );
    }

    fn begin_refs_with_flags(&mut self, frames: &[(usize, &RgbFrame)], flags: FrameFlags) {
        self.core
            .check_arrivals(frames.iter().map(|(id, _)| (*id, flags, Reward::default())));
        self.perception.ingest(
            &mut self.core,
            frames,
            &frames
                .iter()
                .map(|(id, _)| (*id, flags, Reward::default()))
                .collect::<Vec<_>>(),
        );
    }

    /// Critic values and scaled intrinsic bonuses for the exact live beliefs and
    /// selected actions. Call after act, before observe. No RNG or state update.
    pub fn behavior_predictions(&mut self) -> Result<(Vec<f32>, Vec<f32>), &'static str> {
        self.core.behavior_predictions()
    }

    /// Read the exact live actor inputs and raw logits after act, before observe.
    /// Both arrays are row-major by stream; logits precede temperature and unimix.
    /// This only copies existing buffers: no forward pass, RNG or state update.
    pub fn policy_inputs_and_logits(&mut self) -> Result<(Vec<f32>, Vec<f32>), &'static str> {
        self.core.policy_inputs_and_logits()
    }

    /// Set the action softmax temperature before the first observation. This
    /// disables learning for this instance and leaves checkpoints unchanged.
    /// Posterior sampling and the number of action RNG draws are unaffected.
    pub fn set_action_temperature_for_evaluation(
        &mut self,
        temperature: f32,
    ) -> Result<(), &'static str> {
        self.core.set_action_temperature_for_evaluation(temperature)
    }

    pub fn action_temperature(&self) -> Option<f32> {
        self.core.action_temperature
    }

    /// Replace the uniform mix of the acting distribution before the first
    /// observation. This disables learning for this instance and leaves
    /// checkpoints unchanged.
    pub fn set_action_unimix_for_evaluation(&mut self, unimix: f32) -> Result<(), &'static str> {
        self.core.set_action_unimix_for_evaluation(unimix)
    }

    pub fn action_unimix(&self) -> Option<f32> {
        self.core.action_unimix
    }

    pub fn act(&mut self, mode: ActionMode) -> Vec<usize> {
        self.core.act(mode)
    }

    /// Choose multi-head actions across every stream for any composable [`ActionSpec`].
    pub fn act_multi(&mut self, mode: ActionMode, mask: Option<&[bool]>) -> Vec<ActionIndices> {
        self.core.act_multi(mode, mask)
    }

    /// Choose actions, replacing selected streams with explicitly executed controls.
    /// Policy RNG draws are retained, and RSSM/replay consume the overridden action.
    pub fn act_with_overrides(
        &mut self,
        mode: ActionMode,
        overrides: &[Option<usize>],
    ) -> Result<Vec<usize>, &'static str> {
        self.core.act_with_overrides(mode, overrides)
    }

    pub fn observe(&mut self, transitions: &[(usize, Transition)]) -> Vec<Reward> {
        self.observe_refs(
            &transitions
                .iter()
                .map(|(id, t)| (*id, t))
                .collect::<Vec<_>>(),
        )
    }

    pub(super) fn observe_refs(&mut self, transitions: &[(usize, &Transition)]) -> Vec<Reward> {
        self.core
            .check_arrivals(transitions.iter().map(|(id, t)| (*id, t.flags(), t.reward)));
        self.perception.ingest(
            &mut self.core,
            &transitions
                .iter()
                .map(|(id, t)| (*id, &t.frame))
                .collect::<Vec<_>>(),
            &transitions
                .iter()
                .map(|(id, t)| (*id, t.flags(), t.reward))
                .collect::<Vec<_>>(),
        )
    }

    pub(super) fn observe_demo_refs(
        &mut self,
        transitions: &[(usize, &ActionIndices, &Transition)],
    ) -> Vec<Reward> {
        let spec = self.core.learner.config.action_spec();
        for &(id, action, _) in transitions {
            assert!(
                spec.validate_indices(action.as_u16_slice()),
                "demo action indices do not match action_spec"
            );
            let stream = &mut self.core.streams[id];
            assert!(
                stream.active && !stream.needs_reset,
                "begin_demo_episode must precede observe_demo_multi"
            );
            assert!(
                stream.pending_action.is_none(),
                "cannot replace a pending policy action"
            );
            stream.pending_action = Some(action.clone());
        }
        let arrivals: Vec<_> = transitions
            .iter()
            .map(|&(id, _, t)| {
                let mut flags = t.flags();
                flags.is_demo = true;
                (id, flags, t.reward)
            })
            .collect();
        self.core.check_arrivals(arrivals.iter().copied());
        self.perception.ingest(
            &mut self.core,
            &transitions
                .iter()
                .map(|&(id, _, t)| (id, &t.frame))
                .collect::<Vec<_>>(),
            &arrivals,
        )
    }

    /// Context used by the complete perception/belief/policy pipeline.
    pub fn gpu_context(&self) -> Arc<blade_graphics::Context> {
        Arc::clone(&self.core.learner.gpu)
    }

    /// Consume already synchronized resident frames; reset and transition
    /// metadata have the same contract as begin_episodes/observe.
    /// This waits for the GPU to finish reading capture buffers before returning.
    pub fn observe_gpu(
        &mut self,
        arrivals: &[(usize, GpuFrame<'_>, FrameFlags, Reward)],
    ) -> Vec<Reward> {
        let metadata: Vec<_> = arrivals.iter().map(|a| (a.0, a.2, a.3)).collect();
        self.core.check_arrivals(metadata.iter().copied());
        let frames = arrivals.iter().map(|a| (a.0, a.1)).collect::<Vec<_>>();
        let rewards = match &mut self.perception {
            VectorPerception::Causal(perception) => {
                perception.submit_frames_gpu8(
                    &arrivals
                        .iter()
                        .map(|a| (a.0, a.1, a.2.is_first))
                        .collect::<Vec<_>>(),
                );
                self.core.ingest_encoded(perception, &metadata, None)
            }
            VectorPerception::Learned(pixels) => {
                self.core.acting.wait();
                self.core.learner.replay.wait_device();
                if self.core.learner.config.episodic_memory_slots > 0 {
                    let summaries = pixels.gpu_frames_with_summary(&mut self.core.observe, &frames);
                    self.core.ingest_prepared(&metadata, Some(&summaries))
                } else {
                    pixels.gpu_frames(&mut self.core.observe, &frames);
                    self.core.ingest_prepared(&metadata, None)
                }
            }
        };
        // GpuFrame's borrowed capture ownership ends on return. No data readback.
        self.core.acting.wait();
        rewards
    }

    /// Consume GPU-resident demonstration frames into pinned demo replay with
    /// zero pixel readback. For `flags.is_first`, pass `action = None`; for
    /// subsequent steps pass `Some(demo_action)`.
    pub fn observe_demo_gpu(
        &mut self,
        arrivals: &[(
            usize,
            GpuFrame<'_>,
            Option<&ActionIndices>,
            FrameFlags,
            Reward,
        )],
    ) -> Vec<Reward> {
        let spec = self.core.learner.config.action_spec();
        for &(id, _, action, flags, _) in arrivals {
            if flags.is_first {
                assert!(
                    action.is_none(),
                    "demo first frame must not carry a previous action"
                );
            } else {
                let action = action.expect("non-first demo frame requires a demo action");
                assert!(
                    spec.validate_indices(action.as_u16_slice()),
                    "demo action indices do not match action_spec"
                );
                let stream = &mut self.core.streams[id];
                assert!(
                    stream.active && !stream.needs_reset,
                    "is_first demo frame must precede subsequent observe_demo_gpu frames"
                );
                assert!(
                    stream.pending_action.is_none(),
                    "cannot replace a pending policy action"
                );
                stream.pending_action = Some(action.clone());
            }
        }
        let gpu_arrivals: Vec<_> = arrivals
            .iter()
            .map(|&(id, frame, _, mut flags, reward)| {
                flags.is_demo = true;
                (id, frame, flags, reward)
            })
            .collect();
        self.observe_gpu(&gpu_arrivals)
    }

    /// Reset the return `PercentileNormalizer` (used at demo-to-online handoff
    /// so high-return demonstrations do not suppress early online advantages).
    pub fn reset_return_normalizer(&mut self) {
        self.core.learner.reset_return_normalizer();
    }

    pub fn learn_scheduled(&mut self, maximum_updates: usize) -> Vec<LearnReport> {
        self.core.learn_scheduled(maximum_updates)
    }

    pub fn learn(&mut self) -> Option<LearnReport> {
        self.core.learn()
    }

    pub fn save_checkpoint(&mut self, path: impl AsRef<Path>) -> io::Result<()> {
        self.core.learner.save_checkpoint(path)
    }
}

impl Drop for VectorDreamerAgent {
    fn drop(&mut self) {
        self.core.acting.wait();
        self.core.copies.wait();
        self.core.learner.replay.wait_device();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn evaluation_temperature_rejects_non_normal_or_nonpositive_values() {
        for value in [
            0.0,
            -0.0,
            -1.0,
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::from_bits(1),
        ] {
            assert!(check_action_temperature(value).is_err());
        }
        for value in [f32::MIN_POSITIVE, 0.5, 1.0, 2.0, f32::MAX] {
            assert!(check_action_temperature(value).is_ok());
        }
    }

    #[test]
    #[ignore = "requires GPU; action temperature, masks, RNG and frozen-only guards"]
    fn action_temperature_matches_probabilities_and_blocks_learning() {
        let mut config = config();
        config.actor_unimix = 0.1;
        assert_eq!(config.action_count, 3);
        let mut agent = FeatureVectorAgent::new(config.clone(), 2).unwrap();
        assert_eq!(agent.core.action_temperature, None);
        for value in [0.0, -1.0, f32::NAN, f32::INFINITY, f32::from_bits(1)] {
            assert!(
                agent
                    .core
                    .set_action_temperature_for_evaluation(value)
                    .is_err()
            );
            assert_eq!(agent.core.action_temperature, None);
        }
        agent
            .core
            .set_action_temperature_for_evaluation(1.0)
            .unwrap();
        for scheduled in [false, true] {
            assert!(
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    if scheduled {
                        agent.core.learn_scheduled(1);
                    } else {
                        agent.core.learn();
                    }
                }))
                .is_err()
            );
        }
        agent
            .core
            .set_action_temperature_for_evaluation(0.5)
            .unwrap();
        agent.core.learner.behavior_train.set_parameter(
            "behavior.actor.out.weight",
            &vec![0.0; config.network().units * 3],
        );
        agent
            .core
            .learner
            .behavior_train
            .set_parameter("behavior.actor.out.bias", &[0.0, 0.5, -0.5]);
        agent.begin_episodes((0..2).map(|id| (id, observation(id, 0))).collect());
        assert!(
            agent
                .core
                .set_action_temperature_for_evaluation(0.5)
                .is_err()
        );
        agent.core.policy.step();
        agent.core.policy.wait();
        agent.core.acting.wait();
        let mut logits = vec![0.0; 6];
        agent.core.policy.read_output_by_index(0, &mut logits);
        for row in logits.chunks(3) {
            for (&actual, expected) in row.iter().zip([0.0, 0.5, -0.5]) {
                assert!((actual - expected).abs() < 1e-5);
            }
        }
        let expected =
            |values: &[f32], draw: f32, temperature: f32, mask: Option<&[bool]>, mode| {
                let allowed = |i| mask.is_none_or(|m| m[i]);
                let maximum = values
                    .iter()
                    .enumerate()
                    .filter(|(i, _)| allowed(*i))
                    .map(|(_, &x)| f64::from(x))
                    .fold(f64::NEG_INFINITY, f64::max);
                let weights: Vec<f64> = values
                    .iter()
                    .enumerate()
                    .map(|(i, &x)| {
                        if allowed(i) {
                            ((f64::from(x) - maximum) / f64::from(temperature)).exp()
                        } else {
                            0.0
                        }
                    })
                    .collect();
                let normalizer: f64 = weights.iter().sum();
                let count = (0..values.len()).filter(|&i| allowed(i)).count();
                let probabilities: Vec<f64> = weights
                    .iter()
                    .enumerate()
                    .map(|(i, &weight)| {
                        if allowed(i) {
                            (1.0 - f64::from(config.actor_unimix)) * weight / normalizer
                                + f64::from(config.actor_unimix) / count as f64
                        } else {
                            0.0
                        }
                    })
                    .collect();
                if mode == ActionMode::Greedy {
                    let maximum = probabilities
                        .iter()
                        .copied()
                        .fold(f64::NEG_INFINITY, f64::max);
                    return probabilities.iter().position(|&p| p == maximum).unwrap();
                }
                let mut cumulative = 0.0;
                for (i, p) in probabilities.iter().enumerate() {
                    cumulative += p;
                    if f64::from(draw) < cumulative {
                        return i;
                    }
                }
                unreachable!("normalized categorical draw");
            };
        let mask = [true, false, true, true, true, false];
        for temperature in [f32::MIN_POSITIVE, 0.5, 1.0, 2.0, f32::MAX] {
            for mode in [ActionMode::Sample, ActionMode::Greedy] {
                for masked in [false, true] {
                    for draw in [
                        0.013, 0.097, 0.173, 0.281, 0.431, 0.589, 0.743, 0.887, 0.983,
                    ] {
                        let selected = agent.core.acting.actions(
                            &agent.core.policy,
                            &[draw; 2],
                            mode,
                            masked.then_some(&mask),
                            temperature,
                            config.actor_unimix,
                        );
                        let mut actions = [0.0; 2];
                        agent
                            .core
                            .learner
                            .readback
                            .read_regions(&mut [(selected, &mut actions)]);
                        for (id, &action) in actions.iter().enumerate() {
                            let expected = expected(
                                &logits[id * 3..id * 3 + 3],
                                draw,
                                temperature,
                                masked.then_some(&mask[id * 3..id * 3 + 3]),
                                mode,
                            );
                            assert_eq!(
                                action, expected as f32,
                                "temperature={temperature} mask={masked} draw={draw}"
                            );
                        }
                    }
                }
            }
        }
        for round in 0..2 {
            let mut rngs: Vec<_> = agent
                .core
                .streams
                .iter()
                .map(|s| s.policy_rng.clone())
                .collect();
            let before_posterior: Vec<_> = agent
                .core
                .streams
                .iter()
                .map(|s| s.posterior_rng.clone().random::<u64>())
                .collect();
            let draws: Vec<f32> = rngs.iter_mut().map(|rng| rng.random()).collect();
            let actions = agent.act(ActionMode::Sample);
            for id in 0..2 {
                assert_eq!(
                    actions[id],
                    expected(
                        &logits[id * 3..id * 3 + 3],
                        draws[id],
                        0.5,
                        None,
                        ActionMode::Sample
                    )
                );
                assert_eq!(
                    agent.core.streams[id].policy_rng.clone().random::<u64>(),
                    rngs[id].random::<u64>()
                );
                assert_eq!(
                    agent.core.streams[id].posterior_rng.clone().random::<u64>(),
                    before_posterior[id]
                );
            }
            agent.observe(
                (0..2)
                    .map(|id| {
                        (
                            id,
                            observation(id, 1),
                            FrameFlags {
                                is_last: true,
                                is_terminal: true,
                                ..Default::default()
                            },
                            Reward::default(),
                        )
                    })
                    .collect(),
            );
            assert!(
                agent
                    .core
                    .set_action_temperature_for_evaluation(1.0)
                    .is_err()
            );
            if round == 0 {
                agent.begin_episodes((0..2).map(|id| (id, observation(id, 100))).collect());
            }
        }
        assert_eq!(agent.core.learner.config, config);
        assert_eq!(agent.learner().learner_step(), 0);
    }

    #[test]
    #[ignore = "requires GPU; exact live actor buffers and readback state invariance"]
    fn tiny_policy_readback_preserves_live_state_and_action_rng() {
        let mut config = DreamerConfig::tiny(3);
        config.train_ratio = 0.0;
        let mut agent = FeatureVectorAgent::new(config.clone(), 3).unwrap();
        assert!(agent.core.policy_inputs_and_logits().is_err());
        agent.begin_episodes((0..3).map(|id| (id, observation(id, 0))).collect());
        assert!(agent.core.policy_inputs_and_logits().is_err());
        let rngs = |core: &VectorCore| {
            core.streams
                .iter()
                .map(|stream| {
                    (
                        stream.policy_rng.clone().random::<u64>(),
                        stream.posterior_rng.clone().random::<u64>(),
                        stream.pending_action.clone(),
                    )
                })
                .collect::<Vec<_>>()
        };
        for step in 0..3 {
            let actions = match step {
                0 => agent.act(ActionMode::Greedy),
                1 => agent.act(ActionMode::Sample),
                _ => agent
                    .core
                    .act_with_overrides(ActionMode::Greedy, &[Some(2); 3])
                    .unwrap(),
            };
            let before_rng = rngs(&agent.core);
            let before_counters = (
                agent.learner().environment_step(),
                agent.learner().learner_step(),
                agent.learner().replay_len(),
            );
            let snapshot = agent.core.policy_inputs_and_logits().unwrap();
            assert_eq!(snapshot.0.len(), 3 * config.feature_dim());
            assert_eq!(snapshot.1.len(), 9);
            assert!(snapshot.0.iter().chain(&snapshot.1).all(|v| v.is_finite()));
            assert_eq!(snapshot, agent.core.policy_inputs_and_logits().unwrap());
            assert_eq!(before_rng, rngs(&agent.core));
            assert_eq!(
                before_counters,
                (
                    agent.learner().environment_step(),
                    agent.learner().learner_step(),
                    agent.learner().replay_len(),
                )
            );
            assert_eq!(
                snapshot.0,
                (0..3)
                    .flat_map(|id| agent.core.feature(id))
                    .collect::<Vec<_>>()
            );
            if step == 0 {
                assert_eq!(
                    actions,
                    snapshot.1.chunks(3).map(argmax).collect::<Vec<_>>()
                );
            } else if step == 2 {
                assert_eq!(actions, vec![2; 3]);
            }
            agent.observe(
                (0..3)
                    .map(|id| {
                        (
                            id,
                            observation(id, step + 1),
                            FrameFlags::default(),
                            Reward::default(),
                        )
                    })
                    .collect(),
            );
            assert!(agent.core.policy_inputs_and_logits().is_err());
        }
    }

    #[test]
    #[ignore = "requires GPU; batched read-only live values and action-aligned bonuses"]
    fn tiny_live_behavior_predictions_match_existing_heads_without_state_changes() {
        for exploration in [false, true] {
            let mut config = DreamerConfig::tiny(3);
            config.train_ratio = 0.0;
            config.disagreement_bonus = exploration;
            config.intrinsic_reward_scale = if exploration { 0.7 } else { 0.0 };
            let mut agent = FeatureVectorAgent::new(config.clone(), 3).unwrap();
            assert!(agent.core.behavior_predictions().is_err());
            agent.begin_episodes((0..3).map(|id| (id, observation(id, 0))).collect());
            assert!(agent.core.behavior_predictions().is_err());
            let actions = agent.act(ActionMode::Sample);
            let states = (0..3)
                .flat_map(|id| agent.core.feature(id))
                .collect::<Vec<_>>();
            let rngs = |core: &VectorCore| {
                core.streams
                    .iter()
                    .map(|s| {
                        (
                            s.policy_rng.clone().random::<u64>(),
                            s.posterior_rng.clone().random::<u64>(),
                            s.pending_action.clone(),
                        )
                    })
                    .collect::<Vec<_>>()
            };
            let before_rng = rngs(&agent.core);
            let before_counters = (
                agent.learner().environment_step(),
                agent.learner().learner_step(),
                agent.learner().replay_len(),
            );
            let mut value = build_session(
                &behavior::build_value_inference_graph(&config, 3),
                &agent.core.learner.gpu,
                Mode::Inference,
                false,
            );
            let mut one_hot = vec![0.0; 9];
            for (row, &action) in actions.iter().enumerate() {
                one_hot[row * 3 + action] = 1.0;
            }
            for round in 0..2 {
                // Also exercise synchronization after critic parameters change.
                let mut bias = vec![0.0; config.value_bins];
                bias[config.value_bins / 2 + 1] = 0.2 + round as f32;
                agent
                    .core
                    .learner
                    .behavior_train
                    .set_parameter("behavior.value.out.bias", &bias);
                let expected_bonus = if exploration {
                    let mut graph = meganeura::Graph::new();
                    let ensemble =
                        crate::dreamer::exploration::Disagreement::new(&mut graph, &config);
                    let state_in = graph.input("state", &[3, config.feature_dim()]);
                    let action_in = graph.input("action", &[3, config.action_count]);
                    let bonus = ensemble.bonus(&mut graph, state_in, action_in);
                    graph.set_outputs(vec![bonus]);
                    let mut probe =
                        build_session(&graph, &agent.core.learner.gpu, Mode::Inference, false);
                    sync_matching(
                        &agent.core.learner.world_train,
                        &mut probe,
                        "world.exploration.",
                    );
                    probe.set_input("state", &states);
                    probe.set_input("action", &one_hot);
                    probe.step();
                    probe.wait();
                    let mut out = vec![0.0; 3];
                    probe.read_output_by_index(0, &mut out);
                    out.into_iter()
                        .map(|v| v * config.intrinsic_reward_scale)
                        .collect::<Vec<_>>()
                } else {
                    vec![0.0; 3]
                };
                sync_matching(
                    &agent.core.learner.behavior_train,
                    &mut value,
                    "behavior.value.",
                );
                value.set_input("feature", &states);
                value.step();
                value.wait();
                let mut logits = vec![0.0; 3 * config.value_bins];
                value.read_output_by_index(0, &mut logits);
                let expected_value = decode_rows(&logits, 3, &agent.core.learner.bins);
                let actual = agent.core.behavior_predictions().unwrap();
                for (actual, expected) in actual
                    .0
                    .iter()
                    .zip(&expected_value)
                    .chain(actual.1.iter().zip(&expected_bonus))
                {
                    assert!(
                        (actual - expected).abs() <= 2e-5 * expected.abs().max(1.0),
                        "{actual} != {expected}"
                    );
                }
                assert_eq!(actual, agent.core.behavior_predictions().unwrap());
                assert_eq!(before_rng, rngs(&agent.core));
                assert_eq!(
                    before_counters,
                    (
                        agent.learner().environment_step(),
                        agent.learner().learner_step(),
                        agent.learner().replay_len()
                    )
                );
                assert_eq!(
                    states,
                    (0..3)
                        .flat_map(|id| agent.core.feature(id))
                        .collect::<Vec<_>>()
                );
            }
            agent.observe(
                (0..3)
                    .map(|id| {
                        (
                            id,
                            observation(id, 1),
                            FrameFlags::default(),
                            Reward::default(),
                        )
                    })
                    .collect(),
            );
            assert!(agent.core.behavior_predictions().is_err());
        }
    }

    #[test]
    fn rgb_configuration_refusals_precede_device_initialization() {
        let config = DreamerConfig::tiny(3);
        assert!(VectorDreamerAgent::learned_rgb(config.clone(), 2).is_err());
        let mut rgb = config.clone();
        rgb.observation_kind = ObservationKind::rgb(64);
        assert!(VectorDreamerAgent::learned_rgb(rgb.clone(), 0).is_err());
        assert!(FeatureVectorAgent::new(rgb.clone(), 2).is_err());
        assert!(
            VectorDreamerAgent::with_perception(
                rgb.clone(),
                2,
                PerceptionKind::LeVJepaTiny,
                "unused"
            )
            .is_err()
        );
        rgb.loss_scales.future_prediction = 0.25;
        assert!(rgb.check().is_err());
        rgb.loss_scales.future_prediction = 0.0;
        rgb.visitation_bonus = true;
        assert!(rgb.check().is_err());
    }

    #[test]
    #[ignore = "requires GPU; joint RGB learning, pixel replay, stream isolation and restore"]
    fn tiny_rgb_replay_is_reencoded_and_checkpoint_restores() {
        check_rgb_replay_and_restore(false, false);
    }

    #[test]
    #[ignore = "requires separately guarded GPU; CDP encoder learning, pixel replay, stream isolation and restore"]
    fn tiny_cdp_replay_is_reencoded_and_checkpoint_restores() {
        check_rgb_replay_and_restore(true, false);
    }

    #[test]
    #[ignore = "requires GPU; CDP disagreement weights, replay and frozen restore"]
    fn tiny_cdp_disagreement_checkpoint_restores() {
        check_rgb_replay_and_restore(true, true);
    }

    fn check_rgb_replay_and_restore(cdp: bool, exploration: bool) {
        let checkpoint = check_rgb_vector_replay_and_restore(cdp, exploration);
        check_rgb_single_restore(&checkpoint);
        fs::remove_dir_all(checkpoint).unwrap();
    }

    fn check_rgb_vector_replay_and_restore(cdp: bool, exploration: bool) -> std::path::PathBuf {
        let mut config = DreamerConfig::tiny(3);
        config.observation_kind = ObservationKind::rgb(64);
        config.replay_capacity = 32;
        config.train_ratio = 0.0;
        config.disagreement_bonus = exploration;
        config.intrinsic_reward_scale = f32::from(exploration);
        if cdp {
            config.loss_scales.reconstruction = 0.0;
            config.loss_scales.future_prediction = 500.0;
            config.encoder_learning_rate = Some(6e-6);
            config.dynamics_learning_rate = Some(4e-4);
        }
        let mut agent = VectorDreamerAgent::learned_rgb(config.clone(), 2).unwrap();
        if let Ok(expected) = std::env::var("KINDLE_EXPECT_DEVICE_NAME") {
            assert_eq!(agent.gpu_device().device_name, expected);
            assert!(!agent.gpu_device().is_software_emulated);
            let memory = agent.gpu_memory_budget();
            assert!(memory.budget_bytes.saturating_sub(memory.usage_bytes) >= 2 << 30);
        }
        let frame = |id: usize, time: usize| {
            RgbFrame::new(
                19,
                13,
                (0..19 * 13 * 3)
                    .map(|i| ((i * 17 + time * 11 + id * 31) % 256) as u8)
                    .collect(),
            )
        };
        agent.begin_episodes(&[(0, frame(0, 0)), (1, frame(1, 0))]);
        for time in 1..12 {
            agent.act(ActionMode::Sample);
            agent.observe(
                &(0..2)
                    .map(|id| {
                        (
                            id,
                            Transition {
                                frame: frame(id, time),
                                reward: Reward {
                                    extrinsic: (time % 3) as f32,
                                    intrinsic: 0.0,
                                },
                                terminated: time == 11 && id == 0,
                                truncated: false,
                            },
                        )
                    })
                    .collect::<Vec<_>>(),
            );
        }
        let untouched = agent.core.feature(1);
        agent.begin_episodes(&[(0, frame(0, 12))]);
        assert_eq!(untouched, agent.core.feature(1));
        let sample = |agent: &mut VectorDreamerAgent| {
            agent
                .core
                .learner
                .replay
                .sample(&config, &mut StdRng::seed_from_u64(773))
                .unwrap()
        };
        // Fresh-arrival sampling is a consumable queue, independent of RNG.
        // Exhaust it before comparing the same seeded random replay windows.
        for _ in 0..agent.replay_len() {
            sample(&mut agent);
        }
        let before = sample(&mut agent);
        assert!(before.observations.iter().all(|row| row.len()
            == config.batch_size * config.observation_dim()
            && row.iter().all(|x| (-0.5..=0.5).contains(x))));
        let names = agent
            .core
            .learner
            .world_train
            .param_names()
            .into_iter()
            .filter(|name| name.starts_with("world.representation.encoder."))
            .map(str::to_owned)
            .collect::<Vec<_>>();
        let names = names.iter().map(String::as_str).collect::<Vec<_>>();
        let weights = agent.core.learner.world_train.read_params(&names);
        let encoder_output = |agent: &mut VectorDreamerAgent| {
            agent.core.observe.step();
            agent.core.observe.wait();
            let mut values = vec![0.0; 2 * config.encoded_observation_dim()];
            agent.core.observe.read_output_by_index(3, &mut values);
            values
        };
        let encoded_before = encoder_output(&mut agent);
        let report = agent.core.learn().unwrap();
        assert!(report.world.total_loss.is_finite());
        if cdp {
            assert_eq!(report.world.reconstruction_loss, 0.0);
            assert!(report.world.future_prediction_loss > 0.0);
            assert!(
                !agent
                    .core
                    .learner
                    .world_train
                    .param_names()
                    .iter()
                    .any(|n| n.starts_with("world.decoder."))
            );
        } else {
            assert!(report.world.reconstruction_loss > 0.0);
        }
        let updated = agent.core.learner.world_train.read_params(&names);
        assert!(
            weights
                .iter()
                .zip(&updated)
                .all(|(a, b)| a != b && b.iter().all(|x| x.is_finite()))
        );
        assert_ne!(encoded_before, encoder_output(&mut agent));
        assert_eq!(before.observations, sample(&mut agent).observations);
        let moments = agent.core.learner.world_train.read_adam_states(&names);
        let checkpoint =
            std::env::temp_dir().join(format!("kindle-rgb-test-{}", std::process::id()));
        assert!(!checkpoint.exists());
        agent.save_checkpoint(&checkpoint).unwrap();
        drop(agent);
        let mut restored = VectorDreamerAgent::restore_rgb(&checkpoint, 2).unwrap();
        assert_eq!(restored.config(), &config);
        assert_eq!(restored.replay_len(), 0);
        assert_eq!(restored.learner_step(), 1);
        assert_eq!(
            updated,
            restored.core.learner.world_train.read_params(&names)
        );
        assert_eq!(
            moments,
            restored.core.learner.world_train.read_adam_states(&names)
        );
        restored.begin_episodes(&[(0, frame(0, 0)), (1, frame(1, 0))]);
        restored.act(ActionMode::Greedy);
        assert_eq!(
            updated,
            restored.core.learner.world_train.read_params(&names)
        );
        assert_eq!(
            moments,
            restored.core.learner.world_train.read_adam_states(&names)
        );
        drop(restored);
        checkpoint
    }

    fn check_rgb_single_restore(checkpoint: &Path) {
        let mut single = DreamerAgent::restore_rgb(checkpoint).unwrap();
        single.begin_episode(&RgbFrame::new(19, 13, vec![127; 19 * 13 * 3]));
        let width = single.core().config().encoded_observation_dim();
        assert_eq!(single.encoded_observation().len(), width);
        let prediction_width = single.core().config().prediction_dim();
        let prediction = single.observation_prediction();
        assert_eq!(prediction.len(), prediction_width);
        assert!(prediction.iter().all(|x| x.is_finite()));
        let before = single.latent_feature().to_vec();
        let forecast = single.prior_state_rollout(&[1, 2]);
        assert!(forecast.1.iter().all(|row| row.len() == prediction_width));
        assert_eq!(forecast, single.prior_state_rollout(&[1, 2]));
        assert_eq!(before, single.latent_feature());
        assert_eq!(single.core().learner_step(), 1);
    }

    #[test]
    fn action_overrides_validate_every_stream_before_mutation() {
        assert!(check_action_overrides(&[None, Some(2), Some(0)], 3, 3).is_ok());
        assert!(check_action_overrides(&[None], 3, 3).is_err());
        assert!(check_action_overrides(&[None, Some(3), None], 3, 3).is_err());
        assert!(check_action_overrides(&[Some(usize::MAX)], 1, 3).is_err());
    }

    #[test]
    fn action_overrides_preserve_policy_rng_draws_and_default_selection() {
        let logits = [0.4, -0.9, 2.0];
        let mut reference = StdRng::seed_from_u64(73);
        let mut default = reference.clone();
        let mut overridden = reference.clone();
        for time in 0..128 {
            let mut probabilities = vec![0.0; logits.len()];
            softmax_unimix(&logits, 0.01, &mut probabilities);
            let expected = sample_probabilities(&probabilities, &mut reference);
            assert_eq!(
                select_action(&logits, 0.01, ActionMode::Sample, &mut default, None),
                expected
            );
            assert_eq!(
                select_action(
                    &logits,
                    0.01,
                    ActionMode::Sample,
                    &mut overridden,
                    Some(time % 3)
                ),
                time % 3
            );
        }
        let next = reference.random::<u64>();
        assert_eq!(next, default.random::<u64>());
        assert_eq!(next, overridden.random::<u64>());
    }

    #[test]
    fn greedy_overrides_do_not_consume_rng() {
        let mut rng = StdRng::seed_from_u64(73);
        let mut reference = rng.clone();
        assert_eq!(
            select_action(&[0.0, 1.0], 0.01, ActionMode::Greedy, &mut rng, None),
            1
        );
        assert_eq!(
            select_action(&[0.0, 1.0], 0.01, ActionMode::Greedy, &mut rng, Some(0)),
            0
        );
        assert_eq!(rng.random::<u64>(), reference.random::<u64>());
    }

    fn config() -> DreamerConfig {
        let mut config = DreamerConfig::tiny(3);
        config.batch_size = 2;
        config.batch_length = 4;
        config.world_backprop_length = 4;
        config.world_microbatch_size = Some(2);
        config.train_ratio = 8.0;
        config.loss_scales.reconstruction = 0.0;
        config.loss_scales.future_prediction = 0.25;
        config
    }

    fn observation(stream: usize, time: usize) -> Observation {
        Observation::from_vec(
            (0..Observation::LEN)
                .map(|i| ((i + stream * 17 + time * 31) % 101) as f32 / 101.0)
                .collect(),
        )
    }

    fn assert_close(left: &[f32], right: &[f32]) {
        assert_eq!(left.len(), right.len());
        for (&a, &b) in left.iter().zip(right) {
            assert!((a - b).abs() < 1e-4, "{a} != {b}");
        }
    }

    #[test]
    #[ignore = "requires GPU; checks executed-action belief/replay causality and independent RNGs"]
    fn vector_overrides_match_serial_beliefs_and_replay_actions() {
        let config = config();
        let gpu = Arc::new(crate::init_gpu_context().unwrap());
        let learner = DreamerCore::with_gpu(config.clone(), Arc::clone(&gpu));
        let mut vector = VectorCore::new(learner, 3);
        let mut serial: Vec<_> = (0..3)
            .map(|id| {
                let mut core = DreamerCore::with_gpu(config.clone(), Arc::clone(&gpu));
                core.rngs = DreamerRngs::new(config.seed + id);
                core
            })
            .collect();
        let first = FrameFlags {
            is_first: true,
            ..Default::default()
        };
        vector.ingest(
            (0..3)
                .map(|id| (id, observation(id, 0), first, Reward::default()))
                .collect(),
        );
        for (id, core) in serial.iter_mut().enumerate() {
            core.begin_episode(observation(id, 0));
        }
        assert!(
            vector
                .act_with_overrides(ActionMode::Sample, &[None])
                .is_err()
        );
        assert!(
            vector
                .act_with_overrides(ActionMode::Sample, &[None, Some(3), None])
                .is_err()
        );
        assert!(
            vector
                .streams
                .iter()
                .all(|stream| stream.pending_action.is_none())
        );
        for time in 1..25 {
            let overrides = [None, Some(2), (time % 2 == 0).then_some(0)];
            let actions = vector
                .act_with_overrides(ActionMode::Sample, &overrides)
                .unwrap();
            let mut arrivals = Vec::new();
            for (id, core) in serial.iter_mut().enumerate() {
                let mask = overrides[id]
                    .map(|forced| (0..3).map(|action| action == forced).collect::<Vec<_>>());
                assert_eq!(actions[id], core.act(ActionMode::Sample, mask.as_deref()));
                assert_eq!(
                    vector.streams[id].pending_action,
                    Some(ActionIndices::single(actions[id]))
                );
                let flags = FrameFlags {
                    is_last: time % (3 + id) == 0,
                    is_terminal: id != 1 && time % (3 + id) == 0,
                    ..Default::default()
                };
                let reward = Reward {
                    extrinsic: actions[id] as f32,
                    intrinsic: 0.0,
                };
                core.observe(observation(id, time), reward, flags);
                arrivals.push((id, observation(id, time), flags, reward));
            }
            vector.ingest(arrivals);
            let mut resets = Vec::new();
            for (id, core) in serial.iter_mut().enumerate() {
                assert_close(&core.feature, &vector.feature(id));
                assert_eq!(
                    core.rngs.policy.clone().random::<u64>(),
                    vector.streams[id].policy_rng.clone().random::<u64>()
                );
                if core.needs_reset {
                    core.begin_episode(observation(id, 100 + time));
                    resets.push((id, observation(id, 100 + time), first, Reward::default()));
                }
            }
            vector.ingest(resets);
        }
        let mut rng = StdRng::seed_from_u64(97);
        for _ in 0..20 {
            let batch = vector.learner.replay.sample(&config, &mut rng).unwrap();
            for time in 0..batch.previous_actions.len() {
                for row in 0..config.batch_size {
                    let actual = &batch.previous_actions[time][row * 3..(row + 1) * 3];
                    let mut expected = [0.0; 3];
                    if !batch.flags[time][row].is_first {
                        expected[batch.rewards[time][row] as usize] = 1.0;
                    }
                    assert_eq!(actual, expected);
                }
            }
        }
        assert_eq!(vector.learner.environment_step, 72);
        assert_eq!(vector.learner.learner_step, 0);
    }

    #[test]
    #[ignore = "requires GPU; compares batched live states to independent serial streams"]
    fn vector_live_beliefs_and_policy_match_serial() {
        let mut config = config();
        config.replay_capacity = 32;
        let gpu = Arc::new(crate::init_gpu_context().unwrap());
        let learner = DreamerCore::with_gpu(config.clone(), Arc::clone(&gpu));
        let mut vector = VectorCore::new(learner, 3);
        let mut serial: Vec<_> = (0..3)
            .map(|id| {
                let mut core = DreamerCore::with_gpu(config.clone(), Arc::clone(&gpu));
                // Same model initialization, independent live RNGs as in the vector.
                core.rngs = DreamerRngs::new(config.seed + id);
                core
            })
            .collect();
        let first = FrameFlags {
            is_first: true,
            ..Default::default()
        };
        vector.ingest(
            (0..3)
                .map(|id| (id, observation(id, 0), first, Reward::default()))
                .collect(),
        );
        for (id, core) in serial.iter_mut().enumerate() {
            core.begin_episode(observation(id, 0));
        }
        for time in 1..20 {
            let mask: Vec<_> = (0..9)
                .map(|i| time % 3 == 0 || i % 3 != (time + i / 3) % 3)
                .collect();
            let mode = if time % 4 == 0 {
                ActionMode::Greedy
            } else {
                ActionMode::Sample
            };
            let actions = vector.act_inner(mode, None, Some(&mask));
            let mut arrivals = Vec::new();
            for (id, core) in serial.iter_mut().enumerate() {
                assert_eq!(
                    actions[id],
                    core.act(mode, Some(&mask[id * 3..(id + 1) * 3]))
                );
                let last = time % (3 + id) == 0;
                let flags = FrameFlags {
                    is_last: last,
                    is_terminal: last && id != 1,
                    ..Default::default()
                };
                let reward = Reward {
                    extrinsic: actions[id] as f32,
                    intrinsic: 0.0,
                };
                core.observe(observation(id, time), reward, flags);
                arrivals.push((id, observation(id, time), flags, reward));
            }
            vector.ingest(arrivals);
            let mut resets = Vec::new();
            for (id, core) in serial.iter_mut().enumerate() {
                assert_close(core.latent_feature(), &vector.feature(id));
                if core.needs_reset {
                    core.begin_episode(observation(id, 100 + time));
                    resets.push((id, observation(id, 100 + time), first, Reward::default()));
                }
            }
            vector.ingest(resets);
            for (id, core) in serial.iter().enumerate() {
                assert_close(core.latent_feature(), &vector.feature(id));
            }
            assert_eq!(vector.learner.environment_step, 3 * time as u64);
        }
    }

    #[test]
    #[ignore = "requires GPU; includes scheduled updates and checkpoint restore"]
    fn vector_one_matches_serial_learning_and_checkpoint() {
        let mut config = config();
        config.replay_capacity = 20;
        let gpu = Arc::new(crate::init_gpu_context().unwrap());
        let mut serial = DreamerCore::with_gpu(config.clone(), Arc::clone(&gpu));
        let learner = DreamerCore::with_gpu(config.clone(), Arc::clone(&gpu));
        let mut vector = VectorCore::new(learner, 1);
        let first = FrameFlags {
            is_first: true,
            ..Default::default()
        };
        serial.begin_episode(observation(0, 0));
        vector.ingest(vec![(0, observation(0, 0), first, Reward::default())]);
        for time in 1..24 {
            assert_eq!(
                vector.act(ActionMode::Sample)[0],
                serial.act(ActionMode::Sample, None)
            );
            let flags = FrameFlags {
                is_last: time % 5 == 0,
                is_terminal: time % 10 == 0,
                ..Default::default()
            };
            let reward = Reward {
                extrinsic: (time % 3) as f32 - 1.0,
                intrinsic: 0.0,
            };
            serial.observe(observation(0, time), reward, flags);
            vector.ingest(vec![(0, observation(0, time), flags, reward)]);
            let a = serial.learn_scheduled(usize::MAX);
            let b = vector.learn_scheduled(usize::MAX);
            assert_eq!(a.len(), b.len());
            for (a, b) in a.iter().zip(&b) {
                assert_eq!(a.world.total_loss, b.world.total_loss);
                assert_eq!(a.behavior.total_loss, b.behavior.total_loss);
            }
            assert_close(&serial.feature, &vector.feature(0));
            if flags.is_last {
                serial.begin_episode(observation(0, time + 100));
                vector.ingest(vec![(
                    0,
                    observation(0, time + 100),
                    first,
                    Reward::default(),
                )]);
            }
        }
        assert!(vector.learner.learner_step > 0);
        assert_eq!(serial.learner_step, vector.learner.learner_step);
        assert_eq!(
            serial.train_scheduler.credit,
            vector.learner.train_scheduler.credit
        );
        let names = serial.world_train.param_names();
        assert_eq!(
            serial.world_train.read_params(&names),
            vector.learner.world_train.read_params(&names)
        );
        let checkpoint =
            std::env::temp_dir().join(format!("kindle-vector-test-{}", std::process::id()));
        assert!(!checkpoint.exists());
        vector.learner.save_checkpoint(&checkpoint).unwrap();
        let metadata = read_checkpoint_metadata(&checkpoint).unwrap();
        assert_eq!(metadata.collection_streams, 1);
        let learner = DreamerCore::restore_with_gpu(&checkpoint, gpu, metadata).unwrap();
        let mut restored = VectorCore::new(learner, 2);
        assert_eq!(restored.learner.replay_len(), 0);
        assert_eq!(restored.learner.environment_step, 23);
        restored.ingest(
            (0..2)
                .map(|id| (id, observation(id, 0), first, Reward::default()))
                .collect(),
        );
        assert_eq!(restored.act(ActionMode::Sample).len(), 2);
        fs::remove_dir_all(checkpoint).unwrap();
    }

    #[test]
    fn vector_scheduler_counts_actions_not_ticks_or_resets() {
        let mut scheduler = D3TrainScheduler::default();
        for _ in 0..400 {
            scheduler.observe(0.25);
        }
        assert!(!scheduler.update_due(false));
        assert!(scheduler.update_due(true));
        scheduler.consume_update();
        for _ in 0..3 {
            for _ in 0..8 {
                scheduler.observe(0.25);
            }
            for _ in 0..2 {
                assert!(scheduler.update_due(true));
                scheduler.consume_update();
            }
            assert!(!scheduler.update_due(true));
        }
        assert_eq!(scheduler.credit, 0.0);
    }

    #[test]
    fn vector_capacity_includes_each_stream_context() {
        let mut config = config();
        config.replay_capacity = config.replay_warmup_frames();
        assert!(check_capacity(&config, 1).is_ok());
        assert!(check_capacity(&config, 2).is_err());
        assert!(check_capacity(&config, 0).is_err());
        assert!(check_capacity(&config, usize::MAX).is_err());
        config.replay_capacity += config.replay_context + config.batch_length - 1;
        assert!(check_capacity(&config, 2).is_ok());
    }
}

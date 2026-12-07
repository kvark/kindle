use super::*;
use kindle::VectorDreamerAgent;

#[pyclass(name = "VectorAgent", module = "kindle", unsendable)]
pub(crate) struct PyVectorAgent {
    inner: VectorDreamerAgent,
}

pub(super) fn validate_streams(streams: &[usize], count: usize, items: usize) -> PyResult<()> {
    if streams.len() != items {
        return Err(PyValueError::new_err(
            "streams and frames must have equal lengths",
        ));
    }
    let mut seen = vec![false; count];
    for &stream in streams {
        if stream >= count || seen[stream] {
            return Err(PyValueError::new_err("invalid or repeated stream index"));
        }
        seen[stream] = true;
    }
    Ok(())
}

#[pymethods]
impl PyVectorAgent {
    #[classattr]
    const SUPPORTS_ACTOR_DYNAMICS: bool = true;
    #[classattr]
    const SUPPORTS_ACTOR_EXPECTED_VALUE: bool = true;
    #[classattr]
    const SUPPORTS_ACTOR_HIDDEN_UNITS: bool = true;
    #[classattr]
    const SUPPORTS_ACTOR_RESIDUAL: bool = true;
    #[classattr]
    const SUPPORTS_LATENT_SHAPE: bool = true;

    #[classattr]
    const SUPPORTS_COMPLETED_RETURN_ACTOR: bool = true;

    #[classattr]
    const SUPPORTS_COMPLETED_REPLAY_VALUE: bool = true;

    #[classattr]
    const SUPPORTS_CONSERVATIVE_RETURN_ACTOR: bool = true;

    #[classattr]
    const SUPPORTS_ACTOR_RETURN_BOUNDARIES: bool = true;

    #[classattr]
    const SUPPORTS_EXPERT_WORLD_GRADIENT: bool = true;

    #[classattr]
    const SUPPORTS_EXPERT_IMITATION_DECAY: bool = true;

    #[classattr]
    const SUPPORTS_ACTOR_ONLY_IMITATION_DECAY: bool = true;

    #[classattr]
    const SUPPORTS_OPEN_LOOP_SUPERVISION: bool = true;

    #[classattr]
    const SUPPORTS_COLOR_CENTROID_SUPERVISION: bool = true;

    #[classattr]
    const SUPPORTS_REPLAY_VALUE_BOOTSTRAP: bool = true;

    #[classattr]
    const SUPPORTS_REPLAY_CONTEXT: bool = true;

    #[classattr]
    const SUPPORTS_TERMINAL_REPLAY: bool = true;

    #[classattr]
    const SUPPORTS_TERMINAL_CONTINUATION_WEIGHT: bool = true;
    #[classattr]
    const SUPPORTS_PRIOR_CONTINUATION: bool = true;
    #[classattr]
    const SUPPORTS_PRIOR_REWARD: bool = true;

    #[classattr]
    const SUPPORTS_RGB_CROP: bool = true;

    #[classattr]
    const SUPPORTS_RGB_FRAME_PAIR: bool = true;

    #[classattr]
    const SUPPORTS_RGB_COORDINATES: bool = true;

    #[classattr]
    const SUPPORTS_RGB_STRIDE2: bool = true;

    #[classattr]
    const SUPPORTS_RGB96: bool = true;

    #[classattr]
    const SUPPORTS_RGB160: bool = true;

    /// `rgb_encoder_stage5`: a fifth halving stage in the learned RGB encoder.
    #[classattr]
    const SUPPORTS_RGB_ENCODER_STAGE5: bool = true;

    /// `replay_compact_rgb`: device-replay observations kept as one byte per value.
    #[classattr]
    const SUPPORTS_REPLAY_COMPACT_RGB: bool = true;

    /// `world_pixel_loss = cross_entropy` for the CDP auxiliary decoder, also with a crop.
    #[classattr]
    const SUPPORTS_PIXEL_CROSS_ENTROPY: bool = true;

    /// `world_pixel_stride`: the CDP auxiliary decoder decodes every n-th step of the window.
    #[classattr]
    const SUPPORTS_PIXEL_STRIDE: bool = true;

    /// `encoder_freeze_update`: the encoder's learning rate is zero from that learner step.
    #[classattr]
    const SUPPORTS_ENCODER_FREEZE: bool = true;

    /// `learning_rate_drop_update` / `learning_rate_drop_factor`: every learning rate is
    /// multiplied by the factor from that learner step.
    #[classattr]
    const SUPPORTS_LEARNING_RATE_DROP: bool = true;

    /// `actor_entropy_drop_update` / `actor_entropy_drop_factor`: the actor's entropy
    /// coefficient is multiplied by the factor from that learner step.
    #[classattr]
    const SUPPORTS_ACTOR_ENTROPY_DROP: bool = true;

    /// `acting_drop_update` with `acting_temperature` and `acting_unimix`,
    /// and `set_action_unimix_for_evaluation`.
    #[classattr]
    const SUPPORTS_ACTING_DROP: bool = true;

    /// `cdp_scale_floor`: centered CDP with every dimension scaled by its batch deviation.
    #[classattr]
    const SUPPORTS_CDP_SCALE_FLOOR: bool = true;

    #[classmethod]
    fn learned_rgb(
        _class: &Bound<'_, PyType>,
        num_envs: usize,
        config: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        let encoded: String = config
            .py()
            .import("json")?
            .call_method1("dumps", (config,))?
            .extract()?;
        let config: DreamerConfig =
            serde_json::from_str(&encoded).map_err(|e| PyValueError::new_err(e.to_string()))?;
        let inner = VectorDreamerAgent::learned_rgb(config, num_envs)
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        Ok(Self { inner })
    }

    #[classmethod]
    fn restore_rgb(
        _class: &Bound<'_, PyType>,
        dreamer_checkpoint: &str,
        num_envs: usize,
    ) -> PyResult<Self> {
        let inner = VectorDreamerAgent::restore_rgb(dreamer_checkpoint, num_envs)
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        Ok(Self { inner })
    }

    /// The config is the complete dictionary returned by kindle.default_config.
    #[new]
    #[pyo3(signature = (encoder_checkpoint, num_envs, config, *, encoder = "levjepa-tiny"))]
    fn new(
        encoder_checkpoint: &str,
        num_envs: usize,
        config: &Bound<'_, PyAny>,
        encoder: &str,
    ) -> PyResult<Self> {
        let kind = parse_perception_kind(encoder)?;
        if num_envs == 0 {
            return Err(PyValueError::new_err("num_envs must be positive"));
        }
        let encoded: String = config
            .py()
            .import("json")?
            .call_method1("dumps", (config,))?
            .extract()?;
        let config: DreamerConfig =
            serde_json::from_str(&encoded).map_err(|e| PyValueError::new_err(e.to_string()))?;
        config.check().map_err(PyValueError::new_err)?;
        let inner = VectorDreamerAgent::with_perception(config, num_envs, kind, encoder_checkpoint)
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        Ok(Self { inner })
    }

    #[classmethod]
    fn restore(
        _class: &Bound<'_, PyType>,
        dreamer_checkpoint: &str,
        encoder_checkpoint: &str,
        num_envs: usize,
    ) -> PyResult<Self> {
        if num_envs == 0 {
            return Err(PyValueError::new_err("num_envs must be positive"));
        }
        let inner = VectorDreamerAgent::restore(dreamer_checkpoint, num_envs, encoder_checkpoint)
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        Ok(Self { inner })
    }

    fn use_greedy_posterior_for_evaluation(&mut self) -> PyResult<()> {
        self.inner
            .use_greedy_posterior_for_evaluation()
            .map_err(PyValueError::new_err)
    }

    fn set_action_temperature_for_evaluation(&mut self, temperature: f32) -> PyResult<()> {
        self.inner
            .set_action_temperature_for_evaluation(temperature)
            .map_err(PyValueError::new_err)
    }

    fn set_action_unimix_for_evaluation(&mut self, unimix: f32) -> PyResult<()> {
        self.inner
            .set_action_unimix_for_evaluation(unimix)
            .map_err(PyValueError::new_err)
    }

    fn set_actor_posterior_samples_for_evaluation(&mut self, samples: usize) -> PyResult<()> {
        self.inner
            .set_actor_posterior_samples_for_evaluation(samples)
            .map_err(PyValueError::new_err)
    }

    fn begin_episodes(
        &mut self,
        streams: Vec<usize>,
        frames: Vec<Bound<'_, PyAny>>,
    ) -> PyResult<()> {
        validate_streams(&streams, self.inner.stream_count(), frames.len())?;
        let frames = streams
            .into_iter()
            .zip(frames)
            .map(|(id, frame)| Ok((id, parse_rgb_frame(&frame)?)))
            .collect::<PyResult<Vec<_>>>()?;
        self.inner.begin_episodes(&frames);
        Ok(())
    }

    #[pyo3(signature = (greedy = false, action_overrides = None, *, expert_actions = None, expert_labels = None))]
    fn act(
        &mut self,
        greedy: bool,
        action_overrides: Option<Vec<Option<usize>>>,
        expert_actions: Option<Vec<Option<usize>>>,
        expert_labels: Option<Vec<Option<usize>>>,
    ) -> PyResult<Vec<usize>> {
        let mode = if greedy {
            ActionMode::Greedy
        } else {
            ActionMode::Sample
        };
        if let Some(actions) = expert_actions {
            if action_overrides.is_some() || expert_labels.is_some() {
                return Err(PyValueError::new_err(
                    "expert actions are mutually exclusive with ordinary overrides and passive labels",
                ));
            }
            return self
                .inner
                .act_with_expert_actions(mode, &actions)
                .map_err(PyValueError::new_err);
        }
        if let Some(labels) = expert_labels {
            return self
                .inner
                .act_with_expert_labels(mode, &labels, action_overrides.as_deref())
                .map_err(PyValueError::new_err);
        }
        match action_overrides {
            Some(actions) => self
                .inner
                .act_with_overrides(mode, &actions)
                .map_err(PyValueError::new_err),
            None => Ok(self.inner.act(mode)),
        }
    }

    /// Read-only values and scaled bonuses, after act and before observe.
    fn behavior_predictions(&mut self) -> PyResult<(Vec<f32>, Vec<f32>)> {
        self.inner
            .behavior_predictions()
            .map_err(PyValueError::new_err)
    }

    /// Exact row-major actor inputs and raw logits, after act and before observe.
    /// Logits precede temperature and unimix; this only copies existing buffers.
    fn policy_inputs_and_logits(&mut self) -> PyResult<(Vec<f32>, Vec<f32>)> {
        self.inner
            .policy_inputs_and_logits()
            .map_err(PyValueError::new_err)
    }

    #[pyo3(signature = (streams, frames, rewards, terminated, truncated, *, actor_boundaries = None))]
    fn observe(
        &mut self,
        streams: Vec<usize>,
        frames: Vec<Bound<'_, PyAny>>,
        rewards: Vec<f32>,
        terminated: Vec<bool>,
        truncated: Vec<bool>,
        actor_boundaries: Option<Vec<bool>>,
    ) -> PyResult<Vec<(f32, f32)>> {
        validate_streams(&streams, self.inner.stream_count(), frames.len())?;
        let count = frames.len();
        if rewards.len() != count || terminated.len() != count || truncated.len() != count {
            return Err(PyValueError::new_err(
                "every transition field must have the same length",
            ));
        }
        if !rewards.iter().all(|r| r.is_finite()) {
            return Err(PyValueError::new_err("rewards must be finite"));
        }
        if let Some(boundaries) = &actor_boundaries {
            if !self.inner.config().replay_actor_auxiliary_boundaries {
                return Err(PyValueError::new_err(
                    "auxiliary actor boundaries are not enabled",
                ));
            }
            if boundaries.len() != count || rewards.iter().any(|&reward| reward < 0.0) {
                return Err(PyValueError::new_err(
                    "actor boundaries require one boolean per arrival and nonnegative rewards",
                ));
            }
        }
        let transitions = streams
            .into_iter()
            .zip(frames)
            .enumerate()
            .map(|(row, (id, frame))| {
                Ok((
                    id,
                    Transition {
                        frame: parse_rgb_frame(&frame)?,
                        reward: Reward {
                            extrinsic: rewards[row],
                            intrinsic: 0.0,
                        },
                        terminated: terminated[row],
                        truncated: truncated[row],
                    },
                ))
            })
            .collect::<PyResult<Vec<_>>>()?;
        let stored = match actor_boundaries {
            Some(boundaries) => self
                .inner
                .observe_with_actor_boundaries(&transitions, &boundaries)
                .map_err(PyValueError::new_err)?,
            None => self.inner.observe(&transitions),
        };
        Ok(stored
            .into_iter()
            .map(|r| (r.extrinsic, r.intrinsic))
            .collect())
    }

    /// Drain all due updates by default; vector ticks are not individual actions.
    #[pyo3(signature = (maximum_updates = usize::MAX))]
    fn learn_scheduled<'py>(
        &mut self,
        py: Python<'py>,
        maximum_updates: usize,
    ) -> PyResult<Bound<'py, PyAny>> {
        if self.inner.posterior_mode() == ActionMode::Greedy {
            return Err(PyValueError::new_err("greedy posterior is evaluation only"));
        }
        if self.inner.action_temperature().is_some() {
            return Err(PyValueError::new_err(
                "action temperature is evaluation only",
            ));
        }
        if self.inner.action_unimix().is_some() {
            return Err(PyValueError::new_err("action unimix is evaluation only"));
        }
        if self.inner.actor_posterior_samples().is_some() {
            return Err(PyValueError::new_err(
                "actor posterior averaging is evaluation only",
            ));
        }
        reports_to_python(py, &self.inner.learn_scheduled(maximum_updates))
    }

    fn save_checkpoint(&mut self, path: &str) -> PyResult<()> {
        self.inner
            .save_checkpoint(path)
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))
    }

    #[getter]
    fn config<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        json_to_python(py, self.inner.config())
    }
    #[getter]
    fn provenance<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        json_to_python(py, &self.inner.provenance())
    }
    #[getter]
    fn gpu_device<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        json_to_python(py, &self.inner.gpu_device())
    }
    #[getter]
    fn gpu_memory_budget<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        json_to_python(py, &self.inner.gpu_memory_budget())
    }
    #[getter]
    fn trainable_parameter_counts(&self) -> (usize, usize) {
        self.inner.trainable_parameter_counts()
    }
    #[getter]
    fn learner_step(&self) -> u64 {
        self.inner.learner_step()
    }
    #[getter]
    fn environment_step(&self) -> u64 {
        self.inner.environment_step()
    }
    #[getter]
    fn replay_len(&self) -> usize {
        self.inner.replay_len()
    }
    #[getter]
    fn training_debt(&self) -> f32 {
        self.inner.training_debt()
    }
    #[getter]
    fn num_envs(&self) -> usize {
        self.inner.stream_count()
    }

    #[getter]
    fn cpu_worker_threads(&self) -> usize {
        self.inner.cpu_worker_threads()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn validate_stream_ids_before_any_native_mutation() {
        assert!(validate_streams(&[2, 0], 3, 2).is_ok());
        assert!(validate_streams(&[0, 0], 3, 2).is_err());
        assert!(validate_streams(&[3], 3, 1).is_err());
        assert!(validate_streams(&[0], 3, 2).is_err());
    }
}

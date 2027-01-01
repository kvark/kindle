//! Native Phase 2 synthetic benchmark runner for composable hybrid & spatial
//! `ActionSpec` spaces (`MultiKeyAimGrid` and `SpatialClickMenu`).
//!
//! Runs single-life live learned-RGB Dreamer (spatial centered CDP, EMA target,
//! temporal-delta VICReg, and online shadow EMA) and reports sampled-play hit
//! rate against the declared Phase 2 bar (>= 90% within 50k steps).

use clap::{Parser, ValueEnum};
use kindle::{ActionMode, DreamerAgent, DreamerConfig, ModelSize, ObservationKind};
use kindle_gym::hybrid_bench::{DelayedCueCorridor, MultiKeyAimGrid, SpatialClickMenu};
use serde_json::json;
use std::time::Instant;

#[derive(Clone, Copy, Debug, ValueEnum)]
enum Task {
    MultiKeyAim,
    SpatialClick,
    DelayedCue,
}

#[derive(Clone, Copy, Debug, ValueEnum)]
enum SizeArg {
    Tiny,
    #[value(name = "1m")]
    Size1M,
    #[value(name = "4m")]
    Size4M,
    #[value(name = "12m")]
    Size12M,
}

#[derive(Parser)]
struct Args {
    #[arg(long, value_enum)]
    task: Task,
    #[arg(long, default_value_t = 50_000)]
    steps: usize,
    #[arg(long, default_value_t = 200)]
    eval_episodes: usize,
    #[arg(long, default_value_t = 0)]
    seed: u64,
    #[arg(long, default_value_t = 64.0)]
    train_ratio: f32,
    #[arg(long, value_enum, default_value_t = SizeArg::Size4M)]
    model_size: SizeArg,
    #[arg(long, default_value_t = 1e-4)]
    lr: f32,
    #[arg(long, default_value_t = 200)]
    warmup: u64,
    #[arg(long)]
    recon: bool,
    #[arg(long, default_value_t = 0.0)]
    disagreement_scale: f32,
    #[arg(long, default_value_t = 64)]
    image_size: usize,
    #[arg(long)]
    attention_pool: Option<usize>,
    /// Shared per-token 1x1 channel projection width (preserves per-cell spatial slots).
    #[arg(long)]
    token_proj: Option<usize>,
    /// Number of recorded demonstration episodes to warmstart replay before online play.
    #[arg(long, default_value_t = 0)]
    demo_episodes: usize,
    /// Number of offline warmstart learner updates on demos before online play begins.
    #[arg(long, default_value_t = 0)]
    demo_pretrain: usize,
    /// Auxiliary BC cross-entropy weight on demo transitions (0 disables BC).
    #[arg(long, default_value_t = 0.0)]
    demo_bc_scale: f32,
    /// Linear decay updates for `demo_bc_scale` down to 0.
    #[arg(long, default_value_t = 0)]
    demo_bc_decay: u64,
    /// Fraction of each replay batch drawn from pinned demos.
    #[arg(long, default_value_t = 0.0)]
    demo_replay_fraction: f32,
    /// Cue-to-gate delay in steps for `delayed-cue`.
    #[arg(long, default_value_t = 32)]
    cue_delay: usize,
    /// Replay sequence length (default 16; increase for longer delayed-cue BPTT).
    #[arg(long, default_value_t = 16)]
    batch_length: usize,
    /// Truncated BPTT chunk length (must divide `batch_length`).
    #[arg(long)]
    world_bptt: Option<usize>,
    /// Forward-only replay context prefix length (1 = no prefix recomputation).
    #[arg(long, default_value_t = 1)]
    replay_context: usize,
    /// Enable chrono-spaced multi-timescale GRU update biases (-1.0..-4.5).
    #[arg(long)]
    multi_timescale_gru: bool,
    /// Number of O(1)-hop causal episodic memory slots in Posterior (0 disables).
    #[arg(long, default_value_t = 0)]
    episodic_memory: usize,
    /// Free-nats floor for KL regularization (default 1.0).
    #[arg(long, default_value_t = 1.0)]
    free_nats: f32,
    #[arg(long)]
    tiny: bool,
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = Args::parse();
    let spec = match args.task {
        Task::MultiKeyAim => MultiKeyAimGrid::action_spec(),
        Task::SpatialClick => SpatialClickMenu::action_spec(),
        Task::DelayedCue => DelayedCueCorridor::action_spec(),
    };
    let size = if args.tiny {
        SizeArg::Tiny
    } else {
        args.model_size
    };
    let mut config = if matches!(size, SizeArg::Tiny) {
        DreamerConfig::tiny_with_action_spec(spec.clone())
    } else {
        DreamerConfig::with_action_spec(spec.clone())
    };
    config.model_size = match size {
        SizeArg::Tiny => ModelSize::Tiny,
        SizeArg::Size1M => ModelSize::Size1M,
        SizeArg::Size4M => ModelSize::Size4M,
        SizeArg::Size12M => ModelSize::Size12M,
    };
    config.seed = args.seed;
    config.observation_kind = ObservationKind::rgb(args.image_size);
    config.rgb_attention_pool_queries = args.attention_pool;
    config.rgb_token_proj_channels = args.token_proj;
    config.replay_compact_rgb = true;
    config.batch_size = if matches!(size, SizeArg::Tiny) { 2 } else { 16 };
    config.batch_length = if matches!(size, SizeArg::Tiny) {
        4
    } else {
        args.batch_length
    };
    config.world_backprop_length = args.world_bptt.unwrap_or(config.batch_length);
    config.replay_context = args.replay_context;
    config.multi_timescale_gru = args.multi_timescale_gru;
    config.episodic_memory_slots = args.episodic_memory;
    config.free_nats = args.free_nats;
    config.replay_capacity = 50_000;
    config.train_ratio = args.train_ratio;
    config.learning_rate = args.lr;
    config.learning_rate_warmup = args.warmup;
    config.demo_bc_scale = args.demo_bc_scale;
    config.demo_bc_decay_updates = args.demo_bc_decay;
    config.demo_replay_fraction = args.demo_replay_fraction;
    if args.recon {
        config.loss_scales.reconstruction = 1.0;
        config.loss_scales.future_prediction = 0.0;
    } else {
        config.loss_scales.reconstruction = 0.0;
        config.loss_scales.future_prediction = 500.0;
        config.cdp_centered = true;
        config.cdp_spatial = true;
        config.cdp_target_ema_rate = Some(0.005);
        config.cdp_vicreg_variance_scale = 0.2;
        config.cdp_vicreg_covariance_scale = 0.01;
    }
    config.actor_critic_gradient = true;
    if args.disagreement_scale > 0.0 {
        config.disagreement_bonus = true;
        config.intrinsic_reward_scale = args.disagreement_scale;
    }
    config.validate();

    let mut agent = DreamerAgent::learned_rgb(config)?;
    let started = Instant::now();
    let mut train_episodes = 0usize;
    let mut train_hits = 0usize;
    let mut recent_hits = Vec::new();
    let mut last_report: Option<kindle::LearnReport> = None;

    match args.task {
        Task::MultiKeyAim => {
            if args.demo_episodes > 0 {
                let mut demo_env = MultiKeyAimGrid::new(args.seed ^ 0xdddd_0001);
                let mut demo_steps = 0usize;
                for _ in 0..args.demo_episodes {
                    let frame = demo_env.reset();
                    agent.begin_demo_episode(&frame);
                    loop {
                        let act = demo_env.oracle_action(&spec);
                        let tr = demo_env.step(&spec, &act);
                        agent.observe_demo_multi(&act, &tr);
                        demo_steps += 1;
                        if tr.terminated || tr.truncated {
                            break;
                        }
                    }
                }
                for _ in 0..args.demo_pretrain {
                    if let Some(rep) = agent.learn() {
                        last_report = Some(rep);
                    }
                }
                eprintln!(
                    "demo warmstart: episodes={} steps={} pretrain_updates={}",
                    args.demo_episodes,
                    demo_steps,
                    agent.core().learner_step()
                );
            }
            let mut env = MultiKeyAimGrid::new(args.seed);
            let mut need_reset = true;
            for step in 1..=args.steps {
                if need_reset {
                    let frame = env.reset();
                    agent.begin_episode(&frame);
                    need_reset = false;
                }
                let action = agent.act_multi(ActionMode::Sample, None);
                let tr = env.step(&spec, &action);
                agent.observe(&tr);
                if let Some(rep) = agent.learn_scheduled(4).pop() {
                    last_report = Some(rep);
                }
                if tr.terminated || tr.truncated {
                    train_episodes += 1;
                    let hit = usize::from(tr.reward.extrinsic > 0.5);
                    train_hits += hit;
                    recent_hits.push(hit);
                    if recent_hits.len() > 100 {
                        recent_hits.remove(0);
                    }
                    need_reset = true;
                }
                if step % 5_000 == 0 {
                    let rate =
                        recent_hits.iter().sum::<usize>() as f64 / recent_hits.len().max(1) as f64;
                    let diag = last_report.as_ref().map_or_else(String::new, |r| {
                        format!(
                            " rew={:.3} rpos={:.3} r0={:.3} fut={:.4} ent={:.2} adv={:.3}",
                            r.world.reward_loss,
                            r.world.positive_reward_prediction_mean,
                            r.world.zero_reward_prediction_mean,
                            r.world.future_prediction_loss,
                            r.behavior.policy_entropy,
                            r.behavior.advantage_abs_mean,
                        )
                    });
                    eprintln!(
                        "step={step}/{} updates={} episodes={train_episodes} hits={train_hits} recent100_hit={:.1}%{diag}",
                        args.steps,
                        agent.core().learner_step(),
                        rate * 100.0
                    );
                }
            }
            while !need_reset {
                let action = agent.act_multi(ActionMode::Sample, None);
                let tr = env.step(&spec, &action);
                agent.observe(&tr);
                need_reset = tr.terminated || tr.truncated;
            }
            let mut eval_env = MultiKeyAimGrid::new(args.seed ^ 0xeeee_0001);
            let mut eval_hits = 0usize;
            for _ in 0..args.eval_episodes {
                let frame = eval_env.reset();
                agent.begin_episode(&frame);
                loop {
                    let action = agent.act_multi(ActionMode::Sample, None);
                    let tr = eval_env.step(&spec, &action);
                    agent.observe(&tr);
                    if tr.terminated || tr.truncated {
                        eval_hits += usize::from(tr.reward.extrinsic > 0.5);
                        break;
                    }
                }
            }
            println!(
                "{}",
                json!({
                    "task": "multi_key_aim",
                    "steps": args.steps,
                    "updates": agent.core().learner_step(),
                    "train_episodes": train_episodes,
                    "train_hits": train_hits,
                    "eval_episodes": args.eval_episodes,
                    "eval_hits": eval_hits,
                    "eval_hit_rate": eval_hits as f64 / args.eval_episodes.max(1) as f64,
                    "seconds": started.elapsed().as_secs_f64(),
                })
            );
        }
        Task::SpatialClick => {
            if args.demo_episodes > 0 {
                let mut demo_env = SpatialClickMenu::new(args.seed ^ 0xdddd_0002);
                let mut demo_steps = 0usize;
                for _ in 0..args.demo_episodes {
                    let frame = demo_env.reset();
                    agent.begin_demo_episode(&frame);
                    loop {
                        let act = demo_env.oracle_action(&spec);
                        let tr = demo_env.step(&spec, &act);
                        agent.observe_demo_multi(&act, &tr);
                        demo_steps += 1;
                        if tr.terminated || tr.truncated {
                            break;
                        }
                    }
                }
                for _ in 0..args.demo_pretrain {
                    if let Some(rep) = agent.learn() {
                        last_report = Some(rep);
                    }
                }
                eprintln!(
                    "demo warmstart: episodes={} steps={} pretrain_updates={}",
                    args.demo_episodes,
                    demo_steps,
                    agent.core().learner_step()
                );
            }
            let mut env = SpatialClickMenu::new(args.seed);
            let mut need_reset = true;
            for step in 1..=args.steps {
                if need_reset {
                    let frame = env.reset();
                    agent.begin_episode(&frame);
                    need_reset = false;
                }
                let action = agent.act_multi(ActionMode::Sample, None);
                let tr = env.step(&spec, &action);
                agent.observe(&tr);
                if let Some(rep) = agent.learn_scheduled(4).pop() {
                    last_report = Some(rep);
                }
                let hit = usize::from(tr.reward.extrinsic > 0.5);
                train_hits += hit;
                recent_hits.push(hit);
                if recent_hits.len() > 200 {
                    recent_hits.remove(0);
                }
                if tr.terminated || tr.truncated {
                    train_episodes += 1;
                    need_reset = true;
                }
                if step % 5_000 == 0 {
                    let rate =
                        recent_hits.iter().sum::<usize>() as f64 / recent_hits.len().max(1) as f64;
                    let diag = last_report.as_ref().map_or_else(String::new, |r| {
                        format!(
                            " rew={:.3} rpos={:.3} r0={:.3} fut={:.4} ent={:.2} adv={:.3}",
                            r.world.reward_loss,
                            r.world.positive_reward_prediction_mean,
                            r.world.zero_reward_prediction_mean,
                            r.world.future_prediction_loss,
                            r.behavior.policy_entropy,
                            r.behavior.advantage_abs_mean,
                        )
                    });
                    eprintln!(
                        "step={step}/{} updates={} episodes={train_episodes} hits={train_hits} recent200_acc={:.1}%{diag}",
                        args.steps,
                        agent.core().learner_step(),
                        rate * 100.0
                    );
                }
            }
            while !need_reset {
                let action = agent.act_multi(ActionMode::Sample, None);
                let tr = env.step(&spec, &action);
                agent.observe(&tr);
                need_reset = tr.terminated || tr.truncated;
            }
            let mut eval_env = SpatialClickMenu::new(args.seed ^ 0xeeee_0002);
            let mut eval_hits = 0usize;
            let mut eval_y_hits = 0usize;
            let mut eval_x_hits = 0usize;
            let mut eval_click_hits = 0usize;
            let mut eval_clicks = 0usize;
            for _ in 0..args.eval_episodes {
                let frame = eval_env.reset();
                agent.begin_episode(&frame);
                loop {
                    let (ty, tx, kind) = eval_env.target();
                    let action = agent.act_multi(ActionMode::Sample, None);
                    let raw = action.as_u16_slice();
                    eval_y_hits += usize::from(usize::from(raw[0]) == ty);
                    eval_x_hits += usize::from(usize::from(raw[1]) == tx);
                    eval_click_hits += usize::from(usize::from(raw[2]) == kind);
                    let tr = eval_env.step(&spec, &action);
                    agent.observe(&tr);
                    eval_clicks += 1;
                    eval_hits += usize::from(tr.reward.extrinsic > 0.5);
                    if tr.terminated || tr.truncated {
                        break;
                    }
                }
            }
            println!(
                "{}",
                json!({
                    "task": "spatial_click",
                    "steps": args.steps,
                    "updates": agent.core().learner_step(),
                    "train_episodes": train_episodes,
                    "train_hits": train_hits,
                    "eval_episodes": args.eval_episodes,
                    "eval_clicks": eval_clicks,
                    "eval_hits": eval_hits,
                    "eval_accuracy": eval_hits as f64 / eval_clicks.max(1) as f64,
                    "eval_y_accuracy": eval_y_hits as f64 / eval_clicks.max(1) as f64,
                    "eval_x_accuracy": eval_x_hits as f64 / eval_clicks.max(1) as f64,
                    "eval_click_accuracy": eval_click_hits as f64 / eval_clicks.max(1) as f64,
                    "seconds": started.elapsed().as_secs_f64(),
                })
            );
        }
        Task::DelayedCue => {
            if args.demo_episodes > 0 {
                let mut demo_env = DelayedCueCorridor::new(args.seed ^ 0xdddd_0003, args.cue_delay);
                let mut demo_steps = 0usize;
                for _ in 0..args.demo_episodes {
                    let frame = demo_env.reset();
                    agent.begin_demo_episode(&frame);
                    loop {
                        let act = demo_env.oracle_action();
                        let tr = demo_env.step(&act);
                        agent.observe_demo_multi(&act, &tr);
                        demo_steps += 1;
                        if tr.terminated || tr.truncated {
                            break;
                        }
                    }
                }
                for _ in 0..args.demo_pretrain {
                    if let Some(rep) = agent.learn() {
                        last_report = Some(rep);
                    }
                }
                eprintln!(
                    "demo warmstart: episodes={} steps={} pretrain_updates={}",
                    args.demo_episodes,
                    demo_steps,
                    agent.core().learner_step()
                );
            }
            let mut env = DelayedCueCorridor::new(args.seed, args.cue_delay);
            let mut need_reset = true;
            for step in 1..=args.steps {
                if need_reset {
                    let frame = env.reset();
                    agent.begin_episode(&frame);
                    need_reset = false;
                }
                let action = agent.act_multi(ActionMode::Sample, None);
                let tr = env.step(&action);
                agent.observe(&tr);
                if let Some(rep) = agent.learn_scheduled(4).pop() {
                    last_report = Some(rep);
                }
                if tr.terminated || tr.truncated {
                    train_episodes += 1;
                    let hit = usize::from(tr.reward.extrinsic > 0.5);
                    train_hits += hit;
                    recent_hits.push(hit);
                    if recent_hits.len() > 100 {
                        recent_hits.remove(0);
                    }
                    need_reset = true;
                }
                if step % 5_000 == 0 {
                    let rate =
                        recent_hits.iter().sum::<usize>() as f64 / recent_hits.len().max(1) as f64;
                    let diag = last_report.as_ref().map_or_else(String::new, |r| {
                        format!(
                            " rew={:.3} rpos={:.3} r0={:.3} fut={:.4} ent={:.2} adv={:.3}",
                            r.world.reward_loss,
                            r.world.positive_reward_prediction_mean,
                            r.world.zero_reward_prediction_mean,
                            r.world.future_prediction_loss,
                            r.behavior.policy_entropy,
                            r.behavior.advantage_abs_mean,
                        )
                    });
                    eprintln!(
                        "step={step}/{} updates={} episodes={train_episodes} hits={train_hits} recent100_acc={:.1}%{diag}",
                        args.steps,
                        agent.core().learner_step(),
                        rate * 100.0
                    );
                }
            }
            while !need_reset {
                let action = agent.act_multi(ActionMode::Sample, None);
                let tr = env.step(&action);
                agent.observe(&tr);
                need_reset = tr.terminated || tr.truncated;
            }
            let mut eval_env = DelayedCueCorridor::new(args.seed ^ 0xeeee_0003, args.cue_delay);
            let mut eval_hits = 0usize;
            for _ in 0..args.eval_episodes {
                let frame = eval_env.reset();
                agent.begin_episode(&frame);
                loop {
                    let action = agent.act_multi(ActionMode::Sample, None);
                    let tr = eval_env.step(&action);
                    agent.observe(&tr);
                    if tr.terminated || tr.truncated {
                        eval_hits += usize::from(tr.reward.extrinsic > 0.5);
                        break;
                    }
                }
            }
            println!(
                "{}",
                json!({
                    "task": "delayed_cue",
                    "cue_delay": args.cue_delay,
                    "batch_length": args.batch_length,
                    "world_bptt": args.world_bptt.unwrap_or(args.batch_length),
                    "replay_context": args.replay_context,
                    "steps": args.steps,
                    "updates": agent.core().learner_step(),
                    "train_episodes": train_episodes,
                    "train_hits": train_hits,
                    "eval_episodes": args.eval_episodes,
                    "eval_hits": eval_hits,
                    "eval_accuracy": eval_hits as f64 / args.eval_episodes.max(1) as f64,
                    "seconds": started.elapsed().as_secs_f64(),
                })
            );
        }
    }
    Ok(())
}

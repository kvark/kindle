//! Native Phase 2 synthetic benchmark runner for composable hybrid & spatial
//! `ActionSpec` spaces (`MultiKeyAimGrid` and `SpatialClickMenu`).
//!
//! Runs single-life live learned-RGB Dreamer (spatial centered CDP, EMA target,
//! temporal-delta VICReg, and online shadow EMA) and reports sampled-play hit
//! rate against the declared Phase 2 bar (>= 90% within 50k steps).

use clap::{Parser, ValueEnum};
use kindle::{ActionMode, DreamerAgent, DreamerConfig, ModelSize, ObservationKind};
use kindle_gym::hybrid_bench::{MultiKeyAimGrid, SpatialClickMenu};
use serde_json::json;
use std::time::Instant;

#[derive(Clone, Copy, Debug, ValueEnum)]
enum Task {
    MultiKeyAim,
    SpatialClick,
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
    #[arg(long)]
    tiny: bool,
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = Args::parse();
    let spec = match args.task {
        Task::MultiKeyAim => MultiKeyAimGrid::action_spec(),
        Task::SpatialClick => SpatialClickMenu::action_spec(),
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
    config.observation_kind = ObservationKind::rgb(64);
    config.replay_compact_rgb = true;
    config.batch_size = if matches!(size, SizeArg::Tiny) { 2 } else { 16 };
    config.batch_length = if matches!(size, SizeArg::Tiny) { 4 } else { 16 };
    config.world_backprop_length = config.batch_length;
    config.replay_capacity = 50_000;
    config.train_ratio = args.train_ratio;
    config.learning_rate = args.lr;
    config.learning_rate_warmup = args.warmup;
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
            let mut eval_clicks = 0usize;
            for _ in 0..args.eval_episodes {
                let frame = eval_env.reset();
                agent.begin_episode(&frame);
                loop {
                    let action = agent.act_multi(ActionMode::Sample, None);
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
                    "seconds": started.elapsed().as_secs_f64(),
                })
            );
        }
    }
    Ok(())
}

//! Native Phase 2 synthetic benchmark runner for composable hybrid & spatial
//! `ActionSpec` spaces (`MultiKeyAimGrid` and `SpatialClickMenu`).
//!
//! Runs single-life live learned-RGB Dreamer (spatial centered CDP, EMA target,
//! temporal-delta VICReg, and online shadow EMA) and reports sampled-play hit
//! rate against the declared Phase 2 bar (>= 90% within 50k steps).

use clap::{Parser, ValueEnum};
use kindle::{ActionMode, DreamerAgent, DreamerConfig, ObservationKind};
use kindle_gym::hybrid_bench::{MultiKeyAimGrid, SpatialClickMenu};
use serde_json::json;
use std::time::Instant;

#[derive(Clone, Copy, Debug, ValueEnum)]
enum Task {
    MultiKeyAim,
    SpatialClick,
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
    #[arg(long, default_value_t = 32.0)]
    train_ratio: f32,
    #[arg(long)]
    tiny: bool,
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = Args::parse();
    let spec = match args.task {
        Task::MultiKeyAim => MultiKeyAimGrid::action_spec(),
        Task::SpatialClick => SpatialClickMenu::action_spec(),
    };
    let mut config = if args.tiny {
        DreamerConfig::tiny_with_action_spec(spec.clone())
    } else {
        DreamerConfig::with_action_spec(spec.clone())
    };
    config.seed = args.seed;
    config.observation_kind = ObservationKind::rgb(64);
    config.replay_compact_rgb = true;
    config.batch_size = if args.tiny { 2 } else { 16 };
    config.batch_length = if args.tiny { 4 } else { 16 };
    config.world_backprop_length = config.batch_length;
    config.replay_capacity = 50_000;
    config.train_ratio = args.train_ratio;
    config.loss_scales.reconstruction = 0.0;
    config.loss_scales.future_prediction = 500.0;
    config.cdp_centered = true;
    config.cdp_spatial = true;
    config.cdp_target_ema_rate = Some(0.002);
    config.cdp_vicreg_variance_scale = 0.2;
    config.cdp_vicreg_covariance_scale = 0.01;
    config.policy_ema_rate = Some(5e-4);
    config.world_ema_rate = Some(5e-4);
    config.actor_critic_gradient = true;
    config.validate();

    let mut agent = DreamerAgent::learned_rgb(config)?;
    let started = Instant::now();
    let mut train_episodes = 0usize;
    let mut train_hits = 0usize;
    let mut recent_hits = Vec::new();

    match args.task {
        Task::MultiKeyAim => {
            let mut env = MultiKeyAimGrid::new(args.seed);
            let mut frame = env.reset();
            agent.begin_episode(&frame);
            for step in 1..=args.steps {
                let action = agent.act_multi(ActionMode::Sample, None);
                let tr = env.step(&spec, &action);
                agent.observe(&tr);
                agent.learn_scheduled(4);
                if tr.terminated || tr.truncated {
                    train_episodes += 1;
                    let hit = usize::from(tr.reward.extrinsic > 0.5);
                    train_hits += hit;
                    recent_hits.push(hit);
                    if recent_hits.len() > 100 {
                        recent_hits.remove(0);
                    }
                    frame = env.reset();
                    agent.begin_episode(&frame);
                }
                if step % 5_000 == 0 {
                    let rate =
                        recent_hits.iter().sum::<usize>() as f64 / recent_hits.len().max(1) as f64;
                    eprintln!(
                        "step={step}/{} updates={} episodes={train_episodes} recent100_hit={:.1}%",
                        args.steps,
                        agent.core().learner_step(),
                        rate * 100.0
                    );
                }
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
            let mut frame = env.reset();
            agent.begin_episode(&frame);
            for step in 1..=args.steps {
                let action = agent.act_multi(ActionMode::Sample, None);
                let tr = env.step(&spec, &action);
                agent.observe(&tr);
                agent.learn_scheduled(4);
                train_episodes += 1;
                let hit = usize::from(tr.reward.extrinsic > 0.5);
                train_hits += hit;
                recent_hits.push(hit);
                if recent_hits.len() > 200 {
                    recent_hits.remove(0);
                }
                frame = env.reset();
                agent.begin_episode(&frame);
                if step % 5_000 == 0 {
                    let rate =
                        recent_hits.iter().sum::<usize>() as f64 / recent_hits.len().max(1) as f64;
                    eprintln!(
                        "step={step}/{} updates={} recent200_acc={:.1}%",
                        args.steps,
                        agent.core().learner_step(),
                        rate * 100.0
                    );
                }
            }
            let mut eval_env = SpatialClickMenu::new(args.seed ^ 0xeeee_0002);
            let mut eval_hits = 0usize;
            for _ in 0..args.eval_episodes {
                let frame = eval_env.reset();
                agent.begin_episode(&frame);
                let action = agent.act_multi(ActionMode::Sample, None);
                let tr = eval_env.step(&spec, &action);
                agent.observe(&tr);
                eval_hits += usize::from(tr.reward.extrinsic > 0.5);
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
                    "eval_hits": eval_hits,
                    "eval_accuracy": eval_hits as f64 / args.eval_episodes.max(1) as f64,
                    "seconds": started.elapsed().as_secs_f64(),
                })
            );
        }
    }
    Ok(())
}

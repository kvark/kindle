//! Bounded native capture/acting smoke test using a Vulkan capture layer.
//! No reward adapter: this proves transport/acting, not Quake competence.

#[cfg(not(target_os = "linux"))]
fn main() {
    panic!("Vulkan FD capture requires Linux");
}

#[cfg(target_os = "linux")]
mod native {
    use clap::Parser;
    use kindle::{
        ActionComponent, ActionIndices, ActionMode, ActionSpec, ActionValue, DreamerAgent,
        DreamerConfig, FrameFlags, ObservationKind, Reward, vision::capture::CaptureStream,
    };
    use rand::{Rng, SeedableRng, rngs::StdRng};
    use serde_json::json;
    use std::{
        collections::HashSet,
        fs::{self, File},
        io::{self, BufRead, BufReader, Read, Seek, SeekFrom, Write},
        os::unix::process::CommandExt,
        path::PathBuf,
        process::{Child, Command, Stdio},
        thread,
        time::{Duration, Instant},
    };

    #[derive(Parser)]
    pub struct Args {
        /// Optional frozen perception encoder checkpoint. Omit with `--live-rgb`
        /// to train a live unfrozen CNN with spatial centered CDP + VICReg.
        #[arg(long)]
        encoder: Option<PathBuf>,
        /// Train a live unfrozen learned-RGB CNN (Phase 1.5 real-time slice)
        /// instead of using a frozen `--encoder` checkpoint.
        #[arg(long)]
        live_rgb: bool,
        /// Learned-RGB input side (64, 96, or 128) when `--live-rgb` is enabled.
        #[arg(long, default_value_t = 64)]
        image_size: usize,
        /// Optional learned spatial attention-pool query count (bounds posterior width at 96/128).
        #[arg(long)]
        attention_pool: Option<usize>,
        /// Optional shared per-token 1x1 channel projection width (preserves exact (y, x) slots at 128x128).
        #[arg(long)]
        token_proj: Option<usize>,
        /// Number of O(1)-hop causal episodic memory slots (0 disables).
        #[arg(long, default_value_t = 0)]
        episodic_memory: usize,
        /// Optional live-RGB checkpoint directory to restore before play/evaluation.
        #[arg(long)]
        resume: Option<PathBuf>,
        /// Save intermediate checkpoints every N agent decisions (0 disables).
        #[arg(long, default_value_t = 0)]
        checkpoint_every: usize,
        /// Soft-reset episode after N consecutive decisions with < 16 units movement (0 disables).
        #[arg(long, default_value_t = 0)]
        stuck_steps: usize,
        /// Replay train ratio (updates per batch_size*batch_length actions).
        #[arg(long, default_value_t = 32.0)]
        train_ratio: f32,
        /// Intrinsic latent disagreement exploration scale (0 disables ensemble).
        #[arg(long, default_value_t = 0.0)]
        disagreement_scale: f32,
        /// Use composable hybrid FPS ActionSpec: mutually-exclusive
        /// forward/back (`Discrete(3)`), strafe (`Discrete(3)`), turn
        /// (`Discrete(3)`), plus simultaneous attack (`MultiBinary(1)`).
        #[arg(long)]
        hybrid_actions: bool,
        /// Engine frames per agent decision (4 at 60 Hz or 2 at 30 Hz = 15 Hz decision rate).
        #[arg(long, default_value_t = 1)]
        action_repeat: usize,
        /// Deterministic per-frame Quake simulation rate (`host_framerate = 1 / sim_fps`).
        #[arg(long, default_value_t = 60.0)]
        sim_fps: f32,
        /// Environment variable name used by the game binary to write a 64-byte
        /// binary pose telemetry SHM file (enables sparse novel-cell + kill reward).
        #[arg(long)]
        pose_env: Option<String>,
        /// Reset E1M1 every N agent decisions (0 = single continuous life).
        #[arg(long, default_value_t = 0)]
        episode_steps: usize,
        /// Act uniformly at random (zero learning) as an apples-to-apples baseline.
        #[arg(long)]
        random_policy: bool,
        /// Random seed for the agent / baseline.
        #[arg(long, default_value_t = 0)]
        seed: u64,
        /// Optional learning rate override.
        #[arg(long)]
        lr: Option<f32>,
        /// Optional LR warmup updates override.
        #[arg(long)]
        warmup: Option<u64>,
        /// Optional online shadow EMA rate for actor/world (omit for direct sync).
        #[arg(long)]
        ema_rate: Option<f32>,
        /// Replay buffer capacity in frames.
        #[arg(long, default_value_t = 16_384)]
        replay_capacity: usize,
        /// Number of live E1M1 demonstration episodes recorded via zero-readback
        /// `observe_demo_gpu` into pinned demo replay before online play.
        #[arg(long, default_value_t = 0)]
        demo_episodes: usize,
        /// Maximum decisions per recorded demonstration episode.
        #[arg(long, default_value_t = 384)]
        demo_steps_per_ep: usize,
        /// World+behavior pretraining updates on pinned demos before online handoff.
        #[arg(long, default_value_t = 0)]
        demo_pretrain_updates: usize,
        /// Behavioral-cloning auxiliary loss scale on demo replay frames.
        #[arg(long, default_value_t = 0.0)]
        demo_bc_scale: f32,
        /// Learner updates over which `demo_bc_scale` decays linearly to 0 (0 = constant).
        #[arg(long, default_value_t = 0)]
        demo_bc_decay_updates: u64,
        /// Fraction of replay batch rows drawn from pinned demo replay (0.0..=1.0).
        #[arg(long, default_value_t = 0.0)]
        demo_replay_fraction: f32,
        #[arg(long)]
        game: PathBuf,
        /// Directory containing id1/pak0.pak. Existing configs are not copied.
        #[arg(long)]
        data: PathBuf,
        /// Capture layer checkout with a release library and GPU_SYNC v4 support.
        #[arg(long)]
        dullahan: PathBuf,
        #[arg(long)]
        output: PathBuf,
        #[arg(long, default_value_t = 128)]
        steps: usize,
        /// Explicit plumbing-only learner preset; normal default is Dreamer12M.
        #[arg(long)]
        tiny_world: bool,
        #[arg(long)]
        learn: bool,
        /// Optional visual audit; excluded from the action-only hot path.
        #[arg(long)]
        snapshot_at: Option<usize>,
    }

    #[derive(Clone, Copy, Debug)]
    struct PoseSample {
        x: f32,
        y: f32,
        z: f32,
        pitch: f32,
        yaw: f32,
        health: f32,
        kills: f32,
    }

    struct PoseReader {
        path: PathBuf,
        last: Option<PoseSample>,
    }

    impl PoseReader {
        fn new(path: PathBuf) -> Self {
            Self { path, last: None }
        }

        fn poll(&mut self) -> Option<PoseSample> {
            let mut buf = [0u8; 64];
            for _ in 0..8 {
                let Ok(mut file) = File::open(&self.path) else {
                    return self.last;
                };
                if file.read_exact(&mut buf).is_err() {
                    return self.last;
                }
                let tick0 = u32::from_le_bytes(buf[0..4].try_into().unwrap());
                if tick0 == 0 || tick0 % 2 == 1 {
                    continue;
                }
                let f32_at = |off: usize| f32::from_le_bytes(buf[off..off + 4].try_into().unwrap());
                // Re-read tick to confirm seqlock stability.
                let mut tick_check = [0u8; 4];
                if file.seek(SeekFrom::Start(0)).is_ok()
                    && file.read_exact(&mut tick_check).is_ok()
                    && u32::from_le_bytes(tick_check) == tick0
                {
                    let sample = PoseSample {
                        x: f32_at(16),
                        y: f32_at(20),
                        z: f32_at(24),
                        pitch: f32_at(28),
                        yaw: f32_at(32),
                        health: f32_at(40),
                        kills: f32_at(48),
                    };
                    if sample.x.is_finite() && sample.y.is_finite() {
                        self.last = Some(sample);
                    }
                    break;
                }
            }
            self.last
        }
    }

    struct X11Input {
        display: *mut libc::c_void,
        x11_lib: *mut libc::c_void,
        xtst_lib: *mut libc::c_void,
        keycodes: Vec<u32>,
        fake_key:
            unsafe extern "C" fn(*mut libc::c_void, u32, libc::c_int, libc::c_ulong) -> libc::c_int,
        flush: unsafe extern "C" fn(*mut libc::c_void) -> libc::c_int,
        close: unsafe extern "C" fn(*mut libc::c_void) -> libc::c_int,
    }

    impl X11Input {
        fn open(display_name: &str, keys: &[&str]) -> io::Result<Self> {
            use std::ffi::{CStr, CString};
            unsafe {
                let load_sym =
                    |lib: *mut libc::c_void, name: &CStr| -> io::Result<*mut libc::c_void> {
                        let sym = libc::dlsym(lib, name.as_ptr());
                        if sym.is_null() {
                            Err(io::Error::other(format!("missing X11 symbol {name:?}")))
                        } else {
                            Ok(sym)
                        }
                    };
                let x11_lib = libc::dlopen(c"libX11.so.6".as_ptr(), libc::RTLD_NOW);
                let xtst_lib = libc::dlopen(c"libXtst.so.6".as_ptr(), libc::RTLD_NOW);
                if x11_lib.is_null() || xtst_lib.is_null() {
                    if !x11_lib.is_null() {
                        libc::dlclose(x11_lib);
                    }
                    if !xtst_lib.is_null() {
                        libc::dlclose(xtst_lib);
                    }
                    return Err(io::Error::other("libX11.so.6 / libXtst.so.6 unavailable"));
                }
                let open_display: unsafe extern "C" fn(*const libc::c_char) -> *mut libc::c_void =
                    std::mem::transmute(load_sym(x11_lib, c"XOpenDisplay")?);
                let str_to_keysym: unsafe extern "C" fn(*const libc::c_char) -> libc::c_ulong =
                    std::mem::transmute(load_sym(x11_lib, c"XStringToKeysym")?);
                let keysym_to_keycode: unsafe extern "C" fn(
                    *mut libc::c_void,
                    libc::c_ulong,
                ) -> u8 = std::mem::transmute(load_sym(x11_lib, c"XKeysymToKeycode")?);
                let default_root: unsafe extern "C" fn(*mut libc::c_void) -> libc::c_ulong =
                    std::mem::transmute(load_sym(x11_lib, c"XDefaultRootWindow")?);
                let query_tree: unsafe extern "C" fn(
                    *mut libc::c_void,
                    libc::c_ulong,
                    *mut libc::c_ulong,
                    *mut libc::c_ulong,
                    *mut *mut libc::c_ulong,
                    *mut libc::c_uint,
                ) -> libc::c_int = std::mem::transmute(load_sym(x11_lib, c"XQueryTree")?);
                let set_focus: unsafe extern "C" fn(
                    *mut libc::c_void,
                    libc::c_ulong,
                    libc::c_int,
                    libc::c_ulong,
                ) -> libc::c_int = std::mem::transmute(load_sym(x11_lib, c"XSetInputFocus")?);
                let xfree: unsafe extern "C" fn(*mut libc::c_void) -> libc::c_int =
                    std::mem::transmute(load_sym(x11_lib, c"XFree")?);
                let flush: unsafe extern "C" fn(*mut libc::c_void) -> libc::c_int =
                    std::mem::transmute(load_sym(x11_lib, c"XFlush")?);
                let close: unsafe extern "C" fn(*mut libc::c_void) -> libc::c_int =
                    std::mem::transmute(load_sym(x11_lib, c"XCloseDisplay")?);
                let fake_key: unsafe extern "C" fn(
                    *mut libc::c_void,
                    u32,
                    libc::c_int,
                    libc::c_ulong,
                ) -> libc::c_int = std::mem::transmute(load_sym(xtst_lib, c"XTestFakeKeyEvent")?);

                let c_display =
                    CString::new(display_name).map_err(|_| io::Error::other("invalid DISPLAY"))?;
                let display = open_display(c_display.as_ptr());
                if display.is_null() {
                    libc::dlclose(xtst_lib);
                    libc::dlclose(x11_lib);
                    return Err(io::Error::other("XOpenDisplay failed"));
                }
                // Focus the game's top-level X11 window on the private Xvfb display.
                let root = default_root(display);
                let mut root_ret = 0;
                let mut parent_ret = 0;
                let mut children: *mut libc::c_ulong = std::ptr::null_mut();
                let mut nchildren: libc::c_uint = 0;
                if query_tree(
                    display,
                    root,
                    &mut root_ret,
                    &mut parent_ret,
                    &mut children,
                    &mut nchildren,
                ) != 0
                    && !children.is_null()
                {
                    if nchildren > 0 {
                        let win = *children.add((nchildren - 1) as usize);
                        set_focus(
                            display, win, 1, /* RevertToParent */
                            0, /* CurrentTime */
                        );
                        flush(display);
                    }
                    xfree(children.cast());
                }
                let mut keycodes = Vec::with_capacity(keys.len());
                for key in keys {
                    let c_key = CString::new(*key).unwrap();
                    let sym = str_to_keysym(c_key.as_ptr());
                    let code = keysym_to_keycode(display, sym);
                    if code == 0 {
                        close(display);
                        libc::dlclose(xtst_lib);
                        libc::dlclose(x11_lib);
                        return Err(io::Error::other(format!("unknown X11 key {key}")));
                    }
                    keycodes.push(u32::from(code));
                }
                Ok(Self {
                    display,
                    x11_lib,
                    xtst_lib,
                    keycodes,
                    fake_key,
                    flush,
                    close,
                })
            }
        }

        fn send_key(&self, index: usize, press: bool) {
            unsafe {
                (self.fake_key)(
                    self.display,
                    self.keycodes[index],
                    libc::c_int::from(press),
                    0,
                );
                (self.flush)(self.display);
            }
        }
    }

    impl Drop for X11Input {
        fn drop(&mut self) {
            unsafe {
                (self.close)(self.display);
                libc::dlclose(self.xtst_lib);
                libc::dlclose(self.x11_lib);
            }
        }
    }

    struct OwnedChild(Child);
    impl OwnedChild {
        fn spawn(command: &mut Command) -> io::Result<Self> {
            let parent = std::process::id();
            // Only our children are killed. Parent death also contains them if
            // the external host guard terminates this native runner.
            unsafe {
                command.pre_exec(move || {
                    if libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGKILL) != 0 {
                        return Err(io::Error::last_os_error());
                    }
                    if libc::getppid() as u32 != parent {
                        return Err(io::Error::other("parent exited"));
                    }
                    Ok(())
                });
            }
            Ok(Self(command.spawn()?))
        }
    }
    impl Drop for OwnedChild {
        fn drop(&mut self) {
            let _ = self.0.kill();
            let _ = self.0.wait();
        }
    }

    pub fn run(args: Args) -> Result<(), Box<dyn std::error::Error>> {
        if args.steps == 0
            || args.action_repeat == 0
            || !args.sim_fps.is_finite()
            || args.sim_fps <= 0.0
        {
            return Err("steps, action_repeat, and sim_fps must be positive".into());
        }
        fs::create_dir_all(&args.output)?;
        let root = args.output.canonicalize()?;
        let mut result = File::create_new(root.join("frames.jsonl"))?;
        let action_spec = if args.hybrid_actions {
            ActionSpec::new(vec![
                ActionComponent::Discrete { classes: 3 }, // Back(S), Idle, Forward(W)
                ActionComponent::Discrete { classes: 3 }, // StrafeLeft(A), Idle, StrafeRight(D)
                ActionComponent::Discrete { classes: 3 }, // TurnLeft, Straight, TurnRight
                ActionComponent::MultiBinary { count: 1 }, // Attack(Space)
            ])
        } else {
            ActionSpec::discrete(7)
        };
        let mut config = if args.tiny_world {
            DreamerConfig::tiny_with_action_spec(action_spec.clone())
        } else {
            DreamerConfig::with_action_spec(action_spec.clone())
        };
        config.seed = args.seed;
        config.replay_capacity = args.replay_capacity;
        config.train_ratio = args.train_ratio;
        config.demo_bc_scale = args.demo_bc_scale;
        config.demo_bc_decay_updates = args.demo_bc_decay_updates;
        config.demo_replay_fraction = args.demo_replay_fraction;
        if let Some(lr) = args.lr {
            config.learning_rate = lr;
        }
        if let Some(warmup) = args.warmup {
            config.learning_rate_warmup = warmup;
        }
        config.loss_scales.reconstruction = 0.0;
        if args.live_rgb {
            config.observation_kind = ObservationKind::rgb(args.image_size);
            config.rgb_attention_pool_queries = args.attention_pool;
            config.rgb_token_proj_channels = args.token_proj;
            config.episodic_memory_slots = args.episodic_memory;
            config.replay_compact_rgb = true;
            config.batch_size = if args.tiny_world { 2 } else { 16 };
            config.batch_length = if args.tiny_world { 4 } else { 16 };
            config.world_backprop_length = config.batch_length;
            config.loss_scales.future_prediction = 500.0;
            config.cdp_centered = true;
            config.cdp_spatial = true;
            config.cdp_target_ema_rate = Some(0.002);
            config.cdp_vicreg_variance_scale = 0.2;
            config.cdp_vicreg_covariance_scale = 0.01;
            config.policy_ema_rate = args.ema_rate;
            config.world_ema_rate = args.ema_rate;
            config.actor_critic_gradient = true;
            if args.disagreement_scale > 0.0 {
                config.disagreement_bonus = true;
                config.intrinsic_reward_scale = args.disagreement_scale;
            }
        } else {
            config.loss_scales.future_prediction = 0.25;
            if args.tiny_world {
                config.batch_size = 2;
                config.batch_length = 8;
                config.world_backprop_length = 8;
            }
        }
        let mut agent = if let Some(checkpoint) = &args.resume {
            if args.live_rgb {
                DreamerAgent::restore_rgb(checkpoint)?
            } else {
                let encoder = args
                    .encoder
                    .as_ref()
                    .ok_or("pass --encoder <PATH> or --live-rgb with --resume")?;
                DreamerAgent::restore(checkpoint, encoder)?
            }
        } else if args.live_rgb {
            DreamerAgent::learned_rgb(config)?
        } else {
            let encoder = args
                .encoder
                .as_ref()
                .ok_or("pass --encoder <PATH> or --live-rgb")?;
            DreamerAgent::new(config, encoder)?
        };
        let device = agent.core().gpu_device();
        assert!(!device.is_software_emulated);
        if let Ok(expected) = std::env::var("KINDLE_EXPECT_DEVICE_NAME") {
            assert_eq!(device.device_name, expected);
        }
        let budget = agent.core().gpu_memory_budget();
        assert!(budget.budget_bytes.saturating_sub(budget.usage_bytes) >= 2 << 30);
        if args.learn && !args.random_policy {
            agent.save_checkpoint(root.join("initial"))?;
        }

        let mut display = OwnedChild::spawn(
            Command::new("Xvfb")
                .args([
                    "-displayfd",
                    "1",
                    "-screen",
                    "0",
                    "640x480x24",
                    "-nolisten",
                    "tcp",
                ])
                .stdout(Stdio::piped())
                .stderr(File::create_new(root.join("xvfb.log"))?),
        )?;
        let mut number = String::new();
        BufReader::new(display.0.stdout.take().unwrap()).read_line(&mut number)?;
        let number: u16 = number.trim().parse()?;
        let display_name = format!(":{number}");
        // Private game directory: no existing user configs, demos or saves are modified.
        let game_data = root.join("game");
        fs::create_dir_all(game_data.join("id1"))?;
        std::os::unix::fs::symlink(
            args.data.canonicalize()?.join("id1/pak0.pak"),
            game_data.join("id1/pak0.pak"),
        )?;
        // `host_maxfps 72` disables vkQuake's wall-clock `host_netinterval`
        // renderer/server isolation (which activates whenever `host_maxfps <= 0`
        // or `> 72`), ensuring every rendered frame executes exactly one
        // deterministic `host_framerate` physics tick with zero wall-clock jumps
        // across learner updates.
        let host_framerate = 1.0_f64 / f64::from(args.sim_fps);
        fs::write(
            game_data.join("id1/autoexec.cfg"),
            format!(
                "bind w +forward\nbind s +back\nbind a +moveleft\nbind d +moveright\nbind Left +left\nbind Right +right\nbind space +attack\nbind r \"map e1m1\"\ncl_yawspeed 180\nvid_vsync 0\nhost_maxfps 72\nhost_framerate {host_framerate:.9}\nmap e1m1\n"
            ),
        )?;
        let socket = root.join("capture.sock");
        let pose_shm = PathBuf::from(format!("/dev/shm/kindle-pose-{}", std::process::id()));
        let _ = fs::remove_file(&pose_shm);
        let shm = format!("kindle-gpu-{}", std::process::id());
        let mut cmd = Command::new(args.game.canonicalize()?);
        cmd.current_dir(&game_data)
            .args([
                "-nosound", "-window", "-width", "640", "-height", "480", "-basedir",
            ])
            .arg(&game_data)
            .arg("-userdir")
            .arg(&game_data)
            .env("DISPLAY", &display_name)
            .env("SDL_VIDEODRIVER", "x11")
            .env("VK_LAYER_PATH", args.dullahan.canonicalize()?)
            .env(
                "LD_LIBRARY_PATH",
                args.dullahan.canonicalize()?.join("target/release"),
            )
            .env("VK_INSTANCE_LAYERS", "VK_LAYER_PRIVATE_dullahan")
            .env("VK_LAYER_DULLAHAN_MODE", "opaque")
            .env("VK_LAYER_DULLAHAN_SURFACE_EXTENT", "640x480")
            .env("VK_LAYER_DULLAHAN_SHM_NAME", &shm)
            .env("VK_LAYER_DULLAHAN_GPU_SOCKET", &socket)
            .env("VK_LAYER_DULLAHAN_GPU_SYNC", "1")
            .env("RUST_LOG", "info")
            .stdin(Stdio::null())
            .stdout(File::create_new(root.join("game.stdout"))?)
            .stderr(File::create_new(root.join("game.stderr"))?);
        if let Some(env_name) = &args.pose_env {
            cmd.env(env_name, &pose_shm);
        }
        let mut game = OwnedChild::spawn(&mut cmd)?;
        let deadline = Instant::now() + Duration::from_secs(30);
        while !socket.exists() {
            if game.0.try_wait()?.is_some() || Instant::now() > deadline {
                return Err("game did not start capture".into());
            }
            thread::sleep(Duration::from_millis(50));
        }
        // Only this owned Dullahan producer is trusted with the imported allocation.
        let mut capture = unsafe {
            CaptureStream::connect(agent.gpu_context(), &socket, Duration::from_secs(30))?
        };
        // Key order: 0=w, 1=s, 2=a, 3=d, 4=Left, 5=Right, 6=space, 7=r (episode reset).
        let keys = ["w", "s", "a", "d", "Left", "Right", "space", "r"];
        let x11_input = X11Input::open(&display_name, &keys)?;
        let mut pose_reader = args
            .pose_env
            .as_ref()
            .map(|_| PoseReader::new(pose_shm.clone()));
        let mut rng = StdRng::seed_from_u64(args.seed ^ 0x9e37_79b9_7f4a_7c15);
        let action_spec = agent.core().config().action_spec();
        let zero_logits = vec![0.0_f32; action_spec.vector_dim()];

        let started = Instant::now();
        let mut key_counts = [0u64; 7];
        let mut held_keys = [false; 7];
        let mut latencies_ms = Vec::with_capacity(args.steps);
        let mut update_ms = Vec::new();
        let mut visited_cells: HashSet<(i32, i32)> = HashSet::new();
        let mut all_visited_cells: HashSet<(i32, i32)> = HashSet::new();
        let mut spawn_xy: Option<(f32, f32)> = None;
        let mut prev_kills = 0.0_f32;
        let mut ep_kills = 0u32;
        let mut total_kills = 0u32;
        let mut ep_max_dist = 0.0_f32;
        let mut ep_min_health = 100.0_f32;
        let mut ep_cells = 0usize;
        let mut ep_step = 0usize;
        let mut stuck_anchor: Option<(f32, f32)> = None;
        let mut stuck_counter = 0usize;
        let mut stuck_resets = 0usize;
        let mut total_reward = 0.0_f64;
        let mut episode_summaries: Vec<serde_json::Value> = Vec::new();
        let mut need_first = true;

        let release_all = |input: &X11Input, held: &mut [bool; 7]| {
            for (idx, on) in held.iter_mut().enumerate() {
                if *on {
                    input.send_key(idx, false);
                    *on = false;
                }
            }
        };

        // Wait until the map finishes loading and the player spawns with health > 0.
        if let Some(reader) = pose_reader.as_mut() {
            for _ in 0..120 {
                if reader.poll().is_some_and(|p| p.health > 0.0) {
                    break;
                }
                let f = capture.next_frame()?;
                f.finish(false)?;
            }
        }
        // Optional Phase 4a/5 zero-readback GPU demonstration warmstart on E1M1.
        let mut demo_summaries: Vec<serde_json::Value> = Vec::new();
        let mut demo_frames_total = 0usize;
        let mut demo_pretrain_ran = 0usize;
        if args.demo_episodes > 0 {
            if !args.hybrid_actions || args.pose_env.is_none() {
                return Err("--demo-episodes requires --hybrid-actions and --pose-env".into());
            }
            // Opening E1M1 progression waypoints: spawn -> north corridor ->
            // north hall combat bend -> west doorway -> elevator down -> north bridge.
            const WAYPOINTS: [(f32, f32, bool); 6] = [
                (480.0, 128.0, false),
                (464.0, 544.0, false),
                (160.0, 544.0, false),
                (-40.0, 560.0, true), // wait on elevator until z < -180
                (-140.0, 688.0, false),
                (-140.0, 1150.0, false),
            ];
            for demo_ep in 0..args.demo_episodes {
                let mut d_visited: HashSet<(i32, i32)> = HashSet::new();
                let mut d_spawn: Option<(f32, f32)> = None;
                let mut d_prev_kills = 0.0_f32;
                let mut d_kills = 0u32;
                let mut d_max_dist = 0.0_f32;
                let mut d_min_hp = 100.0_f32;
                let mut d_saw_alive = false;
                let mut wp_idx = 0usize;
                let mut prev_action: Option<ActionIndices> = None;
                let ep_yaw_bias: f32 = rng.random_range(-5.0..5.0);

                for d_step in 0..=args.demo_steps_per_ep {
                    let frame = capture.next_frame()?;
                    let pose = pose_reader.as_mut().and_then(PoseReader::poll);
                    let mut extrinsic = 0.0_f32;
                    let mut died = false;
                    let is_first = d_step == 0;
                    if let Some(p) = pose {
                        if p.health > 0.0 {
                            d_saw_alive = true;
                        }
                        if d_saw_alive {
                            d_min_hp = d_min_hp.min(p.health);
                        }
                        let (sx, sy) = *d_spawn.get_or_insert((p.x, p.y));
                        d_max_dist = d_max_dist.max((p.x - sx).hypot(p.y - sy));
                        let cell = ((p.x / 96.0).floor() as i32, (p.y / 96.0).floor() as i32);
                        if d_visited.insert(cell) && !is_first {
                            extrinsic += 1.0;
                        }
                        if !is_first && p.kills > d_prev_kills {
                            let delta = (p.kills - d_prev_kills).round().max(0.0) as u32;
                            extrinsic += 5.0 * delta as f32;
                            d_kills += delta;
                        }
                        d_prev_kills = p.kills;
                        if d_saw_alive && !is_first && p.health <= 0.0 {
                            died = true;
                        }
                    }
                    let is_last = d_step == args.demo_steps_per_ep || died;
                    let boundary = FrameFlags {
                        is_first,
                        is_last,
                        is_terminal: died && !is_first,
                        is_demo: true,
                    };
                    agent.observe_demo_gpu(
                        frame.frame(),
                        if is_first { None } else { prev_action.as_ref() },
                        boundary,
                        Reward {
                            extrinsic,
                            intrinsic: 0.0,
                        },
                    );
                    demo_frames_total += 1;
                    if is_last {
                        release_all(&x11_input, &mut held_keys);
                        demo_summaries.push(json!({
                            "demo_ep": demo_ep,
                            "steps": d_step,
                            "cells": d_visited.len(),
                            "kills": d_kills,
                            "max_dist": d_max_dist,
                            "min_health": d_min_hp,
                            "wp_reached": wp_idx,
                            "died": died,
                        }));
                        eprintln!(
                            "demo_ep={}/{} steps={d_step} cells={} kills={d_kills} max_dist={:.1} min_hp={:.0} wp={wp_idx}/{}",
                            demo_ep + 1,
                            args.demo_episodes,
                            d_visited.len(),
                            d_max_dist,
                            d_min_hp,
                            WAYPOINTS.len()
                        );
                        // Reset E1M1 cleanly before next demo episode or online start.
                        x11_input.send_key(7, true);
                        frame.finish(false)?;
                        for drain in 0..120 {
                            let f = capture.next_frame()?;
                            if drain == 0 {
                                x11_input.send_key(7, false);
                            }
                            f.finish(false)?;
                            if drain >= 8
                                && pose_reader
                                    .as_mut()
                                    .is_none_or(|r| r.poll().is_some_and(|p| p.health > 0.0))
                            {
                                break;
                            }
                        }
                        break;
                    }
                    let (move_fb, strafe, turn, attack) = if let Some(p) = pose {
                        while wp_idx + 1 < WAYPOINTS.len() {
                            let (tx, ty, wait_elev) = WAYPOINTS[wp_idx];
                            let dist = (tx - p.x).hypot(ty - p.y);
                            let done = if wait_elev { p.z < -180.0 } else { dist < 56.0 };
                            if done {
                                wp_idx += 1;
                            } else {
                                break;
                            }
                        }
                        let (tx, ty, wait_elev) = WAYPOINTS[wp_idx];
                        let dist = (tx - p.x).hypot(ty - p.y);
                        let target_yaw = (ty - p.y).atan2(tx - p.x).to_degrees();
                        let jitter: f32 = ep_yaw_bias + rng.random_range(-4.0..4.0);
                        let dyaw =
                            ((target_yaw - p.yaw + 180.0).rem_euclid(360.0) - 180.0) + jitter;
                        let turn = if dyaw > 9.0 {
                            0u16 // Left (+yaw)
                        } else if dyaw < -9.0 {
                            2u16 // Right (-yaw)
                        } else {
                            1u16 // Straight
                        };
                        let waiting_on_elev = wait_elev && dist < 44.0 && p.z > -180.0;
                        let move_fb = if waiting_on_elev {
                            1u16
                        } else if dyaw.abs() < 55.0 {
                            2u16 // Forward (W)
                        } else {
                            1u16
                        };
                        let strafe = if !waiting_on_elev && rng.random_bool(0.12) {
                            if rng.random_bool(0.5) { 0u16 } else { 2u16 }
                        } else {
                            1u16
                        };
                        let in_combat_zone = p.y > 300.0 || p.z < -150.0;
                        let attack = u16::from(in_combat_zone && (d_step % 3 == 0));
                        (move_fb, strafe, turn, attack)
                    } else {
                        (2u16, 1u16, 1u16, 0u16)
                    };
                    let act = ActionIndices::from_slice(&[
                        usize::from(move_fb),
                        usize::from(strafe),
                        usize::from(turn),
                        usize::from(attack),
                    ]);
                    let desired_demo_keys = [
                        move_fb == 2,
                        move_fb == 0,
                        strafe == 0,
                        strafe == 2,
                        turn == 0,
                        turn == 2,
                        attack == 1,
                    ];
                    for (idx, (&want, held)) in desired_demo_keys
                        .iter()
                        .zip(held_keys.iter_mut())
                        .enumerate()
                    {
                        if want != *held {
                            x11_input.send_key(idx, want);
                            *held = want;
                        }
                    }
                    prev_action = Some(act);
                    frame.finish(false)?;
                    for _ in 1..args.action_repeat {
                        let skip = capture.next_frame()?;
                        skip.finish(false)?;
                    }
                }
            }
            if args.learn && !args.random_policy && args.demo_pretrain_updates > 0 {
                let pretrain_start = Instant::now();
                for upd in 0..args.demo_pretrain_updates {
                    if let Some(report) = agent.learn() {
                        assert!(
                            report.world.total_loss.is_finite()
                                && report.behavior.total_loss.is_finite()
                        );
                        demo_pretrain_ran += 1;
                        if (upd + 1) % 100 == 0 || upd + 1 == args.demo_pretrain_updates {
                            eprintln!(
                                "demo_pretrain={}/{} world={:.3} behavior={:.3} elapsed={:.1}s",
                                upd + 1,
                                args.demo_pretrain_updates,
                                report.world.total_loss,
                                report.behavior.total_loss,
                                pretrain_start.elapsed().as_secs_f64()
                            );
                        }
                    }
                }
                // Issue #32 §4.3: reset PercentileNormalizer at demo-to-online handoff
                // so high-return demos do not suppress early online RL advantages.
                agent.reset_return_normalizer();
                agent.save_checkpoint(root.join("post_pretrain"))?;
            }
        }
        let mut saw_alive = false;

        for step in 0..=args.steps {
            let frame = capture.next_frame()?;
            let info = frame.info();
            if args.snapshot_at == Some(step) {
                let rgb = frame.read_rgb8();
                let mut file = File::create_new(root.join("snapshot.ppm"))?;
                write!(file, "P6\n{} {}\n255\n", rgb.width(), rgb.height())?;
                file.write_all(rgb.pixels())?;
            }
            let pose = pose_reader.as_mut().and_then(PoseReader::poll);
            let mut extrinsic = 0.0_f32;
            let mut died = false;
            if let Some(p) = pose {
                if p.health > 0.0 {
                    saw_alive = true;
                }
                if saw_alive {
                    ep_min_health = ep_min_health.min(p.health);
                }
                let (sx, sy) = *spawn_xy.get_or_insert((p.x, p.y));
                let dist = (p.x - sx).hypot(p.y - sy);
                ep_max_dist = ep_max_dist.max(dist);
                let cell = ((p.x / 96.0).floor() as i32, (p.y / 96.0).floor() as i32);
                all_visited_cells.insert(cell);
                if visited_cells.insert(cell) && !need_first {
                    extrinsic += 1.0;
                    ep_cells += 1;
                    total_reward += 1.0;
                }
                if !need_first && p.kills > prev_kills {
                    let delta = (p.kills - prev_kills).round().max(0.0) as u32;
                    extrinsic += 5.0 * delta as f32;
                    ep_kills += delta;
                    total_kills += delta;
                    total_reward += 5.0 * f64::from(delta);
                }
                prev_kills = p.kills;
                if saw_alive && !need_first && p.health <= 0.0 {
                    died = true;
                }
                if args.stuck_steps > 0 && !need_first {
                    let (ax, ay) = *stuck_anchor.get_or_insert((p.x, p.y));
                    if (p.x - ax).hypot(p.y - ay) >= 16.0 {
                        stuck_anchor = Some((p.x, p.y));
                        stuck_counter = 0;
                    } else {
                        stuck_counter += 1;
                    }
                }
            }
            let hit_stuck = args.stuck_steps > 0
                && !need_first
                && stuck_counter >= args.stuck_steps
                && step < args.steps;
            let hit_episode_limit = args.episode_steps > 0
                && !need_first
                && ep_step >= args.episode_steps
                && step < args.steps;
            let reset_now = (hit_episode_limit || died || hit_stuck) && step < args.steps;
            let is_last = step == args.steps || reset_now;
            let boundary = FrameFlags {
                is_first: need_first,
                is_last,
                is_terminal: died && !need_first,
                is_demo: false,
            };
            let acting = Instant::now();
            agent.observe_gpu(
                frame.frame(),
                boundary,
                Reward {
                    extrinsic,
                    intrinsic: 0.0,
                },
            );
            if step == args.steps {
                release_all(&x11_input, &mut held_keys);
                frame.finish(true)?;
                if args.pose_env.is_some() {
                    episode_summaries.push(json!({
                        "episode": episode_summaries.len(),
                        "steps": ep_step,
                        "cells": visited_cells.len(),
                        "novel_reward": ep_cells,
                        "kills": ep_kills,
                        "max_dist": ep_max_dist,
                        "min_health": ep_min_health,
                        "died": died,
                    }));
                }
                break;
            }
            if reset_now {
                if hit_stuck && !died {
                    stuck_resets += 1;
                }
                release_all(&x11_input, &mut held_keys);
                episode_summaries.push(json!({
                    "episode": episode_summaries.len(),
                    "steps": ep_step,
                    "cells": visited_cells.len(),
                    "novel_reward": ep_cells,
                    "kills": ep_kills,
                    "max_dist": ep_max_dist,
                    "min_health": ep_min_health,
                    "died": died,
                    "stuck": hit_stuck,
                }));
                eprintln!(
                    "ep={} step={step}/{} updates={} cells={} kills={} (tot={total_kills}) max_dist={:.1} min_hp={:.0} died={died} stuck={hit_stuck} total_unique_cells={}",
                    episode_summaries.len(),
                    args.steps,
                    agent.core().learner_step(),
                    visited_cells.len(),
                    ep_kills,
                    ep_max_dist,
                    ep_min_health,
                    all_visited_cells.len()
                );
                // Reload E1M1 via `r` key and drain until player respawns with health > 0.
                x11_input.send_key(7, true);
                frame.finish(false)?;
                for drain in 0..120 {
                    let f = capture.next_frame()?;
                    if drain == 0 {
                        x11_input.send_key(7, false);
                    }
                    f.finish(false)?;
                    if drain >= 8
                        && pose_reader
                            .as_mut()
                            .is_none_or(|r| r.poll().is_some_and(|p| p.health > 0.0))
                    {
                        break;
                    }
                }
                visited_cells.clear();
                spawn_xy = None;
                saw_alive = false;
                prev_kills = 0.0;
                ep_kills = 0;
                ep_max_dist = 0.0;
                ep_min_health = 100.0;
                ep_cells = 0;
                ep_step = 0;
                stuck_anchor = None;
                stuck_counter = 0;
                need_first = true;
                continue;
            }
            need_first = false;
            ep_step += 1;

            let mut desired_keys = [false; 7];
            let action_log: serde_json::Value = if args.hybrid_actions {
                let indices = if args.random_policy {
                    let rand_idx = action_spec.sample_logits(
                        &zero_logits,
                        0.0,
                        1.0,
                        ActionMode::Sample,
                        None,
                        &mut rng,
                    );
                    // Keep agent state machine synced with a dummy act when random_policy is set.
                    let _ = agent.act_multi(ActionMode::Sample, None);
                    rand_idx
                } else {
                    agent.act_multi(ActionMode::Sample, None)
                };
                let decoded = action_spec.decode(&indices);
                match decoded.as_slice() {
                    [
                        ActionValue::Discrete(move_fb),
                        ActionValue::Discrete(strafe),
                        ActionValue::Discrete(turn),
                        ActionValue::MultiBinary(attack),
                    ] => {
                        // keys: 0=w, 1=s, 2=a, 3=d, 4=Left, 5=Right, 6=space
                        desired_keys[0] = *move_fb == 2;
                        desired_keys[1] = *move_fb == 0;
                        desired_keys[2] = *strafe == 0;
                        desired_keys[3] = *strafe == 2;
                        desired_keys[4] = *turn == 0;
                        desired_keys[5] = *turn == 2;
                        desired_keys[6] = attack[0];
                    }
                    [ActionValue::MultiBinary(bits), ActionValue::Discrete(turn)] => {
                        // Legacy MultiBinary(5) [W, S, A, D, Space] + Discrete(3) turn
                        desired_keys[0] = bits[0];
                        desired_keys[1] = bits[1];
                        desired_keys[2] = bits[2];
                        desired_keys[3] = bits[3];
                        desired_keys[6] = bits[4];
                        desired_keys[4] = *turn == 0;
                        desired_keys[5] = *turn == 2;
                    }
                    _ => panic!("unexpected hybrid FPS ActionSpec layout"),
                }
                json!(indices.as_u16_slice())
            } else {
                let chosen = if args.random_policy {
                    let _ = agent.act(ActionMode::Sample, None);
                    action_spec
                        .sample_logits(&zero_logits, 0.0, 1.0, ActionMode::Sample, None, &mut rng)
                        .as_single()
                        .unwrap()
                } else {
                    agent.act(ActionMode::Sample, None)
                };
                desired_keys[chosen] = true;
                json!(chosen)
            };
            let policy_seconds = acting.elapsed().as_secs_f64();
            latencies_ms.push(policy_seconds * 1_000.0);
            for (idx, (&want, held)) in desired_keys.iter().zip(held_keys.iter_mut()).enumerate() {
                if want {
                    key_counts[idx] += 1;
                }
                if want != *held {
                    x11_input.send_key(idx, want);
                    *held = want;
                }
            }
            frame.finish(false)?;
            for _ in 1..args.action_repeat {
                let skip = capture.next_frame()?;
                skip.finish(false)?;
            }
            let reports = if args.learn && !args.random_policy {
                agent.learn_scheduled(4)
            } else {
                Vec::new()
            };
            for report in &reports {
                assert!(
                    report.world.total_loss.is_finite() && report.behavior.total_loss.is_finite()
                );
                update_ms.push(report.timing.total_seconds * 1_000.0);
            }
            if args.learn
                && !args.random_policy
                && args.checkpoint_every > 0
                && step > 0
                && step.is_multiple_of(args.checkpoint_every)
            {
                agent.save_checkpoint(root.join(format!("step_{step}")))?;
            }
            let memory = agent.core().gpu_memory_budget();
            assert!(memory.budget_bytes.saturating_sub(memory.usage_bytes) >= 2 << 30);
            writeln!(
                result,
                "{}",
                json!({
                    "step": step,
                    "action": action_log,
                    "reward": extrinsic,
                    "pose": pose.map(|p| [p.x, p.y, p.z, p.pitch, p.yaw, p.health, p.kills]),
                    "width": info.width,
                    "height": info.height,
                    "policy_seconds": policy_seconds,
                    "updates": reports.len(),
                    "world_loss": reports.last().map(|r| r.world.total_loss),
                    "behavior_loss": reports.last().map(|r| r.behavior.total_loss),
                    "memory": memory,
                })
            )?;
        }
        drop(capture);
        drop(x11_input);
        drop(game);
        drop(display);
        // The game may be killed before the layer's normal SHM destructor.
        let _ = fs::remove_file(PathBuf::from("/dev/shm").join(shm));
        let _ = fs::remove_file(&pose_shm);
        if args.learn && !args.random_policy {
            agent.save_checkpoint(root.join("final"))?;
        }
        latencies_ms.sort_by(f64::total_cmp);
        update_ms.sort_by(f64::total_cmp);
        let pct_of = |vals: &[f64], p: f64| -> f64 {
            if vals.is_empty() {
                0.0
            } else {
                let idx = ((vals.len() - 1) as f64 * p).round() as usize;
                vals[idx]
            }
        };
        let update_p50 = pct_of(&update_ms, 0.50);
        let update_p95 = pct_of(&update_ms, 0.95);
        // Sustainable train_ratio at 15 Hz real-time play (batch_size*batch_length=256):
        // updates_per_sec = 1000 / update_p50; TR = updates_per_sec * 256 / 15.
        let batch_frames =
            (agent.core().config().batch_size * agent.core().config().batch_length) as f64;
        let sustainable_tr_15hz = if update_p50 > 0.0 {
            (1_000.0 / update_p50) * batch_frames / 15.0
        } else {
            0.0
        };
        let summary = json!({
            "device": device,
            "live_rgb": args.live_rgb,
            "image_size": args.image_size,
            "attention_pool": args.attention_pool,
            "token_proj": args.token_proj,
            "episodic_memory": args.episodic_memory,
            "resumed_from": args.resume.as_ref().map(|p| p.display().to_string()),
            "hybrid_actions": args.hybrid_actions,
            "action_repeat": args.action_repeat,
            "random_policy": args.random_policy,
            "steps": args.steps,
            "actions": key_counts,
            "seconds": started.elapsed().as_secs_f64(),
            "policy_p50_ms": pct_of(&latencies_ms, 0.50),
            "policy_p95_ms": pct_of(&latencies_ms, 0.95),
            "policy_max_ms": pct_of(&latencies_ms, 1.00),
            "update_p50_ms": update_p50,
            "update_p95_ms": update_p95,
            "sustainable_tr_15hz": sustainable_tr_15hz,
            "updates": agent.core().learner_step(),
            "acting_pixel_readbacks": 0,
            "diagnostic_pixel_readbacks": usize::from(args.snapshot_at.is_some_and(|step| step <= args.steps)),
            "live_feature_readbacks": 0,
            "reward_adapter": args.pose_env.is_some(),
            "stuck_resets": stuck_resets,
            "total_reward": total_reward,
            "total_kills": total_kills,
            "total_unique_cells": all_visited_cells.len(),
            "episodes": episode_summaries,
            "demo_episodes": demo_summaries,
            "demo_frames": demo_frames_total,
            "demo_pretrain_updates": demo_pretrain_ran,
            "competence_claim": false
        });
        fs::write(
            root.join("result.json"),
            serde_json::to_vec_pretty(&summary)?,
        )?;
        println!("{summary}");
        Ok(())
    }
}

#[cfg(target_os = "linux")]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use clap::Parser;
    native::run(native::Args::parse())
}

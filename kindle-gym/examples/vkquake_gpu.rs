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
        ActionMode, DreamerAgent, DreamerConfig, FrameFlags, ObservationKind, Reward,
        vision::capture::CaptureStream,
    };
    use serde_json::json;
    use std::{
        fs::{self, File},
        io::{self, BufRead, BufReader, Write},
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
        /// Learned-RGB input side (64 or 96) when `--live-rgb` is enabled.
        #[arg(long, default_value_t = 64)]
        image_size: usize,
        /// Replay train ratio (updates per batch_size*batch_length actions).
        #[arg(long, default_value_t = 32.0)]
        train_ratio: f32,
        /// Intrinsic latent disagreement exploration scale (0 disables ensemble).
        #[arg(long, default_value_t = 0.0)]
        disagreement_scale: f32,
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

    struct X11Input {
        display: *mut libc::c_void,
        x11_lib: *mut libc::c_void,
        xtst_lib: *mut libc::c_void,
        keycodes: [u32; 7],
        fake_key:
            unsafe extern "C" fn(*mut libc::c_void, u32, libc::c_int, libc::c_ulong) -> libc::c_int,
        flush: unsafe extern "C" fn(*mut libc::c_void) -> libc::c_int,
        close: unsafe extern "C" fn(*mut libc::c_void) -> libc::c_int,
    }

    impl X11Input {
        fn open(display_name: &str, keys: &[&str; 7]) -> io::Result<Self> {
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
                let mut keycodes = [0u32; 7];
                for (slot, key) in keycodes.iter_mut().zip(keys.iter()) {
                    let c_key = CString::new(*key).unwrap();
                    let sym = str_to_keysym(c_key.as_ptr());
                    let code = keysym_to_keycode(display, sym);
                    if code == 0 {
                        close(display);
                        libc::dlclose(xtst_lib);
                        libc::dlclose(x11_lib);
                        return Err(io::Error::other(format!("unknown X11 key {key}")));
                    }
                    *slot = u32::from(code);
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
        if args.steps == 0 {
            return Err("steps must be positive".into());
        }
        fs::create_dir_all(&args.output)?;
        let root = args.output.canonicalize()?;
        let mut result = File::create_new(root.join("frames.jsonl"))?;
        let mut config = if args.tiny_world {
            DreamerConfig::tiny(7)
        } else {
            DreamerConfig::new(7)
        };
        config.replay_capacity = 4096;
        config.train_ratio = args.train_ratio;
        config.loss_scales.reconstruction = 0.0;
        if args.live_rgb {
            config.observation_kind = ObservationKind::rgb(args.image_size);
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
            config.policy_ema_rate = Some(5e-4);
            config.world_ema_rate = Some(5e-4);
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
        let mut agent = if args.live_rgb {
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
        if args.learn {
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
        fs::write(
            game_data.join("id1/autoexec.cfg"),
            "bind w +forward\nbind s +back\nbind a +moveleft\nbind d +moveright\nbind Left +left\nbind Right +right\nbind space +attack\nvid_vsync 0\nhost_maxfps 0\nhost_framerate 0.016666667\nmap e1m1\n",
        )?;
        let socket = root.join("capture.sock");
        let shm = format!("kindle-gpu-{}", std::process::id());
        let mut game = OwnedChild::spawn(
            Command::new(args.game.canonicalize()?)
                .current_dir(&game_data)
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
                .stderr(File::create_new(root.join("game.stderr"))?),
        )?;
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
        let keys = ["w", "s", "a", "d", "Left", "Right", "space"];
        let x11_input = X11Input::open(&display_name, &keys)?;
        let started = Instant::now();
        let mut counts = [0u64; 7];
        let mut held: Option<usize> = None;
        let mut latencies_ms = Vec::with_capacity(args.steps);
        for step in 0..=args.steps {
            let frame = capture.next_frame()?;
            let info = frame.info();
            if args.snapshot_at == Some(step) {
                let rgb = frame.read_rgb8();
                let mut file = File::create_new(root.join("snapshot.ppm"))?;
                write!(file, "P6\n{} {}\n255\n", rgb.width(), rgb.height())?;
                file.write_all(rgb.pixels())?;
            }
            let boundary = FrameFlags {
                is_first: step == 0,
                is_last: step == args.steps,
                is_terminal: false,
            };
            let acting = Instant::now();
            agent.observe_gpu(frame.frame(), boundary, Reward::default());
            if step == args.steps {
                frame.finish(true)?;
                break;
            }
            let action = agent.act(ActionMode::Sample, None);
            let policy_seconds = acting.elapsed().as_secs_f64();
            latencies_ms.push(policy_seconds * 1_000.0);
            counts[action] += 1;
            if held != Some(action) {
                if let Some(previous) = held {
                    x11_input.send_key(previous, false);
                }
                x11_input.send_key(action, true);
                held = Some(action);
            }
            frame.finish(false)?;
            let reports = if args.learn {
                agent.learn_scheduled(1)
            } else {
                Vec::new()
            };
            for report in &reports {
                assert!(
                    report.world.total_loss.is_finite() && report.behavior.total_loss.is_finite()
                );
            }
            let memory = agent.core().gpu_memory_budget();
            assert!(memory.budget_bytes.saturating_sub(memory.usage_bytes) >= 2 << 30);
            writeln!(
                result,
                "{}",
                json!({"step":step,"action":action,"width":info.width,"height":info.height,"policy_seconds":policy_seconds,"updates":reports.len(),"world_loss":reports.last().map(|r| r.world.total_loss),"behavior_loss":reports.last().map(|r| r.behavior.total_loss),"memory":memory})
            )?;
        }
        drop(capture);
        drop(x11_input);
        drop(game);
        drop(display);
        // The game may be killed before the layer's normal SHM destructor.
        let _ = fs::remove_file(PathBuf::from("/dev/shm").join(shm));
        if args.learn {
            agent.save_checkpoint(root.join("final"))?;
        }
        latencies_ms.sort_by(f64::total_cmp);
        let pct = |p: f64| -> f64 {
            if latencies_ms.is_empty() {
                0.0
            } else {
                let idx = ((latencies_ms.len() - 1) as f64 * p).round() as usize;
                latencies_ms[idx]
            }
        };
        let summary = json!({
            "device": device,
            "live_rgb": args.live_rgb,
            "steps": args.steps,
            "actions": counts,
            "seconds": started.elapsed().as_secs_f64(),
            "policy_p50_ms": pct(0.50),
            "policy_p95_ms": pct(0.95),
            "policy_max_ms": pct(1.00),
            "updates": agent.core().learner_step(),
            "acting_pixel_readbacks": 0,
            "diagnostic_pixel_readbacks": usize::from(args.snapshot_at.is_some_and(|step| step <= args.steps)),
            "live_feature_readbacks": 0,
            "reward_adapter": false,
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

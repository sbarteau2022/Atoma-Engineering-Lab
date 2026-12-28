/// Hosted MLX diagnostic. Keep the same eight requests queued at both caps.
/// No production server device admission changes. Time from first submission
/// through last output, excluding engine construction and final log drain.
#[test]
#[ignore = "requires an MLX GPU and real weights"]
fn gpu_width_abba() {
    let dir = PathBuf::from(std::env::var_os("OM_STEP_MODEL").expect("OM_STEP_MODEL"));
    let (mut spec, identity) = attach(&dir);
    let Executor::Mlx(source) = &mut spec.executor else {
        unreachable!()
    };
    (source.overlap, source.state_residency) = (true, true);
    let mut baseline = None;
    let mut rates = [Vec::new(), Vec::new()];
    for (round, width) in [4, 8, 8, 4].into_iter().enumerate() {
        let cfg = config(sched(&spec, 64, 4 * width, 6 * width, width));
        let mut driver = Driver::open(cfg, &spec, identity.clone()).unwrap();
        for i in 0..8 {
            driver.submit(request(i, passage(32 * i, 64), 12)).unwrap();
        }
        driver.run_until_idle().unwrap();
        let _ = driver.take_produced();
        let inputs: Vec<_> = (0..8)
            .map(|i| request(i + 8, passage(32 * i, 64), 128))
            .collect();
        let mut outputs = vec![Vec::new(); 8];
        let mut first = [0.0; 8];
        let clock = std::time::Instant::now();
        for req in inputs {
            driver.submit(req).unwrap();
        }
        while !driver.core().is_idle() {
            driver.step().unwrap();
            for (id, token) in driver.take_produced() {
                let i = id as usize - 9;
                if outputs[i].is_empty() {
                    first[i] = clock.elapsed().as_secs_f64();
                }
                outputs[i].push(token);
            }
        }
        let elapsed = clock.elapsed().as_secs_f64();
        driver.run_until_idle().unwrap();
        assert!(outputs.iter().all(|tokens| tokens.len() == 128));
        assert_eq!(baseline.get_or_insert_with(|| outputs.clone()), &outputs);
        let rate = 1024.0 / elapsed;
        rates[usize::from(width == 8)].push(rate);
        println!("GPU_WIDTH round={round} width={width} tok_s={rate:.3} seconds={elapsed:.3} first_s={first:?}");
    }
    let means = rates.map(|r| r.iter().sum::<f64>() / r.len() as f64);
    println!(
        "GPU_WIDTH mean4={} mean8={} ratio={}",
        means[0],
        means[1],
        means[1] / means[0]
    );
}

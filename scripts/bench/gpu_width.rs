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
    let mut reference = None;
    for piece in [256u32, 512] {
        let mut baseline = None;
        let mut rates = [Vec::new(), Vec::new()];
        for (round, width) in [4, 8, 8, 4].into_iter().enumerate() {
            let mut plan = sched(&spec, 64, 14 * width, 6 * width, width);
            plan.piece_tokens = Some(piece);
            plan.token_budget = plan.token_budget.max(piece + width - 1);
            let cfg = config(plan);
            let submit = |driver: &mut Driver, req: Request| {
                let end = req.prompt.len() as u32;
                driver
                    .submit_typed(
                        req,
                        vec![Span {
                            kind: SpanKind::Span,
                            start: 0,
                            end,
                        }],
                    )
                    .unwrap();
            };
            let mut driver = Driver::open(cfg, &spec, identity.clone()).unwrap();
            for i in 0..8 {
                submit(&mut driver, request(i, held("held-d.u32", 32 * i, 768), 12));
            }
            driver.run_until_idle().unwrap();
            let _ = driver.take_produced();
            let inputs: Vec<_> = (0..8)
                .map(|i| request(i + 8, held("held-d.u32", 32 * i, 768), 128))
                .collect();
            let mut outputs = vec![Vec::new(); 8];
            let mut first = [0.0; 8];
            let clock = std::time::Instant::now();
            for req in inputs {
                submit(&mut driver, req);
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
            println!("GPU_WIDTH piece={piece} round={round} width={width} tok_s={rate:.3} seconds={elapsed:.3} first_s={first:?}");
        }
        let means = rates.map(|r| r.iter().sum::<f64>() / r.len() as f64);
        println!(
            "GPU_WIDTH piece={piece} mean4={} mean8={} ratio={}",
            means[0],
            means[1],
            means[1] / means[0]
        );
        let outputs = baseline.unwrap();
        let matched = reference
            .get_or_insert_with(|| outputs.clone())
            .iter()
            .zip(&outputs)
            .filter(|(a, b)| a == b)
            .count();
        println!("GPU_WIDTH piece={piece} same_as_256={matched}/8");
    }
}

//! Packet SSD-ON (ONE_MIND.md §3.4.5.6): the folder of restore points a run
//! was given by default is there while it serves and gone when it has ended;
//! one the operator named stays. On the reference engine, with the small
//! recurrent model of the shared fixture.
//!
//! Provenance: written in this repository for packet SSD-ON, 2026-12-29.

#[allow(dead_code)]
#[path = "../../om-core/tests/common/fixture.rs"]
mod fixture;

use fixture::{Dir, Inputs};
use om_engine_ir::model::Dtype;
use om_server::backend::{Backend, BackendConfig, PrefixChoice};
use om_server::reference::{attached_entries, scheduler_config, ReferenceConfig};

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_default_restore_folder_ends_with_its_run_and_a_named_one_stays() {
    let model = Dir::new("restore-default-model");
    let inputs = Inputs::new(&model);
    let identity = inputs.attach().unwrap();
    let spec = om_drive::EngineSpec {
        model: inputs.model.clone(),
        kv_dtype: Dtype::F32,
        executor: om_drive::Executor::Reference,
        kernels: None,
        draft: None,
    };
    let top = Dir::new("restore-default");
    for by_default in [true, false] {
        let run = top.file(&format!("run-{by_default}"));
        let points = top.file(&format!("run-{by_default}.restore"));
        let cfg = ReferenceConfig {
            prefix: PrefixChoice::Dag,
            checkpoint_stride: Some(1),
            restore_points: Some(points.clone()),
            ..ReferenceConfig::default()
        };
        let backend = BackendConfig {
            sched: scheduler_config(&spec, &cfg),
            ingress: cfg.ingress,
            queue: cfg.queue,
            regulator: cfg.regulator,
            max_positions: None,
            pipeline_depth: cfg.pipeline_depth,
            sched_policy: cfg.sched_policy,
            width_costs: None,
            attached: attached_entries().unwrap(),
            planned: Vec::new(),
            restore_points: Some(points.clone()),
            restore_points_by_default: by_default,
            checkpoint_every: cfg.checkpoint_every,
            memory: None,
        };
        let kind = om_server::EngineKind::Reference;
        let (backend, _engine) =
            Backend::start(kind, identity.clone(), spec.clone(), backend, &run).unwrap();
        assert!(points.join("index.sqlite").exists());
        let end = backend.shutdown().await.unwrap();
        assert!(end.record.is_some());
        assert_eq!(points.exists(), !by_default);
    }
}

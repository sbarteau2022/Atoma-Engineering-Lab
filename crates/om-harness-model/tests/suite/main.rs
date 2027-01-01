//! The om-harness-model test suite: one test binary. The HTTP client is
//! tested against the real protocol peer process (never called a model), the
//! loop end to end against the peer, the real MCP test server and the real
//! process executor, the recorder as a program, and the recorder through
//! `om-server relay` (packet RELAY-1). Three runs recorded on a
//! real model are replayed from their files. The tests against a real
//! endpoint are `#[ignore]`d and need `OM_MODEL_ENDPOINT` and
//! `OM_MODEL_NAME`.
//!
//! Provenance: written in this repository (first added in commit d0638ea,
//! 2026-12-13, "Add the model edge: an HTTP/1.1 port, a protocol peer and a
//! recorder").

mod common;
mod context;

mod acp_answers;
mod acp_edge;
mod acp_shown;
mod aggregate;
mod app_edge;
mod app_page;
mod bounds;
mod call_check;
#[cfg(feature = "mind")]
mod circuit;
mod cite_judge;
mod code4_symbols;
mod code_cost;
mod coord_rules;
mod coord_run_unit;
mod coord_runs;
mod ctx1b_options;
mod ctx2_options;
mod ctx3_slices;
mod dispatch;
mod dispatch_faults;
mod enrol;
mod faults_enrol;
mod faults_journal;
mod faults_kit;
mod faults_past;
mod faults_rest;
mod faults_slice;
mod faults_step;
mod gate_bounds;
mod gate_runs;
mod govern;
mod govern_handback;
mod govern_rules;
mod governed;
mod handback_answers;
mod handbacks;
mod har_args;
mod har_live;
mod http_client;
mod hw1_options;
mod index_command;
mod journal_crash;
mod kit;
mod later_tools;
mod library_tool;
mod loop2_options;
mod loop_e2e;
mod mcp_url;
mod no_builtin_tools;
mod papers;
mod past_runs;
mod real_endpoint;
mod recorded_runs;
mod recorder;
mod reference_model;
mod relay_e2e;
mod report;
mod run_folder;
mod run_guards;
mod seal_e2e;
mod shell_jail;
mod slice_plan;
mod steps;
mod streamed;
mod symbol_pins_options;
mod system_gate;
mod team_steps;
mod text_yield;
mod tree_bounds;
mod tree_turn;
mod turn_options;
mod typed_schema;
mod wire_faults;
mod wire_form;
mod work_bounds;
mod work_plans;
mod work_recall;
mod work_run;
mod work_shown;
mod workspace_faults;

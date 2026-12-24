// Generated from crates/om-harness/src/ir/work_plan.rs by ts-rs. Do not edit.
export type WorkPlan = { 
/**
 * One after another until one is kept, or all at once. The first that
 * passes in the listed order is kept either way.
 */
order: Order, 
/**
 * The files and directories a plan with edits or changes may touch,
 * relative to the workspace. Empty in a plan that only reads.
 */
scope: Array<string>, 
/**
 * Each solution is its steps, run in order; the first step that does
 * not pass ends it. Best first.
 */
solutions: Array<Array<Step>>, };
export type Order = "one_at_a_time" | "parallel";
export type Step = { "kind": "read", run: string, } | { "kind": "edit", path: string, find: string, put: string, } | { "kind": "change", run: string, } | { "kind": "check", run: string, expect: Array<string>, };
export type KitTool = { params: Array<Param>, plan: WorkPlan, };
export type Param = { name: string, 
/**
 * What the text is, for the caller.
 */
about: string, 
/**
 * The texts it may be; empty means any.
 */
one_of: Array<string>, };

// Generated from crates/om-harness/src/ir/work_plan.rs by ts-rs. Do not edit.
export type WorkPlan = { 
/**
 * In a plan that changes files: one after another until one is kept, or
 * all at once; the first that passes in the listed order is kept. A plan
 * that only looks runs every solution and keeps none.
 */
order: Order, 
/**
 * The files and directories a plan with edits or changes may touch,
 * relative to the workspace. Empty in a plan that only looks.
 */
scope: Array<string>, 
/**
 * Best first.
 */
solutions: Array<Solution>, };
export type Order = "one_at_a_time" | "parallel";
export type Solution = { 
/**
 * Run in order; the first that does not pass ends the solution.
 */
steps: Array<Step>, };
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

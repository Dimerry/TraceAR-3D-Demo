/* tslint:disable */
/* eslint-disable */

export class Engine {
    free(): void;
    [Symbol.dispose](): void;
    /**
     * Add a compiled `.tracear` marker with its physical width (meters, or
     * any unit — poses come out in the same unit; pass 1.0 if unknown).
     * Returns the marker index.
     */
    add_marker(bytes: Uint8Array, physical_width: number): number;
    /**
     * Add every marker contained in a `.tracear` file — a single-marker file
     * or a multi-marker pack. `physical_widths` supplies widths for the
     * contained markers in order; missing entries default to 1.0. Returns
     * the assigned marker indices.
     */
    add_markers(bytes: Uint8Array, physical_widths: Float64Array): Uint32Array;
    /**
     * Stateless one-shot detection (detectImage API): raw un-filtered pose,
     * zero velocities. Same result layout.
     */
    detect_rgba(rgba: Uint8Array, width: number, height: number): Float64Array;
    /**
     * Matching constants: [max distance, ratio, second-best min distance px].
     */
    detector_params(): Float64Array;
    /**
     * Current served focal ratio (f / long side), locked or calibrated.
     */
    focal_ratio(): number;
    /**
     * Whether the focal ratio is currently locked by the caller.
     */
    is_focal_locked(): boolean;
    marker_count(): number;
    /**
     * A marker's descriptors as 8 u32 words each (upload once, keep on GPU).
     */
    marker_descriptors(index: number): Uint32Array;
    /**
     * A marker's descriptor positions as [x, y] f32 pairs (marker space).
     */
    marker_positions(index: number): Float32Array;
    /**
     * Marker native size as [width, height] for overlay drawing.
     */
    marker_size(index: number): Uint32Array;
    constructor();
    /**
     * Marker indices that need detection this frame.
     */
    pending_attempts(): Uint32Array;
    /**
     * Descriptors of the pending frame, 8 u32 words each (Q × 8).
     */
    pending_descriptors(): Uint32Array;
    /**
     * Trained descriptor count per pending attempt (same order as attempts).
     */
    pending_train_counts(): Uint32Array;
    /**
     * Phase A on an RGBA frame: tracking + detection scheduling + shared
     * feature extraction. Inspect the work with `pending_*` getters, then
     * call `process_end` (external matches) or `process_end_cpu`.
     */
    process_begin_rgba(rgba: Uint8Array, width: number, height: number, timestamp: number): void;
    /**
     * Phase A from a VideoFrame Y plane; see [`process_yplane`](Self::process_yplane).
     */
    process_begin_yplane(y: Uint8Array, stride: number, width: number, height: number, out_width: number, out_height: number, timestamp: number): void;
    /**
     * Phase B with externally computed matches: flat records
     * `[marker, query, train, distance]` (u32). Returns the same layout as
     * `process_rgba`.
     */
    process_end(records: Uint32Array): Float64Array;
    /**
     * Phase B with in-engine matching (CPU fallback for the split path).
     */
    process_end_cpu(): Float64Array;
    /**
     * Stateful processing of a live RGBA frame: detect<->track, pose
     * estimation, SE(3) filtering. `timestamp` is the frame's capture time
     * in ms (performance.now() domain). Returns RESULT_STRIDE f64 values
     * per marker (see constant above).
     */
    process_rgba(rgba: Uint8Array, width: number, height: number, timestamp: number): Float64Array;
    /**
     * Stateful processing straight from a camera VideoFrame's Y plane
     * (WebCodecs fast path): the luma plane IS the grayscale image. The
     * frame is area-downscaled in here to exactly (out_width, out_height),
     * so the returned homographies live in that pixel space.
     */
    process_yplane(y: Uint8Array, stride: number, width: number, height: number, out_width: number, out_height: number, timestamp: number): Float64Array;
    /**
     * Drop all tracking/filter state (e.g. when the camera stops).
     */
    reset(): void;
    /**
     * Freeze the focal estimate at `ratio` (f / long side), e.g. from the
     * camera's hardware intrinsics and current zoom. A finite `ratio > 0`
     * locks; `ratio <= 0` resumes self-calibration. Non-finite input is
     * ignored (NaN used to unlock accidentally, since `NaN > 0.0` is false).
     */
    set_focal_ratio(ratio: number): void;
    /**
     * Max full-detection attempts per frame across all lost markers.
     * 0 disables new detections (tracking still runs).
     */
    set_max_detect_per_frame(n: number): void;
    /**
     * Cap the number of simultaneously tracked markers (0 = unlimited).
     * With 1 the session is exclusive: once a target is acquired, no other
     * detection runs at all until it is lost — the cheapest and steadiest
     * mode for "one target at a time" experiences.
     */
    set_max_tracked(n: number): void;
    /**
     * Cap on recently-lost markers retried per frame (within the budget).
     */
    set_priority_attempts(n: number): void;
}

/**
 * Compile an RGBA image into `.tracear` marker bytes.
 */
export function compile_marker_rgba(rgba: Uint8Array, width: number, height: number): Uint8Array;

export type InitInput = RequestInfo | URL | Response | BufferSource | WebAssembly.Module;

export interface InitOutput {
    readonly memory: WebAssembly.Memory;
    readonly __wbg_engine_free: (a: number, b: number) => void;
    readonly compile_marker_rgba: (a: number, b: number, c: number, d: number) => [number, number, number, number];
    readonly engine_add_marker: (a: number, b: number, c: number, d: number) => [number, number, number];
    readonly engine_add_markers: (a: number, b: number, c: number, d: number, e: number) => [number, number, number, number];
    readonly engine_detect_rgba: (a: number, b: number, c: number, d: number, e: number) => [number, number, number, number];
    readonly engine_detector_params: (a: number) => [number, number];
    readonly engine_focal_ratio: (a: number) => number;
    readonly engine_is_focal_locked: (a: number) => number;
    readonly engine_marker_count: (a: number) => number;
    readonly engine_marker_descriptors: (a: number, b: number) => [number, number];
    readonly engine_marker_positions: (a: number, b: number) => [number, number];
    readonly engine_marker_size: (a: number, b: number) => [number, number];
    readonly engine_new: () => number;
    readonly engine_pending_attempts: (a: number) => [number, number];
    readonly engine_pending_descriptors: (a: number) => [number, number];
    readonly engine_pending_train_counts: (a: number) => [number, number];
    readonly engine_process_begin_rgba: (a: number, b: number, c: number, d: number, e: number, f: number) => [number, number];
    readonly engine_process_begin_yplane: (a: number, b: number, c: number, d: number, e: number, f: number, g: number, h: number, i: number) => [number, number];
    readonly engine_process_end: (a: number, b: number, c: number) => [number, number];
    readonly engine_process_end_cpu: (a: number) => [number, number];
    readonly engine_process_rgba: (a: number, b: number, c: number, d: number, e: number, f: number) => [number, number, number, number];
    readonly engine_process_yplane: (a: number, b: number, c: number, d: number, e: number, f: number, g: number, h: number, i: number) => [number, number, number, number];
    readonly engine_reset: (a: number) => void;
    readonly engine_set_focal_ratio: (a: number, b: number) => void;
    readonly engine_set_max_detect_per_frame: (a: number, b: number) => void;
    readonly engine_set_max_tracked: (a: number, b: number) => void;
    readonly engine_set_priority_attempts: (a: number, b: number) => void;
    readonly __wbindgen_externrefs: WebAssembly.Table;
    readonly __wbindgen_malloc: (a: number, b: number) => number;
    readonly __externref_table_dealloc: (a: number) => void;
    readonly __wbindgen_free: (a: number, b: number, c: number) => void;
    readonly __wbindgen_start: () => void;
}

export type SyncInitInput = BufferSource | WebAssembly.Module;

/**
 * Instantiates the given `module`, which can either be bytes or
 * a precompiled `WebAssembly.Module`.
 *
 * @param {{ module: SyncInitInput }} module - Passing `SyncInitInput` directly is deprecated.
 *
 * @returns {InitOutput}
 */
export function initSync(module: { module: SyncInitInput } | SyncInitInput): InitOutput;

/**
 * If `module_or_path` is {RequestInfo} or {URL}, makes a request and
 * for everything else, calls `WebAssembly.instantiate` directly.
 *
 * @param {{ module_or_path: InitInput | Promise<InitInput> }} module_or_path - Passing `InitInput` directly is deprecated.
 *
 * @returns {Promise<InitOutput>}
 */
export default function __wbg_init (module_or_path?: { module_or_path: InitInput | Promise<InitInput> } | InitInput | Promise<InitInput>): Promise<InitOutput>;

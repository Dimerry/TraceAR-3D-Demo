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
    marker_count(): number;
    /**
     * Marker native size as [width, height] for overlay drawing.
     */
    marker_size(index: number): Uint32Array;
    constructor();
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
     * camera's hardware intrinsics and current zoom. `ratio <= 0` resumes
     * self-calibration.
     */
    set_focal_ratio(ratio: number): void;
    /**
     * Cap the number of simultaneously tracked markers (0 = unlimited).
     * With 1 the session is exclusive: once a target is acquired, no other
     * detection runs at all until it is lost — the cheapest and steadiest
     * mode for "one target at a time" experiences.
     */
    set_max_tracked(n: number): void;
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
    readonly engine_marker_count: (a: number) => number;
    readonly engine_marker_size: (a: number, b: number) => [number, number];
    readonly engine_new: () => number;
    readonly engine_process_rgba: (a: number, b: number, c: number, d: number, e: number, f: number) => [number, number, number, number];
    readonly engine_process_yplane: (a: number, b: number, c: number, d: number, e: number, f: number, g: number, h: number, i: number) => [number, number, number, number];
    readonly engine_reset: (a: number) => void;
    readonly engine_set_focal_ratio: (a: number, b: number) => void;
    readonly engine_set_max_tracked: (a: number, b: number) => void;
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

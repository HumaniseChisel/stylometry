/**
 * Raw keystroke session format (see docs/capture.md).
 *
 * Required by the shared spec: session_id, user_id, device?, events.
 * Everything else is optional metadata that consumers may ignore.
 */

export type KeyEventType = 'down' | 'up';

export interface KeyEvent {
	type: KeyEventType;
	/** KeyboardEvent.code: the physical key, layout independent ("KeyA", "ShiftLeft"). "Unidentified" when empty. */
	code: string;
	/** KeyboardEvent.key: what the key produced at that moment ("a", "A", "Shift", "Process"). */
	key: string;
	/** Event time in ms on the performance.now() clock (event.timeStamp when usable). */
	t: number;
}

export type MarkType =
	| 'focus'
	| 'blur'
	| 'hidden'
	| 'visible'
	| 'repeat'
	| 'orphan_up'
	| 'paste'
	| 'drop'
	| 'cut'
	| 'composition_start'
	| 'composition_end'
	| 'caret_move'
	| 'autocorrect'
	| 'reset';

/** Things that happened during the session that are not key presses. */
export interface Mark {
	type: MarkType;
	t: number;
	code?: string;
	/** Number of characters involved (paste, composition_end, autocorrect). */
	length?: number;
}

export interface DeviceInfo {
	user_agent?: string;
	platform?: string;
	language?: string;
	/** True when the device reports a touch screen (mobile keyboards give poor key data). */
	touch?: boolean;
	/** True when the main pointer is coarse (a finger), i.e. a phone or tablet. */
	coarse_pointer?: boolean;
	/** Smallest step observed on performance.now(), in ms. Browsers coarsen timers (100 µs to 1 ms). */
	timer_resolution_ms?: number;
	cross_origin_isolated?: boolean;
	/** Layout guess from navigator.keyboard (Chromium only), e.g. {"KeyQ":"q","KeyY":"z"} for German. */
	layout_sample?: Record<string, string>;
	screen?: { width: number; height: number; dpr: number };
}

export type TaskMode = 'fixed' | 'copy' | 'free';

export interface TaskInfo {
	mode: TaskMode;
	prompt_id?: string;
	/** Free mode: the question the user answered (the session's prompt is null). */
	question?: string;
	/** What was in the text box at submit time. */
	text?: string;
}

/** Everything beyond the shared spec lives here (spec allows any object in meta). */
export interface SessionMeta {
	capture_version: 1;
	device_info?: DeviceInfo;
	task?: TaskInfo;
	/** Wall clock at the first event, ISO 8601. */
	started_at?: string;
	/** performance.timeOrigin in Unix ms, so t + time_origin is wall-clock ms. */
	time_origin?: number;
	marks: Mark[];
	/**
	 * Indices into events of "up" events the recorder had to invent because the real keyup
	 * never arrived (focus lost, tab hidden, same key pressed again, session ended).
	 * Their t is when that happened, not a real release: mask those hold times.
	 */
	synthetic_up: number[];
	/** Indices into events of keys pressed during IME composition. */
	composing: number[];
}

/** docs/specs/event-schema.md (spec 1). additionalProperties is false: no other top-level fields. */
export interface Session {
	schema_version: 1;
	session_id: string;
	user_id: string;
	source: 'site';
	device: 'desktop' | 'mobile' | 'unknown';
	/** Text the user was asked to type; null for free writing. */
	prompt: string | null;
	meta: SessionMeta;
	events: KeyEvent[];
}

/** The subset of KeyboardEvent the recorder reads, so tests can pass plain objects. */
export interface KeyLike {
	code: string;
	key: string;
	timeStamp?: number;
	repeat?: boolean;
	isComposing?: boolean;
}

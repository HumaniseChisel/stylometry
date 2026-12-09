/**
 * Raw keystroke session format (see docs/capture.md).
 *
 * Required by the shared spec: session_id, user_id, device?, events.
 * Everything else is optional metadata that consumers may ignore.
 */

export type KeyEventType = 'down' | 'up';

export interface KeyEvent {
	type: KeyEventType;
	/** KeyboardEvent.code: the physical key, layout independent ("KeyA", "ShiftLeft"). */
	code: string;
	/** KeyboardEvent.key: what the key produced at that moment ("a", "A", "Shift", "Process"). */
	key: string;
	/** Event time in ms on the performance.now() clock (event.timeStamp when usable). */
	t: number;
	/** Set on an "up" the recorder had to invent because the real keyup never came (blur, end of session). */
	synthetic?: true;
	/** Set when the key was pressed during IME composition (key is usually "Process"). */
	composing?: true;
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
	/** The text the user was asked to type (copy modes) or the question they answered (free mode). */
	prompt?: string;
	/** What was in the text box at submit time. */
	text?: string;
}

export interface Session {
	schema: 'stylometry.session.v1';
	session_id: string;
	user_id: string;
	device?: DeviceInfo;
	task?: TaskInfo;
	/** Wall clock at the first event, ISO 8601. */
	started_at?: string;
	/** performance.timeOrigin in Unix ms, so t + time_origin is wall-clock ms. */
	time_origin?: number;
	source?: string;
	events: KeyEvent[];
	marks?: Mark[];
}

/** The subset of KeyboardEvent the recorder reads, so tests can pass plain objects. */
export interface KeyLike {
	code: string;
	key: string;
	timeStamp?: number;
	repeat?: boolean;
	isComposing?: boolean;
}

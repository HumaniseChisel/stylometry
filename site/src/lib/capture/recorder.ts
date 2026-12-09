import type { KeyEvent, KeyLike, Mark, MarkType, Session, DeviceInfo, TaskInfo } from './types';
import { eventTime, round3 } from './time';

/** Pairing key for a press. Some virtual keyboards report an empty code. */
function slot(code: string): string {
	return code === '' ? 'Unidentified' : code;
}

export interface RecorderOptions {
	/** Clock used when an event has no usable timeStamp. Defaults to performance.now. */
	now?: () => number;
}

/**
 * Records raw keydown/keyup events.
 *
 * Guarantees about `events` (also checked by validateSession):
 *  - ordered by t (never decreasing), in the order the browser delivered them;
 *  - overlapping presses are kept as they happened (down A, down B, up A, up B);
 *  - per code, downs and ups alternate, starting with a down and ending with an up.
 *    A keyup we never received (focus lost, session ended) is closed with a synthetic up.
 *  - auto-repeat keydowns are not events; they are counted in marks as "repeat".
 */
export class KeystrokeRecorder {
	readonly events: KeyEvent[] = [];
	readonly marks: Mark[] = [];
	private held = new Map<string, number>(); // slot -> index of its down in events
	private lastT = -Infinity;
	private composing = false;
	private now: () => number;
	private startedAtWall: string | undefined;

	constructor(opts: RecorderOptions = {}) {
		this.now = opts.now ?? (() => performance.now());
	}

	get heldCount(): number {
		return this.held.size;
	}

	get isEmpty(): boolean {
		return this.events.length === 0;
	}

	private time(timeStamp?: number): number {
		let t = eventTime(timeStamp, this.now());
		// Keep delivery order: never let time go backwards.
		if (t < this.lastT) t = this.lastT;
		this.lastT = t;
		return t;
	}

	private push(e: KeyEvent) {
		if (this.events.length === 0) this.startedAtWall = new Date().toISOString();
		this.events.push(e);
	}

	mark(type: MarkType, timeStamp?: number, extra: Partial<Mark> = {}) {
		this.marks.push({ type, t: this.time(timeStamp), ...extra });
	}

	keydown(ev: KeyLike) {
		const s = slot(ev.code);
		if (ev.repeat) {
			this.mark('repeat', ev.timeStamp, { code: ev.code });
			return;
		}
		const t = this.time(ev.timeStamp);
		if (this.held.has(s)) {
			// A second down without an up in between: the keyup was lost (OS shortcut, etc).
			this.closeSlot(s, t);
		}
		const composing = this.composing || ev.isComposing === true || ev.key === 'Process';
		const e: KeyEvent = { type: 'down', code: ev.code || 'Unidentified', key: ev.key, t };
		if (composing) e.composing = true;
		this.held.set(s, this.events.length);
		this.push(e);
	}

	keyup(ev: KeyLike) {
		const s = slot(ev.code);
		const t = this.time(ev.timeStamp);
		if (!this.held.has(s)) {
			// Key was already down before we started listening (or after a blur).
			this.marks.push({ type: 'orphan_up', t, code: ev.code });
			return;
		}
		const downIdx = this.held.get(s)!;
		this.held.delete(s);
		const e: KeyEvent = { type: 'up', code: ev.code || 'Unidentified', key: ev.key, t };
		if (this.events[downIdx].composing) e.composing = true;
		this.push(e);
	}

	private closeSlot(s: string, t: number) {
		const downIdx = this.held.get(s);
		if (downIdx === undefined) return;
		this.held.delete(s);
		const down = this.events[downIdx];
		const e: KeyEvent = { type: 'up', code: down.code, key: down.key, t, synthetic: true };
		if (down.composing) e.composing = true;
		this.push(e);
	}

	/** Close every held key at time t with a synthetic up (focus lost, page hidden, submit). */
	releaseAll(timeStamp?: number) {
		if (this.held.size === 0) return;
		const t = this.time(timeStamp);
		// Release in press order so the output stays deterministic.
		const slots = [...this.held.entries()].sort((a, b) => a[1] - b[1]).map(([s]) => s);
		for (const s of slots) this.closeSlot(s, t);
	}

	blur(timeStamp?: number) {
		this.mark('blur', timeStamp);
		this.releaseAll(timeStamp);
	}

	hidden(timeStamp?: number) {
		this.mark('hidden', timeStamp);
		this.releaseAll(timeStamp);
	}

	compositionStart(timeStamp?: number) {
		this.composing = true;
		this.mark('composition_start', timeStamp);
	}

	compositionEnd(data: string, timeStamp?: number) {
		this.composing = false;
		this.mark('composition_end', timeStamp, { length: data.length });
	}

	reset() {
		this.events.length = 0;
		this.marks.length = 0;
		this.held.clear();
		this.lastT = -Infinity;
		this.composing = false;
		this.startedAtWall = undefined;
	}

	/**
	 * Build the session. Held keys are closed with synthetic ups at the last event time,
	 * so call this after the user has let go of every key when you can.
	 */
	toSession(meta: {
		session_id: string;
		user_id: string;
		device?: DeviceInfo;
		task?: TaskInfo;
		time_origin?: number;
		source?: string;
	}): Session {
		if (this.held.size > 0) this.releaseAll(this.lastT);
		const s: Session = {
			schema: 'stylometry.session.v1',
			session_id: meta.session_id,
			user_id: meta.user_id,
			events: this.events.map((e) => ({ ...e })),
			marks: this.marks.map((m) => ({ ...m }))
		};
		if (meta.device) s.device = meta.device;
		if (meta.task) s.task = meta.task;
		if (this.startedAtWall) s.started_at = this.startedAtWall;
		if (meta.time_origin !== undefined) s.time_origin = round3(meta.time_origin);
		if (meta.source) s.source = meta.source;
		return s;
	}
}

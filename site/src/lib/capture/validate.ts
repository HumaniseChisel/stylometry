import type { KeyEvent } from './types';

export const MAX_EVENTS = 200_000;

const TOP_KEYS = new Set(['schema_version', 'session_id', 'user_id', 'source', 'device', 'prompt', 'meta', 'events']);
const EVENT_KEYS = new Set(['type', 'code', 'key', 't', 'repeat']);
const DEVICES = new Set(['desktop', 'mobile', 'unknown']);

const isObj = (x: unknown): x is Record<string, unknown> => typeof x === 'object' && x !== null && !Array.isArray(x);

/**
 * Check a session against spec 1 (docs/specs/event-schema.json). Returns a list of
 * problems; empty means valid. Mirrors backend/capture/src/capture/schema.py; both run
 * against tests/fixtures/sessions.
 *
 * strictPairing (default true) adds what the site guarantees beyond the spec: code is never
 * empty, t >= 0, per code downs and ups alternate starting with a down, every key is
 * released, and meta.synthetic_up only names "up" events.
 */
export function validateSession(s: unknown, { strictPairing = true } = {}): string[] {
	const errs: string[] = [];
	if (!isObj(s)) return ['session must be an object'];
	for (const k of Object.keys(s)) if (!TOP_KEYS.has(k)) errs.push(`unknown top-level field "${k}" (put extras in meta)`);
	if ('schema_version' in s && s.schema_version !== 1) errs.push('schema_version must be 1');
	for (const f of ['session_id', 'user_id'] as const) {
		const v = s[f];
		if (typeof v !== 'string' || v.trim() === '') errs.push(`${f} must be a non-empty string`);
		else if (v.length > 128) errs.push(`${f} is longer than 128 characters`);
	}
	if ('source' in s && typeof s.source !== 'string') errs.push('source must be a string');
	if ('device' in s && !DEVICES.has(s.device as string)) errs.push('device must be "desktop", "mobile" or "unknown"');
	if ('prompt' in s && s.prompt !== null && typeof s.prompt !== 'string') errs.push('prompt must be a string or null');
	if ('meta' in s && !isObj(s.meta)) errs.push('meta must be an object');
	if (!Array.isArray(s.events)) return [...errs, 'events must be a list'];
	const events = s.events as unknown[];
	if (events.length < 2) errs.push('events needs at least 2 entries');
	if (events.length > MAX_EVENTS) return [...errs, `more than ${MAX_EVENTS} events`];

	const down = new Map<string, boolean>();
	let lastT = -Infinity;
	events.forEach((raw, i) => {
		if (!isObj(raw)) {
			errs.push(`events[${i}] must be an object`);
			return;
		}
		for (const k of Object.keys(raw)) if (!EVENT_KEYS.has(k)) errs.push(`events[${i}] has unknown field "${k}"`);
		const { type, code, key, t } = raw;
		if (type !== 'down' && type !== 'up') errs.push(`events[${i}].type must be "down" or "up"`);
		if (typeof code !== 'string' || (strictPairing && code === ''))
			errs.push(`events[${i}].code must be a non-empty string`);
		if ('key' in raw && key !== null && typeof key !== 'string') errs.push(`events[${i}].key must be a string or null`);
		if ('repeat' in raw && typeof raw.repeat !== 'boolean') errs.push(`events[${i}].repeat must be a boolean`);
		if (typeof t !== 'number' || !Number.isFinite(t) || (strictPairing && t < 0)) {
			errs.push(`events[${i}].t must be a finite number${strictPairing ? ' >= 0' : ''}`);
			return;
		}
		if (t < lastT) errs.push(`events[${i}].t goes back in time (${t} < ${lastT})`);
		lastT = t;
		if (!strictPairing || typeof code !== 'string' || raw.repeat === true) return;
		const isDown = down.get(code) ?? false;
		if (type === 'down' && isDown) errs.push(`events[${i}]: ${code} pressed again before it was released`);
		if (type === 'up' && !isDown) errs.push(`events[${i}]: ${code} released without being pressed`);
		down.set(code, type === 'down');
	});
	if (strictPairing) {
		for (const [code, isDown] of down) if (isDown) errs.push(`${code} is never released`);
		const syn = isObj(s.meta) ? s.meta.synthetic_up : undefined;
		if (syn !== undefined) {
			if (!Array.isArray(syn)) errs.push('meta.synthetic_up must be a list');
			else
				for (const i of syn)
					if (!Number.isInteger(i) || !isObj(events[i as number]) || (events[i as number] as KeyEvent).type !== 'up')
						errs.push(`meta.synthetic_up names ${i}, which is not an "up" event`);
		}
	}
	return errs;
}

export interface Press {
	code: string;
	key: string;
	down: number;
	up: number;
	hold: number;
	/** The release was invented by the recorder (see meta.synthetic_up); hold is not real. */
	synthetic: boolean;
}

/** Pair downs with ups, in press order. Assumes strict pairing. */
export function presses(events: KeyEvent[], syntheticUp: number[] = []): Press[] {
	const syn = new Set(syntheticUp);
	const open = new Map<string, number>();
	const out: Press[] = [];
	events.forEach((e, idx) => {
		if (e.type === 'down') {
			open.set(e.code, out.length);
			out.push({ code: e.code, key: e.key, down: e.t, up: NaN, hold: NaN, synthetic: false });
		} else {
			const i = open.get(e.code);
			if (i === undefined) return;
			open.delete(e.code);
			out[i].up = e.t;
			out[i].hold = e.t - out[i].down;
			out[i].synthetic = syn.has(idx);
		}
	});
	return out;
}

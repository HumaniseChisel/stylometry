import type { KeyEvent } from './types';

export const MAX_EVENTS = 200_000;

/**
 * Check a session against the format rules. Returns a list of problems; empty means valid.
 * Mirrors backend/capture/src/capture/schema.py; both run against schema/fixtures.
 */
export function validateSession(s: unknown): string[] {
	const errs: string[] = [];
	if (typeof s !== 'object' || s === null || Array.isArray(s)) return ['session must be an object'];
	const o = s as Record<string, unknown>;
	for (const f of ['session_id', 'user_id'] as const) {
		const v = o[f];
		if (typeof v !== 'string' || v.trim() === '') errs.push(`${f} must be a non-empty string`);
		else if (v.length > 128) errs.push(`${f} is longer than 128 characters`);
	}
	if (o.device !== undefined && (typeof o.device !== 'object' || o.device === null || Array.isArray(o.device)))
		errs.push('device must be an object');
	if (!Array.isArray(o.events)) return [...errs, 'events must be a list'];
	const events = o.events as unknown[];
	if (events.length === 0) errs.push('events is empty');
	if (events.length > MAX_EVENTS) return [...errs, `more than ${MAX_EVENTS} events`];

	const down = new Map<string, boolean>();
	let lastT = -Infinity;
	events.forEach((raw, i) => {
		if (typeof raw !== 'object' || raw === null) {
			errs.push(`events[${i}] must be an object`);
			return;
		}
		const e = raw as Record<string, unknown>;
		if (e.type !== 'down' && e.type !== 'up') errs.push(`events[${i}].type must be "down" or "up"`);
		if (typeof e.code !== 'string' || e.code === '') errs.push(`events[${i}].code must be a non-empty string`);
		if (typeof e.key !== 'string') errs.push(`events[${i}].key must be a string`);
		if (typeof e.t !== 'number' || !Number.isFinite(e.t) || e.t < 0) {
			errs.push(`events[${i}].t must be a finite number >= 0`);
			return;
		}
		if (e.t < lastT) errs.push(`events[${i}].t goes back in time (${e.t} < ${lastT})`);
		lastT = e.t;
		if (typeof e.code !== 'string') return;
		const isDown = down.get(e.code) ?? false;
		if (e.type === 'down' && isDown) errs.push(`events[${i}]: ${e.code} pressed again before it was released`);
		if (e.type === 'up' && !isDown) errs.push(`events[${i}]: ${e.code} released without being pressed`);
		down.set(e.code, e.type === 'down');
	});
	for (const [code, isDown] of down) if (isDown) errs.push(`${code} is never released`);
	return errs;
}

export interface Press {
	code: string;
	key: string;
	down: number;
	up: number;
	hold: number;
	synthetic: boolean;
}

/** Pair downs with ups, in press order. Assumes a valid session. */
export function presses(events: KeyEvent[]): Press[] {
	const open = new Map<string, number>();
	const out: Press[] = [];
	for (const e of events) {
		if (e.type === 'down') {
			open.set(e.code, out.length);
			out.push({ code: e.code, key: e.key, down: e.t, up: NaN, hold: NaN, synthetic: false });
		} else {
			const i = open.get(e.code);
			if (i === undefined) continue;
			open.delete(e.code);
			out[i].up = e.t;
			out[i].hold = e.t - out[i].down;
			out[i].synthetic = e.synthetic === true;
		}
	}
	return out;
}

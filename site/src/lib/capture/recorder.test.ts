import { describe, expect, it } from 'vitest';
import { readFileSync, readdirSync } from 'node:fs';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { KeystrokeRecorder } from './recorder';
import { presses, validateSession } from './validate';
import { eventTime } from './time';

const k = (code: string, key: string, timeStamp: number, extra: object = {}) => ({ code, key, timeStamp, ...extra });

function rec() {
	let clock = 0;
	const r = new KeystrokeRecorder({ now: () => clock });
	return { r, set: (t: number) => (clock = t) };
}

function session(r: KeystrokeRecorder) {
	return r.toSession({ session_id: 's', user_id: 'u' });
}

describe('KeystrokeRecorder', () => {
	it('records plain down/up pairs with event.code and key', () => {
		const { r, set } = rec();
		set(1000);
		r.keydown(k('KeyT', 't', 100));
		r.keyup(k('KeyT', 't', 180));
		r.keydown(k('KeyH', 'h', 250));
		r.keyup(k('KeyH', 'h', 320));
		const s = session(r);
		expect(s.events).toEqual([
			{ type: 'down', code: 'KeyT', key: 't', t: 100 },
			{ type: 'up', code: 'KeyT', key: 't', t: 180 },
			{ type: 'down', code: 'KeyH', key: 'h', t: 250 },
			{ type: 'up', code: 'KeyH', key: 'h', t: 320 }
		]);
		expect(validateSession(s)).toEqual([]);
		// Positive flight: the v1 key-up bug could only produce 0 or negative values.
		const ps = presses(s.events);
		expect(ps[1].down - ps[0].up).toBe(70);
	});

	it('keeps overlapping presses (rollover) in true order', () => {
		const { r, set } = rec();
		set(1000);
		r.keydown(k('KeyT', 't', 100));
		r.keydown(k('KeyH', 'h', 140));
		r.keyup(k('KeyT', 't', 170));
		r.keyup(k('KeyH', 'h', 220));
		const s = session(r);
		expect(s.events.map((e) => `${e.type}:${e.code}`)).toEqual(['down:KeyT', 'down:KeyH', 'up:KeyT', 'up:KeyH']);
		const ps = presses(s.events);
		expect(ps.map((p) => p.hold)).toEqual([70, 80]);
		expect(ps[1].down - ps[0].up).toBe(-30); // negative flight kept, not clamped to 0
		expect(validateSession(s)).toEqual([]);
	});

	it('records the key value at each moment (shift released first)', () => {
		const { r, set } = rec();
		set(1000);
		r.keydown(k('ShiftLeft', 'Shift', 10));
		r.keydown(k('KeyA', 'A', 50));
		r.keyup(k('ShiftLeft', 'Shift', 80));
		r.keyup(k('KeyA', 'a', 90));
		const ev = session(r).events;
		expect(ev[1].key).toBe('A');
		expect(ev[3].key).toBe('a');
	});

	it('drops auto-repeat keydowns from events and counts them as marks', () => {
		const { r, set } = rec();
		set(5000);
		r.keydown(k('Backspace', 'Backspace', 100));
		r.keydown(k('Backspace', 'Backspace', 600, { repeat: true }));
		r.keydown(k('Backspace', 'Backspace', 633, { repeat: true }));
		r.keyup(k('Backspace', 'Backspace', 650));
		const s = session(r);
		expect(s.events).toHaveLength(2);
		expect(s.meta.marks.filter((m) => m.type === 'repeat')).toHaveLength(2);
		expect(presses(s.events)[0].hold).toBe(550);
	});

	it('closes held keys with synthetic ups on blur and ignores the late keyup', () => {
		const { r, set } = rec();
		set(5000);
		r.keydown(k('KeyA', 'a', 100));
		r.keydown(k('MetaLeft', 'Meta', 120));
		r.blur(130);
		r.keyup(k('KeyA', 'a', 900)); // came back while still holding: no matching down any more
		const s = session(r);
		expect(s.meta.synthetic_up).toEqual([2, 3]);
		expect(s.events.slice(-2).map((e) => e.t)).toEqual([130, 130]);
		expect(s.meta.marks.map((m) => m.type)).toEqual(['blur', 'orphan_up']);
		expect(validateSession(s)).toEqual([]);
	});

	it('closes a key whose keyup was lost before its next press', () => {
		const { r, set } = rec();
		set(5000);
		r.keydown(k('KeyA', 'a', 100));
		r.keydown(k('KeyA', 'a', 300));
		r.keyup(k('KeyA', 'a', 380));
		const s = session(r);
		expect(s.events.map((e) => e.type)).toEqual(['down', 'up', 'down', 'up']);
		expect(s.events[1]).toMatchObject({ type: 'up', t: 300 });
		expect(s.meta.synthetic_up).toEqual([1]);
		expect(validateSession(s)).toEqual([]);
	});

	it('ignores a keyup for a key pressed before recording started', () => {
		const { r, set } = rec();
		set(5000);
		r.keyup(k('Enter', 'Enter', 50));
		expect(r.isEmpty).toBe(true);
		expect(r.marks[0].type).toBe('orphan_up');
	});

	it('flags keys pressed during IME composition', () => {
		const { r, set } = rec();
		set(5000);
		r.compositionStart(90);
		r.keydown(k('KeyN', 'Process', 100, { isComposing: true }));
		r.keyup(k('KeyN', 'n', 150, { isComposing: true }));
		r.compositionEnd('に', 160);
		r.keydown(k('KeyA', 'a', 200));
		r.keyup(k('KeyA', 'a', 260));
		const s = session(r);
		expect(s.meta.composing).toEqual([0, 1]);
		expect(s.meta.marks.find((m) => m.type === 'composition_end')!.length).toBe(1);
	});

	it('uses an empty code as Unidentified (virtual keyboards)', () => {
		const { r, set } = rec();
		set(5000);
		r.keydown(k('', 'Unidentified', 100));
		r.keyup(k('', 'Unidentified', 120));
		const s = session(r);
		expect(s.events.every((e) => e.code === 'Unidentified')).toBe(true);
		expect(validateSession(s)).toEqual([]);
	});

	it('never lets time go backwards', () => {
		const { r, set } = rec();
		set(5000);
		r.keydown(k('KeyA', 'a', 100));
		r.keydown(k('KeyB', 'b', 99.5));
		r.keyup(k('KeyA', 'a', 150));
		r.keyup(k('KeyB', 'b', 160));
		const ts = session(r).events.map((e) => e.t);
		expect(ts).toEqual([...ts].sort((a, b) => a - b));
	});

	it('falls back to the handler clock when timeStamp is unusable', () => {
		expect(eventTime(0, 42.5)).toBe(42.5);
		expect(eventTime(1.7e12, 42.5)).toBe(42.5); // old epoch-based timeStamp
		expect(eventTime(40.1234567, 42.5)).toBe(40.123);
	});

	it('closes still-held keys when the session is built', () => {
		const { r, set } = rec();
		set(5000);
		r.keydown(k('KeyA', 'a', 100));
		const s = session(r);
		expect(s.events.at(-1)).toMatchObject({ type: 'up', t: 100 });
		expect(s.meta.synthetic_up).toEqual([1]);
		expect(presses(s.events, s.meta.synthetic_up)[0].synthetic).toBe(true);
		expect(validateSession(s)).toEqual([]);
	});

	it('reset clears everything', () => {
		const { r, set } = rec();
		set(5000);
		r.keydown(k('KeyA', 'a', 100));
		r.reset();
		expect(r.isEmpty).toBe(true);
		expect(r.heldCount).toBe(0);
	});

	it('survives a long random stream and always produces a valid session', () => {
		const { r, set } = rec();
		set(1e9);
		let seed = 7;
		const rand = () => ((seed = (seed * 1103515245 + 12345) % 2 ** 31) / 2 ** 31);
		const codes = ['KeyA', 'KeyB', 'KeyC', 'ShiftLeft', 'Space', ''];
		let t = 0;
		for (let i = 0; i < 5000; i++) {
			t += rand() * 50 - 5; // occasionally goes backwards
			const c = codes[Math.floor(rand() * codes.length)];
			const p = rand();
			if (p < 0.45) r.keydown(k(c, c, t, { repeat: rand() < 0.1 }));
			else if (p < 0.9) r.keyup(k(c, c, t));
			else if (p < 0.95) r.blur(t);
			else r.compositionStart(t);
		}
		expect(validateSession(session(r))).toEqual([]);
	});
});

describe('shared fixtures', () => {
	const dir = fileURLToPath(new URL('../../../../tests/fixtures/sessions', import.meta.url));
	const load = (kind: string, f: string) => JSON.parse(readFileSync(join(dir, kind, f), 'utf8'));
	for (const kind of ['valid', 'invalid', 'strict_only'] as const) {
		for (const f of readdirSync(join(dir, kind)).filter((f) => f.endsWith('.json'))) {
			it(`${kind}/${f}`, () => {
				const d = load(kind, f);
				const strict = validateSession(d);
				const loose = validateSession(d, { strictPairing: false });
				if (kind === 'valid') expect([strict, loose]).toEqual([[], []]);
				if (kind === 'invalid') expect(loose.length).toBeGreaterThan(0);
				if (kind === 'strict_only') {
					expect(strict.length).toBeGreaterThan(0);
					expect(loose).toEqual([]);
				}
			});
		}
	}
});

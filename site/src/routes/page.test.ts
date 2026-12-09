// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/svelte';
import Page from './+page.svelte';
import { presses, validateSession, type Session } from '$lib/capture';
import { FIXED_PROMPT } from '$lib/capture/prompts';
import Ajv2020 from 'ajv/dist/2020';
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';

// The shared spec's own JSON Schema: every session the page sends must pass it.
const specSchema = JSON.parse(
	readFileSync(resolve(process.cwd(), '../docs/specs/event-schema.json'), 'utf8')
);
const specValid = new Ajv2020({ strict: false }).compile(specSchema);
function expectSpecValid(s: unknown) {
	expect(validateSession(s)).toEqual([]);
	expect(specValid(s), JSON.stringify(specValid.errors)).toBe(true);
}

function codeFor(ch: string) {
	if (ch === ' ') return 'Space';
	if (/[a-z]/i.test(ch)) return 'Key' + ch.toUpperCase();
	return 'Unidentified';
}

let posted: Session[] = [];
let fetchMock: ReturnType<typeof vi.fn>;

beforeEach(() => {
	posted = [];
	localStorage.clear();
	localStorage.setItem('stylometry.userName', 'tester');
	fetchMock = vi.fn(async (url: string, init: RequestInit) => {
		if (String(url).endsWith('/sessions')) posted.push(JSON.parse(String(init.body)));
		return new Response(JSON.stringify({ stored: true }), { status: 201 });
	});
	vi.stubGlobal('fetch', fetchMock);
});

afterEach(() => {
	cleanup();
	vi.unstubAllGlobals();
});

async function setup() {
	render(Page);
	const area = (await screen.findByTestId('typing-area')) as HTMLTextAreaElement;
	await waitFor(() => expect(area.disabled).toBe(false));
	return area;
}

async function down(area: HTMLTextAreaElement, key: string, code = codeFor(key), extra = {}) {
	await fireEvent.keyDown(area, { key, code, ...extra });
}
async function up(area: HTMLTextAreaElement, key: string, code = codeFor(key)) {
	await fireEvent.keyUp(area, { key, code });
}
async function input(area: HTMLTextAreaElement, value: string) {
	await fireEvent.input(area, { target: { value } });
}

describe('typing page', () => {
	it('records the whole pangram with overlaps and posts it after the last key is released', async () => {
		const area = await setup();
		const text = FIXED_PROMPT.text;
		// Type with rollover: press the next key before releasing the current one.
		await down(area, text[0]);
		await input(area, text.slice(0, 1));
		for (let i = 1; i < text.length; i++) {
			await down(area, text[i]);
			await input(area, text.slice(0, i + 1));
			await up(area, text[i - 1]);
		}
		expect(posted).toHaveLength(0); // last key still held: not sent yet (v1 lost it)
		await up(area, text.at(-1)!);
		await waitFor(() => expect(posted).toHaveLength(1));

		const s = posted[0];
		expectSpecValid(s);
		expect(s.user_id).toBe('tester');
		expect(s.prompt).toBe(text);
		expect(s.meta.task).toMatchObject({ mode: 'fixed', text });
		expect(s.events).toHaveLength(text.length * 2);
		expect(s.meta.synthetic_up).toEqual([]);
		const ps = presses(s.events);
		expect(ps.map((p) => p.key).join('')).toBe(text);
		// Every press after the first overlaps the previous one.
		for (let i = 1; i < ps.length; i++) expect(ps[i].down).toBeLessThanOrEqual(ps[i - 1].up);
		expect(ps.every((p) => p.code !== '')).toBe(true);
		expect(ps[0].code).toBe('KeyT');
		expect(area.value).toBe(''); // reset for the next round
	});

	it('records typos, backspace and shift instead of blocking them', async () => {
		const area = await setup();
		const text = FIXED_PROMPT.text;
		await down(area, 'x');
		await input(area, 'x');
		await up(area, 'x');
		await down(area, 'Backspace', 'Backspace');
		await down(area, 'Backspace', 'Backspace', { repeat: true });
		await input(area, '');
		await up(area, 'Backspace', 'Backspace');
		await down(area, 'Shift', 'ShiftLeft');
		await up(area, 'Shift', 'ShiftLeft');
		for (let i = 0; i < text.length; i++) {
			await down(area, text[i]);
			await input(area, text.slice(0, i + 1));
			await up(area, text[i]);
		}
		await waitFor(() => expect(posted).toHaveLength(1));
		const s = posted[0];
		expectSpecValid(s);
		expect(s.events.slice(0, 6).map((e) => `${e.type}:${e.code}`)).toEqual([
			'down:KeyX',
			'up:KeyX',
			'down:Backspace',
			'up:Backspace',
			'down:ShiftLeft',
			'up:ShiftLeft'
		]);
		expect(s.meta.marks.filter((m) => m.type === 'repeat')).toHaveLength(1);
	});

	it('blocks paste and notes it', async () => {
		const area = await setup();
		await fireEvent.paste(area, { clipboardData: { getData: () => 'pasted text' } });
		expect(await screen.findByTestId('status')).toHaveProperty(
			'textContent',
			expect.stringContaining('Pasting is turned off')
		);
	});

	it('free writing submits on Ctrl+Enter only after every key is up', async () => {
		const area = await setup();
		await fireEvent.click(screen.getByRole('tab', { name: 'Free writing' }));
		const words = 'this is free text that goes on for a while. '.repeat(4);
		for (let i = 0; i < words.length; i++) {
			await down(area, words[i]);
			await input(area, words.slice(0, i + 1));
			await up(area, words[i]);
		}
		await down(area, 'Control', 'ControlLeft');
		await down(area, 'Enter', 'Enter', { ctrlKey: true });
		await up(area, 'Enter', 'Enter');
		expect(posted).toHaveLength(0);
		await up(area, 'Control', 'ControlLeft');
		await waitFor(() => expect(posted).toHaveLength(1));
		const s = posted[0];
		expectSpecValid(s);
		expect(s.prompt).toBeNull();
		expect(s.meta.task!.mode).toBe('free');
		expect(s.meta.task!.text).toBe(words);
		expect(s.events.at(-1)).toMatchObject({ type: 'up', code: 'ControlLeft' });
	});

	it('keeps a session on the device when the upload fails, then retries', async () => {
		fetchMock.mockImplementation(async () => new Response('down', { status: 503 }));
		const area = await setup();
		const text = FIXED_PROMPT.text;
		for (let i = 0; i < text.length; i++) {
			await down(area, text[i]);
			await input(area, text.slice(0, i + 1));
			await up(area, text[i]);
		}
		await waitFor(() => expect(JSON.parse(localStorage.getItem('stylometry.pendingSessions')!)).toHaveLength(1));
		fetchMock.mockImplementation(async (url: string, init: RequestInit) => {
			posted.push(JSON.parse(String(init.body)));
			return new Response('{}', { status: 201 });
		});
		await fireEvent.click(screen.getByRole('button', { name: 'Retry upload' }));
		await waitFor(() => expect(posted).toHaveLength(1));
		expect(JSON.parse(localStorage.getItem('stylometry.pendingSessions')!)).toHaveLength(0);
	});
});

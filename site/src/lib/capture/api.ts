import type { Session } from './types';

export const API_BASE_URL: string =
	(import.meta.env.VITE_API_BASE_URL as string | undefined) ?? 'http://localhost:8000';

const QUEUE_KEY = 'stylometry.pendingSessions';

export async function postSession(session: Session, base = API_BASE_URL): Promise<void> {
	const res = await fetch(`${base}/sessions`, {
		method: 'POST',
		headers: { 'Content-Type': 'application/json' },
		body: JSON.stringify(session)
	});
	if (!res.ok) {
		let detail = res.statusText;
		try {
			const body = await res.json();
			detail = typeof body.detail === 'string' ? body.detail : JSON.stringify(body.detail);
		} catch {
			// keep statusText
		}
		throw new Error(`Upload failed (${res.status}): ${detail}`);
	}
}

export async function inferSession(session: Session, base = API_BASE_URL) {
	const res = await fetch(`${base}/inference/session`, {
		method: 'POST',
		headers: { 'Content-Type': 'application/json' },
		body: JSON.stringify(session)
	});
	if (!res.ok) throw new Error(`Inference failed (${res.status}): ${res.statusText}`);
	return res.json();
}

/** Sessions that could not be uploaded are kept in localStorage and retried later. */
export function loadQueue(): Session[] {
	try {
		return JSON.parse(localStorage.getItem(QUEUE_KEY) ?? '[]');
	} catch {
		return [];
	}
}

export function saveQueue(q: Session[]) {
	localStorage.setItem(QUEUE_KEY, JSON.stringify(q));
}

/** Try to upload every queued session. Returns how many are still pending. */
export async function flushQueue(base = API_BASE_URL): Promise<number> {
	const q = loadQueue();
	const left: Session[] = [];
	for (const s of q) {
		try {
			await postSession(s, base);
		} catch {
			left.push(s);
		}
	}
	saveQueue(left);
	return left.length;
}

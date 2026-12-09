/**
 * Pick the best timestamp for an event.
 *
 * event.timeStamp is when the browser created the event, on the same clock as
 * performance.now() in all current browsers. It does not include the delay before our
 * handler runs, so it is more accurate than calling performance.now() in the handler.
 * Very old browsers used Unix ms or 0; in that case we fall back to the handler time.
 */
export function eventTime(timeStamp: number | undefined, handlerNow: number): number {
	if (
		typeof timeStamp === 'number' &&
		Number.isFinite(timeStamp) &&
		timeStamp > 0 &&
		// Not epoch based and not in the future of the handler.
		timeStamp <= handlerNow + 1
	) {
		return round3(timeStamp);
	}
	return round3(handlerNow);
}

/** Round to microseconds; removes float noise like 56680.09999999963. */
export function round3(x: number): number {
	return Math.round(x * 1000) / 1000;
}

/** Smallest positive step seen on a clock, sampled for a few ms. */
export function estimateResolution(now: () => number, budgetMs = 5): number | undefined {
	const start = now();
	let prev = start;
	let best = Infinity;
	let iters = 0;
	while (now() - start < budgetMs && iters < 1_000_000) {
		const cur = now();
		const d = cur - prev;
		if (d > 0 && d < best) best = d;
		prev = cur;
		iters++;
	}
	return Number.isFinite(best) ? Math.round(best * 1e6) / 1e6 : undefined;
}

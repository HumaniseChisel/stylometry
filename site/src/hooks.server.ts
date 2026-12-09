import type { Handle } from '@sveltejs/kit';

// Cross-origin isolation lets browsers give event.timeStamp / performance.now()
// 5 µs resolution instead of 100 µs (Chrome) or 1 ms (Firefox). The API is reached
// with CORS fetches, which still work under require-corp.
export const handle: Handle = async ({ event, resolve }) => {
	const response = await resolve(event);
	response.headers.set('Cross-Origin-Opener-Policy', 'same-origin');
	response.headers.set('Cross-Origin-Embedder-Policy', 'require-corp');
	return response;
};

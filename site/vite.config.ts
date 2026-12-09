import { sveltekit } from '@sveltejs/kit/vite';
import { svelteTesting } from '@testing-library/svelte/vite';
import { defineConfig } from 'vitest/config';
import tailwindcss from '@tailwindcss/vite';

// Cross-origin isolation lets browsers give performance.now()/event.timeStamp
// 5 µs resolution instead of 100 µs (Chrome) or 1 ms (Firefox).
const isolation = {
	'Cross-Origin-Opener-Policy': 'same-origin',
	'Cross-Origin-Embedder-Policy': 'require-corp'
};

export default defineConfig({
	plugins: [tailwindcss(), sveltekit(), svelteTesting()],
	server: {
		allowedHosts: ['dc9dc88930aa.ngrok-free.app'],
		headers: isolation
	},
	preview: { headers: isolation },
	test: {
		include: ['src/**/*.test.ts']
	}
});

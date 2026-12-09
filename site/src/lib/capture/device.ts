import type { DeviceInfo } from './types';
import { estimateResolution } from './time';

const LAYOUT_PROBE = ['KeyQ', 'KeyW', 'KeyA', 'KeyY', 'KeyZ', 'KeyM', 'Semicolon', 'Quote'];

/** Collect what we can about the typing setup. Browser only. */
export async function collectDevice(): Promise<DeviceInfo> {
	const nav = navigator as Navigator & {
		userAgentData?: { platform?: string };
		keyboard?: { getLayoutMap?: () => Promise<Map<string, string>> };
	};
	const d: DeviceInfo = {
		user_agent: nav.userAgent,
		platform: nav.userAgentData?.platform || nav.platform,
		language: nav.language,
		touch: (nav.maxTouchPoints ?? 0) > 0,
		coarse_pointer: typeof matchMedia === 'function' && matchMedia('(pointer: coarse)').matches,
		cross_origin_isolated: globalThis.crossOriginIsolated === true,
		timer_resolution_ms: estimateResolution(() => performance.now()),
		screen: { width: screen.width, height: screen.height, dpr: devicePixelRatio }
	};
	try {
		const map = await nav.keyboard?.getLayoutMap?.();
		if (map) {
			const sample: Record<string, string> = {};
			for (const k of LAYOUT_PROBE) {
				const v = map.get(k);
				if (v !== undefined) sample[k] = v;
			}
			d.layout_sample = sample;
		}
	} catch {
		// Not allowed in iframes / not supported: fine.
	}
	return d;
}

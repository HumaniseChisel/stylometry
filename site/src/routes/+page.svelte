<script lang="ts">
	import { onMount } from 'svelte';
	import { KeystrokeRecorder, presses, validateSession, type Session, type TaskMode } from '$lib/capture';
	import { collectDevice } from '$lib/capture/device';
	import { API_BASE_URL, flushQueue, inferSession, loadQueue, postSession, saveQueue } from '$lib/capture/api';
	import { COPY_PROMPTS, FIXED_PROMPT, FREE_PROMPTS, pick, type Prompt } from '$lib/capture/prompts';
	import type { DeviceInfo } from '$lib/capture/types';

	const FREE_MIN_CHARS = 150;
	const NAME_KEY = 'stylometry.userName';
	const COUNT_KEY = 'stylometry.submittedCount';

	const recorder = new KeystrokeRecorder();
	// Bumped on every recorded event so the UI re-reads the recorder.
	let version = $state(0);

	let userName = $state('');
	let mode = $state<TaskMode>('fixed');
	let prompt = $state<Prompt>(FIXED_PROMPT);
	let text = $state('');
	let device: DeviceInfo | undefined;

	let submitWhenReleased = false;
	let isSubmitting = $state(false);
	let submittedCount = $state(0);
	let pendingCount = $state(0);
	let status = $state<{ type: 'success' | 'error' | 'info'; message: string } | null>(null);
	let isLogExpanded = $state(false);
	let lastSession = $state<Session | null>(null);

	type InferenceResult = { predicted_user: string; confidence: number; num_keystrokes: number };
	let inferenceResult = $state<InferenceResult | null>(null);
	let inferenceError = $state<string | null>(null);
	let isInferring = $state(false);

	let textAreaRef: HTMLTextAreaElement;

	const nameOk = $derived(userName.trim() !== '');
	const copyMode = $derived(mode !== 'free');
	const target = $derived(copyMode ? prompt.text : '');
	const isComplete = $derived(copyMode ? text === target : text.trim().length >= FREE_MIN_CHARS);

	// Character-by-character comparison for the copy prompt.
	const promptChars = $derived(
		[...target].map((ch, i) => ({
			ch,
			state: i >= text.length ? 'todo' : text[i] === ch ? 'ok' : 'bad'
		}))
	);

	const recentPresses = $derived.by(() => {
		version;
		const ps = presses(
			recorder.events,
			recorder.events.map((_, i) => i).filter((i) => recorder.isSynthetic(i))
		);
		return ps
			.map((p, i) => ({
				...p,
				// Press-to-press and release-to-press gaps; negative means the keys overlapped.
				dd: i > 0 ? p.down - ps[i - 1].down : NaN,
				ud: i > 0 ? p.down - ps[i - 1].up : NaN
			}))
			.slice(-40)
			.reverse();
	});
	const eventCount = $derived.by(() => {
		version;
		return recorder.events.length;
	});

	onMount(() => {
		userName = localStorage.getItem(NAME_KEY) ?? '';
		submittedCount = Number(localStorage.getItem(COUNT_KEY) ?? 0);
		pendingCount = loadQueue().length;
		collectDevice().then((d) => (device = d));
		if (pendingCount > 0) retryPending();

		const onVisibility = (e: Event) => {
			if (document.visibilityState === 'hidden') {
				recorder.hidden(e.timeStamp);
				version++;
			}
		};
		const onWindowBlur = (e: FocusEvent) => {
			recorder.blur(e.timeStamp);
			version++;
		};
		document.addEventListener('visibilitychange', onVisibility);
		window.addEventListener('blur', onWindowBlur);
		return () => {
			document.removeEventListener('visibilitychange', onVisibility);
			window.removeEventListener('blur', onWindowBlur);
		};
	});

	$effect(() => {
		localStorage.setItem(NAME_KEY, userName);
	});

	function setMode(m: TaskMode) {
		mode = m;
		prompt = m === 'fixed' ? FIXED_PROMPT : m === 'copy' ? pick(COPY_PROMPTS, prompt) : pick(FREE_PROMPTS, prompt);
		reset();
	}

	function handleKeyDown(event: KeyboardEvent) {
		recorder.keydown(event);
		version++;
		const submitCombo = event.key === 'Enter' && (event.metaKey || event.ctrlKey);
		if (copyMode && event.key === 'Enter') {
			// No new lines in copy mode; Enter submits once the text matches.
			event.preventDefault();
			if (isComplete) submitWhenReleased = true;
		} else if (submitCombo) {
			event.preventDefault();
			if (isComplete) submitWhenReleased = true;
		}
	}

	function handleKeyUp(event: KeyboardEvent) {
		recorder.keyup(event);
		version++;
		// Copy modes finish by themselves once the text matches and every key is up,
		// so the last key's release is part of the session.
		if (recorder.heldCount === 0 && (submitWhenReleased || (copyMode && isComplete))) {
			submitWhenReleased = false;
			finish();
		}
	}

	function handleBlur(event: FocusEvent) {
		recorder.blur(event.timeStamp);
		version++;
	}

	function handleFocus(event: FocusEvent) {
		if (!recorder.isEmpty) recorder.mark('focus', event.timeStamp);
	}

	function handlePaste(event: ClipboardEvent) {
		// Pasted text has no keystrokes behind it, so it is not allowed here.
		event.preventDefault();
		recorder.mark('paste', event.timeStamp, { length: event.clipboardData?.getData('text').length ?? 0 });
		status = { type: 'info', message: 'Pasting is turned off here, please type the text.' };
	}

	function handleDrop(event: DragEvent) {
		event.preventDefault();
		recorder.mark('drop', event.timeStamp);
	}

	function handleBeforeInput(event: InputEvent) {
		if (event.inputType === 'insertReplacementText' || event.inputType === 'insertFromPaste') {
			// Spellcheck/autocorrect replacements change the text without keys.
			recorder.mark('autocorrect', event.timeStamp, { length: event.data?.length ?? 0 });
		}
	}

	function handlePointerDown(event: PointerEvent) {
		if (!recorder.isEmpty && document.activeElement === textAreaRef) recorder.mark('caret_move', event.timeStamp);
	}

	async function finish() {
		if (isSubmitting || recorder.isEmpty || !nameOk) return;
		isSubmitting = true;
		status = null;
		const session = recorder.toSession({
			session_id: crypto.randomUUID(),
			user_id: userName.trim(),
			device,
			prompt: copyMode ? prompt.text : null,
			task: copyMode ? { mode, prompt_id: prompt.id, text } : { mode, prompt_id: prompt.id, question: prompt.text, text },
			time_origin: performance.timeOrigin
		});
		const errs = validateSession(session);
		if (errs.length > 0) {
			// Should not happen; keep the data anyway so nothing is lost.
			console.warn('session failed validation', errs, session);
		}
		lastSession = session;
		try {
			await postSession(session);
			submittedCount += 1;
			localStorage.setItem(COUNT_KEY, String(submittedCount));
			status = { type: 'success', message: `Saved (${session.events.length} key events). Here's the next one.` };
		} catch (e) {
			const q = loadQueue();
			q.push(session);
			saveQueue(q);
			pendingCount = q.length;
			status = {
				type: 'error',
				message: `${e instanceof Error ? e.message : 'Upload failed'}. Kept on this device and will retry.`
			};
		} finally {
			isSubmitting = false;
			// Fixed mode repeats the same sentence; the others move on to a new one.
			if (mode === 'copy') prompt = pick(COPY_PROMPTS, prompt);
			if (mode === 'free') prompt = pick(FREE_PROMPTS, prompt);
			reset();
			setTimeout(() => textAreaRef?.focus(), 0);
		}
	}

	async function retryPending() {
		pendingCount = await flushQueue();
		if (pendingCount === 0 && status?.type === 'error') status = null;
	}

	function reset() {
		recorder.reset();
		text = '';
		submitWhenReleased = false;
		version++;
	}

	async function handleInference() {
		if (!lastSession || isInferring) return;
		isInferring = true;
		inferenceError = null;
		inferenceResult = null;
		try {
			inferenceResult = await inferSession(lastSession);
		} catch (e) {
			inferenceError = e instanceof Error ? e.message : 'Inference failed';
		} finally {
			isInferring = false;
		}
	}

	const fmt = (x: number) => (Number.isFinite(x) ? x.toFixed(1) : '–');
</script>

<div class="flex min-h-screen items-center justify-center p-4">
	<div class="w-full max-w-3xl space-y-6">
		<h1 class="text-center text-4xl font-bold">typometry</h1>

		<input
			id="username"
			type="text"
			bind:value={userName}
			disabled={isSubmitting}
			autocomplete="off"
			placeholder="Enter your name to unlock the test..."
			class="w-full rounded-lg border border-gray-300 px-4 py-2 focus:border-blue-500 focus:ring-2 focus:ring-blue-500 focus:outline-none"
		/>

		<div class="flex gap-2" role="tablist">
			{#each [['fixed', 'Same sentence'], ['copy', 'Copy sentences'], ['free', 'Free writing']] as [m, label] (m)}
				<button
					role="tab"
					aria-selected={mode === m}
					onclick={() => setMode(m as TaskMode)}
					class="rounded-lg border px-3 py-1 text-sm {mode === m
						? 'border-blue-600 bg-blue-600 text-white'
						: 'border-gray-300 bg-white hover:bg-gray-50'}">{label}</button
				>
			{/each}
		</div>

		<div class="rounded-lg border border-gray-300 bg-gray-50 p-4 select-none" data-testid="prompt">
			{#if copyMode}
				<p class="font-mono text-lg whitespace-pre-wrap">
					{#each promptChars as c, i (i)}<span
							class={c.state === 'ok' ? 'text-gray-400' : c.state === 'bad' ? 'bg-red-200 text-red-700' : ''}
							>{c.ch}</span
						>{/each}
				</p>
			{:else}
				<p class="text-lg">{prompt.text}</p>
				<p class="mt-1 text-sm text-gray-500">
					Write at least {FREE_MIN_CHARS} characters in your own words. Mistakes and corrections are fine.
				</p>
			{/if}
		</div>

		<div class="relative">
			<textarea
				bind:this={textAreaRef}
				bind:value={text}
				data-testid="typing-area"
				onkeydown={handleKeyDown}
				onkeyup={handleKeyUp}
				onblur={handleBlur}
				onfocus={handleFocus}
				onpaste={handlePaste}
				ondrop={handleDrop}
				onbeforeinput={handleBeforeInput}
				onpointerdown={handlePointerDown}
				oncompositionstart={(e) => recorder.compositionStart(e.timeStamp)}
				oncompositionend={(e) => recorder.compositionEnd(e.data ?? '', e.timeStamp)}
				disabled={!nameOk || isSubmitting}
				spellcheck="false"
				autocomplete="off"
				autocapitalize="off"
				placeholder={!nameOk
					? 'Please enter your name above first.'
					: copyMode
						? 'Type the text shown above. Typos and backspace are fine.'
						: 'Start typing...'}
				class="w-full resize-none rounded-lg border p-4 font-mono text-lg transition-all focus:outline-none
        {!nameOk || isSubmitting
					? 'cursor-not-allowed border-gray-200 bg-gray-100 text-gray-400'
					: 'border-gray-300 bg-white text-black focus:border-blue-500 focus:ring-2 focus:ring-blue-500'}
        {isComplete ? 'border-green-500 focus:border-green-500 focus:ring-green-500' : ''}"
				rows={copyMode ? 3 : 8}
			></textarea>

			{#if isSubmitting}
				<div class="absolute inset-0 flex items-center justify-center rounded-lg bg-white/50 backdrop-blur-sm">
					<span class="animate-pulse font-semibold text-blue-600">Saving...</span>
				</div>
			{/if}
		</div>

		<div class="flex items-center justify-between gap-3">
			<p class="text-sm text-gray-500" data-testid="counts">
				{submittedCount} saved{#if pendingCount > 0}, {pendingCount} waiting to upload{/if}
				{#if !copyMode}· {text.trim().length}/{FREE_MIN_CHARS}{/if}
			</p>
			<div class="flex gap-3">
				{#if pendingCount > 0}
					<button
						onclick={retryPending}
						class="rounded-lg border border-gray-300 px-4 py-2 font-semibold hover:bg-gray-50">Retry upload</button
					>
				{/if}
				{#if !copyMode}
					<button
						onclick={finish}
						disabled={!isComplete || isSubmitting}
						title="Ctrl/Cmd + Enter"
						class="rounded-lg bg-green-600 px-6 py-2 font-semibold text-white transition-colors hover:bg-green-700 disabled:cursor-not-allowed disabled:opacity-50"
					>
						{isSubmitting ? 'Submitting...' : 'Submit'}
					</button>
				{/if}
				<button
					onclick={handleInference}
					disabled={!lastSession || isInferring || isSubmitting}
					class="rounded-lg bg-blue-600 px-6 py-2 font-semibold text-white transition-colors hover:bg-blue-700 disabled:cursor-not-allowed disabled:opacity-50"
				>
					{isInferring ? 'Inferring...' : 'Who typed my last one?'}
				</button>
				<button
					onclick={() => {
						reset();
						textAreaRef?.focus();
					}}
					disabled={eventCount === 0 || isSubmitting}
					class="rounded-lg bg-gray-600 px-6 py-2 font-semibold text-white transition-colors hover:bg-gray-700 disabled:cursor-not-allowed disabled:opacity-50"
				>
					Reset
				</button>
			</div>
		</div>

		{#if status}
			<div
				data-testid="status"
				class="rounded-lg border p-4 text-center font-medium {status.type === 'success'
					? 'border-green-300 bg-green-100 text-green-800'
					: status.type === 'error'
						? 'border-red-300 bg-red-100 text-red-800'
						: 'border-gray-300 bg-gray-100 text-gray-800'}"
			>
				{status.message}
			</div>
		{/if}

		<p class="text-xs text-gray-500">
			We record when each key goes down and up, and the text you submit, to train a model that recognises people by
			how they type. Sessions go to {API_BASE_URL}.
		</p>

		<div class="rounded-lg border border-gray-300 bg-gray-50 p-4">
			<button
				onclick={() => (isLogExpanded = !isLogExpanded)}
				class="flex w-full items-center justify-between text-lg font-semibold transition-colors hover:text-blue-600"
			>
				<span>Keystroke log ({eventCount} events)</span>
				<span class="text-2xl">{isLogExpanded ? '−' : '+'}</span>
			</button>
			{#if isLogExpanded}
				<div class="mt-2 max-h-64 overflow-y-auto rounded border border-gray-200 bg-white p-2 font-mono text-sm">
					{#if recentPresses.length === 0}
						<p class="text-gray-400">No keystrokes recorded yet...</p>
					{:else}
						<p class="pb-1 text-xs text-gray-500">
							Newest first. Gap = time since the previous key went up; negative means you pressed this key before
							letting go of the previous one.
						</p>
						{#each recentPresses as p (p.down + p.code)}
							<div class="border-b border-gray-100 py-1 last:border-b-0">
								<span class="font-semibold">{p.code}</span>
								<span class="text-gray-500">'{p.key}'</span>
								| hold <span class="text-blue-600">{fmt(p.hold)}ms</span>
								| gap <span class={p.ud < 0 ? 'text-orange-600' : 'text-green-600'}>{fmt(p.ud)}ms</span>
								| press-to-press <span class="text-gray-600">{fmt(p.dd)}ms</span>
								{#if p.synthetic}<span class="text-red-500">(release missed)</span>{/if}
							</div>
						{/each}
					{/if}
				</div>
			{/if}
		</div>

		{#if inferenceResult || inferenceError}
			<div class="rounded-lg border border-gray-300 bg-gray-50 p-4">
				<h3 class="mb-3 text-lg font-semibold">Inference result</h3>
				{#if inferenceError}
					<div class="rounded-lg border border-red-300 bg-red-100 p-4 text-red-800">{inferenceError}</div>
				{:else if inferenceResult}
					<div class="space-y-2 rounded border border-gray-200 bg-white p-4">
						<div class="flex justify-between">
							<span class="text-gray-700">Predicted user</span><span class="font-bold text-blue-600"
								>{inferenceResult.predicted_user}</span
							>
						</div>
						<div class="flex justify-between">
							<span class="text-gray-700">Confidence</span><span class="font-semibold text-green-600"
								>{(inferenceResult.confidence * 100).toFixed(2)}%</span
							>
						</div>
						<div class="flex justify-between">
							<span class="text-gray-700">Keystrokes analysed</span><span>{inferenceResult.num_keystrokes}</span>
						</div>
					</div>
				{/if}
			</div>
		{/if}
	</div>
</div>

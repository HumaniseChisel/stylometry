export interface Prompt {
	id: string;
	text: string;
}

/** The v1 sentence, kept so new data stays comparable with the 200 old samples. */
export const FIXED_PROMPT: Prompt = { id: 'pangram-1', text: 'the quick brown fox jumps over the lazy dog' };

/** Sentences to copy. Plain lowercase-friendly prose with ordinary punctuation. */
export const COPY_PROMPTS: Prompt[] = [
	'She kept the old map folded inside her winter coat.',
	'We missed the last train, so we walked home under the bridge.',
	'The library closes early on Fridays during the summer.',
	'Please send me the final numbers before the meeting starts.',
	'He fixed the bike with a spoon, some tape, and a lot of patience.',
	'Our neighbours grow tomatoes, peppers, and far too much zucchini.',
	'A quiet morning is the best time to think about hard problems.',
	'The recipe calls for two eggs, a cup of flour, and some milk.',
	'I left my phone in the taxi and only noticed an hour later.',
	'They painted the kitchen yellow because it felt warmer that way.',
	'Every good experiment starts with a question that can be wrong.',
	'The river was high after three days of heavy rain.',
	'You can borrow my umbrella if you bring it back tomorrow.',
	'My grandmother still writes letters by hand every Sunday.',
	'The new update moved every button I had finally learned.',
	'Jazz drifted out of the open window across the empty square.',
	'Keep the receipt in case the jacket does not fit.',
	'The puzzle had one missing piece, which the dog had eaten.',
	'Bring water, snacks, and a warm layer for the hike.',
	'Exactly six quiet zebras jogged past the wax museum.',
	'If the build fails again, check the logs before you restart it.',
	'The coffee shop on the corner makes the best croissants in town.',
	'Visitors must sign in at the front desk before going upstairs.',
	'We watched the storm roll in from the top of the hill.'
].map((text, i) => ({ id: `copy-${String(i + 1).padStart(2, '0')}`, text }));

/** Questions for free writing. Answers are typed in the user's own words. */
export const FREE_PROMPTS: Prompt[] = [
	'Describe what you did yesterday, from morning to night.',
	'What is a place you would like to visit, and why?',
	'Explain how to make your favourite meal.',
	'Describe the room you are sitting in right now.',
	'What is something you learned recently?',
	'Tell a short story about a time something went wrong but turned out fine.',
	'What would your perfect weekend look like?',
	'Describe a book, film or show you liked and what made it good.',
	'What is a small habit that makes your day better?',
	'Explain your job or your studies to someone who knows nothing about it.'
].map((text, i) => ({ id: `free-${String(i + 1).padStart(2, '0')}`, text }));

export function pick<T>(xs: T[], avoid?: T): T {
	if (xs.length <= 1) return xs[0];
	let x = xs[Math.floor(Math.random() * xs.length)];
	while (x === avoid) x = xs[Math.floor(Math.random() * xs.length)];
	return x;
}

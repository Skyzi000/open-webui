import { getUsageTokenCount } from '$lib/utils';

export type ContextBreakdown = { system: number; tools: number; summary: number };

type ContextMessage = {
	content?: unknown;
	output?: unknown[];
	tool_calls?: unknown;
	files?: unknown[];
	usage?: Record<string, unknown>;
	info?: { usage?: Record<string, unknown> };
	id?: string;
	contextSummary?: string | null;
	context_summary?: string | null;
	contextSummaryReplyId?: string | null;
	error?: unknown;
	contextBreakdown?: ContextBreakdown;
};

type CheckpointItem = { type?: string; status?: string; call_id?: string; summary?: string };

export const estimateTokens = (value: unknown): number => {
	if (value === null || value === undefined || value === '') return 0;
	if (typeof value !== 'string') {
		try {
			value = JSON.stringify(value);
		} catch {
			value = String(value);
		}
	}
	return Math.max(1, Math.floor(String(value).length / 4));
};

// Not counted: our own bookkeeping, plus reasoning ciphertext whose length says nothing about its tokens.
const OUTPUT_METADATA_KEYS = new Set([
	'encrypted_content',
	'id',
	'original_arguments',
	'display_labels',
	'tool_id',
	'tool_type',
	'started_at',
	'ended_at',
	'duration'
]);

const estimateOutputTokens = (output: unknown[]): number =>
	estimateTokens(
		output.map((item) =>
			item && typeof item === 'object'
				? Object.fromEntries(Object.entries(item).filter(([key]) => !OUTPUT_METADATA_KEYS.has(key)))
				: item
		)
	);

export const estimateMessagesTokens = (messages: ContextMessage[]): number =>
	messages.reduce((total, message) => {
		// Structured output already includes the assistant text and tool calls.
		let next = total + 4;
		next += message.output?.length
			? estimateOutputTokens(message.output)
			: estimateTokens(message.content) + estimateTokens(message.tool_calls);
		if (message.files?.length) {
			next += estimateTokens(
				JSON.stringify(message.files).replace(/data:[\w/+.;=%-]*;base64,[A-Za-z0-9+/=]*/g, '')
			);
		}
		return next;
	}, 0);

// Usage objects survive message copies between streaming events. Weak keys let old
// checkpoints disappear when a new usage snapshot or chat replaces them.
const usageCheckpoints = new WeakMap<object, number>();

export const captureUsageCheckpoint = (message: ContextMessage): void => {
	const usage = message.usage ?? message.info?.usage;
	// Tool results that end the reply came back after the report.
	const output = [...(message.output ?? [])] as { type?: string }[];
	while (output.at(-1)?.type === 'function_call_output') output.pop();
	if (usage) usageCheckpoints.set(usage, estimateMessagesTokens([{ ...message, output }]));
};

export const estimateUsageGrowth = (message: ContextMessage): number => {
	const usage = message.usage ?? message.info?.usage;
	if (!usage) return 0;
	const tokens = estimateMessagesTokens([message]);
	if (!usageCheckpoints.has(usage)) {
		// shortcut: loaded chats anchor here; persist checkpoints if reloads must retain in-flight estimates.
		captureUsageCheckpoint(message);
	}
	return Math.max(0, tokens - usageCheckpoints.get(usage)!);
};

const getContextSummary = (message: ContextMessage): string | null => {
	const value = message.contextSummary ?? message.context_summary;
	return typeof value === 'string' && value.trim() ? value : null;
};

const withoutUsage = (message: ContextMessage): ContextMessage => ({
	...message,
	usage: undefined,
	info: message.info && { ...message.info, usage: undefined }
});

const applyLatestSummaryCheckpoint = (messages: ContextMessage[]): [ContextMessage[], string] => {
	for (let idx = messages.length - 1; idx >= 0; idx -= 1) {
		const message = messages[idx];
		const summary = getContextSummary(message);
		if (summary) {
			const [[trimmedMessage]] = applyLatestSummaryCheckpoint([
				{ ...message, contextSummary: null, context_summary: null }
			]);
			// Replies counted before the summary still carry the replaced history's usage.
			messages = [trimmedMessage, ...messages.slice(idx + 1)];
			idx = Math.max(
				0,
				messages.findIndex((entry) => entry.id === message.contextSummaryReplyId)
			);
			return [
				messages.map((entry, position) => (position <= idx ? withoutUsage(entry) : entry)),
				summary
			];
		}

		const output = (message.output ?? []) as CheckpointItem[];
		const marker = output
			.filter((item) => item.type === 'open_webui:context_compaction' && item.summary)
			.at(-1);
		if (!marker?.summary) continue;

		for (let cutIdx = idx; cutIdx >= 0; cutIdx -= 1) {
			const cutOutput = (messages[cutIdx].output ?? []) as CheckpointItem[];
			let start = cutOutput.findIndex(
				(item) => item.type === 'function_call' && item.call_id === marker.call_id
			);
			if (start === -1) {
				if (cutIdx < idx && getContextSummary(messages[cutIdx])) break;
				continue;
			}
			while (start && cutOutput[start - 1].type !== 'function_call_output') start -= 1;

			// No model call answered after the compaction, so the usage up to it predates it.
			const answered =
				!message.error &&
				output
					.slice(output.indexOf(marker) + 1)
					.some((item) => item.type !== 'reasoning' && item.status === 'completed');
			const usableMessages = answered
				? messages
				: messages.map((entry, position) => (position <= idx ? withoutUsage(entry) : entry));
			return [
				[
					...usableMessages.slice(Math.max(0, cutIdx - 1), cutIdx),
					{
						...usableMessages[cutIdx],
						output: cutOutput
							.slice(start)
							.filter((item) => item.type !== 'open_webui:context_compaction')
					},
					...usableMessages.slice(cutIdx + 1)
				],
				marker.summary
			];
		}
	}
	return [messages, ''];
};

export const estimateRequestTokens = (messages: ContextMessage[], system: string): number => {
	const [sentMessages, summary] = applyLatestSummaryCheckpoint(messages);
	// Growth is measured against the untrimmed reply.
	const savedMessages = messages.slice(messages.length - sentMessages.length);
	for (let idx = sentMessages.length - 1; idx >= 0; idx -= 1) {
		const usageTokens = getUsageTokenCount(
			sentMessages[idx].usage ?? sentMessages[idx].info?.usage
		);
		if (usageTokens) {
			return (
				usageTokens +
				estimateUsageGrowth(savedMessages[idx]) +
				estimateMessagesTokens(sentMessages.slice(idx + 1))
			);
		}
	}
	return estimateTokens(system) + estimateTokens(summary) + estimateMessagesTokens(sentMessages);
};

export const getContextBreakdown = (messages: ContextMessage[], total: number) => {
	const parts = messages.findLast((message) => message.contextBreakdown)?.contextBreakdown;
	if (!parts) return null;
	// The parts are chars/4 estimates while the total is usually measured, so split the total by
	// each part's estimated share instead of subtracting estimates from it.
	const [sentMessages, contextSummary] = applyLatestSummaryCheckpoint(messages);
	const conversation = estimateMessagesTokens(sentMessages);
	const summaryTokens = estimateTokens(contextSummary) || parts.summary;
	const scale = total / (parts.system + parts.tools + summaryTokens + conversation || 1);
	const system = Math.round(parts.system * scale);
	const tools = Math.round(parts.tools * scale);
	const summary = Math.round(summaryTokens * scale);
	return { system, tools, summary, conversation: Math.max(0, total - system - tools - summary) };
};

export type ContextUsageSnapshot = {
	tokens: number;
	threshold: number | null;
	soft_threshold: number | null;
	source: 'estimated' | 'usage';
	breakdown?: unknown;
};

export type ContextUsageLiveState = 'prefetching' | 'ready' | 'compacting' | 'failed';

export type ContextUsageRingState = 'red' | 'amber' | 'blue' | 'green' | 'normal';

export const isContextUsageSnapshot = (value: unknown): value is ContextUsageSnapshot =>
	typeof value === 'object' &&
	value !== null &&
	typeof (value as ContextUsageSnapshot).tokens === 'number' &&
	Number.isFinite((value as ContextUsageSnapshot).tokens) &&
	((value as ContextUsageSnapshot).threshold === null ||
		typeof (value as ContextUsageSnapshot).threshold === 'number') &&
	((value as ContextUsageSnapshot).soft_threshold === null ||
		typeof (value as ContextUsageSnapshot).soft_threshold === 'number') &&
	(typeof (value as ContextUsageSnapshot).source === 'undefined' ||
		(value as ContextUsageSnapshot).source === 'estimated' ||
		(value as ContextUsageSnapshot).source === 'usage');

export type BranchContextUsage = {
	snapshot: ContextUsageSnapshot;
	messageId: string;
};

type BranchMessage = {
	parentId?: string | null;
	context_usage?: unknown;
};

export const resolveBranchContextUsage = (
	messages: Record<string, BranchMessage> | null | undefined,
	currentId: string | null | undefined
): BranchContextUsage | null => {
	let currentIdWalker: string | null = currentId ?? null;
	while (typeof currentIdWalker === 'string' && currentIdWalker !== '') {
		const message = messages?.[currentIdWalker];
		if (!message) {
			break;
		}
		if (isContextUsageSnapshot(message.context_usage)) {
			return { snapshot: message.context_usage, messageId: currentIdWalker };
		}
		currentIdWalker = message.parentId ?? null;
	}
	return null;
};

export const resolveBranchContextLiveState = (
	messages: Record<string, BranchMessage> | null | undefined,
	currentId: string | null | undefined,
	liveStates: Record<string, ContextUsageLiveState> | null | undefined,
	snapshotOwnerId: string | null | undefined
): ContextUsageLiveState | null => {
	if (!snapshotOwnerId) {
		return null;
	}
	let currentIdWalker: string | null = currentId ?? null;
	while (typeof currentIdWalker === 'string' && currentIdWalker !== '') {
		const state = liveStates?.[currentIdWalker];
		if (state) {
			return state;
		}
		if (currentIdWalker === snapshotOwnerId) {
			return null;
		}
		currentIdWalker = messages?.[currentIdWalker]?.parentId ?? null;
	}
	return null;
};

export const contextUsagePercent = (
	snapshot: ContextUsageSnapshot | null | undefined
): number | null => {
	const threshold = Number(snapshot?.threshold);
	if (!snapshot || !Number.isFinite(threshold) || threshold <= 0) {
		return null;
	}
	return Math.max(0, Math.round((snapshot.tokens / threshold) * 100));
};

export const contextRingState = (
	snapshot: ContextUsageSnapshot | null | undefined,
	liveState: ContextUsageLiveState | null | undefined,
	contextCompactionEnabled: boolean
): ContextUsageRingState | null => {
	if (!contextCompactionEnabled) {
		return null;
	}
	const threshold = Number(snapshot?.threshold);
	if (!snapshot || !Number.isFinite(threshold) || threshold <= 0) {
		return null;
	}
	if (liveState === 'failed') {
		return 'red';
	}
	if (snapshot.tokens > threshold || liveState === 'compacting') {
		return 'amber';
	}
	if (liveState === 'prefetching') {
		return 'blue';
	}
	if (liveState === 'ready') {
		return 'green';
	}
	return 'normal';
};

type CompactionStatus = {
	action?: unknown;
	description?: unknown;
	done?: unknown;
	error?: unknown;
	phase?: unknown;
	summary?: unknown;
	context_usage?: unknown;
};

const isCompactionStatus = (value: unknown): value is CompactionStatus =>
	typeof value === 'object' &&
	value !== null &&
	(value as CompactionStatus).action === 'context_compaction';

export const markContextSummaryReady = (
	liveStates: Record<string, ContextUsageLiveState>,
	readySummaries: Record<string, string>,
	messageId: string,
	summary: unknown,
	messages: Record<string, { parentId?: string | null }>
): void => {
	// A new summary becomes its branch's latest checkpoint, so one prepared earlier on that branch is never used.
	for (let id = messages[messageId]?.parentId; id; id = messages[id]?.parentId) {
		if (liveStates[id] === 'ready') {
			delete liveStates[id];
			delete readySummaries[id];
		}
	}
	liveStates[messageId] = 'ready';
	if (typeof summary === 'string') {
		readySummaries[messageId] = summary;
	}
};

export const applyContextCompactionEvent = (
	liveStates: Record<string, ContextUsageLiveState>,
	readySummaries: Record<string, string>,
	status: unknown,
	messageId: string,
	messages: Record<string, { parentId?: string | null }> = {}
): void => {
	if (!isCompactionStatus(status)) {
		return;
	}
	if (status.description === undefined) {
		// Only a freshly accepted send estimate retires a stale blocking
		// failure; a measured usage value keeps the failure on screen.
		if (
			liveStates[messageId] === 'failed' &&
			isContextUsageSnapshot(status.context_usage) &&
			status.context_usage.source === 'estimated'
		) {
			delete liveStates[messageId];
		}
		return;
	}
	if (status.phase === 'prefetch') {
		if (liveStates[messageId] === 'failed' || liveStates[messageId] === 'compacting') {
			// Background prefetch must not visually override blocking compaction.
			if (status.done && typeof status.summary === 'string') {
				readySummaries[messageId] = status.summary;
			}
			return;
		}
		if (status.done) {
			if (status.error) {
				// A failed prefetch stops generation without failing the chat.
				delete liveStates[messageId];
			} else {
				markContextSummaryReady(liveStates, readySummaries, messageId, status.summary, messages);
			}
		} else {
			liveStates[messageId] = 'prefetching';
		}
	} else if (status.done) {
		if (status.error) {
			liveStates[messageId] = 'failed';
		} else {
			delete liveStates[messageId];
		}
	} else {
		liveStates[messageId] = 'compacting';
	}
};

type SummaryMessage = {
	contextSummary?: string;
	output?: { id?: string; contextSummary?: string }[];
};

export const applyContextSummary = (
	messages: Record<string, SummaryMessage>,
	messageId: string,
	status: { summary?: unknown; message_id?: string; output_item_id?: string }
): boolean => {
	if (typeof status?.summary !== 'string') {
		return false;
	}
	let applied = false;
	const summaryTarget = status.message_id ? messages[status.message_id] : undefined;
	if (summaryTarget) {
		summaryTarget.contextSummary = status.summary;
		applied = true;
	}
	const reply = status.output_item_id ? messages[messageId] : undefined;
	const carrier = reply?.output?.find((item) => item?.id === status.output_item_id);
	if (reply?.output && carrier) {
		carrier.contextSummary = status.summary;
		reply.output = [...reply.output];
		applied = true;
	}
	return applied;
};

export const directContextSummary = (
	message: Record<string, unknown> | null | undefined
): string | null => {
	const value = message?.contextSummary ?? message?.context_summary;
	return typeof value === 'string' && value.trim() ? value : null;
};

type SendContextBreakdown = {
	system: number;
	tools: number;
	summary: number;
	conversation: number;
};

export const scaleContextBreakdown = (parts: unknown, total: number) => {
	const breakdown = parts as Partial<SendContextBreakdown> | null | undefined;
	if (!breakdown || typeof breakdown.conversation !== 'number') return null;
	const { system = 0, tools = 0, summary = 0, conversation } = breakdown;
	const scale = Math.min(1, total / (system + tools + summary + conversation || 1));
	const scaled = {
		system: Math.round(system * scale),
		tools: Math.round(tools * scale),
		summary: Math.round(summary * scale)
	};
	return {
		...scaled,
		conversation: Math.max(0, total - scaled.system - scaled.tools - scaled.summary)
	};
};

/**
 * Pi Cursor Provider Extension
 *
 * Routes Pi model requests through the Cursor Agent CLI (`agent`) so that any
 * active Cursor subscription can be used from inside Pi.
 *
 * Authentication is handled by the CLI itself — run `agent login` before using
 * this provider.
 *
 * Configuration env vars:
 *   CURSOR_AGENT_PATH   Path to the Cursor Agent CLI binary (default: "agent")
 */

import { mkdtemp, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import type {
    Api,
    AssistantMessage,
    AssistantMessageEventStream,
    Context,
    ImageContent,
    Model,
    OAuthCredentials,
    SimpleStreamOptions,
    TextContent,
} from "@earendil-works/pi-ai";
import { createAssistantMessageEventStream } from "@earendil-works/pi-ai";
import { type ExtensionAPI, type ExtensionContext, estimateTokens } from "@earendil-works/pi-coding-agent";
import { askQuestionsInPi, type CursorQuestionSet, formatAnswersMessage } from "./ask-question.js";
import {
    type CursorNativeLiveRun,
    disposeCursorNativeRun,
    endsWithCursorReplayResult,
    getCursorAgentPath,
    getCursorNativeQueuedEventCount,
    getPendingCursorNativeReplayId,
    getPendingCursorNativeRun,
    isCursorNativeReplayRunPending,
    peekCursorNativeQueuedEvent,
    startCursorNativeRun,
    takeCursorNativeQueuedEvent,
    waitForCursorNativeRunProgress,
} from "./cursor-process.js";
import {
    CURSOR_TURN_STATS_TYPE,
    autoRoutedModel,
    collectCacheStatus,
    formatCacheStatus,
    statsFromUsage,
    type CursorTurnStats,
} from "./status-line.js";
import { runAgentModels, STATIC_MODELS, toCursorId, toProviderModels } from "./models.js";
import {
    type CursorNativeToolDisplayItem,
    recordCursorNativeToolDisplay,
    registerCursorNativeToolDisplay,
    setCursorReplayRunPendingCheck,
} from "./native-tool-display.js";

// ---------------------------------------------------------------------------
// Prompt serialisation
// Serialises the Pi context into a single text prompt for the CLI.
// The first Cursor CLI invocation receives the full Pi context. Once we have
// a Cursor chat session id, later invocations resume that chat and only send
// the latest user prompt.
// ---------------------------------------------------------------------------

const CURSOR_SESSION_ENTRY_TYPE = "cursor-cli-session";
const CURSOR_CLI_PLACEHOLDER_API_KEY = "cursor-cli";
/** Prompts larger than this go to Cursor on stdin instead of as an argument (see ARG_MAX). */
const MAX_PROMPT_ARG_BYTES = 128 * 1024;

interface CursorSessionEntryData {
    cursorSessionId: string | null;
}

interface CursorSessionState {
    current: string | undefined;
    persisted: string | null;
    pending: string | null | undefined;
    estimatedContextTokens: number | undefined;
}

interface PromptTempFiles {
    dir: string | null;
    imageCount: number;
}

/**
 * Cursor authentication belongs to the CLI, so credentials stored by Pi are
 * never used. Pi gives stored credentials precedence over configured auth; an
 * old OAuth entry for this provider would otherwise hide every Cursor model.
 */
function createCursorCliOAuthCompatibility() {
    return {
        name: "Cursor CLI",
        async login(): Promise<OAuthCredentials> {
            throw new Error("Authenticate with Cursor using `agent login`");
        },
        async refreshToken(credentials: OAuthCredentials): Promise<OAuthCredentials> {
            return {
                ...credentials,
                expires: Number.MAX_SAFE_INTEGER,
            };
        },
        getApiKey(): string {
            return CURSOR_CLI_PLACEHOLDER_API_KEY;
        },
    };
}

const MIME_TYPE_TO_EXTENSION: Record<string, string> = {
    "image/png": "png",
    "image/jpeg": "jpg",
    "image/jpg": "jpg",
    "image/webp": "webp",
    "image/gif": "gif",
    "image/svg+xml": "svg",
    "image/bmp": "bmp",
    "image/tiff": "tiff",
};

const CHARS_PER_TOKEN_ESTIMATE = 4;

function stripDataUrlPrefix(data: string): string {
    return data.replace(/^data:[^;]+;base64,/, "").replace(/\s+/g, "");
}

function getImageExtension(mimeType: string): string {
    return MIME_TYPE_TO_EXTENSION[mimeType] ?? "bin";
}

function estimateTextTokens(text: string): number {
    if (!text) return 0;
    return Math.ceil(text.length / CHARS_PER_TOKEN_ESTIMATE);
}

function estimateContextTokens(context: Context): number {
    return (
        estimateTextTokens(context.systemPrompt ?? "") +
        context.messages.reduce((total, message) => total + estimateTokens(message), 0)
    );
}

function updateEstimatedUsage(output: AssistantMessage, inputTokens: number, outputTokens: number): void {
    output.usage.input = inputTokens;
    output.usage.output = outputTokens;
    output.usage.totalTokens = inputTokens + outputTokens;
}

async function ensurePromptTempDir(state: PromptTempFiles): Promise<string> {
    if (state.dir) return state.dir;
    state.dir = await mkdtemp(join(tmpdir(), "pi-cursor-cli-images-"));
    return state.dir;
}

async function cleanupPromptTempFiles(state: PromptTempFiles): Promise<void> {
    if (!state.dir) return;
    const dir = state.dir;
    state.dir = null;
    await rm(dir, { recursive: true, force: true });
}

async function imageBlockToPromptText(block: ImageContent, state: PromptTempFiles): Promise<string> {
    try {
        const dir = await ensurePromptTempDir(state);
        state.imageCount += 1;
        const extension = getImageExtension(block.mimeType);
        const path = join(dir, `image-${state.imageCount}.${extension}`);
        const data = stripDataUrlPrefix(block.data);
        await writeFile(path, Buffer.from(data, "base64"));
        return path;
    } catch (error) {
        const reason = error instanceof Error ? error.message : String(error);
        throw new Error(`Failed to save image (${block.mimeType}) to a temporary file for Cursor CLI: ${reason}`);
    }
}

async function contentBlockToText(block: TextContent | ImageContent, state: PromptTempFiles): Promise<string> {
    if (block.type === "text") return block.text;
    return imageBlockToPromptText(block, state);
}

async function serializeContentBlocks(blocks: (TextContent | ImageContent)[], state: PromptTempFiles): Promise<string> {
    const lines: string[] = [];
    for (const block of blocks) {
        lines.push(await contentBlockToText(block, state));
    }
    return lines.join("\n");
}

async function serializeMessageContent(
    content: string | (TextContent | ImageContent)[],
    state: PromptTempFiles,
): Promise<string> {
    if (typeof content === "string") return content;
    return serializeContentBlocks(content, state);
}

async function serializeContext(context: Context, state: PromptTempFiles): Promise<string> {
    const lines: string[] = [];

    if (context.systemPrompt) {
        lines.push(`[System]\n${context.systemPrompt}\n`);
    }

    for (const msg of context.messages) {
        if (msg.role === "user") {
            const text = await serializeMessageContent(msg.content, state);
            lines.push(`[User]\n${text}`);
        } else if (msg.role === "assistant") {
            const text = msg.content
                .filter((c): c is TextContent => c.type === "text")
                .map((c) => c.text)
                .join("\n");
            if (text.trim()) {
                lines.push(`[Assistant]\n${text}`);
            }
        } else if (msg.role === "toolResult") {
            const text = await serializeContentBlocks(msg.content, state);
            if (text.trim()) {
                lines.push(`[Tool result: ${msg.toolName}]\n${text}`);
            }
        }
    }

    return lines.join("\n\n");
}

async function serializeLatestUserPrompt(context: Context, state: PromptTempFiles): Promise<string> {
    for (let i = context.messages.length - 1; i >= 0; i -= 1) {
        const message = context.messages[i];
        if (message.role !== "user") continue;
        return serializeMessageContent(message.content, state);
    }
    return serializeContext(context, state);
}

function restoreCursorSessionId(ctx: ExtensionContext): string | undefined {
    let cursorSessionId: string | undefined;

    for (const entry of ctx.sessionManager.getBranch()) {
        if (entry.type !== "custom" || entry.customType !== CURSOR_SESSION_ENTRY_TYPE) {
            continue;
        }

        const data = entry.data as CursorSessionEntryData | undefined;
        const value = data?.cursorSessionId;
        cursorSessionId = typeof value === "string" && value.trim() ? value : undefined;
    }

    return cursorSessionId;
}

function persistCursorSessionId(
    pi: ExtensionAPI,
    state: CursorSessionState,
    cursorSessionId: string | undefined,
): void {
    const nextPersisted = cursorSessionId ?? null;
    if (state.persisted === nextPersisted) return;

    pi.appendEntry<CursorSessionEntryData>(CURSOR_SESSION_ENTRY_TYPE, {
        cursorSessionId: nextPersisted,
    });
    state.persisted = nextPersisted;
}

function syncCursorSessionState(ctx: ExtensionContext, state: CursorSessionState): string | undefined {
    const restored = restoreCursorSessionId(ctx);
    const previous = state.current;
    state.current = restored;
    state.persisted = restored ?? null;
    state.pending = undefined;
    if (restored !== previous) {
        state.estimatedContextTokens = undefined;
    }
    return restored;
}

// Opening lines of pi's SUMMARIZATION_SYSTEM_PROMPT (compaction, turn prefix and branch
// summaries) and BUG_SUMMARY_SYSTEM_PROMPT. Pi does not export them from its package root.
const PI_SUMMARIZATION_PROMPT_PREFIXES = [
    "You are a context summarization assistant.",
    "You are helping a user file a bug report about pi",
];

export function isPiSummarizationRequest(context: Pick<Context, "systemPrompt">): boolean {
    const systemPrompt = context.systemPrompt?.trimStart() ?? "";
    return PI_SUMMARIZATION_PROMPT_PREFIXES.some((prefix) => systemPrompt.startsWith(prefix));
}

// ---------------------------------------------------------------------------
// streamSimple — the custom backend for the cursor provider
// ---------------------------------------------------------------------------

function createStreamCursorCli(
    cursorSessionState: CursorSessionState,
    onRunSettled: (run: CursorNativeLiveRun) => void,
) {
    return function streamCursorCli(
        model: Model<Api>,
        context: Context,
        options?: SimpleStreamOptions,
    ): AssistantMessageEventStream {
        const stream = createAssistantMessageEventStream();

        (async () => {
            const startTime = Date.now();
            let firstTokenTime: number | undefined;
            // Pi's summarization calls (compaction, turn prefix, branch and bug-report summaries)
            // reject any reply that contains a tool call. Run them as a one-off, read-only
            // Cursor chat that never resumes or replaces the session's own chat, and keep only
            // their text. (Normal turns can also arrive without pi tools, so check the prompt.)
            const isSummary = isPiSummarizationRequest(context);

            const output: AssistantMessage & {
                duration?: number;
                ttft?: number;
            } = {
                role: "assistant",
                content: [],
                api: model.api,
                provider: model.provider,
                model: model.id,
                usage: {
                    input: 0,
                    output: 0,
                    cacheRead: 0,
                    cacheWrite: 0,
                    totalTokens: 0,
                    cost: {
                        input: 0,
                        output: 0,
                        cacheRead: 0,
                        cacheWrite: 0,
                        total: 0,
                    },
                },
                stopReason: "stop",
                timestamp: Date.now(),
            };

            const setTiming = () => {
                output.duration = Date.now() - startTime;
                output.ttft = firstTokenTime != null ? firstTokenTime - startTime : undefined;
            };

            const promptTempFiles: PromptTempFiles = {
                dir: null,
                imageCount: 0,
            };

            try {
                let nativeTextIndex = -1;
                let nativeThinkingIndex = -1;

                const closeNativeTextBlock = () => {
                    if (nativeTextIndex < 0) return;
                    const contentIndex = nativeTextIndex;
                    nativeTextIndex = -1;
                    const block = output.content[contentIndex];
                    if (block.type !== "text") return;
                    stream.push({ type: "text_end", contentIndex, content: block.text, partial: output });
                };

                let estimatedInputTokens = 0;
                let estimatedOutputTokens = 0;

                const addEstimatedOutputTokens = (delta: string) => {
                    estimatedOutputTokens += estimateTextTokens(delta);
                    updateEstimatedUsage(output, estimatedInputTokens, estimatedOutputTokens);
                };

                const closeNativeThinkingBlock = () => {
                    if (nativeThinkingIndex < 0) return;
                    const contentIndex = nativeThinkingIndex;
                    nativeThinkingIndex = -1;
                    const block = output.content[contentIndex];
                    if (block.type === "thinking") {
                        stream.push({ type: "thinking_end", contentIndex, content: block.thinking, partial: output });
                    }
                };

                const appendNativeTextDelta = (delta: string) => {
                    if (!delta) return;
                    if (firstTokenTime === undefined) firstTokenTime = Date.now();
                    closeNativeThinkingBlock();
                    if (nativeTextIndex < 0) {
                        nativeTextIndex = output.content.length;
                        output.content.push({ type: "text", text: "" });
                        stream.push({ type: "text_start", contentIndex: nativeTextIndex, partial: output });
                    }
                    const block = output.content[nativeTextIndex];
                    if (block.type !== "text") return;
                    block.text += delta;
                    addEstimatedOutputTokens(delta);
                    stream.push({ type: "text_delta", contentIndex: nativeTextIndex, delta, partial: output });
                };

                const appendNativeThinkingDelta = (delta: string) => {
                    if (!delta) return;
                    if (firstTokenTime === undefined) firstTokenTime = Date.now();
                    closeNativeTextBlock();
                    if (nativeThinkingIndex < 0) {
                        nativeThinkingIndex = output.content.length;
                        output.content.push({ type: "thinking", thinking: "" });
                        stream.push({
                            type: "thinking_start",
                            contentIndex: nativeThinkingIndex,
                            partial: output,
                        });
                    }
                    const block = output.content[nativeThinkingIndex];
                    if (block.type !== "thinking") return;
                    block.thinking += delta;
                    addEstimatedOutputTokens(delta);
                    stream.push({
                        type: "thinking_delta",
                        contentIndex: nativeThinkingIndex,
                        delta,
                        partial: output,
                    });
                };

                const nativeToolContentIndexes = new Map<string, number>();

                const appendNativeToolStart = (tool: CursorNativeToolDisplayItem) => {
                    if (nativeToolContentIndexes.has(tool.id)) return;
                    closeNativeThinkingBlock();
                    closeNativeTextBlock();
                    const contentIndex = output.content.length;
                    output.content.push({
                        type: "toolCall",
                        id: tool.id,
                        name: tool.toolName,
                        arguments: tool.args,
                    });
                    nativeToolContentIndexes.set(tool.id, contentIndex);
                    const serializedArgs = JSON.stringify(tool.args);
                    addEstimatedOutputTokens(`${tool.toolName} ${serializedArgs}`);
                    stream.push({ type: "toolcall_start", contentIndex, partial: output });
                    stream.push({
                        type: "toolcall_delta",
                        contentIndex,
                        delta: serializedArgs,
                        partial: output,
                    });
                };

                // Drop tool calls that Cursor started but has not finished. Pi executes every
                // toolCall in the final message, and one without a recorded result would run
                // locally a second time. Cursor's completion re-emits it in a later message.
                const dropUnfinishedToolCalls = () => {
                    if (nativeToolContentIndexes.size === 0) return;
                    const unfinished = new Set(nativeToolContentIndexes.keys());
                    nativeToolContentIndexes.clear();
                    output.content = output.content.filter(
                        (block) => block.type !== "toolCall" || !unfinished.has(block.id),
                    );
                };

                const hasUnfinishedToolCalls = (completed: CursorNativeToolDisplayItem[]) => {
                    for (const id of nativeToolContentIndexes.keys()) {
                        if (!completed.some((tool) => tool.id === id)) return true;
                    }
                    return false;
                };

                const emitNativeToolUseTurn = (run: CursorNativeLiveRun, tools: CursorNativeToolDisplayItem[]) => {
                    closeNativeThinkingBlock();
                    closeNativeTextBlock();
                    const shouldTerminate = run.done && getCursorNativeQueuedEventCount(run) === 0;
                    for (const tool of tools) {
                        appendNativeToolStart(tool);
                        const contentIndex = nativeToolContentIndexes.get(tool.id);
                        if (contentIndex === undefined) continue;
                        const block = output.content[contentIndex];
                        if (block.type === "toolCall")
                            stream.push({ type: "toolcall_end", contentIndex, toolCall: block, partial: output });
                        nativeToolContentIndexes.delete(tool.id);
                        if (recordCursorNativeToolDisplay({ ...tool, terminate: shouldTerminate })) {
                            run.recordedToolDisplayIds.push(tool.id);
                        }
                    }
                    dropUnfinishedToolCalls();
                    output.stopReason = "toolUse";
                    setTiming();
                    updateEstimatedUsage(output, estimatedInputTokens, estimatedOutputTokens);
                    cursorSessionState.estimatedContextTokens = output.usage.totalTokens;
                    stream.push({ type: "done", reason: "toolUse", message: output });
                    stream.end();
                };

                const drainNativeRun = async (run: CursorNativeLiveRun) => {
                    stream.push({ type: "start", partial: output });
                    const completedTools: CursorNativeToolDisplayItem[] = [];
                    while (true) {
                        await waitForCursorNativeRunProgress(run, options?.signal);

                        // Parallel calls start together but complete one by one. Collect
                        // completions (and further starts of the same batch) until every
                        // started call has completed, then end the message once.
                        while (true) {
                            const next = peekCursorNativeQueuedEvent(run);
                            if (isSummary && (next?.type === "tool" || next?.type === "tool-start")) {
                                // Cursor ran a tool on its own; pi must not see it. Keep waiting for text.
                                takeCursorNativeQueuedEvent(run);
                                continue;
                            }
                            if (next?.type === "tool") {
                                takeCursorNativeQueuedEvent(run);
                                completedTools.push(next.tool);
                                continue;
                            }
                            if (next?.type === "tool-start" && completedTools.length > 0) {
                                takeCursorNativeQueuedEvent(run);
                                appendNativeToolStart(next.tool);
                                continue;
                            }
                            break;
                        }
                        if (completedTools.length > 0) {
                            const waitForMore =
                                peekCursorNativeQueuedEvent(run) === undefined &&
                                !run.done &&
                                hasUnfinishedToolCalls(completedTools);
                            if (waitForMore) continue;
                            emitNativeToolUseTurn(run, completedTools);
                            return;
                        }

                        const event = takeCursorNativeQueuedEvent(run);
                        if (!event) continue;
                        if (event.type === "text-delta") appendNativeTextDelta(event.text);
                        if (event.type === "thinking-delta") appendNativeThinkingDelta(event.text);
                        if (event.type === "thinking-completed") closeNativeThinkingBlock();
                        if (event.type === "tool-start") appendNativeToolStart(event.tool);
                        if (event.type === "error") {
                            closeNativeThinkingBlock();
                            closeNativeTextBlock();
                            output.stopReason = "error";
                            output.errorMessage = event.message;
                            setTiming();
                            updateEstimatedUsage(output, estimatedInputTokens, estimatedOutputTokens);
                            disposeCursorNativeRun(run);
                            stream.push({ type: "error", reason: "error", error: output });
                            stream.end();
                            return;
                        }
                        if (event.type === "done") {
                            closeNativeThinkingBlock();
                            closeNativeTextBlock();
                            dropUnfinishedToolCalls();
                            setTiming();
                            updateEstimatedUsage(output, estimatedInputTokens, estimatedOutputTokens);
                            if (!isSummary) cursorSessionState.estimatedContextTokens = output.usage.totalTokens;
                            disposeCursorNativeRun(run);
                            stream.push({ type: "done", reason: "stop", message: output });
                            stream.end();
                            return;
                        }
                    }
                };

                const pendingReplayId = getPendingCursorNativeReplayId(context);
                if (pendingReplayId) {
                    const run = getPendingCursorNativeRun(pendingReplayId);
                    if (run) {
                        estimatedInputTokens = estimateContextTokens(context);
                        updateEstimatedUsage(output, estimatedInputTokens, estimatedOutputTokens);
                        await drainNativeRun(run);
                        return;
                    }
                }
                if (endsWithCursorReplayResult(context)) {
                    // That Cursor run has finished: end here rather than resend the last prompt.
                    setTiming();
                    stream.push({ type: "start", partial: output });
                    stream.push({ type: "done", reason: "stop", message: output });
                    stream.end();
                    return;
                }

                const agentPath = getCursorAgentPath();

                const workspacePath = process.cwd();
                const resumeId = isSummary ? undefined : cursorSessionState.current;
                const prompt = resumeId
                    ? await serializeLatestUserPrompt(context, promptTempFiles)
                    : await serializeContext(context, promptTempFiles);
                if (resumeId && cursorSessionState.estimatedContextTokens !== undefined) {
                    estimatedInputTokens = cursorSessionState.estimatedContextTokens + estimateTextTokens(prompt);
                } else if (resumeId) {
                    estimatedInputTokens = estimateContextTokens(context);
                } else {
                    estimatedInputTokens = estimateTextTokens(prompt);
                }
                updateEstimatedUsage(output, estimatedInputTokens, estimatedOutputTokens);
                const reasoningLevel = (options as { reasoning?: string })?.reasoning;
                const cliModelId = toCursorId(model.id, reasoningLevel);

                const args = ["--print", "--yolo", "--output-format", "stream-json", "--model", cliModelId];

                if (isSummary) {
                    // Read-only: a summary must never edit files or run commands.
                    args.push("--mode", "ask");
                } else if (resumeId) {
                    args.push("--resume", resumeId);
                }

                args.push("--trust", "--workspace", workspacePath);
                // macOS caps arguments plus environment at 1 MB (ARG_MAX), and a compaction prompt
                // holds the whole conversation, so spawn fails with E2BIG. Send large prompts on stdin.
                const promptOnStdin = Buffer.byteLength(prompt) > MAX_PROMPT_ARG_BYTES;
                if (!promptOnStdin) args.push(prompt);

                const run = startCursorNativeRun({
                    agentPath,
                    args,
                    stdin: promptOnStdin ? prompt : undefined,
                    signal: options?.signal,
                    onSettled: onRunSettled,
                    onSessionId: (cursorSessionId) => {
                        // A one-off summary chat must not replace the session's own Cursor chat.
                        if (isSummary) return;
                        cursorSessionState.current = cursorSessionId;
                        if (cursorSessionState.persisted !== cursorSessionId) {
                            cursorSessionState.pending = cursorSessionId;
                        }
                    },
                });
                await drainNativeRun(run);
            } catch (error) {
                output.stopReason = options?.signal?.aborted ? "aborted" : "error";
                output.errorMessage = error instanceof Error ? error.message : String(error);
                setTiming();
                stream.push({
                    type: "error",
                    reason: output.stopReason,
                    error: output,
                });
                stream.end();
            } finally {
                await cleanupPromptTempFiles(promptTempFiles);
            }
        })();

        return stream;
    };
}

// ---------------------------------------------------------------------------
// Extension entry point
// ---------------------------------------------------------------------------

export default async function (pi: ExtensionAPI) {
    registerCursorNativeToolDisplay(pi);
    setCursorReplayRunPendingCheck(isCursorNativeReplayRunPending);

    const agentPath = getCursorAgentPath();
    const cursorSessionState: CursorSessionState = {
        current: undefined,
        persisted: null,
        pending: undefined,
        estimatedContextTokens: undefined,
    };

    pi.on("session_start", async (event, ctx) => {
        const restored = syncCursorSessionState(ctx, cursorSessionState);
        if ((event.reason === "new" || event.reason === "fork") && restored) {
            cursorSessionState.current = undefined;
            cursorSessionState.pending = undefined;
            cursorSessionState.estimatedContextTokens = undefined;
            persistCursorSessionId(pi, cursorSessionState, undefined);
        }
    });

    pi.on("session_tree", async (_event, ctx) => {
        syncCursorSessionState(ctx, cursorSessionState);
    });

    const pendingTurnStats: CursorTurnStats[] = [];

    // Questions from Cursor's askQuestion tool, asked in pi's dialogs once the run has settled.
    let pendingQuestion: CursorQuestionSet | undefined;

    const rememberTurnStats = (run: CursorNativeLiveRun) => {
        if (run.question) pendingQuestion = run.question;
        if (run.statsQueued) return;
        const stats = statsFromUsage(run.usage, run.routedModel);
        if (!stats) return;
        run.statsQueued = true;
        pendingTurnStats.push(stats);
    };

    const flushTurnStats = (piApi: ExtensionAPI) => {
        while (pendingTurnStats.length > 0) {
            const stats = pendingTurnStats.shift();
            if (stats) piApi.appendEntry(CURSOR_TURN_STATS_TYPE, stats);
        }
    };

    const publishStatus = (ctx: ExtensionContext, extraText = "") => {
        const stats = collectCacheStatus(ctx.sessionManager.getBranch(), extraText);
        const footer = globalThis as { __piCursorFooterRight?: string; __piCursorRoutedModel?: string };
        footer.__piCursorFooterRight = formatCacheStatus(stats);
        // Appended to the model id, so the agent label reads `auto → Grok 4.7`.
        footer.__piCursorRoutedModel = autoRoutedModel(stats, ctx.model?.id);
        // The built-in footer reads both onto the right of the stats line.
        // A setStatus row would add a second line.
        ctx.ui.setStatus("cache", undefined);
    };

    const assistantText = (message: { role?: string; content?: unknown } | undefined): string => {
        if (!message || message.role !== "assistant") return "";
        const content = message.content;
        if (typeof content === "string") return content;
        if (!Array.isArray(content)) return "";
        return content
            .filter((block): block is { type: string; text?: string } => !!block && typeof block === "object")
            .filter((block) => block.type === "text" && typeof block.text === "string")
            .map((block) => block.text ?? "")
            .join("\n");
    };

    pi.on("session_start", async (_event, ctx) => {
        publishStatus(ctx);
    });

    pi.on("session_tree", async (_event, ctx) => {
        publishStatus(ctx);
    });

    pi.on("model_select", async (_event, ctx) => {
        publishStatus(ctx);
    });

    pi.on("message_update", async (event, ctx) => {
        publishStatus(ctx, assistantText(event.message));
    });

    pi.on("turn_end", async (_event, ctx) => {
        flushTurnStats(pi);
        publishStatus(ctx);
    });

    pi.on("agent_end", async (_event, ctx) => {
        const pending = cursorSessionState.pending;
        cursorSessionState.pending = undefined;
        if (pending !== undefined) persistCursorSessionId(pi, cursorSessionState, pending ?? undefined);
        flushTurnStats(pi);
        publishStatus(ctx);
    });

    pi.on("agent_settled", async (_event, ctx) => {
        const question = pendingQuestion;
        pendingQuestion = undefined;
        // Without a UI (print mode), the questions stay in the reply to answer by typing.
        if (!question || !ctx.hasUI) return;
        const answers = await askQuestionsInPi(ctx.ui, question);
        if (answers) pi.sendUserMessage(formatAnswersMessage(question, answers));
        else ctx.ui.notify("Questions left in the chat. Type your answers when you're ready.", "info");
    });

    let modelDefs = STATIC_MODELS;
    try {
        modelDefs = await runAgentModels(agentPath);
    } catch {
        // assume CLI is not available if `agent models` fails - do not register provider
        return;
    }

    pi.registerProvider("cursor", {
        baseUrl: "cli://cursor-agent",
        // Auth is handled by the Cursor CLI itself (browser login via `agent login`).
        // A literal non-empty value is required here so pi considers the provider
        // authenticated and shows its models. The value is never sent over the wire
        // because this provider uses a custom streamSimple implementation.
        apiKey: CURSOR_CLI_PLACEHOLDER_API_KEY,
        oauth: createCursorCliOAuthCompatibility(),
        api: "cursor-cli" as Api,
        models: toProviderModels(modelDefs),
        streamSimple: createStreamCursorCli(cursorSessionState, rememberTurnStats),
    });
}

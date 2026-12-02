import { spawn } from "node:child_process";
import { createInterface } from "node:readline";
import type { Context } from "@earendil-works/pi-ai";
import {
    ASK_QUESTION_CLI_KEY,
    type CursorQuestionSet,
    formatQuestionsText,
    parseAskQuestionArgs,
} from "./ask-question.js";
import {
    type CursorNativeToolDisplayItem,
    canRenderCursorToolNatively,
    deleteCursorNativeToolDisplay,
} from "./native-tool-display.js";
import { buildCursorPiToolDisplay, type CursorToolCallPayload, renderCompletedToolCall } from "./renderer.js";

const DEFAULT_CURSOR_AGENT_PATH = "agent";
const CURSOR_NATIVE_REPLAY_TOOL_ID_PATTERN = /^(cursor-cli-replay-\d+-\d+)-tool-\d+$/;

export function getCursorAgentPath(): string {
    return process.env.CURSOR_AGENT_PATH ?? process.env.AGENT_PATH ?? DEFAULT_CURSOR_AGENT_PATH;
}

export interface CursorAssistantEvent {
    type: "assistant";
    message: {
        role: "assistant";
        content: Array<{ type: "text"; text: string }>;
    };
    session_id: string;
}

export interface CursorToolCallEvent {
    type: "tool_call";
    subtype: "started" | "completed";
    /** Stable id shared by a call's started and completed events. */
    call_id?: string;
    /** The outer object has exactly one key: the tool name (e.g. "shellToolCall"). */
    tool_call: Record<string, CursorToolCallPayload>;
}

export interface CursorThinkingEvent {
    type: "thinking";
    subtype: "delta" | "completed";
    text?: string;
}

interface CursorResultEvent {
    type: "result";
    subtype: string;
    duration_ms: number;
    usage?: {
        inputTokens?: number;
        outputTokens?: number;
        cacheReadTokens?: number;
        cacheWriteTokens?: number;
    };
}

/** Tokens from one Cursor CLI process. `input` is uncached prompt tokens (cache misses). */
export interface CursorTurnUsage {
    input: number;
    output: number;
    cacheRead: number;
    cacheWrite: number;
}

interface CursorEventBase {
    type: string;
    session_id?: string;
}

export type CursorStreamEvent =
    | CursorAssistantEvent
    | CursorThinkingEvent
    | CursorToolCallEvent
    | CursorResultEvent
    | CursorEventBase;

export type CursorNativeQueuedEvent =
    | { type: "thinking-delta"; text: string }
    | { type: "thinking-completed" }
    | { type: "text-delta"; text: string }
    | { type: "tool-start"; tool: CursorNativeToolDisplayItem }
    | { type: "tool"; tool: CursorNativeToolDisplayItem }
    | { type: "done" }
    | { type: "error"; message: string };

export interface CursorNativeLiveRun {
    id: string;
    pendingEvents: CursorNativeQueuedEvent[];
    pendingEventIndex: number;
    recordedToolDisplayIds: string[];
    startedToolIds: Map<string, string[]>;
    waiters: Set<() => void>;
    done: boolean;
    errorMessage?: string;
    child?: ReturnType<typeof spawn>;
    toolCounter: number;
    /** Rolling tail of assistant text, used to catch a split "Auto routed to" line. */
    routedScan?: string;
    /** Display name of the model Cursor Auto last selected in this process. */
    routedModel?: string;
    /** Real token usage from the CLI result event. Absent when the CLI did not report it. */
    usage?: CursorTurnUsage;
    statsQueued?: boolean;
    /** Questions from Cursor's askQuestion tool. The run is stopped when one starts; pi asks them. */
    question?: CursorQuestionSet;
}

/** Last "Auto routed to …" name in assistant text, if Cursor announced one. */
export function latestRoutedModel(text: string): string | undefined {
    const routed = /(?:^|\n)>\s*Auto routed to\s+([^\n]+)/gi;
    let last: string | undefined;
    for (const match of text.matchAll(routed)) {
        const name = match[1]?.trim();
        if (name && name.toLowerCase() !== "auto") last = name;
    }
    return last;
}

export function noteCursorRoutedModel(run: CursorNativeLiveRun, text: string): void {
    if (!text) return;
    run.routedScan = `${run.routedScan ?? ""}${text}`.slice(-800);
    const routed = latestRoutedModel(run.routedScan);
    if (routed) run.routedModel = routed;
}

function finiteToken(value: unknown): number {
    const parsed = typeof value === "number" ? value : typeof value === "string" ? Number(value) : Number.NaN;
    return Number.isFinite(parsed) ? parsed : 0;
}

/** Read cache hits (`cacheRead`) and misses (`input`) from a Cursor stream-json result. */
export function readCursorResultUsage(event: { usage?: CursorResultEvent["usage"] }): CursorTurnUsage | undefined {
    const usage = event.usage;
    if (!usage) return undefined;
    const present = [usage.inputTokens, usage.outputTokens, usage.cacheReadTokens, usage.cacheWriteTokens].some(
        (value) => value !== undefined && value !== null,
    );
    if (!present) return undefined;
    return {
        input: finiteToken(usage.inputTokens),
        output: finiteToken(usage.outputTokens),
        cacheRead: finiteToken(usage.cacheReadTokens),
        cacheWrite: finiteToken(usage.cacheWriteTokens),
    };
}

interface StartCursorNativeRunOptions {
    agentPath: string;
    args: string[];
    /** Text written to the child's stdin. Cursor reads the prompt from stdin when args has none. */
    stdin?: string;
    signal?: AbortSignal;
    onSessionId: (cursorSessionId: string) => void;
    /** Called once stdout has closed and the process has exited, before the run is marked done. */
    onSettled?: (run: CursorNativeLiveRun) => void;
}

let cursorNativeReplayCounter = 0;
const pendingCursorNativeRuns = new Map<string, CursorNativeLiveRun>();
const MAX_STDERR_CHARS = 64 * 1024;

export function parseLine(line: string): CursorStreamEvent | null {
    const trimmed = line.trim();
    if (!trimmed) return null;
    try {
        return JSON.parse(trimmed) as CursorStreamEvent;
    } catch {
        return null;
    }
}

export function getCursorSessionId(event: CursorStreamEvent): string | undefined {
    const sessionId = (event as CursorEventBase).session_id;
    return typeof sessionId === "string" && sessionId.trim() ? sessionId : undefined;
}

function createCursorNativeReplayId(): string {
    cursorNativeReplayCounter += 1;
    return `cursor-cli-replay-${Date.now()}-${cursorNativeReplayCounter}`;
}

function getCursorNativeToolStartKey(
    event: CursorToolCallEvent,
    cliKey: string,
    payload: CursorToolCallPayload,
): string {
    // Prefer Cursor's call id: args can differ between started and completed, and two
    // parallel calls can share the same args.
    if (typeof event.call_id === "string" && event.call_id) return `call:${event.call_id}`;
    return `${cliKey}:${JSON.stringify(payload.args ?? {})}`;
}

function getCursorNativeReplayIdFromToolCallId(toolCallId: string): string | undefined {
    return CURSOR_NATIVE_REPLAY_TOOL_ID_PATTERN.exec(toolCallId)?.[1];
}

export function getPendingCursorNativeReplayId(context: Context): string | undefined {
    for (let index = context.messages.length - 1; index >= 0; index -= 1) {
        const message = context.messages[index];
        if (message.role !== "toolResult") break;
        const replayId = getCursorNativeReplayIdFromToolCallId(message.toolCallId);
        if (replayId && pendingCursorNativeRuns.has(replayId)) return replayId;
    }
    return undefined;
}

/**
 * True when the conversation ends in results of Cursor replay calls. Cursor finished that turn
 * itself, so there is nothing to send: starting a new run here would resend the last user
 * message, and Cursor would do the work again.
 */
export function endsWithCursorReplayResult(context: Context): boolean {
    const last = context.messages[context.messages.length - 1];
    return last?.role === "toolResult" && getCursorNativeReplayIdFromToolCallId(last.toolCallId) !== undefined;
}

/** True while the Cursor run that produced this replay tool call id is still being drained. */
export function isCursorNativeReplayRunPending(toolCallId: string): boolean {
    const replayId = getCursorNativeReplayIdFromToolCallId(toolCallId);
    return replayId !== undefined && pendingCursorNativeRuns.has(replayId);
}

export function getPendingCursorNativeRun(replayId: string): CursorNativeLiveRun | undefined {
    return pendingCursorNativeRuns.get(replayId);
}

function notifyCursorNativeRun(run: CursorNativeLiveRun): void {
    for (const waiter of run.waiters) waiter();
    run.waiters.clear();
}

function queueCursorNativeEvent(run: CursorNativeLiveRun, event: CursorNativeQueuedEvent): void {
    run.pendingEvents.push(event);
    notifyCursorNativeRun(run);
}

export async function waitForCursorNativeRunProgress(run: CursorNativeLiveRun, signal?: AbortSignal): Promise<void> {
    if (run.pendingEventIndex < run.pendingEvents.length || run.done || run.errorMessage !== undefined) return;
    await new Promise<void>((resolve, reject) => {
        let waiter: (() => void) | undefined;
        const cleanup = () => {
            if (waiter) run.waiters.delete(waiter);
            signal?.removeEventListener("abort", onAbort);
        };
        const onAbort = () => {
            cleanup();
            reject(new Error("aborted"));
        };
        waiter = () => {
            cleanup();
            resolve();
        };
        run.waiters.add(waiter);
        signal?.addEventListener("abort", onAbort, { once: true });
    });
}

export function getCursorNativeQueuedEventCount(run: CursorNativeLiveRun): number {
    return run.pendingEvents.length - run.pendingEventIndex;
}

export function peekCursorNativeQueuedEvent(run: CursorNativeLiveRun): CursorNativeQueuedEvent | undefined {
    return run.pendingEvents[run.pendingEventIndex];
}

export function takeCursorNativeQueuedEvent(run: CursorNativeLiveRun): CursorNativeQueuedEvent | undefined {
    const event = run.pendingEvents[run.pendingEventIndex];
    if (!event) return undefined;
    run.pendingEventIndex += 1;
    if (run.pendingEventIndex > 64 && run.pendingEventIndex * 2 > run.pendingEvents.length) {
        run.pendingEvents.splice(0, run.pendingEventIndex);
        run.pendingEventIndex = 0;
    }
    return event;
}

export function disposeCursorNativeRun(run: CursorNativeLiveRun): void {
    pendingCursorNativeRuns.delete(run.id);
    for (const id of run.recordedToolDisplayIds) deleteCursorNativeToolDisplay(id);
    run.recordedToolDisplayIds.length = 0;
}

/**
 * Process arguments cannot contain NUL, and spawn() throws if one does. Tool output from
 * binary files can carry NULs into the prompt (for example when compaction serializes the
 * whole conversation), so replace them with U+FFFD.
 */
export function stripNullBytes(arg: string): string {
    return arg.includes("\0") ? arg.replaceAll("\0", "�") : arg;
}

export function startCursorNativeRun(options: StartCursorNativeRunOptions): CursorNativeLiveRun {
    const run: CursorNativeLiveRun = {
        id: createCursorNativeReplayId(),
        pendingEvents: [],
        pendingEventIndex: 0,
        recordedToolDisplayIds: [],
        startedToolIds: new Map(),
        waiters: new Set(),
        done: false,
        toolCounter: 0,
    };
    pendingCursorNativeRuns.set(run.id, run);

    const child = spawn(options.agentPath, options.args.map(stripNullBytes), {
        stdio: [options.stdin === undefined ? "ignore" : "pipe", "pipe", "pipe"],
        env: process.env,
    });
    run.child = child;
    if (options.stdin !== undefined && child.stdin) {
        // A child that exits early closes the pipe; its exit code reports that, not EPIPE.
        child.stdin.on("error", () => {});
        child.stdin.end(stripNullBytes(options.stdin));
    }

    const onAbort = () => {
        child.kill("SIGTERM");
    };
    options.signal?.addEventListener("abort", onAbort, { once: true });

    const stderrChunks: string[] = [];
    let stderrLength = 0;
    child.stderr?.on("data", (chunk: Buffer) => {
        let text = chunk.toString();
        stderrLength += text.length;
        stderrChunks.push(text);
        while (stderrLength > MAX_STDERR_CHARS && stderrChunks.length > 0) {
            const first = stderrChunks[0];
            const overflow = stderrLength - MAX_STDERR_CHARS;
            if (first.length <= overflow) {
                stderrLength -= first.length;
                stderrChunks.shift();
                continue;
            }
            text = first.slice(overflow);
            stderrChunks[0] = text;
            stderrLength -= overflow;
        }
    });

    const stdout = child.stdout;
    if (!stdout) {
        throw new Error("Child process has no stdout (expected pipe)");
    }
    const rl = createInterface({ input: stdout, crlfDelay: Infinity });

    rl.on("line", (line: string) => {
        const event = parseLine(line);
        if (!event) return;

        const cursorSessionId = getCursorSessionId(event);
        if (cursorSessionId) options.onSessionId(cursorSessionId);
        // Stopped for a question: anything after it is the model acting on "skipped".
        if (run.question) return;

        if (event.type === "assistant") {
            const ae = event as CursorAssistantEvent;
            for (const block of ae.message.content) {
                if (block.type !== "text" || !block.text) continue;
                noteCursorRoutedModel(run, block.text);
                if (block.text.trim()) {
                    queueCursorNativeEvent(run, { type: "text-delta", text: block.text });
                }
            }
            return;
        }

        if (event.type === "result") {
            const usage = readCursorResultUsage(event as CursorResultEvent);
            if (usage) run.usage = usage;
            return;
        }

        if (event.type === "thinking") {
            const te = event as CursorThinkingEvent;
            if (te.subtype === "delta") queueCursorNativeEvent(run, { type: "thinking-delta", text: te.text ?? "" });
            if (te.subtype === "completed") queueCursorNativeEvent(run, { type: "thinking-completed" });
            return;
        }

        if (event.type === "tool_call") {
            const tce = event as CursorToolCallEvent;
            const cliKey = Object.keys(tce.tool_call)[0];
            if (!cliKey) return;
            const payload = tce.tool_call[cliKey];
            if (!payload) return;

            if (cliKey === ASK_QUESTION_CLI_KEY) {
                const question = parseAskQuestionArgs(payload.args);
                if (question) {
                    run.question = question;
                    queueCursorNativeEvent(run, { type: "text-delta", text: formatQuestionsText(question) });
                    child.kill("SIGTERM");
                    return;
                }
            }

            const display = buildCursorPiToolDisplay(cliKey, payload);
            if (tce.subtype === "started") {
                if (display.omitStartRender || !canRenderCursorToolNatively(display.toolName)) return;
                const id = `${run.id}-tool-${++run.toolCounter}`;
                const key = getCursorNativeToolStartKey(tce, cliKey, payload);
                const ids = run.startedToolIds.get(key) ?? [];
                ids.push(id);
                run.startedToolIds.set(key, ids);
                queueCursorNativeEvent(run, {
                    type: "tool-start",
                    tool: {
                        ...display,
                        id,
                    },
                });
                return;
            }

            if (tce.subtype !== "completed") return;
            if (canRenderCursorToolNatively(display.toolName)) {
                const key = getCursorNativeToolStartKey(tce, cliKey, payload);
                const ids = run.startedToolIds.get(key);
                const startedId = ids?.shift();
                if (ids && ids.length === 0) run.startedToolIds.delete(key);
                queueCursorNativeEvent(run, {
                    type: "tool",
                    tool: {
                        ...display,
                        id: startedId ?? `${run.id}-tool-${++run.toolCounter}`,
                    },
                });
            } else {
                queueCursorNativeEvent(run, {
                    type: "text-delta",
                    text: renderCompletedToolCall(cliKey, payload),
                });
            }
        }
    });

    // The result line is the last thing the CLI writes. Wait for readline to finish
    // that line before marking the run done, or the usage never lands on the run.
    let childExitCode: number | null | undefined;
    let stdoutClosed = false;
    const finishRun = () => {
        if (childExitCode === undefined || !stdoutClosed || run.done) return;
        options.signal?.removeEventListener("abort", onAbort);
        if (options.signal?.aborted) run.question = undefined; // you stopped it: nothing to ask
        options.onSettled?.(run);
        run.done = true;
        if (options.signal?.aborted) {
            run.errorMessage = "aborted";
            queueCursorNativeEvent(run, { type: "error", message: "aborted" });
            return;
        }
        if (childExitCode !== 0 && !run.question) {
            const stderr = stderrChunks.join("").trim();
            run.errorMessage = stderr || `Cursor CLI exited with code ${childExitCode}`;
            queueCursorNativeEvent(run, { type: "error", message: run.errorMessage });
            return;
        }
        queueCursorNativeEvent(run, { type: "done" });
    };

    child.on("close", (code) => {
        childExitCode = code;
        finishRun();
    });

    rl.on("close", () => {
        stdoutClosed = true;
        finishRun();
    });

    child.on("error", (err) => {
        options.signal?.removeEventListener("abort", onAbort);
        if (!run.done) options.onSettled?.(run);
        run.done = true;
        run.errorMessage = err.message;
        queueCursorNativeEvent(run, { type: "error", message: err.message });
    });

    return run;
}

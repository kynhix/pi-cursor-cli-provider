// A Cursor replay tool call (cursor-cli-replay-*) was already run by Cursor. pi must never run it
// again with its real tool: bash commands have side effects, so a second run duplicates them.
import assert from "node:assert/strict";
import { existsSync, mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, beforeEach, test } from "node:test";
import { createBashToolDefinition } from "@earendil-works/pi-coding-agent";
import {
    canRenderCursorToolNatively,
    recordCursorNativeToolDisplay,
    registerCursorNativeToolDisplay,
} from "../src/native-tool-display.ts";

process.env.PI_CURSOR_NATIVE_TOOL_DISPLAY = "1";

type Handler = (event: any, ctx: any) => any;

/** The parts of pi's ExtensionAPI the provider uses. Each instance is one extension load. */
function fakePi() {
    const builtins = ["read", "bash", "edit", "grep", "ls"];
    const registered = new Map<string, any>();
    const handlers = new Map<string, Handler[]>();
    let active = [...builtins];
    const pi = {
        registered,
        on(event: string, handler: Handler) {
            handlers.set(event, [...(handlers.get(event) ?? []), handler]);
        },
        registerTool(tool: any) {
            registered.set(tool.name, tool);
        },
        getAllTools() {
            return [
                ...builtins
                    .filter((n) => !registered.has(n))
                    .map((name) => ({ name, sourceInfo: { source: "builtin" } })),
                ...[...registered.keys()].map((name) => ({ name, sourceInfo: { source: "extension" } })),
            ];
        },
        getActiveTools: () => active,
        setActiveTools: (names: string[]) => {
            active = names;
        },
        async emit(event: string, payload: any) {
            let result: any;
            for (const h of handlers.get(event) ?? []) result = (await h(payload, ctx)) ?? result;
            return result;
        },
        /** pi's own tool for a name: the extension's if it registered one, else the builtin. */
        tool(name: string) {
            return registered.get(name) ?? (name === "bash" ? createBashToolDefinition(process.cwd()) : undefined);
        },
    };
    const ctx = { hasUI: false, ui: { notify() {} } };
    return pi;
}

/** Load the extension into a fresh pi instance and start a session, as pi does. */
async function load() {
    const pi = fakePi();
    registerCursorNativeToolDisplay(pi as any);
    await pi.emit("session_start", { type: "session_start", reason: "startup" });
    return pi;
}

let dir: string;
let marker: string;
let counter = 0;
const replayId = () => `cursor-cli-replay-${Date.now()}-${++counter}-tool-1`;
beforeEach(() => {
    dir = mkdtempSync(join(tmpdir(), "replay-guard-"));
    marker = join(dir, "ran");
});
afterEach(() => rmSync(dir, { recursive: true, force: true }));

/** Run a replay bash call the way pi does: tool_call hooks first, then the tool unless blocked. */
async function runAsPi(pi: ReturnType<typeof fakePi>, toolCallId: string) {
    const input = { command: `touch ${JSON.stringify(marker)}` };
    const hook = await pi.emit("tool_call", { type: "tool_call", toolName: "bash", toolCallId, input });
    if (hook?.block) return { blocked: true, result: undefined };
    const toolCtx = { sessionManager: { getSessionId: () => "test", getSessionFile: () => undefined } };
    const result = await pi.tool("bash").execute(toolCallId, input, undefined, undefined, toolCtx);
    return { blocked: false, result };
}

test("a replay call with no recorded result is never run by pi's bash", async () => {
    const pi = await load();
    await runAsPi(pi, replayId());
    assert.equal(existsSync(marker), false, "bash ran the replayed command a second time");
});

test("after pi loads the extension again (new session, resume), replay calls still never run", async () => {
    await load(); // the first session
    const pi = await load(); // pi reuses the cached module for the next session, with fresh tools
    assert.ok(pi.registered.has("bash"), "the second load registered no bash wrapper");
    assert.ok(canRenderCursorToolNatively("bash"));
    await runAsPi(pi, replayId());
    assert.equal(existsSync(marker), false, "bash ran the replayed command a second time");
});

test("the tool_call guard blocks a replay call even when the bash wrapper is missing", async () => {
    const pi = await load();
    pi.registered.delete("bash"); // as if another extension had replaced it
    const { blocked } = await runAsPi(pi, replayId());
    assert.equal(blocked, true);
    assert.equal(existsSync(marker), false);
});

test("a replay call with Cursor's recorded result returns that result without running", async () => {
    const pi = await load();
    const id = replayId();
    const recorded = recordCursorNativeToolDisplay({
        id,
        toolName: "bash",
        args: { command: "touch x" },
        result: { content: [{ type: "text", text: "recorded by Cursor" }] },
        isError: false,
    });
    assert.ok(recorded);
    const { blocked, result } = await runAsPi(pi, id);
    assert.equal(blocked, false);
    assert.equal(result.content[0].text, "recorded by Cursor");
    assert.equal(existsSync(marker), false);
});

test("ordinary (non-replay) bash calls still run", async () => {
    const pi = await load();
    const { blocked } = await runAsPi(pi, "toolu_regular_123");
    assert.equal(blocked, false);
    assert.equal(existsSync(marker), true);
});

test("after a finished Cursor turn's replay results, the provider sends nothing to Cursor again", async () => {
    const { endsWithCursorReplayResult } = await import("../src/cursor-process.ts");
    const user = { role: "user", content: "Run the migration", timestamp: 0 };
    const call = (id: string) => ({
        role: "toolResult",
        toolCallId: id,
        toolName: "bash",
        content: [],
        isError: false,
        timestamp: 0,
    });
    const ctx = (...messages: any[]) => ({ messages }) as any;
    assert.equal(endsWithCursorReplayResult(ctx(user, call(replayId()))), true);
    assert.equal(endsWithCursorReplayResult(ctx(user, call("toolu_regular"))), false);
    assert.equal(endsWithCursorReplayResult(ctx(user)), false);
});

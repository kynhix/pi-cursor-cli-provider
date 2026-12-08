// Pi's summarization calls must be recognized so they run as one-off read-only Cursor chats.
// Normal turns must not be: they can arrive without pi tools and must keep resuming the session's chat.
import assert from "node:assert/strict";
import { test } from "node:test";
import { isPiSummarizationRequest } from "../src/index.ts";

test("recognizes pi's compaction and branch summary prompt", () => {
    const systemPrompt =
        "You are a context summarization assistant. Your task is to read a conversation between a user and an AI assistant, then produce a structured summary following the exact format specified.";
    assert.equal(isPiSummarizationRequest({ systemPrompt }), true);
});

test("recognizes pi's bug report summary prompt", () => {
    const systemPrompt = "You are helping a user file a bug report about pi, the coding agent they are talking to.";
    assert.equal(isPiSummarizationRequest({ systemPrompt }), true);
});

test("does not treat a normal turn as a summary, with or without tools", () => {
    assert.equal(
        isPiSummarizationRequest({ systemPrompt: "You are an expert coding assistant operating inside pi." }),
        false,
    );
    assert.equal(isPiSummarizationRequest({ systemPrompt: undefined }), false);
});

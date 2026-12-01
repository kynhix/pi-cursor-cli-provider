/**
 * Cursor's askQuestion tool, asked in pi instead.
 *
 * In --print mode the Cursor CLI answers every askQuestion call itself with "Questions skipped by
 * the user", so the model carries on as if you had skipped them. The provider stops the run when
 * the call starts, shows the questions in the chat, and once the turn has settled asks them in
 * pi's own dialogs. The answers go back as the next user message, which resumes the same session.
 */
import type { ExtensionUIContext } from "@earendil-works/pi-coding-agent";

export const ASK_QUESTION_CLI_KEY = "askQuestionToolCall";

export interface CursorQuestionOption {
    id: string;
    label: string;
}

export interface CursorQuestion {
    id: string;
    prompt: string;
    options: CursorQuestionOption[];
    allowMultiple: boolean;
}

export interface CursorQuestionSet {
    title?: string;
    questions: CursorQuestion[];
}

export interface CursorQuestionAnswer {
    question: CursorQuestion;
    answer: string;
}

const OWN_ANSWER = "✎ Type my own answer";

const str = (value: unknown): string | undefined =>
    typeof value === "string" && value.trim() ? value.trim() : undefined;

/** Read askQuestion's arguments. Undefined when there is no question to ask. */
export function parseAskQuestionArgs(args: unknown): CursorQuestionSet | undefined {
    if (!args || typeof args !== "object") return undefined;
    const raw = (args as { questions?: unknown }).questions;
    if (!Array.isArray(raw)) return undefined;
    const questions: CursorQuestion[] = [];
    for (const [i, q] of raw.entries()) {
        if (!q || typeof q !== "object") continue;
        const record = q as Record<string, unknown>;
        const prompt = str(record.prompt) ?? str(record.question);
        if (!prompt) continue;
        const options = (Array.isArray(record.options) ? record.options : [])
            .map((o, j): CursorQuestionOption | undefined => {
                if (typeof o === "string") return str(o) ? { id: String(j), label: o.trim() } : undefined;
                if (!o || typeof o !== "object") return undefined;
                const label = str((o as Record<string, unknown>).label);
                return label ? { id: str((o as Record<string, unknown>).id) ?? String(j), label } : undefined;
            })
            .filter((o): o is CursorQuestionOption => o !== undefined);
        const allowMultiple = record.allowMultiple === true || record.allow_multiple === true;
        questions.push({ id: str(record.id) ?? `q${i + 1}`, prompt, options, allowMultiple });
    }
    if (questions.length === 0) return undefined;
    return { title: str((args as { title?: unknown }).title), questions };
}

/** The questions as chat text, so they are on record whether or not they are answered in a dialog. */
export function formatQuestionsText(set: CursorQuestionSet): string {
    const lines: string[] = [set.title ? `**${set.title}**` : "**Questions for you**", ""];
    set.questions.forEach((q, i) => {
        lines.push(`${set.questions.length > 1 ? `${i + 1}. ` : ""}${q.prompt}`);
        for (const o of q.options) lines.push(`   - ${o.label}`);
        if (q.allowMultiple && q.options.length) lines.push("   (more than one can apply)");
        lines.push("");
    });
    return `\n\n${lines.join("\n").trimEnd()}\n`;
}

/** The user message that carries the answers back to the model. */
export function formatAnswersMessage(set: CursorQuestionSet, answers: CursorQuestionAnswer[]): string {
    const lines = [`Answers to your questions${set.title ? ` (${set.title})` : ""}:`, ""];
    answers.forEach(({ question, answer }, i) => {
        lines.push(`${answers.length > 1 ? `${i + 1}. ` : ""}${question.prompt}`);
        lines.push(`   Answer: ${answer}`);
        lines.push("");
    });
    return lines.join("\n").trimEnd();
}

/**
 * Ask each question in pi's dialogs. Returns undefined if the user dismisses one,
 * leaving the questions in the chat to answer by typing.
 */
export async function askQuestionsInPi(
    ui: ExtensionUIContext,
    set: CursorQuestionSet,
): Promise<CursorQuestionAnswer[] | undefined> {
    const answers: CursorQuestionAnswer[] = [];
    for (const [i, question] of set.questions.entries()) {
        const counter = set.questions.length > 1 ? `(${i + 1}/${set.questions.length}) ` : "";
        const title = `${counter}${question.prompt}`;
        let answer: string | undefined;
        if (question.options.length > 0) {
            const hint = question.allowMultiple ? `${OWN_ANSWER} (to pick several)` : OWN_ANSWER;
            const choice = await ui.select(title, [...question.options.map((o) => o.label), hint]);
            if (choice === undefined) return undefined;
            answer = choice === hint ? await ui.input(title, "Your answer") : choice;
        } else {
            answer = await ui.input(title, "Your answer");
        }
        if (answer === undefined || !answer.trim()) return undefined;
        answers.push({ question, answer: answer.trim() });
    }
    return answers;
}

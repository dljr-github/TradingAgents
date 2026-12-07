// SPDX-License-Identifier: Apache-2.0
/**
 * Model calls on a GitHub Copilot subscription, at api.githubcopilot.com with the GitHub OAuth token as
 * the bearer. Copilot serves each model on its own set of APIs: Claude on Anthropic's Messages API
 * (and Chat Completions), Gemini on Chat Completions, GPT-5 and later and Grok on OpenAI's Responses API
 * only, some on more than one. Its model list (GET /models) says which, along with each model's window,
 * output cap and reasoning levels, so it is read once per token and each model is sent where it is
 * served: Messages first (Claude thinks there, and shows a summary of it), then Responses, then Chat
 * Completions (a model listed on none of them, or a list not read, tries Chat Completions and then
 * Responses). Copilot refuses some models an API it lists ("no model endpoints available"); such a model
 * moves to the next before anything is written.
 *
 * Copilot answers only requests that name an editor integration, so those headers go with every
 * request; the token goes only to Copilot's own origin.
 */
import { createAnthropic } from "@ai-sdk/anthropic";
import { createOpenAI } from "@ai-sdk/openai";
import { createOpenAICompatible } from "@ai-sdk/openai-compatible";
import type { JSONValue } from "ai";
import {
  type ModelChunk,
  type ModelClient,
  type ModelRequest,
  message,
  REASONING_LEVELS,
  type ReasoningLevel,
} from "../contracts/index.js";
import { REQUEST_MS } from "../contracts/limits.js";
import { AiSdkModelClient, OVERFLOW, type ProviderClassifier } from "./ai-sdk.js";
import { promptCacheKey } from "./hosted.js";

export const COPILOT_API_BASE = "https://api.githubcopilot.com";

/** The editor integration Copilot is told it serves; it refuses requests that name none. */
const COPILOT_HEADERS: Readonly<Record<string, string>> = {
  "Copilot-Integration-Id": "vscode-chat",
  "Editor-Version": "vscode/1.100.0",
  "Editor-Plugin-Version": "copilot-chat/0.30.0",
  "User-Agent": "GitHubCopilotChat/0.30.0",
};

/** What Copilot's model list says of one model. */
export type CopilotModel = {
  id: string;
  name: string;
  /** The APIs it is served on ("/chat/completions", "/responses", ...), when the list says. */
  endpoints?: string[];
  /** Its context window and output cap in tokens, when listed. */
  contextWindow?: number;
  maxOutput?: number;
  /** The reasoning levels it takes, least first, when it takes any the app knows. */
  efforts?: ReasoningLevel[];
  /** Whether it thinks as it sees fit (Claude's adaptive thinking), which a request may ask to summarize. */
  adaptive?: boolean;
  /** Whether Copilot offers it to choose: a chat model, enabled for the account, on an API the app speaks. */
  pickable: boolean;
};

/** Who a Copilot model's replay data may be sent back to. */
export function copilotReplayKey(model: string): string {
  return `copilot ${COPILOT_API_BASE} ${model}`;
}

/** `fetch` that adds the token and the integration headers, for Copilot's own origin only. */
export function copilotFetch(
  token: string,
  fetchImpl: typeof globalThis.fetch = fetch,
): typeof globalThis.fetch {
  const origin = new URL(COPILOT_API_BASE).origin;
  // A wrapper lacks the `preconnect` that Bun's fetch type adds, so it is asserted to the fetch type.
  return (async (input, init) => {
    const url = new URL(input instanceof Request ? input.url : String(input));
    if (url.origin !== origin) throw new Error(`refusing to send the GitHub token to ${url.origin}`);
    const headers = new Headers(init?.headers);
    for (const [name, value] of Object.entries(COPILOT_HEADERS)) headers.set(name, value);
    headers.set("Authorization", `Bearer ${token}`);
    // The SDKs' own key header carries a placeholder; Copilot reads only the bearer.
    headers.delete("x-api-key");
    return fetchImpl(input, { ...init, headers, redirect: "error" });
  }) as typeof globalThis.fetch;
}

const APIS = ["/v1/messages", "/chat/completions", "/responses"];

/** How long a model list that could not be read is left before it is asked for again. */
const LIST_RETRY_MS = 60_000;

/** The marker of Copilot's refusal of a model on the API asked, kept in the error a step ends with. */
const NOT_SERVED = /no model endpoints available/i;

/** One entry of Copilot's list as the app reads it; undefined for an entry without an id. */
function readModel(raw: unknown): CopilotModel | undefined {
  if (typeof raw !== "object" || raw === null) return undefined;
  const entry = raw as Record<string, unknown>;
  if (typeof entry.id !== "string" || !entry.id) return undefined;
  const capabilities = (entry.capabilities ?? {}) as Record<string, unknown>;
  const limits = (capabilities.limits ?? {}) as Record<string, unknown>;
  const supports = (capabilities.supports ?? {}) as Record<string, unknown>;
  const endpoints = Array.isArray(entry.supported_endpoints)
    ? entry.supported_endpoints.filter((value): value is string => typeof value === "string")
    : undefined;
  // Only levels the app can name are kept: another could not be saved or asked for.
  const efforts = Array.isArray(supports.reasoning_effort)
    ? supports.reasoning_effort
        .filter((value): value is (typeof REASONING_LEVELS)[number] =>
          (REASONING_LEVELS as readonly unknown[]).includes(value),
        )
        .sort((a, b) => REASONING_LEVELS.indexOf(a) - REASONING_LEVELS.indexOf(b))
    : undefined;
  const count = (value: unknown) =>
    typeof value === "number" && Number.isInteger(value) && value > 0 ? value : undefined;
  const contextWindow = count(limits.max_context_window_tokens);
  const maxOutput = count(limits.max_output_tokens);
  const policy = (entry.policy ?? {}) as Record<string, unknown>;
  const pickable =
    (capabilities.type ?? "chat") === "chat" &&
    entry.model_picker_enabled !== false &&
    policy.state !== "disabled" &&
    (endpoints === undefined || endpoints.some((endpoint) => APIS.includes(endpoint)));
  return {
    id: entry.id,
    name: typeof entry.name === "string" && entry.name ? entry.name : entry.id,
    ...(endpoints ? { endpoints } : {}),
    ...(contextWindow ? { contextWindow } : {}),
    ...(maxOutput ? { maxOutput } : {}),
    ...(efforts?.length ? { efforts } : {}),
    ...(supports.adaptive_thinking === true ? { adaptive: true } : {}),
    pickable,
  };
}

/** A model list Copilot would not give, with its status when it answered. */
export class CopilotListError extends Error {
  constructor(
    message: string,
    readonly status?: number,
  ) {
    super(message);
    this.name = "CopilotListError";
  }
}

/**
 * Each token's model list, read once; a list that could not be read is asked for again after a minute,
 * so a step does not wait for a list that keeps failing.
 */
const lists = new Map<string, Promise<CopilotModel[]>>();
/** Each token's last list read, for what must be known at once (a window, an output cap). */
const settled = new Map<string, CopilotModel[]>();
/** The reads that failed, which a person's own ask (the model picker) does not wait out. */
const failed = new WeakSet<Promise<CopilotModel[]>>();
/** The reads under way, which the app ends when it closes rather than waiting them out. */
const reading = new Set<AbortController>();

/** Ends every model-list read under way: a list a closing app no longer needs does not hold it open. */
export function stopCopilotReads(): void {
  for (const controller of reading) controller.abort();
  reading.clear();
}
/** The reads that named no models, which a person's own ask reads again (the account may have changed). */
const emptied = new WeakSet<Promise<CopilotModel[]>>();

/** Copilot's models for the account the token belongs to, in its order, each id once. */
export function copilotModels(
  token: string,
  fetchImpl: typeof globalThis.fetch = fetch,
  { fresh = false }: { fresh?: boolean } = {},
): Promise<CopilotModel[]> {
  const known = lists.get(token);
  if (known && !(fresh && (failed.has(known) || emptied.has(known)))) return known;
  const stop = new AbortController();
  reading.add(stop);
  const read = (async () => {
    const response = await copilotFetch(token, fetchImpl)(`${COPILOT_API_BASE}/models`, {
      signal: AbortSignal.any([AbortSignal.timeout(REQUEST_MS.modelProbe * 2), stop.signal]),
    });
    if (!response.ok) {
      // The body's words, never the token should Copilot repeat it.
      const said = bodyReason(await response.text().catch(() => ""))
        .split(token)
        .join("***")
        .slice(0, 200);
      throw new CopilotListError(
        `Copilot's model list answered ${response.status}${said ? `: ${said}` : ""}`,
        response.status,
      );
    }
    const body = (await response.json()) as { data?: unknown };
    // A list without its data is not an account without models: it is read again later.
    if (!Array.isArray(body.data)) throw new CopilotListError("Copilot's model list came without its models");
    const seen = new Set<string>();
    return body.data.map(readModel).filter((model): model is CopilotModel => {
      if (!model || seen.has(model.id)) return false;
      seen.add(model.id);
      return true;
    });
  })();
  lists.set(token, read);
  void read.then(
    () => reading.delete(stop),
    () => reading.delete(stop),
  );
  read.then(
    (models) => {
      if (lists.get(token) === read) settled.set(token, models);
      if (!models.length) emptied.add(read);
    },
    () => {},
  );
  read.catch(() => {
    failed.add(read);
    const retry = setTimeout(() => {
      if (lists.get(token) === read) lists.delete(token);
    }, LIST_RETRY_MS);
    retry.unref?.();
  });
  return read;
}

/**
 * A window every chat model Copilot serves has (its least is 200k), assumed while its list cannot be read:
 * the app's general fallback (32k) is too small for a session's own first request.
 */
const UNLISTED_WINDOW = 128_000;

/** How long a session's start waits for the list before it starts with the window every model has. */
const START_WAIT_MS = 2_000;

/** The model's entry in the last list read for the token, without waiting for one. */
export function copilotListed(token: string, model: string): CopilotModel | undefined {
  return settled.get(token)?.find((entry) => entry.id === model);
}

/**
 * The context window Copilot lists for the model; a window every Copilot model has, while the list
 * cannot be read or is slow to come (the list read goes on, and the session takes the model's own
 * window from the next question once it has come: see copilotListed).
 */
export async function copilotWindow(
  token: string,
  model: string,
  fetchImpl?: typeof globalThis.fetch,
): Promise<number | undefined> {
  let timer: ReturnType<typeof setTimeout> | undefined;
  const late = new Promise<"late">((resolve) => {
    timer = setTimeout(() => resolve("late"), START_WAIT_MS);
  });
  try {
    const models = await Promise.race([copilotModels(token, fetchImpl), late]);
    if (models === "late") return UNLISTED_WINDOW;
    // A model the list does not name has no window to say; its first request says why.
    // A model the list does not name gets the same: its first request says it is not offered.
    const entry = models.find((listed) => listed.id === model);
    return entry ? entry.contextWindow : UNLISTED_WINDOW;
  } catch {
    return UNLISTED_WINDOW;
  } finally {
    clearTimeout(timer);
  }
}

type Api = "messages" | "chat" | "responses";

/** The APIs in the order a model is tried on them, and the path each is listed under. */
// A model listed on both Chat Completions and Responses (MAI's) is tried on Responses first: Chat
// Completions refuses some of them, and Responses keeps their reasoning.
const ORDER: readonly (readonly [Api, string])[] = [
  ["messages", "/v1/messages"],
  ["responses", "/responses"],
  ["chat", "/chat/completions"],
];

/**
 * The APIs a model may be sent to, in order: those the list names, else (a model listed without them,
 * or a list not read) Chat Completions and then Responses.
 */
function apisOf(info: CopilotModel | undefined): Api[] {
  const listed = ORDER.filter(([, path]) => info?.endpoints?.includes(path)).map(([api]) => api);
  return listed.length ? listed : ["chat", "responses"];
}

/**
 * The effort a step asks for: the least the model takes when the step does not think, else the level
 * set (or the nearest above it the model takes, else its most); nothing for a model without levels, or
 * when the level is left to the provider.
 */
function effortOf(
  efforts: readonly ReasoningLevel[] | undefined,
  level: ReasoningLevel | undefined,
  thinking: boolean | undefined,
): ReasoningLevel | undefined {
  if (!efforts?.length) return undefined;
  if (thinking === false) return efforts[0];
  if (!level || level === "provider-default") return undefined;
  if (efforts.includes(level)) return level;
  const at = REASONING_LEVELS.indexOf(level);
  return (
    efforts.find((effort) => REASONING_LEVELS.indexOf(effort as (typeof REASONING_LEVELS)[number]) > at) ??
    efforts.at(-1)
  );
}

/** The reason in an error body: its message when it is JSON, else its text; cut short. */
function bodyReason(body: string | undefined): string {
  const text = body?.trim() ?? "";
  if (!text) return "";
  try {
    const parsed = JSON.parse(text) as { error?: { message?: unknown } | string; message?: unknown };
    const said =
      typeof parsed.error === "string"
        ? parsed.error
        : typeof parsed.error?.message === "string"
          ? parsed.error.message
          : typeof parsed.message === "string"
            ? parsed.message
            : "";
    return said.trim().slice(0, 300);
  } catch {
    return text.slice(0, 300);
  }
}

const SIGNED_OUT =
  /unauthori[sz]ed|authentication|invalid_api_key|bad credentials|token expired|expired token/i;
const QUOTA = /quota/i;
/** Whether a failure came as an error frame in a stream (none, or one the SDK kept as the body). */
function streamFrame(body: string | undefined): boolean {
  return body === undefined || /"sequence_number"|"type"\s*:\s*"(?:error|response\.failed)"/.test(body);
}

const FILTERED = /content_filter|content management policy/i;

/**
 * `fetch` whose Chat Completions stream names the reasoning as the SDK reads it: Copilot sends a
 * model's thinking (Gemini's, Claude's) as `reasoning_text`, the SDK reads `reasoning_content`. The
 * stream is rewritten a line at a time, so a name split between chunks is still found.
 */
function readableReasoning(fetchImpl: typeof globalThis.fetch): typeof globalThis.fetch {
  return (async (input, init) => {
    const response = await fetchImpl(input, init);
    if (
      !response.ok ||
      !response.body ||
      !(response.headers.get("content-type") ?? "").includes("text/event-stream")
    )
      return response;
    let rest = "";
    const rename = (line: string) => line.replace(/"reasoning_text"(\s*):/g, '"reasoning_content"$1:');
    const body = response.body
      .pipeThrough(new TextDecoderStream())
      .pipeThrough(
        new TransformStream<string, string>({
          transform(chunk, controller) {
            const lines = (rest + chunk).split("\n");
            rest = lines.pop() ?? "";
            if (lines.length) controller.enqueue(`${lines.map(rename).join("\n")}\n`);
          },
          flush(controller) {
            if (rest) controller.enqueue(rename(rest));
          },
        }),
      )
      .pipeThrough(new TextEncoderStream());
    return new Response(body, {
      status: response.status,
      statusText: response.statusText,
      headers: response.headers,
    });
  }) as typeof globalThis.fetch;
}

/** The efforts Anthropic's API takes. */
const ANTHROPIC_EFFORTS: readonly ReasoningLevel[] = ["low", "medium", "high", "xhigh", "max"];

export function copilotClient({
  model,
  token,
  tokenFrom,
  reasoning,
  fetch: fetchImpl = fetch,
  stallMs,
}: {
  model: string;
  /** The GitHub OAuth token, sent only to Copilot. */
  token: string;
  /** The variable the token was taken from, when it was: a refusal names it, as it hides any gh sign-in. */
  tokenFrom?: string;
  /** How much it reasons when it thinks; the provider's default when unset. */
  reasoning?: ReasoningLevel;
  fetch?: typeof globalThis.fetch;
  /** How long a request may send nothing before it is ended as stalled. */
  stallMs?: number;
}): ModelClient {
  // The SDKs require a key; the token is set per request by the fetch wrapper.
  const signed = copilotFetch(token, fetchImpl);
  const placeholder = "signed-in-with-github";
  const sdk = {
    messages: () =>
      createAnthropic({ baseURL: `${COPILOT_API_BASE}/v1`, apiKey: placeholder, fetch: signed })(model),
    // Chat Completions through the SDK that reads a model's thinking from the stream.
    chat: () =>
      createOpenAICompatible({
        name: "copilot",
        baseURL: COPILOT_API_BASE,
        apiKey: placeholder,
        fetch: readableReasoning(signed),
        includeUsage: true,
      }).chatModel(model),
    responses: () =>
      createOpenAI({ baseURL: COPILOT_API_BASE, apiKey: placeholder, fetch: signed }).responses(model),
  };
  /** Copilot's whole list, once read: an answer refusing a model it does not name says so. */
  let catalog: CopilotModel[] | undefined;
  const classify: ProviderClassifier = ({ status, code, type, body, message: said, retryable }) => {
    // Copilot answers with plain text, which the SDK does not read into its message (and over HTTP/2 there
    // is no status text either): the body's own words are the reason, else the SDK's, else the status.
    const reason = bodyReason(body) || said.trim() || (status ? `HTTP ${status}` : "no reason given");
    const marks = `${code ?? ""} ${type ?? ""}`;
    const text = `${said} ${body ?? ""} ${marks}`;
    // A model the account's list does not name: say which it does.
    if (
      catalog &&
      !catalog.some((entry) => entry.id === model) &&
      !OVERFLOW.test(text) &&
      (status === 400 || status === 404 || NOT_SERVED.test(text))
    ) {
      const offered = catalog.filter((entry) => entry.pickable).map((entry) => entry.id);
      return {
        kind: "provider",
        message: message("copilot.notListed", { model, models: offered.join(", ") }),
        retryable: false,
      };
    }
    // The refusal is kept in the message, which the step's caller reads to move the model to the next API.
    if (NOT_SERVED.test(text))
      return {
        kind: "provider",
        message: NOT_SERVED.test(reason) ? reason : `${reason} (no model endpoints available)`,
        retryable: false,
      };
    // A token refused, by status or (inside a stream that began well) by its code.
    if (
      status === 401 ||
      SIGNED_OUT.test(marks) ||
      (status === 403 &&
        !QUOTA.test(text) &&
        /credential|\btoken\b|access tokens?|expired|unauthori[sz]ed/i.test(text))
    )
      return {
        kind: "auth",
        message: tokenFrom
          ? message("copilot.refusedVariable", { said: reason, name: tokenFrom })
          : message("copilot.refused", { said: reason }),
        retryable: false,
      };
    if (status === 403 && !QUOTA.test(text))
      return { kind: "auth", message: message("copilot.forbidden", { said: reason }), retryable: false };
    // A plan's allowance spent does not come back within a step's retries.
    // (Inside a stream, the SDK gives an unknown code a 500: its code then says quota.)
    // A server error that only mentions a quota (its quota service down, say) is still worth retrying.
    if (
      QUOTA.test(text) &&
      status !== 400 &&
      status !== 413 &&
      // (An error frame inside a stream, before or after output, carries Copilot's own words.)
      (status === undefined || status < 500 || QUOTA.test(marks) || streamFrame(body))
    )
      return {
        kind: "rate_limited",
        message: message("copilot.limited", { said: reason }),
        retryable: false,
      };
    if (status === 429 || /rate_limit/i.test(marks))
      return { kind: "rate_limited", message: message("copilot.busy", { said: reason }), retryable: true };
    // A filtered prompt is filtered again.
    if (FILTERED.test(text)) return { kind: "provider", message: reason, retryable: false };
    // Otherwise the shared rules decide, unless they would have no words to show.
    if (!said.trim()) {
      const refusedLength = status === undefined || status === 400 || status === 413;
      if (refusedLength && OVERFLOW.test(`${reason} ${marks}`))
        return { kind: "context", message: reason, retryable: false };
      return { kind: "provider", message: reason, retryable };
    }
    return undefined;
  };
  const identity = { replayKey: copilotReplayKey(model), classify };

  /** The model's entry as last read from Copilot's list; each step's options read it when sent. */
  let latest: CopilotModel | undefined;
  const clients = new Map<Api, ModelClient>();
  const clientFor = (api: Api): ModelClient => {
    const known = clients.get(api);
    if (known) return known;
    const options = (request: ModelRequest) => {
      const efforts = latest?.efforts;
      const thinking = request.sampling?.thinking;
      const effort = effortOf(efforts, reasoning, thinking);
      // Copilot's own models take no sampling settings from the app; they sample as they are served.
      if (api === "messages") {
        // Claude thinks adaptively and shows nothing of it unless a summary is asked for; a step that
        // skips thinking asks for none, at the least effort.
        const anthropic: Record<string, JSONValue> = {
          ...(latest?.adaptive && thinking !== false && reasoning !== "none"
            ? { thinking: { type: "adaptive", display: "summarized" } }
            : {}),
          ...(effort && ANTHROPIC_EFFORTS.includes(effort) ? { effort } : {}),
        };
        return { sampling: {}, providerOptions: { anthropic } };
      }
      if (api === "chat")
        return {
          sampling: {},
          providerOptions: { copilot: { ...(effort ? { reasoningEffort: effort } : {}) } },
        };
      const openai: Record<string, JSONValue> = {
        // Kept by the client and sent back with each request, never stored by Copilot.
        store: false,
        // A model listed with levels reasons, whatever its name: the SDK knows only OpenAI's names,
        // and sends a level, a summary and the encrypted reasoning back only for a reasoning model.
        ...(efforts?.length ? { forceReasoning: true } : {}),
        ...(effort ? { reasoningEffort: effort, reasoningSummary: "auto" } : {}),
        ...promptCacheKey(request),
      };
      return { sampling: {}, providerOptions: { openai } };
    };
    const client = new AiSdkModelClient(sdk[api](), model, options, stallMs, identity);
    clients.set(api, client);
    return client;
  };

  /** The API the model is sent to, once the list has said (or Copilot has refused the other). */
  let api: Api | undefined;
  let guessed = false;
  return {
    model,
    replayKey: identity.replayKey,
    keepsReasoning: "turn",
    // The cap each request is held to below, once the list has said it: a step asked again for more
    // is held to it too.
    outputCap: () => latest?.maxOutput,
    async *stream(request: ModelRequest, signal?: AbortSignal): AsyncIterable<ModelChunk> {
      // A step cancelled while the list is read is not held up by it; the step itself then ends at once.
      let onAbort: (() => void) | undefined;
      const info = await Promise.race([
        copilotModels(token, fetchImpl).then(
          (models) => {
            catalog = models;
            return models.find((entry) => entry.id === model);
          },
          () => undefined,
        ),
        new Promise<undefined>((resolve) => {
          onAbort = () => resolve(undefined);
          if (signal?.aborted) resolve(undefined);
          else signal?.addEventListener("abort", onAbort, { once: true });
        }),
      ]).finally(() => {
        if (onAbort) signal?.removeEventListener("abort", onAbort);
      });
      if (info) {
        latest = info;
        // A move to Responses made without a list was a guess: the list now says where the model is served.
        if (guessed) {
          api = undefined;
          guessed = false;
        }
      }
      // The APIs this step may go to, in order: from the one the model was last served on.
      const apis = apisOf(latest);
      const from = api && apis.includes(api) ? apis.indexOf(api) : 0;
      // An output cap over the model's own is refused by some models, so it is held to the model's.
      const cap = latest?.maxOutput;
      const capped =
        cap !== undefined && request.maxOutputTokens !== undefined
          ? { ...request, maxOutputTokens: Math.min(request.maxOutputTokens, cap) }
          : request;
      for (let at = from; at < apis.length; at++) {
        const use = apis[at] as Api;
        // A model listed on this API is kept on it; one tried without a list is a guess, until it lists.
        if (latest || at > from) {
          api = use;
          guessed = !latest;
        }
        const next = apis[at + 1];
        let written = false;
        let refused = false;
        for await (const chunk of clientFor(use).stream(capped, signal)) {
          // Refused before anything was written, where another API may serve it: the step moves on.
          if (!written && next && chunk.type === "error" && NOT_SERVED.test(chunk.error.message)) {
            refused = true;
            break;
          }
          written = true;
          yield chunk;
        }
        if (!refused) return;
      }
    },
  };
}

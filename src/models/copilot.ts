// SPDX-License-Identifier: Apache-2.0
/**
 * Model calls on a GitHub Copilot subscription, at api.githubcopilot.com with the GitHub OAuth token as
 * the bearer. Copilot speaks OpenAI's APIs but serves each model on its own set of them: Claude and
 * Gemini on Chat Completions, GPT-5 and later and Grok on the Responses API only, some on both. Its
 * model list (GET /models) says which, along with each model's window, output cap and reasoning levels,
 * so it is read once per token and each model is sent where it is served. A model that lists both is
 * tried on Chat Completions first; Copilot refuses that for some ("no model endpoints available"), and
 * such a model moves to the Responses API before anything is written.
 *
 * Copilot answers only requests that name an editor integration, so those headers go with every
 * request; the token goes only to Copilot's own origin.
 */
import { createOpenAI } from "@ai-sdk/openai";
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
import { AiSdkModelClient, type ProviderClassifier } from "./ai-sdk.js";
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
    return fetchImpl(input, { ...init, headers, redirect: "error" });
  }) as typeof globalThis.fetch;
}

const APIS = ["/chat/completions", "/responses"];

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
    pickable,
  };
}

/**
 * Each token's model list, read once; a list that could not be read is asked for again after a minute,
 * so a step does not wait for a list that keeps failing.
 */
const lists = new Map<string, Promise<CopilotModel[]>>();

/** Copilot's models for the account the token belongs to, in its order, each id once. */
export function copilotModels(
  token: string,
  fetchImpl: typeof globalThis.fetch = fetch,
): Promise<CopilotModel[]> {
  const known = lists.get(token);
  if (known) return known;
  const read = (async () => {
    const response = await copilotFetch(token, fetchImpl)(`${COPILOT_API_BASE}/models`, {
      signal: AbortSignal.timeout(REQUEST_MS.modelProbe * 3),
    });
    if (!response.ok) {
      await response.body?.cancel().catch(() => {});
      throw new Error(`Copilot's model list answered ${response.status}`);
    }
    const body = (await response.json()) as { data?: unknown };
    const seen = new Set<string>();
    return (Array.isArray(body.data) ? body.data : [])
      .map(readModel)
      .filter((model): model is CopilotModel => {
        if (!model || seen.has(model.id)) return false;
        seen.add(model.id);
        return true;
      });
  })();
  lists.set(token, read);
  read.catch(() => {
    const retry = setTimeout(() => {
      if (lists.get(token) === read) lists.delete(token);
    }, LIST_RETRY_MS);
    retry.unref?.();
  });
  return read;
}

/** The model's entry in the list, or undefined when it is not listed or the list cannot be read. */
async function listed(token: string, model: string, fetchImpl?: typeof globalThis.fetch) {
  try {
    return (await copilotModels(token, fetchImpl)).find((entry) => entry.id === model);
  } catch {
    return undefined;
  }
}

/** The context window Copilot lists for the model, if it lists one. */
export async function copilotWindow(
  token: string,
  model: string,
  fetchImpl?: typeof globalThis.fetch,
): Promise<number | undefined> {
  return (await listed(token, model, fetchImpl))?.contextWindow;
}

type Api = "chat" | "responses";

/** Responses only for a model served there and not on Chat Completions; an unknown model takes Chat. */
function firstApi(info: CopilotModel | undefined): Api {
  const endpoints = info?.endpoints;
  return endpoints?.includes("/responses") && !endpoints.includes("/chat/completions") ? "responses" : "chat";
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

export function copilotClient({
  model,
  token,
  reasoning,
  fetch: fetchImpl = fetch,
  stallMs,
}: {
  model: string;
  /** The GitHub OAuth token, sent only to Copilot. */
  token: string;
  /** How much it reasons when it thinks; the provider's default when unset. */
  reasoning?: ReasoningLevel;
  fetch?: typeof globalThis.fetch;
  /** How long a request may send nothing before it is ended as stalled. */
  stallMs?: number;
}): ModelClient {
  const provider = createOpenAI({
    baseURL: COPILOT_API_BASE,
    // The SDK requires a key; the token is set per request by the fetch wrapper.
    apiKey: "signed-in-with-github",
    fetch: copilotFetch(token, fetchImpl),
  });
  const classify: ProviderClassifier = ({ status, body, message: said }) => {
    const text = `${said} ${body ?? ""}`;
    // Copilot's body is plain text: the refusal is kept in the message, which the step's caller reads.
    if (NOT_SERVED.test(text))
      return {
        kind: "provider",
        message: NOT_SERVED.test(said) ? said : `${said} (no model endpoints available)`,
        retryable: false,
      };
    if (status === 401 || (status === 403 && /credential|token|expired|unauthori[sz]ed/i.test(text)))
      return {
        kind: "auth",
        message: message("copilot.refused", { said: said || String(status) }),
        retryable: false,
      };
    if (status === 403)
      return { kind: "auth", message: message("copilot.forbidden", { said }), retryable: false };
    if (status === 429 && /quota|limit/i.test(text))
      return { kind: "rate_limited", message: message("copilot.limited", { said }), retryable: true };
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
      const effort = effortOf(efforts, reasoning, request.sampling?.thinking);
      const openai: Record<string, JSONValue> =
        api === "responses"
          ? {
              // Kept by the client and sent back with each request, never stored by Copilot.
              store: false,
              // A model listed with levels reasons, whatever its name: the SDK knows only OpenAI's names,
              // and sends a level, a summary and the encrypted reasoning back only for a reasoning model.
              ...(efforts?.length ? { forceReasoning: true } : {}),
              ...(effort ? { reasoningEffort: effort, reasoningSummary: "auto" } : {}),
              ...promptCacheKey(request),
            }
          : { ...(effort ? { reasoningEffort: effort } : {}) };
      // Copilot's own models take no sampling settings from the app; they sample as they are served.
      return { sampling: {}, providerOptions: { openai } };
    };
    const client = new AiSdkModelClient(
      api === "responses" ? provider.responses(model) : provider.chat(model),
      model,
      options,
      stallMs,
      identity,
    );
    clients.set(api, client);
    return client;
  };

  /** The API the model is sent to, once the list has said (or Copilot has refused the other). */
  let api: Api | undefined;
  return {
    model,
    replayKey: identity.replayKey,
    keepsReasoning: "turn",
    async *stream(request: ModelRequest, signal?: AbortSignal): AsyncIterable<ModelChunk> {
      // A step cancelled while the list is read is not held up by it; the step itself then ends at once.
      const info = await Promise.race([
        listed(token, model, fetchImpl),
        new Promise<undefined>((resolve) => {
          if (signal?.aborted) resolve(undefined);
          signal?.addEventListener("abort", () => resolve(undefined), { once: true });
        }),
      ]);
      if (info) latest = info;
      // Without a list the step goes to Chat Completions, and the choice waits for a list that says.
      const use = api ?? firstApi(latest);
      if (latest) api = use;
      // An output cap over the model's own is refused by some models, so it is held to the model's.
      const cap = latest?.maxOutput;
      const capped =
        cap !== undefined && request.maxOutputTokens !== undefined
          ? { ...request, maxOutputTokens: Math.min(request.maxOutputTokens, cap) }
          : request;
      let written = false;
      for await (const chunk of clientFor(use).stream(capped, signal)) {
        if (
          !written &&
          chunk.type === "error" &&
          use === "chat" &&
          NOT_SERVED.test(chunk.error.message) &&
          latest?.endpoints?.includes("/responses")
        ) {
          // Nothing was written, so the step is asked again where the model is served, and stays there.
          api = "responses";
          yield* clientFor("responses").stream(capped, signal);
          return;
        }
        written = true;
        yield chunk;
      }
    },
  };
}

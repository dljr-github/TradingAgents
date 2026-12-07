// SPDX-License-Identifier: Apache-2.0
/**
 * The GitHub token a Copilot subscription is used with: Copilot takes the GitHub OAuth token itself as
 * its bearer (no exchange for a short-lived token). It is looked for in the environment first, then asked
 * of the GitHub CLI; it is never stored by the app.
 */
import { execFile } from "node:child_process";
import { COPILOT_TOKEN_VARS } from "./env.js";

/** Reads the GitHub CLI's token: undefined when gh is missing, signed out, or does not answer in time. */
export type GitHubTokenReader = () => Promise<string | undefined>;

/** How long `gh auth token` may take before the sign-in is treated as missing. */
const GH_TIMEOUT_MS = 10_000;

/** The call to the GitHub CLI under way, which another asker shares rather than starting a second. */
let asking: Promise<string | undefined> | undefined;

/** The GitHub CLI's token for github.com: never another host's (GH_HOST), which Copilot would not take. */
export const ghAuthToken: GitHubTokenReader = () => {
  asking ??= askGh().finally(() => {
    asking = undefined;
  });
  return asking;
};

const askGh = (): Promise<string | undefined> =>
  new Promise((resolve) => {
    execFile(
      "gh",
      ["auth", "token", "--hostname", "github.com"],
      { timeout: GH_TIMEOUT_MS, windowsHide: true },
      (error, stdout) => resolve(error ? undefined : String(stdout).trim() || undefined),
    );
  });

/**
 * Where a GitHub sign-in for Copilot is found, for a note beside the provider (signed in, or not): a
 * GitHub CLI that does not answer within `waitMs` leaves the note off rather than holding up a screen
 * (choosing Copilot still asks it, then waits for it).
 */
export async function copilotSignInSoon(
  env: NodeJS.ProcessEnv,
  waitMs = 1_500,
  readGh: GitHubTokenReader = ghAuthToken,
): Promise<string | undefined> {
  let timer: ReturnType<typeof setTimeout> | undefined;
  const late = new Promise<undefined>((resolve) => {
    timer = setTimeout(() => resolve(undefined), waitMs);
  });
  try {
    return await Promise.race([copilotToken(env, readGh).then((found) => found?.from), late]);
  } finally {
    clearTimeout(timer);
  }
}

/** The token for Copilot and where it was found (a variable's name, or the GitHub CLI), if anywhere. */
export async function copilotToken(
  env: NodeJS.ProcessEnv,
  readGh: GitHubTokenReader = ghAuthToken,
): Promise<{ token: string; from: string } | undefined> {
  for (const name of COPILOT_TOKEN_VARS) {
    const value = env[name]?.trim();
    if (value) return { token: value, from: name };
  }
  const token = await readGh();
  return token ? { token, from: "gh auth token" } : undefined;
}

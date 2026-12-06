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

/** The GitHub CLI's token for github.com: never another host's (GH_HOST), which Copilot would not take. */
export const ghAuthToken: GitHubTokenReader = () =>
  new Promise((resolve) => {
    execFile(
      "gh",
      ["auth", "token", "--hostname", "github.com"],
      { timeout: GH_TIMEOUT_MS, windowsHide: true },
      (error, stdout) => resolve(error ? undefined : String(stdout).trim() || undefined),
    );
  });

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

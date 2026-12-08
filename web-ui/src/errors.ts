import { STATIC } from "./api";

/** An error in words a person can act on. The browser's own words when the server is gone
 * ("Failed to fetch", "NetworkError ...") say nothing about what to do. */
export function errorText(error: unknown): string {
  if (error instanceof TypeError && /fetch|network|load failed/i.test(error.message)) {
    return STATIC
      ? "This page could not load its recorded files. Check the connection and reload."
      : "Could not reach the Creature Lab server. Is it still running? Start it again with creature-lab, then reload this page.";
  }
  return error instanceof Error ? error.message : String(error);
}

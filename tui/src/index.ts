import { createCliRenderer, TextRenderable, BoxRenderable } from "@opentui/core";
import { spawn } from "node:child_process";

type ApiState = { plans?: Array<{ request: string; raw_output?: string | null; planning_error?: string | null; tasks: Array<{label: string; description: string; status: string; claimed_by?: string | null; dependency_labels?: string[]; result?: string | null; messages?: Array<{role: string; content: string}> }> }>; turns?: Array<{id:string;status:string;reply?:string;error?:string;question?:string}> };
const backend = spawn("harness", ["--api", "--api-port", "0"], { stdio: ["ignore", "pipe", "pipe"] });
// Consume backend stderr without exposing operational logs in the TUI.
backend.stderr.resume();
const startup = await new Promise<{ apiUrl: string; dashboardUrl: string }>((resolve, reject) => {
  const timeout = setTimeout(() => reject(new Error("API startup timed out")), 15_000);
  backend.stdout.setEncoding("utf8");
  let pending = "";
  backend.stdout.on("data", (chunk: string) => {
    pending += chunk;
    const apiUrl = pending.match(/^HARNESS_API_URL=(http:\/\/127\.0\.0\.1:\d+)$/m)?.[1];
    const dashboardUrl = pending.match(/^HARNESS_DASHBOARD_URL=(http:\/\/127\.0\.0\.1:\d+)$/m)?.[1];
    if (apiUrl && dashboardUrl) {
      clearTimeout(timeout);
      resolve({ apiUrl, dashboardUrl });
    }
  });
  backend.once("exit", code => reject(new Error(`Harness API exited (${code})`)));
});
const { apiUrl: url, dashboardUrl } = startup;
const renderer = await createCliRenderer();
const chatDisplay = new TextRenderable(renderer, { content: "" });
const planDisplay = new TextRenderable(renderer, { content: "" });
const root = renderer.root;
const frame = new BoxRenderable(renderer, { padding: 1, width: "100%", height: "100%", flexDirection: "column" });
const panes = new BoxRenderable(renderer, { width: "100%", flexGrow: 1, flexDirection: "row", gap: 1 });
const chatPane = new BoxRenderable(renderer, { title: "Harness · Chat", width: "68%", flexGrow: 2, flexDirection: "column", padding: 1, border: true });
const statusPane = new BoxRenderable(renderer, { title: "Plans · Status", width: "32%", flexGrow: 1, flexDirection: "column", padding: 1, border: true });
chatDisplay.flexGrow = 1;
planDisplay.flexGrow = 1;
chatPane.add(chatDisplay);
statusPane.add(planDisplay);
panes.add(chatPane);
panes.add(statusPane);
frame.add(panes);
root.add(frame);
// Keep both panes readable when the terminal is too narrow for a side-by-side layout.
const updatePaneLayout = () => {
  panes.flexDirection = (process.stdout.columns ?? 120) < 100 ? "column" : "row";
  chatPane.width = "68%";
  statusPane.width = "32%";
  renderer.requestRender();
};
process.stdout.on("resize", updatePaneLayout);
updatePaneLayout();
let draft = "";
let transcript = "Connected. Type a message and press Enter. /quit exits.\n";
let busy = false;
let spinnerFrame = 0;
let pendingClarificationTurn: string | undefined;
const spinnerFrames = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"];
const render = (state?: ApiState) => {
  const statusIcon: Record<string, string> = {
    pending: "○",
    running: "◉",
    completed: "✓",
    failed: "✗",
  };
  const plans = (state?.plans ?? []).map(p => [
    `▸ ${p.request}`,
    ...p.tasks.map(t => `${statusIcon[t.status] ?? "•"} ${t.label}. ${t.description}`),
  ].join("\n"))
    .filter(Boolean)
    .join("\n\n");
  const activity = busy ? `\n${spinnerFrames[spinnerFrame % spinnerFrames.length]} Agent call in progress…` : "";
  chatDisplay.content = `${transcript}${activity}\n\n> ${draft}`;
  planDisplay.content = `Task dashboard: ${dashboardUrl}\n\n${plans || "No plans yet."}`;
  renderer.requestRender();
};
const spinnerTimer = setInterval(() => {
  if (busy) {
    spinnerFrame++;
    render();
  }
}, 100);
async function poll(turnId: string) {
  while (busy) {
    try {
      const state = await (await fetch(`${url}/api/state`)).json() as ApiState;
      render(state);
      const turn = state.turns?.find(item => item.id === turnId);
      if (turn?.status === "needs_input") {
        pendingClarificationTurn = turnId;
        transcript += `Planner: ${turn.question ?? "Please clarify the request."}\nYour answer: `;
        render(state);
        return;
      }
      if (turn && turn.status !== "running") {
        pendingClarificationTurn = undefined;
        transcript += turn.status === "completed"
          ? `Agent: ${turn.reply ?? "(empty reply)"}\n`
          : `Agent error: ${turn.error ?? "turn failed"}\n`;
        render(state);
        return;
      }
    } catch { /* transient local API failure */ }
    await new Promise(resolve => setTimeout(resolve, 500));
  }
}
renderer.addInputHandler(sequence => {
  if (sequence === "\u0003" || sequence === "\u001b") { void shutdown(); return true; }
  if (sequence === "\r" || sequence === "\n") {
    const prompt = draft.trim(); draft = "";
    if (prompt === "/quit") { void shutdown(); return true; }
    if (!prompt || busy) { render(); return true; }
    const clarificationTurn = pendingClarificationTurn;
    transcript += clarificationTurn ? `${prompt}\n` : `\nYou: ${prompt}\n`;
    busy = true; render();
    void (async () => {
      try {
        const response = await fetch(`${url}/api/turn`, {
          method: "POST",
          headers: {"content-type":"application/json"},
          body: JSON.stringify(clarificationTurn
            ? {turn_id: clarificationTurn, answer: prompt}
            : {prompt}),
        });
        const data = await response.json() as {id?:string; error?:string};
        if (!response.ok || !data.id) {
          transcript += `API error: ${data.error ?? response.statusText}\n`;
          return;
        }
        await poll(data.id);
      } catch (error) {
        transcript += `API error: ${String(error)}\n`;
      } finally {
        busy = false;
        await refresh();
      }
    })();
    return true;
  }
  if (sequence === "\u007f" || sequence === "\b") draft = draft.slice(0, -1);
  else if (sequence.length === 1 && sequence >= " ") draft += sequence;
  render();
  return true;
});
async function refresh() { try { render(await (await fetch(`${url}/api/state`)).json() as ApiState); } catch { render(); } }
async function shutdown() {
  clearInterval(spinnerTimer);
  process.stdout.off("resize", updatePaneLayout);
  backend.stderr.removeAllListeners("data");
  if (backend.exitCode === null && backend.signalCode === null) backend.kill("SIGTERM");
  renderer.destroy();
  process.exit(0);
}
await refresh();

## Evaluation suite

The `app.evals` package runs a suite of ~30+ scripted cases against the
real pipeline. It is **offline-first**: a stub LLM replaces the provider,
and a recording `ToolManager` captures every tool call without executing
the tool body. That means the suite exercises routing, tool selection,
permission checks, loop guard, retry cap, and injection defense without
touching a real provider, real OS, or the user's real data.

### Run it

```powershell
py -m app.evals                    # full offline suite
py -m app.evals --fast             # 15 cases, quick smoke
py -m app.evals --category chat    # one category
py -m app.evals --threshold 0.9    # exit 1 below 90% pass
py -m app.evals --save-baseline    # snapshot baseline for diffing



## Reloading the browser extension after an update

The Azmuth Bridge extension lives in `data/chrome_extension/`. Whenever
`manifest.json`, `background.js`, or any other file in that folder
changes, every connected browser must be reloaded:

1. Open `chrome://extensions/` (or `edge://extensions/`,
   `brave://extensions/`, `opera://extensions/`, `vivaldi://extensions/`).
2. Enable **Developer mode** (top-right toggle).
3. Click the **↻ reload** icon on the **Azmuth Bridge** card.
4. The status line under the card should read **Service worker
   (active)**.
5. Return to Azmuth. The bridge will auto-reconnect within 5 seconds
   (or use the extension's popup to reconnect immediately).

If you added or changed `host_permissions` in `manifest.json`, the
browser will prompt to grant the new host permissions the first time
a script runs on a new site. Accept the prompt.

Symptom of a stale extension: `chrome_ext_eval_js` or
`chrome_ext_click_on_page` returns
`{"ok": false, "error": "Missing host permission for the tab"}`.
The fix is the reload above; no code change is needed.
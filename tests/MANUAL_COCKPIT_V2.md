# Manual checklist: the cockpit v2 (ticket 31)

Run on a projects root with at least two real project folders (one finished, one not started), on Linux and on macOS.

    KAGGLE_AGENT_RUN_COCKPIT_DIR=<projects root> .venv/bin/pytest -q tests/test_cockpit_v2_manual.py

Open the page with `python -m kaggle_agent.web --projects-root <projects root>` and go through the steps.

**Screenshots.** Take each of these at **1440 px**, **1280 px** and **800 px**, in the **light** and in the **dark** theme, and keep them in `docs/screenshots/`:

1. **Home**: one card per project (name, status in plain words, runs, best result, last activity) and the New project card.
2. **Overview**: the KPI cards, the line chart, the matrix with its legend.
3. **Live**: Now and Next, the flow diagram, the plain timeline.
4. **Runs / Models**: the models list with the baseline bars, then one family with its columns.
5. **Decisions**: the question first, the badge on the tab, the banner on every page.

**Steps.**

1. The sidebar has only Projects, Suggestions, Learnings, Environment and Audit log. The tabs along the top are Overview, Live, Decisions, Runs, Analytics, Submission and Settings.
2. A real approve click: when the plan waits, "Approve and start the run" saves the decision and starts the run once; the page says so in plain words. With the setting off it only saves and says to press Resume.
3. Browser notification opt-in: the button asks for permission only when clicked; when the run waits a notification says "The run is waiting for you".
4. A second project started while the first runs: the second start is refused with a message that names the first project.
5. The matrix: darker is better (also for a metric where lower is better), the best cell has a star, an empty cell is a dash, a click opens that model.
6. The flow diagram follows a real run live, and is right after Pause, Stop, a failure and a finished run.
7. Chart bars and columns have square or barely rounded ends; cards, badges and buttons stay rounded; the dark theme has the same layout.
8. The tabs scroll sideways and the matrix scrolls inside its card at 800 px; nothing is cut off.
9. Features: a run without `describe.json` says "not described for this run" and shows no number.
10. No page or console line ever shows the Kaggle token. Browser rendering of SVG corners (older Safari) and macOS behaviour are checked here, not in the automatic tests.

Ticket 32 restyled these pages (typography, depth, icons, motion); its own pass is in `tests/MANUAL_COCKPIT_POLISH.md`.

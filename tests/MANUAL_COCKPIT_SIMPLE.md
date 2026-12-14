# Manual checklist: the simple Run page (ticket 34)

The automatic tests check the markup, the words, the tab sets, the controls, the lookup and the engine step; they cannot judge
how the pages look or run JavaScript. This pass is done by a person in a browser. The development container has no browser, so
it was **not** done there.

Start the cockpit on a projects root:

    python -m kaggle_agent.web --projects-root <projects root>

**Screenshots.** Take every item at **1440 px** and **1280 px**, in the **light** and in the **dark** theme (toggle in the status
bar), and keep them in `docs/screenshots/cockpit-simple-<page>-<width>-<light|dark>.png` or attach them to the pull request:

1. **Run page, never started**: the explanation and one big Start; the four blocks as one-line placeholders; tabs Run, Settings.
2. **Run page, running**: "Round N of M, step: ..." and one bar; the lines of the round; the winner card; the history chart; only
   Pause and Stop; the page refreshes by itself every 5 seconds.
3. **Run page, waiting**: the one loud notice "Waiting for you: ..., for N minutes" with the button inside; for a plan the three-line
   summary and "Approve and start the run"; nothing refreshes by itself.
4. **Guidance step**: the four-question view of the round that ended, a wide text box with the label above, "Send guidance" and
   "Continue without guidance"; type a long text, wait a minute: it must not be replaced.
5. **Run page, finished** and **Results** (third tab on the right).
6. **Project creation**: type a competition name, press the button, see "Found: ...", confirm, land on the Run page; then a link;
   then a misspelt name ("I could not find a competition called ...").

**Quality bar** (tick for every screenshot):

- [ ] One thing to look at first on each page; the waiting notice is the only loud element.
- [ ] Every number has a short plain label; scores are percentages; no `±`, no candidate code, no "sealed", no "strict bar" in the main view.
- [ ] The chart bars and the weight bars are flat; the history lines are told apart by the legend, not by colour alone; the baseline is dashed.
- [ ] Details is closed, at the bottom, and every chip opens a page that has a "Back to Run" strip and no second row of tabs.
- [ ] The Live step boxes are wide: Time, Model calls and Result with the label above the value.
- [ ] With the operating system set to reduced motion, nothing moves.
- [ ] No request leaves `localhost` (network panel); no secret field anywhere in the New project card.
- [ ] Contrast looks right by eye in the dark theme, in particular the six history line colours.

**With a real run (not done by the tests).** (a) The real Kaggle search: press the lookup with a real name and a real link, with and
without a token (`kaggle==2.2.4`, `competitions_list(search=...)`; the stub was written from the library source, only a real call
confirms it). (b) The weights of the winner after each round in a real run: check the extra time is tens of seconds, and that
Pause pressed during it is honoured right after. (c) A suspended run (log out of Claude) and a failed one: the plain reason and the
next step. (d) The htmx refresh while running, and the browser notification button.

**Not checked in the development container:** screenshots at 1440 and 1280 px in both themes, the real SVG rendering of the history
chart and the weight bars, the htmx refresh, browser notifications, a real Kaggle search, a real Claude login failure, macOS and
Python 3.13 and 3.14. The git merge of `origin/main` was not done here (no network, merge not allowed in this setup).

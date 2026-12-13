# Manual checklist: the visual polish of the cockpit (ticket 32)

The automatic tests check tokens, contrast, markup and rules; they cannot judge how the pages look. This pass is done by a
person in a browser (the development container has no browser, so it was **not** done there). Start the cockpit on a
projects root with one finished project and one that waits for you:

    python -m kaggle_agent.web --projects-root <projects root>

**Screenshots.** Take each page at **1440 px**, **1280 px** and **800 px**, in the **light** and in the **dark** theme (the
toggle of the status bar; light must stay the first look even on a dark operating system), and keep them in
`docs/screenshots/cockpit-<page>-<width>-<light|dark>.png` or attach them to the pull request:

1. **Home**: the project cards (one "Waiting for you" chip at most per waiting project) and the New project card.
2. **Overview**: the title and the key numbers, the hero card, the line chart (draws in once), the matrix.
3. **Live**: the Now and Next lines, the flow diagram, the plain timeline.
4. **Runs and models**: the runs list with its numbers, then the Models list with the "against the baseline" bars.
5. **Decisions**: the question first, the banner, the count on the tab.
6. **Setup**: the short title and the form.

**Quality bar** (tick each one for every page):

- [ ] Hue count: neutrals, one light-blue accent and one muted amber warning. Nothing else is coloured.
- [ ] One clear first, second and third read on the page (what to see first, then next, then the details).
- [ ] Every number has a short label next to it.
- [ ] No truncated label, no orphan word (a single word alone on the last line) in a headline.
- [ ] Alignment and radius family are consistent: cards 20px, controls 12px, pills round, chart bars flat.
- [ ] No gradient text, no glow, no emoji, no rainbow pills and no green arrow beside every number.
- [ ] "Dashboard" is not a headline anywhere.
- [ ] "Waiting for you" is said once by the banner and once by one compact chip; the Now line is only on Live.
- [ ] Cards in a row have the same height and the same top line; no dead space inside a card; nothing sticks out at 800 px.
- [ ] Hover lifts a light card by a few pixels with a deeper shadow; buttons and tabs change softly; no bouncing.
- [ ] With the operating system set to **reduced motion**, the lifts, the chart draw-in and the placeholders shimmer stop.
- [ ] The serif titles are never smaller than 22px; numbers line up (tabular); the fonts come from the server (check the
  network panel: no request leaves `localhost`).

**One decorative element removed per page** (check it is really gone): home, the dashed outline of the New project card;
overview, the outlines of the key-number cards and of the chart; live, the coloured boxes of the timeline rows; runs and
models, the box around the table; decisions, the outlines of the panels; setup, the outlines of the fieldsets.

**Browser checks the tests cannot make:** the draw-in of the line chart (uPlot), the flat corners of the SVG bars in
older Safari (the `rx` from CSS), the real fonts on macOS (SF Pro and New York are only the fallback), and the contrast of
the dark theme by eye.

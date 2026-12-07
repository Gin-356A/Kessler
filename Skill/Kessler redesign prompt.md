# Task: Completely redesign the Kessler front end (detailed specification)

Kessler is an orbital surveillance application: a FastAPI backend and a React, TypeScript and CesiumJS front end. Redesign the whole front end from scratch as a white-theme, glass-surfaced, motion-led, palantir.com-inspired product with a video-and-animation landing experience. It must look like the tool of a real space-monitoring team, not an AI-made template.

Every number, size, duration and word below is a proposed default. In Phase 0 you may propose changes with a reason; do not change them silently.

---

## 0. How to work

### 0.1 Scope
Discard the existing visual design entirely: layouts, components, styling, copy, icons. Do not restyle or imitate any old part. Keep what is underneath: data fetching, API clients and types, application state, orbital and coordinate logic, the Cesium viewer setup, tests, and every feature the app has today. My working copy is newer than GitHub `main`: go by the working copy. Check `backend/app/models/` and `/openapi.json` for data shapes where they disagree with `backend/FRONTEND_INTEGRATION.md`.

### 0.2 Phase 0: plan, critique, stop
1. Run `npm run typecheck`, `npm test`, `npm run build` and record results.
2. List every current control, feature and behavior (offline demonstration mode, three clock modes, search, category filters, tracking, playback, share links, WebGL failure fallback, the Cesium setup). Map each to its place in the new design, or to "removed" with a one-line reason I can veto.
3. Study palantir.com (section 3). Write down what you observed.
4. Propose: two typeface options with samples, the token file, a wireframe per page, the landing storyboard, and the control audit (section 5).
5. Critique your own proposal: for each choice ask "would I have produced this for any similar dashboard?" If yes, revise and say what changed.
6. Stop and wait for my approval.

### 0.3 Rules
- Rebuild all existing features in the new design; none may be lost.
- Never invent data, activity or "live" indicators. Where data is unavailable, say so in the interface.
- Do not change backend contracts or orbital calculations without asking.
- Never commit API keys. Front-end environment variables are public.
- Work on a branch, in small reviewable commits. Do not add dependencies (animation libraries, font packages, icon sets) without asking me; say what you propose and why.
- Fonts, video, imagery and textures are bundled locally so offline demonstration mode works.

### 0.4 Scientific constraints the interface must respect
- `risk_score` (0-100) is a heuristic, not a collision probability. Never show it as a percentage or as Pc. Covariance and hard-body radii are unavailable: draw no uncertainty ellipsoids.
- A close approach under the threshold is a prediction, not a confirmed collision.
- Maneuvers are `unverified_hypothetical` and never operationally approved. Show this clearly. `no_suitable_candidate` is a valid result, not an error.
- Missing or partial secondary screening must never look like zero conflicts. Show completeness and truncation.
- Positions and velocities are GCRS; `geographic` is WGS84. Transform maneuver trajectories from GCRS to Earth-fixed at each sample time before drawing on the globe.
- Show UTC, units, data source status and orbital element age wherever a measurement appears.
- Screening, maneuver and chat requests are expensive: run them only on user action and never auto-retry them. Show a distinct busy state for HTTP 429 and a distinct expired state for HTTP 410.
- Positions refresh about every 30 seconds in real-time mode. Do not extrapolate motion between updates without asking me.

---

## 1. Design tokens (define once, use everywhere, no one-off values)

### 1.1 Color: "Daylight" (white theme for the whole website; no dark theme)
| Token | Hex | Use |
|---|---|---|
| `bg` | `#FFFFFF` | page background |
| `surface` | `#F3F5F9` | glass tint, quiet fills |
| `ink` | `#0B1220` | text, icons, borders, focus rings, active navigation |
| `ink-2` | `#3B4558` | secondary text (never paler) |
| `action` | `#0B7A5C` | the one main button per page; white text on it |
| `selected` | `#946200` | selected object, ISS |
| `starlink` | `#2F4BC0` | Starlink |
| `debris` | `#C2410C` | debris |
| `critical` | `#C81E4B` | critical |

All have at least 4.5:1 contrast on white and on `surface`. Risk: LOW `#2F4BC0`, MODERATE `#946200`, HIGH `#C2410C`, CRITICAL `#C81E4B`, always with a text label and a distinct icon. Colour is reserved for data and the one action button; navigation, icons, borders and focus rings are ink. Reports print black on white.

### 1.2 Type
- Choose the family yourself (two samples in Phase 0), bundled locally, with tabular numerals for all measurements.
- Scale (desktop / phone): display 88/48, headline 56/36, title 36/28, subtitle 24/20, body 18/17, secondary 16/16, label 14/14. Nothing important below 14px. Readings (altitude, speed, miss distance) 56/40.
- Line height 1.1 for display, 1.2 headline, 1.5 body. Line length under 70 characters. Sentence case everywhere. Left aligned, except the landing statements, which are left aligned on a wide column, never centred blocks.
- Do not accent one word of a headline in colour or italics.

### 1.3 Space, shape, depth
- Spacing scale: 4, 8, 12, 16, 24, 32, 48, 64, 96, 128. Page margins 48 desktop, 24 tablet, 16 phone.
- Radius varies by role: panels 24, controls 14, popovers 12, the main button fully round. Not one radius for everything.
- Glass: `surface` at 70% (navigation 60%, popover 85%, dense text and tables 92%), backdrop blur 20px (popover 28px) with saturate 1.2, 1px edge in ink at 10%, shadow `0 12px 40px rgba(11,18,32,0.12)`. No glass on glass. Solid `surface` fallback for `prefers-reduced-transparency` or no `backdrop-filter`. Cut blur if frame rate drops below 50 fps with panels open.

### 1.4 Motion tokens
- Durations: press 120 ms, small 240 ms, panel 400 ms, page 600 ms, camera 1600 ms, landing statement in 700 ms / out 450 ms.
- Easings: standard `cubic-bezier(0.2, 0, 0, 1)`; exit `cubic-bezier(0.4, 0, 1, 1)`; entrance `cubic-bezier(0.05, 0.7, 0.1, 1)`.
- Animate only `transform` and `opacity` where possible. All motion is interruptible: a new action cancels the current animation from its current state. `prefers-reduced-motion`: replace movement with 120 ms fades, no camera flights (jump cut), no scroll-driven scenes (use the still version).

---

## 2. Landing experience

Order: space video with timed text, then a scroll-driven animation, then the app. The first time a visitor arrives, they see all of it. Later visits go to the app with "Replay intro" available in the More menu (remember with `localStorage` in try/catch). Links with `?tab=` or `?norad=` go straight to the app. A "Skip to app" button is visible at all times (bottom right, white glass, 48px tall, keyboard reachable, Escape also skips).

### 2.1 Part 1: video (file already in the project; ask me for the path if you cannot find it)
- Full screen, covers the viewport (`object-fit: cover`), muted, `playsinline`, no controls UI except a pause/play button (bottom left, 48px) and Skip. Poster image shown until the first frame. If the video fails to load, jump to Part 2 after 1 s.
- Credit, bottom left above the pause button, 14px white: "Video: NASA's Scientific Visualization Studio". Check the licence and credit terms on the source page and tell me what you found.
- Let T be the video's length. Text moments (white, display size, left aligned on a 7-column-wide block starting at the left margin, vertically at 60% of the screen height; soft dark gradient behind the text only where needed for 4.5:1 contrast):

| Moment | Appears at | Leaves at | Text |
|---|---|---|---|
| 1 | 0.08 T | 0.30 T | "Thousands of objects circle the Earth at more than 7 kilometres a second." |
| 2 | 0.38 T | 0.60 T | "Some are satellites. Many are debris." |
| 3 | 0.68 T | 0.92 T | "One collision can make more." |

- Entrance: each line splits into words; words rise 16 px and fade from 0 to 1 over 700 ms, staggered 60 ms, using the entrance easing. Exit: the whole line fades over 450 ms with the exit easing. One motion style for all three.
- The video ends or is skipped: over 900 ms the video fades to white while the page background shows white; then Part 2 begins. If paused, text pauses too (drive text from `video.currentTime`, not timers).
- If the viewer prefers reduced motion, or the video is skipped, show the three lines as a static, readable list on white. Expose the text to screen readers as one list (`aria-live` off).

### 2.2 Part 2: scroll-driven animation
A single full-viewport pinned scene using the same Cesium viewer the app uses (do not create a second viewer). The page scrolls about 700 vh in total; scroll position (0 to 1) drives the scene. Scrolling back reverses it exactly. Never trap or hijack the scroll: use native scrolling and map progress to the scene. Text on this part is ink on white. Statements are headline size, one at a time, left aligned in the same position as in Part 1, with a thin ink progress line along the bottom edge (2 px) showing scroll progress. Provide an "Illustration" label (14 px, ink-2) on scenes that are not real data.

| Scroll | Scene | What is drawn | Text |
|---|---|---|---|
| 0.00-0.12 | Setting | Pale stage, Earth small and centred in daylight imagery with a soft atmosphere. A thin ink orbit ring. | "On 10 February 2009," |
| 0.12-0.30 | The collision (illustration) | Camera moves closer. Two points on crossing orbits, labelled "Iridium 33" and "Cosmos 2251", approach each other. At 0.28 they meet with a single ring pulse (once, 600 ms). | "two satellites collided: Iridium 33 and Cosmos 2251." Fact line (14 px under it): "16:55 UTC. Iridium 33 weighed 556 kg, Cosmos 2251 weighed 900 kg." Label: "Illustration" |
| 0.30-0.50 | The break-up (illustration) | The points burst into 200 small fragments (debris colour) that spread along drifting orbits over the scroll range, so the debris belt forms around Earth. | "Every fragment became another object to avoid." Then one line: "When collisions create debris that causes more collisions, it is called the Kessler syndrome." Fact line: "By June 2012, 2,201 fragments from this collision had been catalogued, and 315 had already fallen back to Earth." |
| 0.50-0.68 | The real sky | Illustration fragments dissolve; the real tracked objects from the API appear in categories (Starlink blue, debris orange, ISS gold), counted up as they appear. Use real positions from the existing positions endpoint. | "Kessler tracks [N] of them." N is the real count from the API. If unreachable: "Kessler tracks them from public orbital data." Fact line: "In 2025, more than 4,000 new satellites and other payloads were launched." |
| 0.68-0.86 | What Kessler does | Three beats, one per third. Beat 1: two real object paths approach, closest point marked. Beat 2: one pair highlighted among many. Beat 3: a path bends away from the other, marked "Hypothetical". Use real objects when the API returns a real conjunction; otherwise mark the scene "Illustration". | Beat 1: "Predicts close approaches." Beat 2: "Ranks the risk." Beat 3: "Tests ways to avoid them." |
| 0.86-1.00 | Entry | Camera settles on the home view. The button appears. | "See the sky as it is." Button "Enter orbital picture". Under it, 14px: "Preliminary screening from public data. Not certified for operations." |

- "Enter orbital picture" (the main action button, 56 px tall): camera flight of 1600 ms to the app's home view; at 400 ms the navigation bar slides down from the top (600 ms), at 800 ms the status line and the time control rise from the bottom (400 ms), and the inspector remains closed. The landing text fades out in 450 ms. Focus moves to the Find field.
- Still version (reduced motion, WebGL failure, no backend, or a phone that cannot hold 40 fps): static sequence of the same statements over a single globe image, plus the button. Never block the app.
- Keyboard: Space and Page Down advance by one scene; focus is never trapped.

---

## 2.3 Facts shown on screen (verified, with sources)
Show only the facts below, each as a small fact line (16 px, ink-2 on white; secondary white text on the video) with its source beneath it (14 px). Add no other number or claim without a source I can check. Re-check each source before release and tell me if one has changed.

| Fact line | Source to credit and link in a "Sources" page reachable from the landing footer and the More menu | As of |
|---|---|---|
| "16:55 UTC" (collision on 10 February 2009; the source gives 16:55:59.806 UTC) | CelesTrak, "Iridium 33/Cosmos 2251 Collision" (celestrak.org/events/collision) | 2009 |
| "Iridium 33 weighed 556 kg, Cosmos 2251 weighed 900 kg" (dry mass) | same CelesTrak page | 2009 |
| "By June 2012, 2,201 fragments had been catalogued, and 315 had already fallen back to Earth." (Iridium 33: 598 catalogued, 93 decayed. Cosmos 2251: 1,603 catalogued, 222 decayed. 598 + 1,603 = 2,201; 93 + 222 = 315) | same CelesTrak page, table dated 22 June 2012 | 22 June 2012 |
| "In 2025, more than 4,000 new satellites and other payloads were launched." | ESA Space Environment Report 2026 (esa.int/Space_Safety/Space_Debris/ESA_Space_Environment_Report_2026) | end of 2025 |
| "[N] objects tracked by Kessler" | the app's own API, with the data source status and UTC time of the count | live |
| "more than 7 kilometres a second" (video line 1) | Back it with the app's own data: show the ISS speed from the API in the credit line ("The ISS: 7.66 km/s" using the live value) rather than a number from memory | live |

Do not show a collision altitude, collision speed or total fragment counts beyond the table: I could not verify them from a source. If you can verify them from a primary source (NASA or ESA), propose them and cite the source. Labels: "As of June 2012" must always appear next to the 2,201 figure, because later counts differ.

---

## 3. Reference: palantir.com (typography, animation, pacing, the whole site)
I could not view the site and do not want a description from me or from memory. If you can open it, study it. Otherwise ask me for 4 to 6 screenshots taken at different scroll points; screenshots show no motion, so ask me to describe any movement I like. Before designing, write down what you observe: type scale, weights, line lengths, spacing, motion timing, transition style, how sections hand over. State which qualities you will borrow and why they suit Kessler. Never copy its layout, text, logo, imagery, fonts or code. The result must be unmistakably Kessler.

---

## 4. App shell and page transitions

### 4.1 One persistent globe
Mount the Cesium viewer once at the app root, full bleed, behind all pages. Pages do not remount it. Each page positions the camera and shows or hides layers:
- Orbital Picture: home view, all objects.
- Conjunctions: camera frames the selected pair; other objects dim to 15% opacity.
- Maneuvers: camera frames the target's orbit; other objects hidden.
- Flight Director, Reports, Analytics: the globe sits behind a pale 92% `surface` wash and is paused (no rendering), with faint orbit lines drawn from real data behind the content, so glass has something behind it. Reports and Analytics may use the plain white background instead.

### 4.2 Navigation
- One floating glass bar, top, 72 px tall, 24 px from the edges: Kessler mark (left), up to 5 page tabs, search field (opens the command palette, Ctrl/Cmd+K), a "More" menu (right). Tabs 56 px tall, 18px text. Active page: filled ink pill with white text, which slides between tabs over 400 ms (shared element). Hover: surface fill at 120 ms. Pressed: scale 0.98 at 120 ms. Focus: 3 px ink ring with 2 px white gap.
- Phone: the bar becomes a bottom tab bar of 4 items plus More; search is an icon in the top left.
- Pages that are not built yet do not appear in the navigation.
- Status line: one small line at the bottom left, 14px: data source status, UTC time, element age. Click opens a detail popover. This replaces the clock and status badges.

### 4.3 Page transition
On tab change: the outgoing page content fades and moves 8 px toward the exit direction over 240 ms; the camera flies to the new page's framing over 1600 ms (or 600 ms if both pages frame the same area); the incoming content fades up 12 px over 400 ms starting at 200 ms, staggered by 60 ms between its main blocks (workspace first, then side panel). The nav indicator slides at the same time. Direction: moving right in the tab order shifts content left. Never block input during transitions; a new click cancels and restarts from the current state. Reduced motion: 120 ms cross-fade, camera jump.

### 4.4 Command palette
Ctrl/Cmd+K or the search field. Glass popover, 640 px wide, results grouped: Objects (name or NORAD ID), Pages, View settings. Arrow keys, Enter, Escape. Opens in 240 ms, scales from 0.98. Shows the 5 most recent objects when empty.

---

## 5. Controls: far fewer, bigger

- Each page: one primary action, at most 2 other visible controls. Everything else goes into the single "View" menu (per page), "More", the command palette, or is removed.
- Delete duplicates (the same toggle in the catalog, bottom bar and inspector) and controls that repeat what clicking the globe does.
- Buttons, tabs, toggles and sliders are at least 48 px tall with 16px+ text; navigation items 56 px. Spacing between controls at least 12 px. Same sizes on every page. Icon-only buttons only for close and collapse (with accessible names and tooltips).
- Rarely changed choices get a sensible default and live in the View menu, not on the page.
- Deliver an audit table: control, page, kept / moved to View / removed, reason. Report visible controls per page before and after. I can veto any removal.

---

## 6. Pages (each has its own composition, one main task, large readings, real data only)

### 6.1 Orbital Picture
Fix these faults of the current build: the "Telemetry" title wraps one letter per line and "Inclination" splits across lines; three stacked control bars with the category filters shown twice; a clipped label overlapping the catalog pill; a black globe and neon green orbit lines on a white page; cramped telemetry with values run together ("Lat -12.6° Lon -116.3°") and labels overlapping the gauge. Titles get room, never share a row with action buttons, never wrap mid-word.

```
+--------------------------------------------------------------+
| [K]  Orbital  Conjunctions  Maneuvers  Director  Reports  [Find Ctrl K] [More] |
|                                                    +---------+|
|                  (full-bleed globe)                | ISS     ||
|                                                    | 25544   ||
|                                                    | 422 km  ||
|                                                    | 7.66 km/s|
|                                                    | ...     ||
| data: persisted · 11:48 UTC · element age 2 h      |         ||
|            [ Real-time | Fixed demo | Playback ]    +---------+|
+--------------------------------------------------------------+
```
- Globe: pale stage, daylight Earth with soft atmosphere, no star field. Time-correct lighting driven by the app clock (set `viewer.clock.currentTime`, request a render). Markers: distinct shapes per category as well as colour (ISS diamond, Starlink dot, debris small cross), 6 px, unselected at 55% opacity, selected 14 px with a 2 px ink ring. Orbit lines: past thin grey, future solid ink 2 px. Hover shows a small popover (name, category, altitude) after 150 ms.
- Selecting an object (globe, search or catalog): camera flies 1600 ms to frame it; orbit draws in over 800 ms from the object forward; the inspector slides in from the right over 400 ms. Clear with Escape or one close button; tracking stops and the camera is released (reset the camera transform).
- Inspector (right, 420 px wide at 1920, glass 92%): one column. Name (title), NORAD ID and international designator (secondary); altitude and speed in readings size on separate lines with units; position (latitude, longitude on separate lines); orbit shape as one drawn instrument (perigee and apogee on an ellipse; say if exaggerated); inclination as a tilted orbit against the equator at the true angle; altitude chart for the next 2 hours where scrubbing moves the object on the globe. One "Track" action. No boxes within boxes. Values ease over 300 ms only when new data arrives.
- Catalog: opens from "Objects" in the View menu or search; a 420 px glass list with search, category filter chips (shown once) and rows of name, NORAD ID and altitude. Closing it returns the globe to full width.
- Time control (bottom centre): three-option segmented control, then the UTC time. In Playback it expands (400 ms) to show play/pause, speed and a scrubber.

### 6.2 Conjunctions (collision intelligence)
Main task: find which close approaches matter and understand one. Data: `GET /api/collisions/screen`, `POST /api/risk/assess`.
```
+--------------------------------------------------------------+
|  [nav]                                                       |
|  Close approaches, next 72 h           [Run screening]       |
|  ---- time axis: now ---|--|-----|--------|----- +72 h ----  |
|        (events as marks sized by closeness, coloured by risk)|
|                                                              |
|  +------------------------------+  +----------------------+ |
|  | encounter view (globe):      |  | HIGH                 | |
|  | both paths, closest point,   |  | 39.1 km  in 2 d 3 h  | |
|  | scrub to move both objects   |  | relative 13.7 km/s   | |
|  +------------------------------+  | data confidence ...  | |
|                                    +----------------------+ |
+--------------------------------------------------------------+
```
- A wide timeline is the main way to explore: one mark per event positioned at its closest-approach time; mark height shows miss distance (lower = closer), colour and icon show risk. Hover shows a popover; click selects. Linked selection with the globe and the detail.
- The main action "Run screening" (default: satellites vs debris, 72 h, 50 km); mode, threshold and horizon live in the View menu. While running: a progress bar with elapsed time and "Screening can take up to a minute"; on 429, a busy state with Retry-After and a manual retry button; never auto-retry. Show completeness and truncation ("Showing 100 of 214 events").
- Detail order: risk label (with icon), time to closest approach (live countdown computed from UTC, large), miss distance, relative speed, then confidence, score contributions as a plain bar (never a percentage), object names with their NORAD IDs. Always the note "Predicted from public orbital elements; not a confirmed collision".
- Encounter view: scrubbing the timeline moves both objects along their paths toward the closest point; a line shows the distance between them with its value updating. Past events are visibly marked "Passed".
- Actions from detail: "Test a maneuver" (goes to Maneuvers with the link context) and "Ask Flight Director".
- Empty state: "No close approaches found under 50 km in the next 72 h. Screening is complete." (only if the response says complete; otherwise say it is partial and why).

### 6.3 Maneuvers (hypothetical trajectory planning)
Main task: see how a burn changes the path. Data: `POST /api/maneuvers/simulate`, `/assess`, `GET/DELETE /api/maneuvers/results/{id}`.
- Layout: left 70% globe or orbit view with the baseline path (grey) and maneuvered path (ink), the burn point marked on the baseline, and the point where the paths separate; right panel (glass 92%) with the delta-v (radial, along-track, cross-track in m/s), burn time and horizon in plain controls.
- Main action "Simulate maneuver"; "Find a maneuver" runs assess. Progress state while running; 429 busy; 410 expired result with "This result expired. Run it again." Only non-debris objects may be the maneuvering object.
- Always show the badge "Hypothetical: not operationally approved". `no_suitable_candidate` is shown as a normal result: "No candidate met the constraints", with the reason codes in plain words.
- Result: miss distance before and after (large), delta-v magnitude, and secondary screening with completeness; incomplete screening is shown as "Not fully checked", never as "no conflicts". Model disagreement and numerical warnings are shown, not hidden.
- Maneuver trajectories are GCRS: convert to Earth-fixed per sample time before drawing on the globe.

### 6.4 Flight Director (AI assistant)
Main task: ask a question about the selected object or event and get verified facts first. Data: `POST /api/ai/chat`, sessions endpoints, `GET /api/ai/status`.
- Two columns on desktop: left the conversation (max 70 characters per line), right "Verified facts" for the current answer. Facts (`authoritative_facts`) are visually separate from the AI's interpretation (`ai_interpretation`), which is labelled "Explanation, not independently verified" and appears below the facts, never mixed with them.
- Show abstention, evidence sufficiency and physics completeness in plain words. Citations as a small list.
- States: AI disabled ("The assistant is turned off. Verified facts still work."), busy with a real progress state (elapsed time; no fake typing animation), 409 conflict ("The conversation changed. Reload it." with one button), timeout, dependency unavailable.
- Quick starts above the input (at most 3), tied to the selected object or event. One send button.

### 6.5 Reports
Main task: a readable summary of a verified conjunction and its maneuver result. Single column, 720 px, large type; sections assemble top to bottom with a 400 ms fade as they scroll in (once). One action: "Print or save as PDF". Prints solid black on white, no glass. Contains only data from verified results, with UTC times, units, data age and the standard limitations.

### 6.6 Analytics (only if I approve it as a new page)
Main task: understand the catalog and screening results. One large chart at a time with a plain-language heading (for example "How high are the tracked objects?"), chart choice by question: altitude distribution (histogram), inclination vs altitude (scatter), element age (histogram), conjunctions by risk and time (timeline). Linked filtering by category; hover shows exact values; axes labelled with units; transitions between filters animate marks over 400 ms. Colours by category as in the tokens. No decorative charts.

---

## 7. Globe upgrades (in order)
1. Sky atmosphere and ground atmosphere on (soft, light); no star field on the white theme.
2. Lighting on, clock from app time, request a render on every time change.
3. Higher-resolution day imagery and night lights, bundled locally (check licence and size; NASA Blue Marble / Black Marble are candidates); show night lights only on the dark side.
4. Sharper rendering: cap device pixel ratio at 2, enable MSAA; try HDR and subtle bloom only if frame rate and marker legibility hold.
5. Markers, labels, orbits as in 6.1; avoid overlapping labels.
6. Camera: fly to selection; release fully when tracking stops (reset the transform after any `lookAt`).
7. Up to 1,000 objects at 55+ fps on a mid-range laptop; pause rendering when the globe is hidden.

---

## 8. States, copy and accessibility

### 8.1 States on every page
Loading (skeleton shapes with a 1.2 s shimmer, no spinners), empty (what to do next), error (what happened, how to fix it, one retry button for safe GETs only), busy (429), expired (410), offline demonstration (a persistent "Demonstration data, fixed at [UTC time]" note in the status line), and WebGL failure (the globe is replaced by a message; catalog, telemetry and all other pages still work).

### 8.2 Words
Name things as users understand them. Sentence case, plain verbs, active voice. A button says what it does; the action keeps its name afterwards ("Run screening" produces "Screening complete"). Errors do not apologise and are never vague. No filler, no marketing words, no "Insights", no middle-dot meta strings, no arrows on buttons.

### 8.3 Authenticity
Use real names, real data, real units and honest empty states. No decorative numbers, fake activity, stat-tile rows, identical card grids, gradient glows, badge clusters or sparkles. Each page is built around one real task and its real data.

### 8.4 Accessibility
WCAG 2.2 AA: contrast, 3 px focus rings, visible focus on every control, full keyboard use (Tab order follows reading order; Escape closes popovers and the inspector), labels for all controls, live regions for results (polite), target size at least 48 px, `prefers-reduced-motion` and `prefers-reduced-transparency` honoured, status never conveyed by colour alone, the globe has a text alternative (the catalog list) and every selection reachable without the pointer.

### 8.5 Responsiveness
Works at 360, 768, 1280 and 1920+ px, recomposing: at 768 panels become 360 px floating drawers; at 360 the inspector and catalog become bottom sheets (draggable, 3 heights), the nav becomes the bottom tab bar, and the landing uses the still version unless the device holds 40 fps.

---

## 9. Performance and engineering
- Budgets: first interactive under 3 s on a mid-range laptop, landing video under 10 MB (MP4 H.264 and WebM, with a poster), JavaScript for the landing under 250 KB gzip excluding Cesium (lazy-load Cesium for the app, share the same instance with the landing).
- Measure frame rate before and after with panels open; report both.
- Keep logic and presentation separate: tokens in one file, shared components in one folder (Button, Menu, Popover, Panel, Sheet, Segmented, Tabs, Timeline, Gauge, Chart), each page in its own folder. Add tests for new logic (timeline mapping, countdown, coordinate conversion, scroll-to-scene mapping, state mapping).

---

## 10. Order of work (stop after each step for my check)
1. Phase 0 plan and approval.
2. Tokens, fonts, glass and motion primitives, shared components, navigation, status line, command palette, persistent globe.
3. Orbital Picture.
4. Landing: video with text, then the scroll animation, then entry.
5. Conjunctions, then Maneuvers.
6. Flight Director, Reports, Analytics.
7. Responsive, accessibility and performance pass.

After each step: run `npm run typecheck`, `npm test`, `npm run build`; screenshot every affected page at 1920, 768 and 360 px (and record a short video of each transition); critique the screenshots against the approved plan; remove decoration that serves no purpose; fix CSS specificity conflicts. Report what changed, what you verified, what you could not, and the control count before and after.
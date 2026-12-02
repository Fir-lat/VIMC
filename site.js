"use strict";

const byId = (id) => document.getElementById(id);

function element(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

function fillRange(input) {
  const fraction = (Number(input.value) - Number(input.min)) / (Number(input.max) - Number(input.min));
  input.style.setProperty("--progress", (fraction * 100) + "%");
}

function prepareDrivingReplay() {
  const video = byId("drive-video");
  const toggle = byId("drive-toggle");
  const seek = byId("drive-seek");
  const counter = byId("drive-step");
  const course = byId("course-map");
  const line = course.querySelector(".course-line");
  const traveled = course.querySelector(".course-progress");
  const marker = course.querySelector("circle");
  const {track, progress, steps, fps, posterStep, actions, actionNames} = paperData.drive;
  course.querySelectorAll("path").forEach((path) => path.setAttribute("d", track));
  const courseLength = line.getTotalLength();
  traveled.style.strokeDasharray = courseLength + " " + courseLength;
  const motion = window.matchMedia("(prefers-reduced-motion: reduce)");
  let wantsPlayback = !motion.matches && !navigator.connection?.saveData;
  let inView = video.getBoundingClientRect().bottom > 0;
  let positioned = false;
  let manualStep = null;
  let preparingSource = false;
  let seekableSource;

  function paint(step) {
    const frame = Math.min(steps, Math.max(0, step));
    seek.value = frame;
    const action = actionNames[actions[frame]] ?? "Start of lap";
    seek.setAttribute("aria-valuetext", "Decision " + frame + " of " + steps + " · " + action);
    byId("drive-action").textContent = action;
    traveled.style.strokeDashoffset = courseLength * (1 - progress[frame]);
    counter.value = String(frame).padStart(3, "0");
    fillRange(seek);
    const point = line.getPointAtLength(courseLength * progress[frame]);
    marker.setAttribute("cx", point.x);
    marker.setAttribute("cy", point.y);
  }

  function showState() {
    const playing = !video.paused && !video.ended;
    const label = playing ? "Pause driving replay" : "Play driving replay";
    toggle.classList.toggle("is-playing", playing);
    toggle.setAttribute("aria-label", label);
    toggle.title = label;
  }

  function syncPlayback() {
    if (wantsPlayback && inView && !document.hidden && positioned) {
      video.play().catch((error) => {
        if (error.name === "NotAllowedError") wantsPlayback = false;
        showState();
      });
    } else {
      video.pause();
    }
  }

  async function positionOnLoad() {
    if (positioned || preparingSource || !Number.isFinite(video.duration)) return;
    const ranges = video.seekable;
    const wholeLapSeekable = ranges.length && ranges.end(ranges.length - 1) >= (steps / fps);
    // Static servers without byte ranges can play MP4s but cannot seek to a decision.
    if (!wholeLapSeekable && !seekableSource && /^https?:/.test(video.currentSrc)) {
      if (video.readyState < HTMLMediaElement.HAVE_METADATA) return;
      preparingSource = true;
      try {
        const response = await fetch(video.currentSrc);
        if (response.ok) {
          seekableSource = URL.createObjectURL(await response.blob());
          video.src = seekableSource;
          video.load();
          return;
        }
      } catch {
        // The existing media stream can still play if an offline download fails.
      } finally {
        preparingSource = false;
      }
    }
    positioned = true;
    const firstStep = manualStep ?? posterStep;
    video.currentTime = firstStep / fps;
    paint(firstStep);
    syncPlayback();
  }

  paint(posterStep);
  video.addEventListener("loadedmetadata", positionOnLoad);
  video.addEventListener("loadeddata", positionOnLoad);
  if (video.readyState >= 1) positionOnLoad();
  window.addEventListener("pagehide", (event) => {
    if (!event.persisted && seekableSource) URL.revokeObjectURL(seekableSource);
  });
  video.addEventListener("timeupdate", () => {
    if (positioned) paint(Math.floor(video.currentTime * fps + 0.0001));
  });
  video.addEventListener("play", showState);
  video.addEventListener("pause", showState);
  toggle.addEventListener("click", () => {
    wantsPlayback = video.paused;
    if (wantsPlayback && video.readyState === 0) video.load();
    syncPlayback();
  });
  seek.addEventListener("input", () => {
    wantsPlayback = false;
    video.pause();
    manualStep = Number(seek.value);
    if (positioned) video.currentTime = manualStep / fps;
    else if (video.readyState === 0) video.load();
    paint(manualStep);
  });
  motion.addEventListener("change", () => {
    if (motion.matches) {
      wantsPlayback = false;
      syncPlayback();
    }
  });
  const observer = new IntersectionObserver(([entry]) => {
    inView = entry.isIntersecting;
    syncPlayback();
  }, {threshold: 0.08});
  observer.observe(video);
  document.addEventListener("visibilitychange", syncPlayback);
  video.addEventListener("error", () => {
    video.hidden = true;
    toggle.disabled = true;
    seek.disabled = true;
    const fallback = element("a", "text-link", "Open the original replay");
    fallback.href = "https://github.com/Fir-lat/VIMC/blob/main/figures/donkey-warren.gif";
    document.querySelector(".reel-caption").append(fallback);
  }, {once:true});
}

function prepareDecisionInspector() {
  const slider = byId("decision-seek");
  const moves = ["Up", "Right", "Down", "Left"];
  const rows = moves.map((move) => {
    const row = element("div", "action-score");
    const name = element("span", "action-name", move);
    const rail = element("span", "score-rail");
    const bar = element("span", "score-bar");
    rail.setAttribute("aria-hidden", "true");
    const value = element("span", "score-val");
    rail.append(bar);
    row.append(name, rail, value);
    byId("action-scores").append(row);
    return {row, bar, value};
  });

  function showDecision() {
    const index = Number(slider.value) - 1;
    const decision = paperData.decisions[index];
    byId("decision-frame").src = "./assets/decisions/" + decision.frame + ".png";
    byId("decision-step").value = String(index + 1).padStart(2, "0");
    slider.setAttribute("aria-valuetext", "Decision " + (index + 1) + " of " + paperData.decisions.length);
    rows.forEach(({row, bar, value}, i) => {
      row.classList.toggle("chosen", i === decision.action);
      bar.style.width = (decision.q[i] * 100) + "%";
      value.textContent = decision.q[i].toFixed(3);
    });
    const mode = decision.mode === "explore" ? "Exploration" : "Greedy choice";
    byId("decision-mode").textContent = mode + " · Move " + moves[decision.action].toLowerCase();
    byId("mc-target").textContent = decision.target.toFixed(3);
    fillRange(slider);
  }
  slider.addEventListener("input", showDecision);
  showDecision();
}

function prepareEpisodes() {
  const menu = byId("episode-menu");
  const video = byId("episode-video");
  let active = "maze";
  function choose(key) {
    if (active === key) return;
    const episode = paperData.episodes[key];
    active = key;
    video.pause();
    video.poster = "./assets/" + key + ".webp";
    video.src = "./assets/" + key + ".mp4";
    video.setAttribute("aria-label", episode.name + " held-out test episode");
    byId("episode-meta").textContent = episode.model + " · Seed " + episode.seed + " · Test episode " + episode.episode;
    byId("episode-name").textContent = episode.name;
    byId("episode-task").textContent = episode.task;
    byId("episode-outcome").textContent = episode.outcome;
    for (const item of menu.children) item.setAttribute("aria-pressed", String(item.dataset.key === key));
    video.load();
  }

  for (const [key, episode] of Object.entries(paperData.episodes)) {
    const button = element("button", "episode-option");
    button.type = "button";
    button.dataset.key = key;
    button.setAttribute("aria-controls", "episode-video episode-caption");
    button.setAttribute("aria-pressed", String(key === active));
    const thumb = element("img");
    thumb.loading = "lazy";
    thumb.alt = "";
    thumb.src = "./assets/" + (key === "warren" ? "warren-thumb" : key) + ".webp";
    button.append(thumb, element("span", "", episode.name));
    button.addEventListener("click", () => choose(key));
    menu.append(button);
  }
  new IntersectionObserver(([entry]) => {
    if (!entry.isIntersecting) video.pause();
  }).observe(video);
  document.addEventListener("visibilitychange", () => { if (document.hidden) video.pause(); });
}

function prepareResults() {
  const selector = byId("result-env");
  const buttons = [...document.querySelectorAll("[data-measure]")];
  for (const [key, result] of Object.entries(paperData.results)) {
    selector.add(new Option(result.name, key));
  }
  let measure = "metric";

  function draw() {
    const key = selector.value;
    const env = paperData.results[key];
    const metric = measure === "metric" ? env.metric : "Test return";
    const percent = measure === "metric" && env.unit === "%";
    const rows = Object.entries(env.rows).map(([method, values]) => ({
      method, mean: values[measure][0], sd: values[measure][1]
    })).sort((a, b) => b.mean - a.mean);
    const maxValue = rows[0].mean;
    const magnitude = 10 ** Math.floor(Math.log10(maxValue));
    const upper = percent ? 100 : Math.ceil(maxValue / magnitude) * magnitude;
    const fragment = document.createDocumentFragment();
    for (const {method, mean, sd} of rows) {
      const row = element("tr");
      if (method === "VIMC") row.dataset.tone = "base";
      if (method === "VIMC-Pro") row.dataset.tone = "pro";
      const label = element("th", "", method);
      label.scope = "row";
      const trackCell = element("td");
      trackCell.setAttribute("aria-hidden", "true");
      const rail = element("span", "bar-cell");
      const bar = element("i");
      bar.style.width = (mean / upper * 100) + "%";
      rail.append(bar);
      trackCell.append(rail);
      const value = element("td", "number");
      value.append(mean.toFixed(2), element("span", "", " ± " + sd.toFixed(2)));
      row.append(label, trackCell, value);
      fragment.append(row);
    }
    byId("result-rows").replaceChildren(fragment);
    byId("chart-env").textContent = env.name;
    byId("chart-heading").textContent = metric + (percent ? " (%)" : "");
    byId("chart-caption").textContent = env.name + " · " + metric + (percent ? " in percent" : "") + " across eight independent seeds";
    if (key === "warren" || key === "unseen") {
      const tracks = key === "warren" ? "The policy collects its driving experience on Warren. Progress uses the simulator’s track metric." :
        "The unseen courses are Mini Monaco and Circuit Launch. Progress is measured along the course centerline.";
      byId("chart-note").textContent = tracks + " All methods received five expert trajectories before interacting with the simulator.";
    } else {
      byId("chart-note").textContent = "Each discrete task has 64 instances for online interaction and 32 held-out test instances. Evaluation uses a greedy policy with a fixed context.";
    }
    buttons.forEach((button) => button.setAttribute("aria-pressed", String(measure === button.dataset.measure)));
  }
  selector.addEventListener("change", draw);
  buttons.forEach((button) => button.addEventListener("click", () => {
    measure = button.dataset.measure;
    draw();
  }));
  draw();
}

function prepareCitation() {
  const button = byId("copy-citation");
  const code = byId("bibtex");
  let timer;
  button.addEventListener("click", async () => {
    let copied = false;
    try {
      await navigator.clipboard.writeText(code.textContent);
      copied = true;
    } catch {
      const selection = window.getSelection();
      const range = document.createRange();
      range.selectNodeContents(code);
      selection.removeAllRanges();
      selection.addRange(range);
      copied = document.execCommand("copy");
      if (copied) selection.removeAllRanges();
    }
    button.querySelector("span").textContent = copied ? "Copied" : "Selected";
    byId("copy-status").textContent = copied ? "Citation copied to the clipboard." : "Citation selected. Use your device’s copy command.";
    clearTimeout(timer);
    timer = setTimeout(() => { button.querySelector("span").textContent = "Copy"; }, 2500);
  });
}

function prepareNavigation() {
  const menu = document.querySelector(".mobile-nav");
  const summary = menu.querySelector("summary");
  menu.querySelectorAll("a").forEach((link) => link.addEventListener("click", () => { menu.open = false; }));
  document.addEventListener("click", (e) => { if (!menu.contains(e.target)) menu.open = false; });
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && menu.open) { menu.open = false; summary.focus(); }
  });
  const links = [...document.querySelectorAll(".masthead nav a")];
  const sections = [...document.querySelectorAll("main > section[id]")];
  function markCurrent() {
    const active = sections.filter((section) => section.getBoundingClientRect().top <= window.innerHeight * .32).at(-1);
    for (const link of links) {
      if (link.hash === "#" + active?.id) link.setAttribute("aria-current", "location");
      else link.removeAttribute("aria-current");
    }
  }
  let scheduled = false;
  function updateWhenPainted() {
    if (scheduled) return;
    scheduled = true;
    requestAnimationFrame(() => { scheduled = false; markCurrent(); });
  }
  window.addEventListener("scroll", updateWhenPainted, {passive:true});
  window.addEventListener("resize", updateWhenPainted);
  markCurrent();
}

document.documentElement.dataset.enhanced = "";
prepareDrivingReplay();
prepareDecisionInspector();
prepareEpisodes();
prepareResults();
prepareCitation();
prepareNavigation();

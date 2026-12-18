// 19:30 CET, simultaneous in every time zone. Only the sky animation autoplays.
const PREMIERE = Date.parse("2026-12-18T18:30:00Z");

export function phaseAt(now) {
  return now < PREMIERE ? "sunrise" : "film";
}

function playScene(section, phase) {
  const film = phase === "film";
  const clip = section.querySelector(".sky");
  const control = section.querySelector(".sky-control");
  const events = new AbortController();
  const { signal } = events;
  const still = () => {
    if (signal.aborted) return;
    clip.pause();
    control.hidden = true;
    section.classList.remove("running");
    section.classList.add("still", "caption");
    events.abort();
  };
  const shared = location.hash === "#generate" || new URLSearchParams(location.search).has("seed");
  if (shared || matchMedia("(prefers-reduced-motion: reduce)").matches || navigator.connection?.saveData) {
    still();
    return;
  }
  const action = (name) => {
    control.hidden = false;
    control.dataset.action = name.toLowerCase();
    control.querySelector("span").textContent = name;
    control.setAttribute("aria-label", name + " sky animation");
  };
  const start = () => clip.play().catch(still);
  clip.addEventListener("playing", () => {
    section.classList.add("running");
    action("Pause");
  }, { signal });
  clip.addEventListener("pause", () => action(clip.ended ? "Replay" : "Resume"), { signal });
  clip.addEventListener("ended", () => action("Replay"), { signal });
  if (!film) clip.addEventListener("timeupdate", () => {
    if (clip.currentTime >= 3.4) section.classList.add("caption");
  }, { signal });
  control.addEventListener("click", () => {
    if (clip.paused) start();
    else clip.pause();
  }, { signal });
  clip.addEventListener("error", still, { signal });
  clip.muted = true;
  clip.src = film ? "assets/launch/transit.mp4" : "assets/launch/rise.mp4";
  start();
  return () => {
    events.abort();
    clip.pause();
    control.hidden = true;
  };
}

// The lettering separates into two narrow bands as the eclipse settles.
function setupWatch(button) {
  const motion = matchMedia("(prefers-reduced-motion: no-preference)");
  const label = button.querySelector(".watch-label");
  const echoes = ["#ff995d", "#9ae4ff"].map(color => {
    const echo = label.cloneNode(false);
    echo.setAttribute("aria-hidden", "true");
    echo.dataset.label = label.textContent;
    echo.style.color = color;
    button.append(echo);
    return echo;
  });
  const frames = [[8, 22], [-5, 58], [3, 39], [1, 38], [-3, 63], [1, 29], [0, 43]];
  function split(delay) {
    if (!motion.matches) return;
    const timing = { duration: delay ? 540 : 320, delay, easing: "steps(12, end)" };
    // Cut a strip out of the white letters for the first two displacements.
    label.getAnimations().forEach(animation => animation.cancel());
    label.animate(frames.map(([, y], step) => {
      const end = y + (step < 2 ? 15 : 0);
      return { clipPath: `polygon(0 0, 100% 0, 100% ${y}%, 0 ${y}%, 0 ${end}%, 100% ${end}%, 100% 100%, 0 100%)` };
    }), timing);
    echoes.forEach((echo, i) => {
      echo.getAnimations().forEach(animation => animation.cancel());
      const direction = i ? -1 : 1;
      echo.animate(frames.map(([shift, y], step) => ({
        clipPath: `inset(${i ? 84 - y : y}% 0 ${i ? y : 84 - y}% 0)`,
        transform: `translateX(${shift * direction}px)`,
        opacity: 0.9 - step * 0.15,
      })), timing);
    });
  }
  split(400);
  button.addEventListener("pointerenter", event => { if (event.pointerType === "mouse") split(0); });
  button.addEventListener("focus", () => { if (button.matches(":focus-visible")) split(0); });
}

function setupPlayer(section) {
  const dialog = section.querySelector("dialog");
  const player = dialog.querySelector("video");
  const error = dialog.querySelector(".film-error");
  const showError = () => {
    if (!dialog.open) return;
    error.querySelector("a").href = player.src;
    error.hidden = false;
  };
  player.addEventListener("error", showError);
  section.querySelector(".watch").addEventListener("click", () => {
    dialog.showModal();
    section.querySelector(".sky").pause();
    error.hidden = true;
    if (!player.src || player.error) player.src = "assets/launch/atlas.mp4";
    player.play().catch(showError);
  });
  dialog.querySelector("button").addEventListener("click", () => dialog.close());
  dialog.addEventListener("close", () => player.pause());
}

export function startPremiere(section) {
  const header = document.querySelector(".masthead");
  const pin = () => header.classList.toggle("pinned", scrollY > 24);
  pin();
  window.addEventListener("scroll", pin, { passive: true });

  const watch = section.querySelector(".watch");
  setupPlayer(section);
  function focusTrailer() {
    if (location.hash !== "#trailer") return;
    section.scrollIntoView({ block: "start", behavior: "instant" });
    watch.focus({ preventScroll: true });
  }
  window.addEventListener("hashchange", focusTrailer);
  let timer, stopScene;
  function sync() {
    clearTimeout(timer);
    const now = Date.now(), phase = phaseAt(now);
    if (phase !== section.dataset.phase) {
      stopScene?.();
      section.classList.remove("running", "still", "caption");
      section.dataset.phase = phase;
      section.querySelector(".teaser").hidden = phase === "film";
      section.querySelector(".film").hidden = phase !== "film";
      stopScene = playScene(section, phase);
      if (phase === "film") {
        setupWatch(watch);
        focusTrailer();
      }
    }
    if (phase === "film") {
      document.removeEventListener("visibilitychange", sync);
      window.removeEventListener("pageshow", sync);
      return;
    }
    timer = setTimeout(sync, Math.min(PREMIERE - now, 60_000));
  }
  document.addEventListener("visibilitychange", sync);
  window.addEventListener("pageshow", sync);
  sync();
}

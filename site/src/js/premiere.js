// 19:30 and 20:00 CET, simultaneous in every time zone.
const SUNRISE = Date.parse("2026-12-18T18:30:00Z");
const PREMIERE = Date.parse("2026-12-18T19:00:00Z");

export function phaseAt(now) {
  if (now < SUNRISE) return "eclipse";
  if (now < PREMIERE) return "sunrise";
  return "film";
}

function playScene(section, phase) {
  const alignment = phase === "film";
  const cue = alignment ? 4.65 : 3.4;
  const clip = section.querySelector(".sky");
  const skip = section.querySelector(".skip-intro");
  const events = new AbortController();
  const { signal } = events;
  let fallback;
  const reveal = () => {
    clearTimeout(fallback);
    if (section.classList.contains("caption")) return;
    section.classList.add("caption");
    if (alignment) {
      section.querySelector(".teaser").hidden = true;
      section.querySelector(".film").hidden = false;
      const watch = section.querySelector(".watch");
      setupWatch(watch);
      if (skip === document.activeElement) watch.focus();
      skip.hidden = true;
    }
  };
  const still = () => {
    if (signal.aborted) return;
    clip.pause();
    section.classList.add("still");
    reveal();
    events.abort();
  };
  if (matchMedia("(prefers-reduced-motion: reduce)").matches || navigator.connection?.saveData) {
    still();
    return;
  }
  // Cue against the movie clock. Don't leave a stalled connection on a blank frame.
  const guard = () => { clearTimeout(fallback); fallback = setTimeout(still, 5000); };
  skip.hidden = !alignment;
  skip.addEventListener("click", still, { signal });
  clip.addEventListener("playing", () => section.classList.add("running"), { signal });
  clip.addEventListener("timeupdate", () => {
    if (clip.currentTime < cue) guard();
    else reveal();
  }, { signal });
  clip.addEventListener("error", still, { signal });
  clip.muted = true;
  clip.src = alignment ? "assets/launch/align.mp4" : "assets/launch/rise.mp4";
  guard();
  clip.play().catch(still);
  return () => {
    events.abort();
    clearTimeout(fallback);
    clip.pause();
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
  section.querySelector(".film button").addEventListener("click", () => {
    dialog.showModal();
    error.hidden = true;
    if (!player.src || player.error) player.src = "assets/launch/atlas.mp4";
    player.play().catch(showError);
  });
  dialog.querySelector("button").addEventListener("click", () => dialog.close());
  dialog.addEventListener("close", () => player.pause());
}

export function startPremiere(section) {
  // Shared map links should go straight to their terrain, without loading an intro.
  if (location.hash === "#generate" || new URLSearchParams(location.search).has("seed")) {
    section.hidden = true;
    return;
  }
  const teaser = section.querySelector(".teaser");
  let timer, stopScene;
  function sync() {
    clearTimeout(timer);
    const now = Date.now(), phase = phaseAt(now);
    if (phase !== section.dataset.phase) {
      stopScene?.();
      const fadeOut = section.dataset.phase === "sunrise" && section.classList.contains("caption");
      section.classList.remove("running", "still", "caption");
      section.dataset.phase = phase;
      if (phase === "film") {
        teaser.hidden = !fadeOut;
        setupPlayer(section);
      } else {
        teaser.textContent = phase === "sunrise" ? "The planets didnt align yet.." : "Let the planets align.";
      }
      if (phase !== "eclipse") stopScene = playScene(section, phase);
    }
    if (phase === "film") {
      document.removeEventListener("visibilitychange", sync);
      window.removeEventListener("pageshow", sync);
      return;
    }
    // Recheck the wall clock on wake. Background tabs can miss either boundary.
    const next = phase === "eclipse" ? SUNRISE : PREMIERE;
    timer = setTimeout(sync, Math.min(next - now, 60_000));
  }
  document.addEventListener("visibilitychange", sync);
  window.addEventListener("pageshow", sync);
  sync();
}

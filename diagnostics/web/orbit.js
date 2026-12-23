"use strict";

async function inspect() {
  const scene = new URLSearchParams(location.search).get("scene");
  if (!["bounce", "edge", "remove"].includes(scene)) throw new Error("Unknown scene");
  await wasm_bindgen({module_or_path: "/re_viewer_bg.wasm"});
  const handle = new wasm_bindgen.WebHandle({
    url: [location.origin + "/" + scene + ".rrd"],
    analytics: "off",
    hideWelcomeScreen: true,
    enableHistory: false,
  });
  await handle.start(document.querySelector("#view"));
  document.querySelector("#status").remove();
  window.addEventListener("pagehide", () => handle.destroy(), {once: true});
}

inspect().catch((error) => {
  document.querySelector("#status").textContent = "Viewer unavailable. " + error;
});

// Provenance: written in this repository, for the pages of a task report (page.rs).
"use strict";
const tip = document.getElementById("tip");
document.addEventListener("pointermove", (e) => {
  const on = e.target instanceof Element ? e.target.closest("[data-t]") : null;
  tip.hidden = !on;
  if (!on) return;
  tip.textContent = on.getAttribute("data-t");
  const box = tip.getBoundingClientRect();
  tip.style.left = Math.max(4, Math.min(e.clientX + 14, innerWidth - box.width - 4)) + "px";
  tip.style.top = (e.clientY + 18 + box.height > innerHeight ? e.clientY - box.height - 10 : e.clientY + 18) + "px";
});
const who = document.getElementById("who"), what = document.getElementById("what"), shown = document.getElementById("shown");
const rows = [...document.querySelectorAll("#log tbody tr")];
const pick = () => {
  let n = 0;
  for (const r of rows) {
    const on = (who.value === "" || r.dataset.who === who.value) && (what.value === "" || r.dataset.what === what.value);
    r.hidden = !on;
    if (on) n += 1;
  }
  shown.textContent = `${n} of ${rows.length} shown`;
};
who.addEventListener("change", pick);
what.addEventListener("change", pick);
document.querySelector(".pick").hidden = false;
pick();

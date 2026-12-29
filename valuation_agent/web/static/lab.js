// The strategy lab. Uses $, element, show, request and drawBlocks from app.js.
let labLoad = 0; // a newer request makes older ones stop updating the page

async function showLab() {
  const mine = ++labLoad;
  const query = new URLSearchParams({ times: $("times").value, rate: $("rate").value });
  show("lab-error", "");
  show("lab-status", "Working… The first time each day takes up to a minute, while prices load.");
  try {
    const page = await request(`/api/lab?${query}`);
    if (mine !== labLoad) return;
    drawBlocks($("lab-body"), page.blocks);
    $("lab-downloads").replaceChildren(...[["xlsx", "Excel"], ["pdf", "PDF"], ["docx", "Word"]].map(([kind, label]) => {
      const link = element("a", `Download ${label}`);
      link.href = `/lab.${kind}?${query}`;
      return link;
    }));
    $("lab-report").hidden = false;
  } catch (e) {
    if (mine === labLoad) show("lab-error", e.message);
  } finally {
    if (mine === labLoad) show("lab-status", "");
  }
}

$("lab-form").addEventListener("submit", (event) => { event.preventDefault(); showLab(); });
$("tab-lab").addEventListener("click", () => { if ($("lab-report").hidden) showLab(); });

const $ = (id) => document.getElementById(id);
const rupees = (x) => "₹" + x.toLocaleString("en-IN", x >= 1000 ? { maximumFractionDigits: 0 } : { minimumFractionDigits: 2, maximumFractionDigits: 2 });
const percent = (x) => (x * 100).toFixed(0) + "%";
const signed = (x) => (x >= 0 ? "+" : "−") + Math.abs(x * 100).toFixed(0) + "%";
let current = 0; // a newer request makes older ones stop updating the page

function element(tag, text, className) {
  const node = document.createElement(tag);
  node.textContent = text;
  if (className) node.className = className;
  return node;
}

function show(id, text) {
  $(id).textContent = text;
  $(id).hidden = !text;
}

async function request(url, options) {
  let response;
  try {
    response = await fetch(url, options);
  } catch {
    throw new Error("Cannot reach the server. Check that it is still running, then try again.");
  }
  const body = await response.json().catch(() => ({}));
  if (!response.ok) {
    throw new Error(body.error || (response.status === 404 ? "This report is no longer available. Generate it again." : "The server could not handle that request."));
  }
  return body;
}

function fill(body, rows) {
  body.replaceChildren(...rows.map((cells) => {
    const row = document.createElement("tr");
    row.append(...cells.map(([text, className]) => element("td", text, className)));
    return row;
  }));
}

function table(section, rows) {
  fill(section.querySelector("tbody"), rows);
  section.querySelector(".scroll").hidden = !rows.length;
}

const points = (r) => (r.stock === null || r.nifty === null ? "n/a" : (r.stock >= r.nifty ? "+" : "−") + Math.abs((r.stock - r.nifty) * 100).toFixed(0) + " points");
const signedOr = (x) => (x === null ? "n/a" : signed(x));

function showPerformance(r, symbol) {
  const p = r.performance;
  $("performance").hidden = !p;
  if (!p) return;
  $("verdict").textContent = p.verdict;
  $("footnote").textContent = p.footnote;
  $("performance-chart").hidden = !r.performance_chart;
  if (r.performance_chart) {
    $("performance-chart").src = r.performance_chart;
    $("performance-chart").alt = `${symbol} against the Nifty 50${p.sector ? " and the " + p.sector : ""}, each starting at 100. The table below has the returns.`;
  }
  const head = document.createElement("tr");
  head.append(...["Period", symbol, "Nifty 50", ...(p.sector ? [p.sector] : []), "Ahead of the Nifty 50"].map((h, i) => {
    const cell = element("th", h, i ? "n" : "");
    cell.scope = "col";
    return cell;
  }));
  $("returns").tHead.replaceChildren(head);
  fill($("returns").tBodies[0], p.returns.map((x) => [[x.period], [signedOr(x.stock), "n"], [signedOr(x.nifty), "n"], ...(p.sector ? [[signedOr(x.sector), "n"]] : []), [points(x), "n"]]));
  fill($("indicators").tBodies[0], p.indicators.map(([name, value, meaning]) => [[name], [value, "n"], [meaning]]));
}

const pictures = new Map(); // object URLs to release, by the element that shows them

// Sections of text, lists, tables and charts, as sent by the server.
function drawBlocks(target, blocks) {
  (pictures.get(target) || []).forEach(URL.revokeObjectURL);
  const urls = [], nodes = [];
  let section = "";
  for (const block of blocks) {
    if (block.section !== section) nodes.push(element("h3", (section = block.section)));
    if (block.kind === "text") nodes.push(element("p", block.body));
    if (block.kind === "list") {
      const list = document.createElement("ul");
      list.append(...block.body.map((x) => element("li", x)));
      nodes.push(list);
    }
    if (block.kind === "chart") {
      const image = document.createElement("img");
      image.src = URL.createObjectURL(new Blob([Uint8Array.from(block.body.match(/../g), (x) => parseInt(x, 16))], { type: "image/png" }));
      urls.push(image.src);
      image.alt = `${section}, as a chart. The tables have the figures.`;
      nodes.push(image);
    }
    if (block.kind === "table") {
      const { header, rows, words } = block.body;
      const style = (i) => (i && !words.includes(i) ? "n" : "");
      const grid = document.createElement("table"), head = document.createElement("tr");
      head.append(...header.map((h, i) => Object.assign(element("th", h, style(i)), { scope: "col" })));
      grid.createTHead().append(head);
      fill(grid.createTBody(), rows.map((r) => r.map((x, i) => [x, style(i)])));
      const scroll = element("div", "", "scroll");
      scroll.append(grid);
      nodes.push(scroll);
    }
  }
  pictures.set(target, urls);
  target.replaceChildren(...nodes);
}

function render(job) {
  const r = job.report;
  $("name").textContent = `${r.name} (${job.symbol})`;
  $("headline").textContent = r.headline;
  $("downloads").replaceChildren(...[["xlsx", "Excel"], ["pdf", "PDF"], ["docx", "Word"]].map(([kind, label]) => {
    const link = element("a", `Download ${label}`);
    link.href = `/reports/${job.id}.${kind}`;
    return link;
  }));
  $("cautions").hidden = !r.cautions.length;
  $("cautions").querySelector("ul").replaceChildren(...r.cautions.map((c) => element("li", c)));
  $("summary").replaceChildren(element("h3", "Summary"), ...r.summary.map((s) => element("p", s)));
  if (r.model_text) {
    $("summary").append(element("p", "A language model wrote this summary, and its words are not checked. The figures in the tables are calculated by code.", "hint"));
  }
  $("valuation").hidden = !r.cases.length;
  table($("valuation"), r.cases.map((c) => [
    [c.name[0].toUpperCase() + c.name.slice(1)], [rupees(c.value), "n"], [signed(c.value / r.price - 1), "n"], [c.rationale],
  ]));
  showPerformance(r, job.symbol);
  drawBlocks($("factors"), r.factors);
  drawBlocks($("rules"), r.rules);
  table($("forecast"), r.forecast.map((f) => [
    [f.date], [rupees(f.price), "n"], [`${rupees(f.low)} to ${rupees(f.high)}`, "n"], [percent(f.chance_of_rise), "n"],
  ]));
  $("note").textContent = r.forecast_note;
  $("chart").hidden = !r.chart;
  if (r.chart) {
    $("chart").src = r.chart;
    $("chart").alt = `Share price over the past year, closing at ${rupees(r.price)}` + (r.forecast.length ? ", with the six-month forecast range. The table below has the figures." : ".");
  }
  $("report").hidden = false;
  $("name").focus();
}

$("form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const mine = ++current;
  const number = (id) => ($(id).value === "" ? null : Number($(id).value));
  const type = document.querySelector("input[name=type]:checked");
  $("report").hidden = true;
  show("error", "");
  show("status", "Starting…");
  $("go").disabled = true;
  try {
    let job = await request("/api/reports", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ symbol: $("symbol").value, detailed: type?.value === "detailed", growth: number("growth"), margin: number("margin") }),
    });
    while (job.status === "waiting" || job.status === "working") {
      show("status", job.step);
      await new Promise((done) => setTimeout(done, 1500));
      job = await request(`/api/reports/${job.id}`);
      if (mine !== current) return;
    }
    if (job.status === "failed") throw new Error(job.error);
    render(job);
  } catch (error) {
    show("error", error.message);
  } finally {
    if (mine === current) {
      show("status", "");
      $("go").disabled = false;
    }
  }
});

let timer;
$("symbol").addEventListener("input", () => {
  clearTimeout(timer);
  timer = setTimeout(async () => {
    const found = await request("/api/symbols?q=" + encodeURIComponent($("symbol").value)).catch(() => []);
    $("symbols").replaceChildren(...found.map((s) => {
      const option = element("option", s.name);
      option.value = s.symbol;
      return option;
    }));
  }, 200);
});

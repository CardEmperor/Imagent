const $ = (id) => document.getElementById(id);
const rupees = (x) => "₹" + x.toLocaleString("en-IN", x >= 1000 ? { maximumFractionDigits: 0 } : { minimumFractionDigits: 2, maximumFractionDigits: 2 });
const percent = (x) => (x * 100).toFixed(0) + "%";
const signed = (x) => (x >= 0 ? "+" : "−") + Math.abs(x * 100).toFixed(0) + "%";
const isStatic = "static" in document.body.dataset; // the public site: finished reports, no server
let companies = null; // the public site's list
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

function showPerformance(r, chart, symbol) {
  const p = r.performance;
  $("performance").hidden = !p;
  if (!p) return;
  $("verdict").textContent = p.verdict;
  $("performance-chart").hidden = !chart;
  if (chart) {
    $("performance-chart").src = chart;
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

function render(job) {
  const r = job.report;
  $("name").textContent = `${r.name} (${job.symbol})`;
  $("headline").textContent = r.headline;
  $("downloads").replaceChildren(...[["xlsx", "Excel"], ["pdf", "PDF"], ["docx", "Word"]].map(([kind, label]) => {
    const link = element("a", `Download ${label}`);
    link.href = isStatic ? `reports/${job.file}.${kind}` : `/reports/${job.id}.${kind}`;
    if (isStatic) link.download = `${job.file}_${r.price_date}.${kind}`;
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
  showPerformance(r, isStatic ? r.performance && `reports/${job.file}_nifty.png?${r.price_date}` : r.performance_chart, job.symbol);
  table($("forecast"), r.forecast.map((f) => [
    [f.date], [rupees(f.price), "n"], [`${rupees(f.low)} to ${rupees(f.high)}`, "n"], [percent(f.chance_of_rise), "n"],
  ]));
  $("note").textContent = r.forecast_note;
  const chart = isStatic ? r.has_chart && `reports/${job.file}.png?${r.price_date}` : r.chart;
  $("chart").hidden = !chart;
  if (chart) {
    $("chart").src = chart;
    $("chart").alt = `Share price over the past year, closing at ${rupees(r.price)}` + (r.forecast.length ? ", with the six-month forecast range. The table below has the figures." : ".");
  }
  $("report").hidden = false;
  $("name").focus();
}

async function finished(typed) {
  companies ??= await request("symbols.json");
  const wanted = typed.trim().toUpperCase();
  const company = companies.find((c) => c.symbol === wanted) || companies.find((c) => c.name.toUpperCase() === wanted);
  if (!company) throw new Error(`There is no report for ${wanted}. Check the NSE symbol; smaller companies are not covered.`);
  return { symbol: company.symbol, file: company.file, report: await request(`reports/${company.file}.json`) };
}

$("form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const mine = ++current;
  const number = (id) => (!$(id) || $(id).value === "" ? null : Number($(id).value));
  const type = document.querySelector("input[name=type]:checked");
  $("report").hidden = true;
  show("error", "");
  show("status", "Starting…");
  $("go").disabled = true;
  try {
    if (isStatic) {
      const job = await finished($("symbol").value);
      if (mine === current) {
        history.replaceState(null, "", "#" + encodeURIComponent(job.symbol)); // a link that opens this report
        render(job);
      }
      return;
    }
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
    const found = isStatic ? matching($("symbol").value) : await request("/api/symbols?q=" + encodeURIComponent($("symbol").value)).catch(() => []);
    $("symbols").replaceChildren(...found.map((s) => {
      const option = element("option", s.name);
      option.value = s.symbol;
      return option;
    }));
  }, 200);
});

function matching(typed) {
  const q = typed.trim().toUpperCase();
  if (!q || !companies) return [];
  const starts = companies.filter((c) => c.symbol.startsWith(q));
  return starts.concat(companies.filter((c) => !c.symbol.startsWith(q) && (c.symbol.includes(q) || c.name.toUpperCase().includes(q)))).slice(0, 10);
}

function openLinked() {
  const symbol = decodeURIComponent(location.hash.slice(1));
  if (symbol) {
    document.dispatchEvent(new CustomEvent("show-company"));
    $("symbol").value = symbol;
    $("form").requestSubmit();
  }
}

if (isStatic) {
  request("symbols.json").then((list) => { companies = list; }).catch(() => {});
  window.addEventListener("hashchange", openLinked);
  openLinked();
}

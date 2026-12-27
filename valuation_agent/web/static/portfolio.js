// The portfolio page. Uses $, element, fill, show, request and isStatic from app.js, and parseHoldings from holdings.js.
const assets = document.currentScript.src.replace(/portfolio\.js.*$/, "");
let listed = null; // [{symbol, name, price}] of every company
let market = null; // the public site's data, as text for the worker
let reader = null; // text recognition, started on the first picture
let analyst = null; // the public site's Python worker

const tabs = [$("tab-company"), $("tab-portfolio")];
function select(tab, focus) {
  for (const t of tabs) {
    const on = t === tab;
    t.setAttribute("aria-selected", on);
    t.tabIndex = on ? 0 : -1;
    $(t.getAttribute("aria-controls")).hidden = !on;
  }
  if (focus) tab.focus();
}
for (const t of tabs) {
  t.addEventListener("click", () => select(t));
  t.addEventListener("keydown", (e) => {
    if (e.key === "ArrowLeft" || e.key === "ArrowRight") select(tabs[1 - tabs.indexOf(t)], true);
  });
}
document.addEventListener("show-company", () => select(tabs[0]));

async function companyList() {
  if (listed) return listed;
  if (isStatic) {
    const response = await fetch("market.json").catch(() => null);
    if (!response?.ok) throw new Error("The market data could not be loaded. Check your connection, then try again.");
    market = await response.text();
    listed = Object.entries(JSON.parse(market).companies).map(([symbol, c]) => ({ symbol, name: c.name, price: c.closes.at(-1) }));
  } else {
    listed = await request("/api/companies");
  }
  $("all-symbols").replaceChildren(...listed.map((c) => {
    const option = element("option", c.name);
    option.value = c.symbol;
    return option;
  }));
  return listed;
}

// Phone screenshots are small and often dark; the reader does best with large black text on white.
async function prepare(file) {
  const picture = await createImageBitmap(file).catch(() => { throw new Error(`${file.name} is not a picture this browser can open.`); });
  const scale = Math.min(Math.max(1, 2200 / picture.width), 3, Math.sqrt(2.4e7 / (picture.width * picture.height)));
  const canvas = document.createElement("canvas");
  canvas.width = Math.round(picture.width * scale);
  canvas.height = Math.round(picture.height * scale);
  const context = canvas.getContext("2d", { willReadFrequently: true });
  context.imageSmoothingQuality = "high";
  context.drawImage(picture, 0, 0, canvas.width, canvas.height);
  const image = context.getImageData(0, 0, canvas.width, canvas.height), d = image.data;
  let total = 0;
  for (let i = 0; i < d.length; i += 4) {
    // The darkest channel on light screens keeps coloured text dark; the brightest does so on dark ones.
    total += (d[i] + d[i + 1] + d[i + 2]) / 3;
  }
  const dark = total / (d.length / 4) < 128;
  for (let i = 0; i < d.length; i += 4) {
    const v = dark ? 255 - Math.max(d[i], d[i + 1], d[i + 2]) : Math.min(d[i], d[i + 1], d[i + 2]);
    d[i] = d[i + 1] = d[i + 2] = v;
  }
  context.putImageData(image, 0, 0);
  return canvas;
}

async function readPicture(file) {
  reader ??= Tesseract.createWorker("eng", 1, {
    workerPath: assets + "ocr/worker.min.js", corePath: assets + "ocr/tesseract-core-simd-lstm.wasm.js", langPath: assets + "ocr", workerBlobURL: false,
  }).then(async (worker) => {
    await worker.setParameters({ tessedit_pageseg_mode: "6", preserve_interword_spaces: "1" });
    return worker;
  });
  reader.catch(() => { reader = null; });
  const worker = await reader;
  return (await worker.recognize(await prepare(file))).data.text;
}

function addRow({ symbol = "", quantity = null, cost = null, sure = true } = {}) {
  const row = document.createElement("tr");
  const input = (value, label, options) => {
    const box = Object.assign(document.createElement("input"), { value: value ?? "", ...options });
    box.setAttribute("aria-label", label);
    const cell = document.createElement("td");
    cell.append(box);
    row.append(cell);
    return box;
  };
  const box = input(symbol, "NSE symbol", { maxLength: 20, spellcheck: false });
  box.setAttribute("list", "all-symbols");
  input(quantity, "Quantity", { placeholder: "Quantity", type: "number", min: 0, step: "any" });
  input(cost, "Average price in rupees", { placeholder: "Average price", type: "number", min: 0, step: "any" });
  const name = element("td", "");
  const describe = () => {
    const company = listed?.find((c) => c.symbol === box.value.trim().toUpperCase());
    name.textContent = company ? `${company.name}, now ₹${company.price.toLocaleString("en-IN")}` : box.value.trim() ? "Not found on NSE: check the symbol" : "";
    row.classList.toggle("check", !sure || (Boolean(box.value.trim()) && !company));
  };
  row.addEventListener("input", () => { sure = true; describe(); });
  describe();
  const remove = element("button", "Remove", "quiet");
  remove.type = "button";
  remove.addEventListener("click", () => { row.remove(); note(); });
  const last = document.createElement("td");
  last.append(remove);
  row.append(name, last);
  $("rows").tBodies[0].append(row);
  $("review").hidden = false;
}

function note() {
  const rows = [...$("rows").tBodies[0].rows], unsure = rows.filter((r) => r.classList.contains("check")).length;
  $("review").hidden = !rows.length;
  $("review-note").textContent = `${rows.length} holding${rows.length === 1 ? "" : "s"} found. ` +
    (unsure ? `Check the ${unsure} highlighted: the symbol or a number is missing or uncertain. ` : "Check them against your broker. ") +
    "Quantity and average price are optional, but the report says more with them.";
}

function add(found) {
  const have = new Set([...$("rows").tBodies[0].rows].map((r) => r.cells[0].firstChild.value.trim().toUpperCase()));
  const fresh = found.filter((f) => !have.has(f.symbol)); // screenshots of a long list overlap
  fresh.forEach(addRow);
  note();
  return fresh.length;
}

async function busy(work) {
  show("portfolio-error", "");
  const controls = [$("files"), $("add-typed"), $("analyse")];
  controls.forEach((c) => { c.disabled = true; });
  try {
    await work();
  } catch (error) {
    show("portfolio-error", error.message);
  } finally {
    show("reading", "");
    controls.forEach((c) => { c.disabled = false; });
  }
}

$("files").addEventListener("change", () => busy(async () => {
  const files = [...$("files").files];
  $("files").value = "";
  show("reading", "Loading the list of companies…");
  const companies = await companyList();
  for (const [i, file] of files.entries()) {
    if (file.size > 25e6) throw new Error(`${file.name} is larger than 25 MB.`);
    const picture = file.type.startsWith("image/");
    show("reading", `Reading ${file.name}${files.length > 1 ? ` (${i + 1} of ${files.length})` : ""}${picture ? ". The first picture takes a few seconds longer" : ""}…`);
    const text = picture ? await readPicture(file) : await file.text();
    const found = parseHoldings(text, companies);
    if (!found.length) {
      throw new Error(`No holdings were recognised in ${file.name}. Try a sharper screenshot that shows the names and quantities, or type them.`);
    }
    add(found);
  }
}));

$("add-typed").addEventListener("click", () => busy(async () => {
  show("reading", "Loading the list of companies…");
  const found = parseHoldings($("typed").value, await companyList(), { typed: true });
  if (!found.length) throw new Error("No companies were recognised. Put one holding on each line, starting with its NSE symbol.");
  add(found);
  $("typed").value = "";
}));

$("add-row").addEventListener("click", () => { addRow(); note(); $("rows").tBodies[0].lastChild.querySelector("input").focus(); });
$("clear").addEventListener("click", () => { $("rows").tBodies[0].replaceChildren(); note(); $("portfolio-report").hidden = true; });

function holdings() {
  return [...$("rows").tBodies[0].rows].map((r) => {
    const [symbol, quantity, cost] = [...r.querySelectorAll("input")].map((i) => i.value.trim());
    return { symbol: symbol.toUpperCase(), quantity: quantity === "" ? null : Number(quantity), cost: cost === "" ? null : Number(cost) };
  }).filter((h) => h.symbol);
}

const progress = (text) => show("portfolio-status", text);

// Public site: Python in a worker. The page never sends the holdings anywhere.
function ask(message) {
  analyst ??= new Worker(assets + "portfolio-worker.js", { type: "module" });
  return new Promise((resolve, reject) => {
    analyst.onmessage = ({ data }) => {
      if (data.step) progress(data.step);
      else if (data.error) reject(new Error(data.error));
      else resolve(data);
    };
    analyst.onerror = () => { analyst = null; reject(new Error("The analysis could not start. Reload the page and try again.")); };
    analyst.postMessage(message);
  });
}

async function onServer(rows) {
  let job = await request("/api/portfolios", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ holdings: rows }) });
  while (job.status === "waiting" || job.status === "working") {
    progress(job.step);
    await new Promise((done) => setTimeout(done, 1200));
    job = await request(`/api/reports/${job.id}`);
  }
  if (job.status === "failed") throw new Error(job.error);
  return { page: job.portfolio, link: (kind) => `/reports/${job.id}.${kind}` };
}

async function inBrowser(rows) {
  await companyList();
  const { page } = await ask({ holdings: JSON.stringify(rows), market });
  return { page: JSON.parse(page), link: null };
}

function save(bytes, name, type) {
  const link = element("a", "");
  link.href = URL.createObjectURL(new Blob([bytes], { type }));
  link.download = name;
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 60000);
}

function download(kind, label, result) {
  const link = element("a", `Download ${label}`);
  link.href = result.link ? result.link(kind) : "#";
  if (!result.link) {
    link.setAttribute("role", "button");
    link.addEventListener("click", async (event) => {
      event.preventDefault();
      try {
        progress(`Making the ${label} file…`);
        const { file } = await ask({ kind });
        save(file, `portfolio_${result.page.price_date}.${kind}`, "application/octet-stream");
      } catch (error) {
        show("portfolio-error", error.message);
      } finally {
        progress("");
      }
    });
  }
  return link;
}

const bytes = (hex) => Uint8Array.from(hex.match(/../g), (x) => parseInt(x, 16));
let pictures = [];

function draw({ page }) {
  pictures.forEach(URL.revokeObjectURL);
  pictures = [];
  let section = "";
  const nodes = [];
  for (const block of page.blocks) {
    if (block.section !== section) nodes.push(element("h3", (section = block.section)));
    if (block.kind === "text") nodes.push(element("p", block.body));
    if (block.kind === "list") {
      const list = document.createElement("ul");
      list.append(...block.body.map((x) => element("li", x)));
      nodes.push(list);
    }
    if (block.kind === "chart") {
      const image = document.createElement("img");
      image.src = URL.createObjectURL(new Blob([bytes(block.body)], { type: "image/png" }));
      pictures.push(image.src);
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
  $("portfolio-body").replaceChildren(...nodes);
}

$("holdings-form").addEventListener("submit", (event) => {
  event.preventDefault();
  busy(async () => {
    const rows = holdings();
    if (!rows.length) throw new Error("Add at least one holding.");
    $("portfolio-report").hidden = true;
    try {
      progress("Starting…");
      const result = await (isStatic ? inBrowser(rows) : onServer(rows));
      draw(result);
      $("portfolio-headline").textContent = result.page.headline;
      $("portfolio-downloads").replaceChildren(download("xlsx", "Excel", result), download("pdf", "PDF", result), download("docx", "Word", result));
      $("portfolio-report").hidden = false;
      $("portfolio-title").focus();
    } finally {
      progress("");
    }
  });
});

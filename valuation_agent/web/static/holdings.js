// Read holdings from the text of a broker screenshot, a CSV file or a typed list.
// Every row is shown to the user to check, so an uncertain guess is marked rather than dropped.
(function (root) {
  const NOISE = new Set(("QTY QUANTITY AVG AVERAGE LTP COST PRICE VALUE CUR CURRENT INVESTED INVESTMENT TOTAL NET DAY CHG CHANGE PNL P&L PL NSE BSE EQ " +
    "HOLDINGS HOLDING STOCKS STOCK SHARES SHARE UNITS PORTFOLIO RETURNS RETURN GAIN LOSS TODAY TODAYS OVERALL SYMBOL INSTRUMENT COMPANY NAME ISIN THE AND " +
    "BUY SELL ORDERS WATCHLIST POSITIONS FUNDS HOME SEARCH ANALYTICS FAMILY MARKET MKT RS INR AT IN OF ON TO").split(" "));
  const FILLER = new Set(["LTD", "LIMITED", "THE", "CO", "COMPANY", "CORP", "CORPORATION", "INDIA", "IND", "AND"]);
  const NUMBER = /\d[\d,]*(?:\.\d+)?/;

  const number = (text) => {
    const m = String(text).match(NUMBER);
    return m ? Number(m[0].replace(/,/g, "")) : null;
  };
  const words = (text) => text.toUpperCase().replace(/[^A-Z0-9& ]+/g, " ").split(/\s+/).filter(Boolean);

  function distanceOne(a, b) { // equal but for one wrong, missing or extra letter
    if (Math.abs(a.length - b.length) > 1) return false;
    let i = 0;
    while (i < a.length && a[i] === b[i]) i++;
    let j = 0;
    while (j < a.length - i && j < b.length - i && a[a.length - 1 - j] === b[b.length - 1 - j]) j++;
    return Math.max(a.length, b.length) - i - j <= 1;
  }

  function index(companies) {
    const bySymbol = new Map(companies.map((c) => [c.symbol, c]));
    const byFirst = new Map();
    for (const c of companies) {
      const name = words(c.name).filter((w) => !FILLER.has(w));
      if (!name.length) continue;
      if (!byFirst.has(name[0])) byFirst.set(name[0], []);
      byFirst.get(name[0]).push({ company: c, name });
    }
    return { bySymbol, byFirst, companies };
  }

  // The company a piece of text names, and whether that is certain.
  function find(text, lookup, loose) {
    const raw = text.replace(/[^A-Za-z0-9&\- ]+/g, " ").split(/\s+/).filter(Boolean);
    for (const t of raw) {
      const symbol = loose ? t.toUpperCase() : t;
      if (symbol.length > 1 && /[A-Z]/.test(symbol) && !NOISE.has(symbol) && lookup.bySymbol.has(symbol)) {
        return { company: lookup.bySymbol.get(symbol), sure: true };
      }
    }
    // Company names: the words must follow the listed name from its start.
    const said = words(text).filter((w) => /[A-Z]{2}|&/.test(w) && !FILLER.has(w));
    for (let start = 0; start < Math.min(said.length, 3); start++) {
      const options = (lookup.byFirst.get(said[start]) || []).map(({ company, name }) => {
        let n = 1;
        // Listed names are cut short, so "TECHNO" matches "TECHNOLOGIES".
        while (n < name.length && start + n < said.length && (said[start + n].startsWith(name[n]) || name[n].startsWith(said[start + n]))) n++;
        return { company, matched: n, missed: name.length - n };
      });
      if (!options.length) continue;
      options.sort((a, b) => b.matched - a.matched || a.missed - b.missed);
      const [best, next] = options;
      if (best.matched === 1 && (said[start].length < 4 || NOISE.has(said[start]))) continue;
      const alone = !next || next.matched < best.matched || next.missed > best.missed;
      return { company: best.company, sure: alone && (best.matched > 1 || options.length === 1) };
    }
    // One misread letter in a symbol.
    for (const t of raw) {
      const u = t.toUpperCase();
      if (u.length < 5 || NOISE.has(u) || !/[A-Z]{3}/.test(u) || (!loose && t !== u)) continue;
      const near = lookup.companies.filter((c) => c.symbol.length >= 5 && distanceOne(c.symbol, u));
      if (near.length === 1) return { company: near[0], sure: false };
    }
    return null;
  }

  // A rupee sign is often misread as a digit: "₹1,450" becomes "21,450".
  function plausible(cost, price) {
    if (!cost || !price || cost < price * 5) return { cost, sure: true };
    const shorter = Number(String(cost).slice(1));
    return shorter > price / 5 && shorter < price * 5 ? { cost: shorter, sure: false } : { cost, sure: false };
  }

  const COLUMNS = [
    ["quantity", /^(net\s*)?(qty|quantity|shares|units|no\.? of shares)|quantity available/i],
    ["cost", /(avg|average|buy)\.?\s*(cost|price|rate|trad\w*)?/i],
    ["symbol", /^(symbol|instrument|stock|scrip|ticker|trading ?symbol|company|name|stock name|security)/i],
  ];

  function csvCells(line, separator) {
    const cells = [];
    let cell = "", quoted = false;
    for (let i = 0; i < line.length; i++) {
      const c = line[i];
      if (c === '"' && quoted && line[i + 1] === '"') { cell += '"'; i++; }
      else if (c === '"') quoted = !quoted;
      else if (c === separator && !quoted) { cells.push(cell.trim()); cell = ""; }
      else cell += c;
    }
    cells.push(cell.trim());
    return cells;
  }

  function fromTable(lines, lookup) {
    for (const separator of [",", "\t", ";"]) {
      for (let h = 0; h < Math.min(lines.length, 40); h++) {
        const head = csvCells(lines[h], separator);
        if (head.length < 2) continue;
        const at = {};
        for (const [key, pattern] of COLUMNS) {
          const k = head.findIndex((c, i) => pattern.test(c) && !Object.values(at).includes(i));
          if (k >= 0) at[key] = k;
        }
        if (at.symbol === undefined || at.quantity === undefined) continue;
        return lines.slice(h + 1).map((line) => {
          const cells = csvCells(line, separator);
          const text = (cells[at.symbol] || "").replace(/-(EQ|BE|BZ|SM)$/i, "");
          if (!text || /^total/i.test(text)) return null;
          const found = find(text, lookup, true);
          return { symbol: found ? found.company.symbol : text.toUpperCase().slice(0, 20), quantity: number(cells[at.quantity] || ""),
            cost: at.cost === undefined ? null : number(cells[at.cost] || ""), sure: Boolean(found && found.sure) };
        }).filter(Boolean);
      }
    }
    return null;
  }

  function parse(text, companies, options = {}) {
    const lookup = index(companies);
    const lines = text.replace(/\r/g, "").split("\n").map((l) => l.trim()).filter(Boolean);
    const table = fromTable(lines, lookup);
    if (table && table.length) return merge(table);

    // Columns of a table in a picture, in the order its heading names them.
    let order = null;
    for (const line of lines) {
      const places = [["quantity", /\bqty\b|\bquantity\b/i], ["cost", /\bavg\b|\baverage\b|\bbuy price\b/i], ["price", /\bltp\b|\bcmp\b/i], ["value", /\bcur\b|\bcurrent\b|\bvalue\b/i],
        ["invested", /\binvested\b/i]].map(([k, p]) => [k, line.search(p)]).filter(([, i]) => i >= 0).sort((a, b) => a[1] - b[1]);
      if (places.length >= 3 && places.some(([k]) => k === "quantity") && !NUMBER.test(line)) { order = places.map(([k]) => k); break; }
    }

    const items = lines.map((line) => {
      const quantity = line.match(/(\d[\d,]*(?:\.\d+)?)\s*(?:qty|quantity|shares?|units?)\b/i) || line.match(/\b(?:qty|quantity|shares|units)\b\.?\s*:?\s*(\d[\d,]*(?:\.\d+)?)/i);
      const cost = line.match(/\b(?:avg|average|buy)\b\.?\s*(?:cost|price|rate)?\s*:?\s*[^\d\s]{0,2}\s*(\d[\d,]*(?:\.\d+)?)/i);
      return { line, quantity: quantity && number(quantity[1]), cost: cost && number(cost[1]), found: find(line, lookup, options.typed) };
    });
    const firstLabel = items.findIndex((x) => x.quantity);
    const firstName = items.findIndex((x) => x.found);
    // Some apps print "10 Qty. Avg. 1,450" above the name, others below it.
    const above = firstLabel >= 0 && firstLabel < firstName;
    const rows = [];
    let waiting = {}, last = null;
    for (const { line, quantity, cost, found } of items) {
      if (found) {
        last = { symbol: found.company.symbol, price: found.company.price, quantity: quantity || null, cost: cost || null, sure: found.sure };
        if (above) { last.quantity ||= waiting.quantity || null; last.cost ||= waiting.cost || null; waiting = {}; }
        rows.push(last);
        if (firstLabel < 0) fromNumbers(last, line, order);
      } else if (quantity || cost) {
        const target = above ? waiting : last;
        if (target) { target.quantity ||= quantity; target.cost ||= cost; }
      }
    }
    return merge(rows);
  }

  function fromNumbers(row, line, order) {
    // Leave out percentages and signed changes, and digits that belong to the name.
    const rest = line.replace(/[+\-−–]?\s*\d[\d,]*(?:\.\d+)?\s*%/g, " ").replace(/\b[A-Za-z&]+\d+\w*|\b\d+[A-Za-z]+\w*/g, " ");
    const numbers = (rest.match(/\d[\d,]*(?:\.\d+)?/g) || []).map((x) => Number(x.replace(/,/g, "")));
    const at = order ? [order.indexOf("quantity"), order.indexOf("cost")] : [0, 1];
    if (numbers.length > at[0]) row.quantity = numbers[at[0]];
    if (at[1] >= 0 && numbers.length > at[1]) row.cost = numbers[at[1]];
  }

  function merge(rows) {
    const seen = new Map();
    for (const { price, ...row } of rows) {
      const p = plausible(row.cost, price);
      row.cost = p.cost || null;
      row.sure = row.sure && p.sure && Boolean(row.quantity);
      const same = seen.get(row.symbol);
      if (!same) seen.set(row.symbol, row);
      else if (!same.quantity && row.quantity) Object.assign(same, row); // the same name printed twice
    }
    return [...seen.values()];
  }

  root.parseHoldings = parse;
  if (typeof module !== "undefined") module.exports = { parseHoldings: parse };
})(typeof self !== "undefined" ? self : globalThis);

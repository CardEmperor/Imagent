// Run with: node --test tests/
const test = require("node:test");
const assert = require("node:assert");
const { parseHoldings } = require("../valuation_agent/web/static/holdings.js");

const companies = [["INFY", "Infosys Limited", 1083.5], ["TCS", "Tata Consultancy Serv Lt", 2474.9], ["TATAPOWER", "Tata Power Co Ltd", 316.9],
  ["TATASTEEL", "Tata Steel Limited", 158.41], ["HAPPSTMNDS", "Happiest Minds Techno Ltd", 279.75], ["M&M", "Mahindra & Mahindra Ltd", 3500],
  ["JIOFIN", "Jio Fin Services Ltd", 203.1], ["VISL", "Vedanta Iron And Steel L", 20.72], ["TATAINVEST", "Tata Investment Corp Ltd", 577.2],
  ["HDFCBANK", "Hdfc Bank Ltd", 859.8], ["HDFCLIFE", "Hdfc Life Ins Co Ltd", 583.15], ["3MINDIA", "3m India Limited", 30000], ["TOTAL", "Total Transport Sys Ltd", 60],
].map(([symbol, name, price]) => ({ symbol, name, price }));
const read = (text, options) => parseHoldings(text, companies, options).map((r) => [r.symbol, r.quantity, r.cost]);

test("typed list", () => {
  assert.deepEqual(read("infy 10 1450\nM&M, 5 @ 2,900.50\ntcs", { typed: true }), [["INFY", 10, 1450], ["M&M", 5, 2900.5], ["TCS", null, null]]);
});

test("broker CSV with quoted cells, extra lines and a total", () => {
  const csv = 'Holdings as on 24-12-2026\n\n"Instrument","Qty.","Avg. cost","LTP","Cur. val"\n"INFY",10,"1,450.25",1083.5,10835\n"JIOFIN-EQ",100,234,203.1,20310\n"Total","","","",31145';
  assert.deepEqual(read(csv), [["INFY", 10, 1450.25], ["JIOFIN", 100, 234]]);
});

test("a CSV symbol that is not listed is kept for the user to correct", () => {
  const [row] = parseHoldings("Symbol,Quantity\nOLDNAME,5", companies);
  assert.deepEqual(row, { symbol: "OLDNAME", quantity: 5, cost: null, sure: false });
});

test("web table, with columns in the order of its heading", () => {
  const text = "Holdings (3)\nInstrument Qty. Avg. cost LTP Cur. val P&L Net chg.\nINFY 10 1,450.00 1,083.50 10,835.00 -3,665.00 -25.28%\nHAPPSTMNDS 25 364.11 279.75 6,993.75 -2,109.00 -23.17%\nTotal 23,602.75";
  assert.deepEqual(read(text), [["INFY", 10, 1450], ["HAPPSTMNDS", 25, 364.11]]);
  assert.deepEqual(read("Name LTP Qty Avg price Current\nTCS 2,474.90 4 3,100.00 9,899.60"), [["TCS", 4, 3100]]);
});

test("phone app with quantity and average above the name", () => {
  const text = "Invested 1,20,000 Current 1,00,000\n10 Qty. • Avg. 1,450.00 -25.28%\nINFY -3,665.00\nInvested 14,500.00 LTP 1,083.50 (-0.40%)\n25 Qty. • Avg. 364.11 -23.17%\nHAPPSTMNDS -2,109.00\nInvested 9,102.75 LTP 279.75 (+0.10%)";
  assert.deepEqual(read(text), [["INFY", 10, 1450], ["HAPPSTMNDS", 25, 364.11]]);
});

test("phone app with company names and the quantity below", () => {
  const text = "Happiest Minds Technologies ₹6,993\n25 shares -23.17%\nTata Power ₹3,169\n10 shares +2.10%\nVedanta Iron & Steel ₹20,720\n1000 shares";
  assert.deepEqual(read(text), [["HAPPSTMNDS", 25, null], ["TATAPOWER", 10, null], ["VISL", 1000, null]]);
});

test("an ambiguous name and a misread letter are marked as unsure", () => {
  const [hdfc] = parseHoldings("HDFC 10 800", companies);
  assert.equal(hdfc.sure, false);
  const [happiest] = parseHoldings("HAPPSTMNOS 25 364.11", companies);
  assert.deepEqual([happiest.symbol, happiest.sure], ["HAPPSTMNDS", false]);
});

test("a rupee sign read as a digit is removed from the average", () => {
  const [row] = parseHoldings("INFY 10 21,450.00", companies);
  assert.deepEqual([row.cost, row.sure], [1450, false]);
});

test("words that are also symbols are not holdings", () => {
  assert.deepEqual(read("TOTAL 5 100\nNothing here"), []);
});

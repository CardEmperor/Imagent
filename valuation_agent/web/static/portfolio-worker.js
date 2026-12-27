// Runs the portfolio analysis in the visitor's browser, with the same Python code the server version uses.
import { loadPyodide } from "./python/pyodide.mjs";
let ready = null, makeFile = null;

async function start() {
  postMessage({ step: "Preparing the analysis. The first time, this downloads about 30 MB." });
  const contents = await (await fetch("python/contents.json")).json();
  const py = await loadPyodide({ indexURL: new URL("python/", self.location).href });
  await py.loadPackage(contents.packages, { messageCallback: () => {} });
  const folder = py.runPython("import site; site.getsitepackages()[0]");
  for (const name of [...contents.wheels, "analysis.zip"]) {
    const response = await fetch("python/" + name);
    if (!response.ok) throw new Error("download failed");
    py.unpackArchive(await response.arrayBuffer(), "zip", { extractDir: folder });
  }
  py.runPython("import importlib; importlib.invalidate_caches()");
  return py;
}

onmessage = async ({ data }) => {
  let py;
  try {
    ready ??= start();
    py = await ready;
  } catch (error) {
    ready = null;
    console.error(error);
    postMessage({ error: "The analysis tools could not be downloaded. Check your connection, then try again." });
    return;
  }
  try {
    if (data.kind) {
      const result = makeFile(data.kind);
      const file = result.toJs();
      result.destroy();
      postMessage({ file });
      return;
    }
    postMessage({ step: "Analysing your holdings…" });
    const result = py.pyimport("valuation_agent.portfolio").from_browser(data.holdings, data.market);
    makeFile?.destroy();
    makeFile = result.get(1);
    postMessage({ page: result.get(0) });
    result.destroy();
  } catch (error) {
    // The last line of a Python error is "module.PortfolioError: message".
    const said = String(error.message).trim().split("\n").at(-1).match(/PortfolioError: (.*)/);
    if (!said) console.error(error);
    postMessage({ error: said ? said[1] : "Something went wrong while analysing. Check the quantities and prices, then try again." });
  }
};

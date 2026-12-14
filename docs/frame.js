/* frame.js - bridge between a view and the app shell (app.html).
 *
 * Opened on its own (GitHub Pages, a file on disk) a view does nothing here and
 * behaves as an ordinary page. Inside the shell's frame it:
 *   - reports which view is showing, so the shell can keep a bookmarkable #name;
 *   - hands links to other sites to the shell, which opens them from the top page
 *     (a sandboxed inner frame may not be allowed to open a new tab itself).
 */
(function () {
  if (window.parent === window || window.name !== "algo-view") return;
  var view = (location.pathname.split("/").pop() || "home.html").replace(/\.html$/, "") || "home";
  function tell() {
    try { window.parent.postMessage({ algoView: view }, "*"); } catch (e) { /* shell unreachable */ }
  }
  tell();
  window.addEventListener("pageshow", tell);
  document.addEventListener("click", function (e) {
    var a = e.target && e.target.closest ? e.target.closest("a[href]") : null;
    if (!a || !/^https?:\/\//i.test(a.getAttribute("href") || "")) return;
    e.preventDefault();
    var label = (a.textContent || "").replace(/[↗→]/g, "").replace(/\s+/g, " ").trim().slice(0, 140);
    try { window.parent.postMessage({ algoOpen: a.href, label: label }, "*"); } catch (err) { window.open(a.href, "_blank", "noopener"); }
  }, true);
})();

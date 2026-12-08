// Mark right-hand TOC entries that point at depth-level headings (h2.level.level-N),
// so the table of contents can show the level structure of an article.
(function () {
  function markToc() {
    var heads = document.querySelectorAll(".md-typeset h2.level");
    heads.forEach(function (h) {
      var cls = Array.prototype.find.call(h.classList, function (c) { return /^level-\d$/.test(c); });
      if (!cls || !h.id) return;
      var link = document.querySelector('.md-sidebar--secondary .md-nav__link[href="#' + h.id + '"]');
      if (link && link.parentElement) {
        link.parentElement.classList.add("toc-level", "toc-" + cls);
        link.setAttribute("data-level", cls.slice(-1));
      }
    });
  }
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", markToc);
  else markToc();
})();

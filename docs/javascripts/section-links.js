// Old bookmarks point to an anchor beside the guide link. Follow the link
// to the same heading on that page. Without JavaScript the link stays usable.
function followSectionLink() {
  // On a direct visit the browser may not have applied :target yet.
  const anchor = document.getElementById(location.hash.slice(1));
  if (!anchor?.matches(".section-links > a")) return;
  const link = anchor.parentElement.nextElementSibling;
  if (!link?.matches("a[href]")) return;
  const destination = new URL(link.href);
  destination.hash = location.hash;
  location.replace(destination);
}

window.addEventListener("hashchange", followSectionLink);
followSectionLink();

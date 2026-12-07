// Copy icons in code blocks, on the home page and the docs page.
// The text to copy is in data-copy. A check mark shows for a moment once it is copied.
const CHECK = '<svg viewBox="0 0 24 24" width="16" height="16" aria-hidden="true"><path d="M5 12l5 5L20 7"/></svg>';
for (const b of document.querySelectorAll("button.copy")) {
  const icon = b.innerHTML;
  b.addEventListener("click", async () => {
    try {
      await navigator.clipboard.writeText(b.dataset.copy);
      b.innerHTML = CHECK;
      b.classList.add("done");
      b.title = "Copied";
      setTimeout(() => { b.innerHTML = icon; b.classList.remove("done"); b.title = "Copy"; }, 1500);
    } catch {  // no clipboard access: select the command so it can be copied by hand
      const range = document.createRange();
      range.setStartAfter(b);
      range.setEndAfter(b.parentElement.lastChild);
      getSelection().removeAllRanges();
      getSelection().addRange(range);
    }
  });
}

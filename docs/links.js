// After publication, set e.g. arxiv: 'https://arxiv.org/abs/...' and
// hf: 'https://huggingface.co/ORG/MODEL'. Empty values keep the labels inactive.
const resources = {
  arxiv: "",
  hf: "https://huggingface.co/XulongZhao/DuoEmbed",
};
for (const el of document.querySelectorAll("[data-resource]")) {
  const key = el.dataset.resource;
  const url = resources[key];
  if (
    !url ||
    (key === "arxiv"
      ? !/^https:\/\/arxiv\.org\/abs\/\d{4}\.\d{4,5}(v\d+)?$/.test(url)
      : !/^https:\/\/huggingface\.co\/[\w.-]+\/[\w.-]+\/?$/.test(url))
  )
    continue;
  const a = document.createElement("a");
  a.href = url;
  a.textContent = (key === "arxiv" ? "arXiv" : "Hugging Face") + " ↗";
  a.target = "_blank";
  a.rel = "noopener noreferrer";
  el.replaceWith(a);
}

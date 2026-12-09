// PhishGuard Client Helpers (no external URL fetching)
document.addEventListener("DOMContentLoaded", () => {
  // Quick-fill synthetic demo URL chips on Home Page
  const urlInput = document.getElementById("url-input");
  document.querySelectorAll("[data-sample-url]").forEach((btn) => {
    btn.addEventListener("click", () => {
      if (urlInput) {
        urlInput.value = btn.getAttribute("data-sample-url") || "";
        urlInput.focus();
      }
    });
  });

  // Loading state feedback on scan submit
  const scanForm = document.getElementById("scan-form");
  const scanBtn = document.getElementById("scan-submit-btn");
  if (scanForm && scanBtn) {
    scanForm.addEventListener("submit", () => {
      scanBtn.disabled = true;
      scanBtn.textContent = "Analyzing...";
    });
  }
});

window.PhishGuardCharts = {
  parseJsonScript(id) {
    const el = document.getElementById(id);
    if (!el) return null;
    try {
      return JSON.parse(el.textContent);
    } catch (_err) {
      return null;
    }
  },
};

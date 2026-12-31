// Light and dark only, without Furo's "auto" step. The browser's setting is used until the reader picks one.
const browserDark = window.matchMedia("(prefers-color-scheme: dark)");

function followBrowser() {
    if (!["light", "dark"].includes(localStorage.getItem("theme"))) {
        document.body.dataset.theme = browserDark.matches ? "dark" : "light";
    }
}

browserDark.addEventListener("change", followBrowser);
document.addEventListener("DOMContentLoaded", () => {
    followBrowser();
    document.querySelectorAll(".theme-toggle").forEach((button) => {
        button.setAttribute("aria-label", "Toggle light / dark color theme");
    });
});

// Runs before Furo's own handler, and replaces it.
document.addEventListener("click", (event) => {
    if (!event.target.closest(".theme-toggle")) return;
    event.stopPropagation();
    const theme = document.body.dataset.theme === "dark" ? "light" : "dark";
    document.body.dataset.theme = theme;
    localStorage.setItem("theme", theme);
}, true);

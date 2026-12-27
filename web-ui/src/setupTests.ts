import "@testing-library/jest-dom";
import { afterEach, vi } from "vitest";

// Prevent jsdom "Not implemented: navigation" stderr from synthetic anchor download clicks.
if (typeof HTMLAnchorElement !== "undefined") {
  const originalClick = HTMLAnchorElement.prototype.click;
  HTMLAnchorElement.prototype.click = function (this: HTMLAnchorElement) {
    if (this.hasAttribute("download") || this.getAttribute("href")?.startsWith("blob:")) {
      return;
    }
    return originalClick.call(this);
  };
}

afterEach(() => {
  vi.clearAllTimers();
});
